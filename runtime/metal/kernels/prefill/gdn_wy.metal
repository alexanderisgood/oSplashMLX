// A block of C tokens of the gated delta rule. Each threadgroup carries 16
// value rows of one head. State and deltas stay FP32 across block boundaries.
// The only device stores are the live output rows and the run's final state.
#include "metal/abi/GDN.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

namespace gdn_wy {
constant constexpr uint C = 32, R = 16, D = 128;
struct Scratch {
  bfloat planes[3][R * D];
  float gram[C][C], attention[C][C], memory[C][R], response[C][R];
  float decay[C], prefix[C], tail[C];
};
static_assert(sizeof(Scratch) < 32768);

// Three BF16 parts reproduce the significand of a normal FP32 state or
// weighted delta. Truncation avoids rounding a finite high part to infinity.
inline void split(float x, threadgroup Scratch &s, uint index) {
  for (uint p = 0; p < 3; ++p) {
    const uint hi = as_type<uint>(x) & 0xffff0000u;
    s.planes[p][index] = as_type<bfloat>(ushort(hi >> 16));
    x -= as_type<float>(hi);
  }
}

template <int X, int Y, class Ptr>
inline auto tile(Ptr data, int stride) {
  return tensor(data, extents<int, X, Y>(), array<int, 2>{1, stride});
}

// One SIMD group's tile. During the state projections and update one
// operand is an FP32 matrix split over the three BF16 planes.
template <int M, int N, int K, bool TransposeB, uint Parts, class Left, class Right, class Write>
inline void product(Left left, Right right, Write write) {
  constexpr auto desc = matmul2d_descriptor(M, N, K, false, TransposeB, false);
  matmul2d<desc, execution_simdgroup> op;
  auto a = left(0);
  auto b = right(0);
  auto sum = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  op.run(a, b, sum);
  if constexpr (Parts == 3) {
    auto mid = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto lo = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto am = left(1);
    auto bm = right(1);
    auto al = left(2);
    auto bl = right(2);
    op.run(am, bm, mid);
    op.run(al, bl, lo);
    for (ushort e = 0; e < sum.get_capacity(); ++e) sum[e] += mid[e] + lo[e];
  }
  for (ushort e = 0; e < sum.get_capacity(); ++e) {
    if (!sum.is_valid_element(e)) continue;
    const auto coordinate = sum.get_multidimensional_index(e);
    write(uint(coordinate[1]), uint(coordinate[0]), sum[e]);
  }
}

template <class State, uint ValueHeads>
kernel void scan(device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]], device const bfloat *v [[buffer(2)]],
                 device const float *decay [[buffer(3)]], device const bfloat *beta [[buffer(4)]],
                 device const State *stateIn [[buffer(5)]], device State *stateOut [[buffer(6)]],
                 device bfloat *output [[buffer(7)]], constant GDNPrefillParams &params [[buffer(8)]],
                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  static_assert(R == SPLASH_GDN_SCAN_STATE_ROWS && D == SPLASH_GDN_SCAN_THREADS);
  constexpr uint keyHeads = 16, keyStride = keyHeads * D;
  const uint vh = group / (D / R), kh = vh / (ValueHeads / keyHeads), row0 = group % (D / R) * R;
  const ulong state0 = (ulong(vh) * D + row0) * D;
  threadgroup Scratch s;
  // Indexed by row and key column. The SIMD group with index sg
  // updates its 32 columns. One thread loads a column in all 16 rows.
  float state[R];
  for (uint r = 0; r < R; ++r) state[r] = float(stateIn[state0 + r * D + tid]);
  for (uint begin = 0; begin < params.tokens; begin += C) {
    // Right-align a partial block in 32 readable token rows. Its leading
    // slots are identity updates. The host selects this scan at >=64 rows.
    const uint first = min(begin, params.tokens - C), skip = begin - first;
    const uint t = first + lane;
    device bfloat *keys = k + (ulong(first) * keyHeads + kh) * D;
    device bfloat *queries = q + (ulong(first) * keyHeads + kh) * D;
    const uint halfRow = (sg % 2) * 16;
    const auto left = [&](uint) { return tile<D, 16>((sg < 2 ? keys : queries) + halfRow * keyStride, keyStride); };
    product<16, C, D, true, 1>(left, [&](uint) { return tile<D, C>(keys, keyStride); },
        [&](uint i, uint j, float dot) { (sg < 2 ? s.gram : s.attention)[halfRow + i][j] = dot; });
    if (sg == 0) s.decay[lane] = lane < skip ? 1.0f : decay[ulong(t) * ValueHeads + vh];
    for (uint r = 0; r < R; ++r) split(state[r], s, r * D + tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    product<16, R, D, true, 3>(left, [&](uint p) { return tile<D, R>(s.planes[p], D); },
        [&](uint i, uint j, float dot) { (sg < 2 ? s.memory : s.response)[halfRow + i][j] = dot; });
    // Products of decays between endpoints handle exact zero, including
    // underflow, without division or subtracting infinite log-prefixes.
    for (uint i = sg; i < C; i += 4) {
      float ratio = 1;
      for (uint j = i; j > lane; --j) ratio *= s.decay[j];
      const float b = float(beta[ulong(first + i) * ValueHeads + vh]);
      s.gram[i][lane] *= lane < i && lane >= skip ? b * ratio : 0.0f;
      s.attention[i][lane] *= lane <= i && lane >= skip ? ratio : 0.0f;
    }
    if (sg == 0) {
      float prefix = 1, tail = 1;
      for (uint j = 0; j <= lane; ++j) prefix *= s.decay[j];
      for (uint j = lane + 1; j < C; ++j) tail *= s.decay[j];
      s.prefix[lane] = prefix;
      s.tail[lane] = tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve M delta = beta (V - D K S^T) directly. A lane holds
    // one equation. Broadcast the solved pivot to all later equations,
    // accumulating P delta into the output in the same sweep.
    const ulong v0 = (ulong(t) * ValueHeads + vh) * D + row0;
    for (uint r = sg; r < R; r += 4) {
      const float b = float(beta[ulong(t) * ValueHeads + vh]);
      float delta = lane < skip ? 0.0f : b * (float(v[v0 + r]) - s.prefix[lane] * s.memory[lane][r]);
      float out = s.prefix[lane] * s.response[lane][r];
      for (uint j = skip; j < C; ++j) {
        const float pivot = simd_shuffle(delta, j);
        if (j < lane) delta = fma(-s.gram[lane][j], pivot, delta);
        if (j <= lane) out = fma(s.attention[lane][j], pivot, out);
      }
      if (lane >= skip) output[v0 + r] = bfloat(out);
      split(delta * s.tail[lane], s, r * C + lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // delta^T diag(tail) K. Reuse the projection temporaries for
    // the four independent result tiles, one slab of 512 floats per
    // SIMD group in gram and attention, then read in state-column order.
    threadgroup float (*update)[C] = (sg < 2 ? s.gram : s.attention) + (sg % 2) * R;
    product<R, 32, C, false, 3>([&](uint p) { return tile<C, R>(s.planes[p], C); },
        [&](uint) { return tile<32, C>(keys + sg * 32, keyStride); },
        [&](uint r, uint c, float x) { update[r][c] = x; });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R; ++r) state[r] = fma(state[r], s.prefix[C - 1], update[r][lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0; r < R; ++r) stateOut[state0 + r * D + tid] = State(state[r]);
}

using F32 = void(device bfloat *, device bfloat *, device const bfloat *, device const float *, device const bfloat *,
                 device const float *, device float *, device bfloat *, constant GDNPrefillParams &, uint, uint, uint, uint);
using BF16 = void(device bfloat *, device bfloat *, device const bfloat *, device const float *, device const bfloat *,
                  device const bfloat *, device bfloat *, device bfloat *, constant GDNPrefillParams &, uint, uint, uint, uint);
#define WY_SCAN(name, heads) \
  template [[host_name(name)]] kernel F32 scan<float, heads>; \
  template [[host_name(name "_bf16_state")]] kernel BF16 scan<bfloat, heads>;
WY_SCAN("prefill_gdn_wy", 48)
WY_SCAN("prefill_gdn_wy_vh32", 32)
WY_SCAN("prefill_gdn_wy_vh64", 64)
#undef WY_SCAN
} // namespace gdn_wy
