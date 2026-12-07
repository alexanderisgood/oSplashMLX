// Block WY form of the gated delta rule. Preparation is independent for every
// chunk and value head. Only the second dispatch walks the recurrent state.
#include "metal/abi/GDN.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

namespace gdn_wy {
constant constexpr uint C = SPLASH_GDN_WY_CHUNK, D = 128, KeyHeads = 16;

template <int X, int Y, class Ptr>
inline auto tile(Ptr data, int stride) {
  return tensor(data, extents<int, X, Y>(), array<int, 2>{1, stride});
}

template <int M, int N, int K, bool TransposeB, class Left, class Right, class Write>
inline void product(Left left, Right right, Write write) {
  constexpr auto desc = matmul2d_descriptor(M, N, K, false, TransposeB, false);
  matmul2d<desc, execution_simdgroup> op;
  auto sum = op.template get_destination_cooperative_tensor<Left, Right, float>();
  op.run(left, right, sum);
  for (ushort e = 0; e < sum.get_capacity(); ++e) {
    if (!sum.is_valid_element(e)) continue;
    const auto xy = sum.get_multidimensional_index(e);
    write(uint(xy[1]), uint(xy[0]), sum[e]);
  }
}

template <uint Heads, class Coef>
kernel void prep(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                 device const bfloat *v [[buffer(2)]], device const float *decay [[buffer(3)]],
                 device const bfloat *beta [[buffer(4)]], device GdnWyChunk<Coef> *chunks [[buffer(5)]],
                 constant GDNPrefillParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  const uint vh = group.x, kh = vh / (Heads / KeyHeads), begin = group.y * C;
  device auto &block = chunks[ulong(group.y) * Heads + vh];
  threadgroup bfloat keys[C][D], qv[C][D];
  threadgroup float gram[C][C], d[C], b[C], prefix[C];
  // Gram and attention consume all ratios before the inverse overwrites them.
  union Factors { float ratio[C][C]; Coef tw[C][C]; };
  threadgroup Factors factors;
  threadgroup Coef tu[C][C];
  // Live rows alone are read from device memory, even for runs shorter than C.
  for (uint i = 0; i < C; ++i) {
    const ulong at = (ulong(begin + i) * KeyHeads + kh) * D + tid;
    keys[i][tid] = begin + i < p.tokens ? k[at] : bfloat(0);
    qv[i][tid] = begin + i < p.tokens ? q[at] : bfloat(0);
  }
  if (p.tokens - begin < C && vh % (Heads / KeyHeads) == 0) {
    auto tail = reinterpret_cast<device GdnWyTail<bfloat> *>(chunks + ulong(group.y + 1) * Heads) + kh;
    for (uint i = 0; i < C; ++i) {
      tail->key[i][tid] = keys[i][tid];
      tail->query[i][tid] = qv[i][tid];
    }
  }
  if (tid < C) {
    const ulong at = ulong(begin + tid) * Heads + vh;
    d[tid] = begin + tid < p.tokens ? decay[at] : 1;
    b[tid] = begin + tid < p.tokens ? float(beta[at]) : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) {
    float acc = 1;
    for (int j = int(tid); j >= 0; --j) {
      factors.ratio[tid][j] = acc;
      acc *= d[j];
    }
    block.prefix[tid] = prefix[tid] = acc;
    acc = 1;
    for (uint j = tid + 1; j < C; ++j) acc *= d[j];
    block.tail[tid] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row0 = (sg % 2) * 16;
  product<16, C, D, true>(tile<D, 16>(sg < 2 ? keys[row0] : qv[row0], D), tile<D, C>(keys[0], D),
      [&](uint r, uint j, float dot) {
        const uint i = row0 + r;
        if (sg < 2) gram[i][j] = j < i ? b[i] * factors.ratio[i][j] * dot : 0;
        else block.attention[i][j] = Coef(j <= i ? factors.ratio[i][j] * dot : 0);
      });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each SIMD group solves eight columns of (I + L) T = I. A lane holds
  // one equation and broadcasts its solved pivot directly to later rows.
  for (uint j = sg; j < C; j += 4) {
    float x = float(lane == j);
    for (uint pivot = j; pivot < C - 1; ++pivot) {
      const float solved = simd_shuffle(x, pivot);
      if (lane > pivot) x = fma(-gram[lane][pivot], solved, x);
    }
    tu[lane][j] = Coef(x * b[j]);
    factors.tw[lane][j] = Coef(x * b[j] * prefix[j]);
  }
  for (uint i = 0; i < C; ++i)
    qv[i][tid] = begin + i < p.tokens ? v[(ulong(begin + i) * Heads + vh) * D + tid] : bfloat(0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint col = sg * 32;
  product<C, 32, C, false>(tile<C, C>(factors.tw[0], C), tile<32, C>(keys[0] + col, D),
      [&](uint i, uint c, float x) { block.w[i][col + c] = Coef(x); });
  product<C, 32, C, false>(tile<C, C>(tu[0], C), tile<32, C>(qv[0] + col, D),
      [&](uint i, uint c, float x) { block.u[i][col + c] = Coef(x); });
}

template <uint Heads, class State, class Coef, uint R>
kernel void scan(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                 device GdnWyChunk<Coef> *chunks [[buffer(2)]], device const State *stateIn [[buffer(3)]],
                 device State *stateOut [[buffer(4)]], device bfloat *out [[buffer(5)]],
                 constant GDNPrefillParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint vh = group.x, kh = vh / (Heads / KeyHeads), row0 = group.y * R;
  const ulong state0 = (ulong(vh) * D + row0) * D;
  // Value rows of delta are contiguous in time for the attention product.
  threadgroup Coef stateTile[R][D], delta[R][C], deltaTail[C][R];
  // Each SIMD group owns 32 columns of the carried FP32 state. Hold these
  // in the update product's destination layout, including between chunks.
  constexpr auto updateDesc = matmul2d_descriptor(R, 32, C, true, false, false);
  matmul2d<updateDesc, execution_simdgroup> update;
  auto lhs = tile<R, C>(deltaTail[0], R);
  using Keys = decltype(tile<32, C>(const_cast<device bfloat *>(k), D));
  auto state = update.template get_destination_cooperative_tensor<decltype(lhs), Keys, float>();
  auto upd = update.template get_destination_cooperative_tensor<decltype(lhs), Keys, float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    for (ushort e = 0; e < state.get_capacity(); ++e) {
      if (!state.is_valid_element(e)) continue;
      const auto xy = state.get_multidimensional_index(e);
      fn(e, uint(xy[1]), sg * 32 + uint(xy[0]));
    }
  };
  each([&](ushort e, uint r, uint c) { state[e] = float(stateIn[state0 + r * D + c]); });
  constexpr uint N = R / 2;
  const uint i0 = (sg / 2) * 16, j0 = (sg % 2) * N;
  // Both output products are A @ B^T. Static operand extents supply their
  // respective K (D or C), while a common descriptor fixes the register layout.
  constexpr auto outDesc = matmul2d_descriptor(16, N, int(dynamic_extent), false, true, false);
  matmul2d<outDesc, execution_simdgroup> outputProduct;
  for (uint begin = 0; begin < p.tokens; begin += C) {
    device auto &block = chunks[ulong(begin / C) * Heads + vh];
    each([&](ushort e, uint r, uint c) { stateTile[r][c] = Coef(state[e]); });
    // Full chunks use strided views of the producer's rows directly. The
    // final partial tile uses preparation's zero-filled, compact operands.
    const bool partial = p.tokens - begin < C;
    const uint stride = partial ? D : KeyHeads * D;
    const ulong at = (ulong(begin) * KeyHeads + kh) * D;
    device bfloat *queries = const_cast<device bfloat *>(q + at);
    device bfloat *keys = const_cast<device bfloat *>(k + at);
    if (partial) {
      auto tail = reinterpret_cast<device GdnWyTail<bfloat> *>(chunks + ulong(begin / C + 1) * Heads) + kh;
      queries = tail->query[0];
      keys = tail->key[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto carried = tile<D, N>(stateTile[j0], D);
    product<16, N, D, true>(tile<D, 16>(block.w[i0], D), carried,
        [&](uint i, uint j, float dot) {
          const float d = float(block.u[i0 + i][row0 + j0 + j]) - dot;
          delta[j0 + j][i0 + i] = Coef(d);
          deltaTail[i0 + i][j0 + j] = Coef(d * block.tail[i0 + i]);
        });
    auto query = tile<D, 16>(queries + i0 * stride, stride);
    auto response = outputProduct.template get_destination_cooperative_tensor<decltype(query), decltype(carried), float>();
    outputProduct.run(query, carried, response);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto attention = tile<C, 16>(block.attention[i0], C);
    auto rhsDelta = tile<C, N>(delta[j0], C);
    auto scores = outputProduct.template get_destination_cooperative_tensor<decltype(attention), decltype(rhsDelta), float>();
    constexpr bool compact = is_same_v<Coef, bfloat>;
    static_assert(!compact || is_same_v<decltype(response), decltype(scores)>);
    if constexpr (!compact) {
      // Mixed BF16/FP32 and pure FP32 products may distribute elements
      // differently. Reuse this SIMD group's part of the consumed state tile.
      response.store(tile<N, 16>(stateTile[i0] + j0, D));
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    outputProduct.run(attention, rhsDelta, scores);
    for (ushort e = 0; e < scores.get_capacity(); ++e) {
      if (!scores.is_valid_element(e)) continue;
      const auto xy = scores.get_multidimensional_index(e);
      const uint i = i0 + xy[1], j = j0 + xy[0];
      if (begin + i < p.tokens) {
        float qState;
        if constexpr (compact) qState = response[e];
        else qState = stateTile[i][j];
        out[(ulong(begin + i) * Heads + vh) * D + row0 + j] = bfloat(fma(block.prefix[i], qState, scores[e]));
      }
    }
    auto rhs = tile<32, C>(keys + sg * 32, stride);
    update.run(lhs, rhs, upd);
    each([&](ushort e, uint, uint) { state[e] = fma(block.prefix[C - 1], state[e], upd[e]); });
    // Only FP32 still reads stateTile after the delta barrier. For compact
    // the next chunk's first barrier already fences reuse of both deltas.
    if constexpr (!compact) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  each([&](ushort e, uint r, uint c) { stateOut[state0 + r * D + c] = State(state[e]); });
}

template <class T> using Prep = void(device const bfloat *, device const bfloat *, device const bfloat *,
    device const float *, device const bfloat *, device GdnWyChunk<T> *, constant GDNPrefillParams &, uint2, uint, uint, uint);
template <class State, class T> using Scan = void(device const bfloat *, device const bfloat *, device GdnWyChunk<T> *,
    device const State *, device State *, device bfloat *, constant GDNPrefillParams &, uint2, uint);

#define WY_SCAN(heads, suffix, T, R) \
  template [[host_name("prefill_gdn_wy_scan" suffix)]] kernel Scan<float, T> scan<heads, float, T, R>; \
  template [[host_name("prefill_gdn_wy_scan" suffix "_bf16_state")]] kernel Scan<bfloat, T> scan<heads, bfloat, T, R>;
#define WY_HEADS(heads, suffix) \
  template [[host_name("prefill_gdn_wy_prep" suffix)]] kernel Prep<float> prep<heads, float>; \
  template [[host_name("prefill_gdn_wy_prep" suffix "_compact")]] kernel Prep<bfloat> prep<heads, bfloat>; \
  WY_SCAN(heads, suffix, float, SPLASH_GDN_WY_ROWS) \
  WY_SCAN(heads, suffix "_compact", bfloat, SPLASH_GDN_WY_ROWS) \
  WY_SCAN(heads, suffix "_compact_r64", bfloat, SPLASH_GDN_WY_ROWS_R64)
WY_HEADS(32, "_vh32")
WY_HEADS(48, "")
WY_HEADS(64, "_vh64")
#undef WY_HEADS
#undef WY_SCAN
} // namespace gdn_wy
