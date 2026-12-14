#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/prefill_int8_write.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup per row that waits on each load in turn runs
// latency-bound. The two sum alike, so a row's output and weights are bit for
// bit the same whichever of them runs it. They write no table: a register-tile
// down projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.
//
// A combining pair (kCombines, hyper_connection_combine_norm_*) first adds the
// block output before the mix into the streams, as hyper_connection_combine
// does, by the injection weights the mix before wrote, and stores the streams
// it then normalizes: a combine of its own took 2.2 us a mix at 16 rows on a
// 16-core M5 Pro, nearly all of it its dispatch. A row's threads read those
// weights before any of them writes the mix's own.

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; each thread holds its values of every stream.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_row(device float *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, device const bfloat *branch,
                                  constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  float xs[kStreams][kNormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) xs[s][i] = x[s * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues], w[kStreams];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s)
      for (uint i = 0; i < kNormValues; ++i) {
        xs[s][i] = hyper_combined(xs[s][i], b[i], w[s]);
        x[s * kNormHidden + tid + i * kRowThreads] = xs[s][i];
      }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[s * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = s * kNormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

// Decode's rows of an injecting mix: a threadgroup of
// HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose quarter q stands for the
// loaded row's threadgroup in stream q's sum and in injection weight q's dot:
// each of its threads sums its values of stream q, then runs injection dot q
// over every stream's values in order, and writes stream q's normalized
// values. Combining, each thread stores its values of stream q, which the
// dots of every quarter read once the threadgroup's stores are in memory.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_quarter_row(device float *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   constant HyperConnectionParams &p, uint row, uint thread_id, uint lane,
                                   uint simdgroup, threadgroup float *scratch, threadgroup float *scales) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  float mine[kNormValues];
  for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kNormValues; ++i) {
      mine[i] = hyper_combined(mine[i], b[i], w);
      x[q * kNormHidden + tid + i * kRowThreads] = mine[i];
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  if (kCombines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      out[c] = bfloat(mine[i] * scales[q] * norm[c]);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        xv[i] = s == q ? mine[i] : x[c];
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = xv[i] * scale * ns[i];
        if (s == q) out[c] = bfloat(v);
        dot += ws[i] * v;
      }
    }
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

// Bindings: the streams, the norm, the injection weights, the normalized
// rows, the mix's weights (combining, the mix before's until it writes its
// own) and the branch a combining pair adds (any buffer for the rest).
#define HYPER_NORM_ARGUMENTS                                                                                     \
  device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                  \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]]

#define HYPER_NORM_KERNEL_PAIR(name, hidden, combines)                                                          \
  kernel void name##_loaded_##hidden(                                                                             \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row, tid,      \
                                            lane, sg, scratch);                                                   \
  }                                                                                                               \
  kernel void name##_quarters_##hidden(                                                                           \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup float scratch[kStreams * kSimdgroups];                                                            \
    threadgroup float scales[kStreams];                                                                           \
    hyper_norm_quarter_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row,          \
                                             thread_id, lane, simdgroup, scratch, scales);                        \
  }
#define HYPER_NORM_KERNELS(hidden)                                                                              \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_norm, hidden, false)                                                  \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_combine_norm, hidden, true)

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)

enum class HyperWrite { Direct, Defer, Replay };

// A deferred update must round in FP32 before the next update. Keep
// multiply-add contraction as in hyper_combined, but forbid reassociation
// across the two successive additions.
inline float hyper_pair_update(float x, float branch, float weight) {
#pragma clang fp reassociate(off)
  return x + branch * weight;
}

template <uint Hidden, bool Combines, HyperWrite Write>
inline void hyper_norm_int8_row(
    device float *streams, device const float *norm, device const float *inject, device bfloat *normalized,
    device float *weights, device const bfloat *branch, device char *codes, device float2 *scales,
    device float *mixer_weights, device const bfloat *mixer_output, constant HyperConnectionParams &p,
    uint row, uint tid, uint lane, uint sg, threadgroup float *scratch, threadgroup bfloat *rounded) {
  constexpr uint width = Hidden * kStreams, values = Hidden / kRowThreads;
  static_assert(Hidden % kRowThreads == 0);
  if (row >= p.rows) return;
  float b[values], mixer[values];
  if constexpr (Combines)
    for (uint i = 0; i < values; ++i) {
      const ulong at = ulong(row) * Hidden + tid + i * kRowThreads;
      b[i] = float(branch[at]);
      if constexpr (Write == HyperWrite::Replay) mixer[i] = float(mixer_output[at]);
    }
  float dots[kStreams] = {};
  for (uint s = 0; s < kStreams; ++s) {
    const ulong base = ulong(row) * width + s * Hidden;
    const float w = Combines ? weights[row * kStreams + s] : 0.0f;
    const float mw = Write == HyperWrite::Replay ? mixer_weights[row * kStreams + s] : 0.0f;
    float xs[values], sum = 0;
    for (uint i = 0; i < values; ++i) {
      const uint c = tid + i * kRowThreads;
      xs[i] = streams[base + c];
      if constexpr (Combines) {
        if constexpr (Write == HyperWrite::Direct) xs[i] = hyper_combined(xs[i], b[i], w);
        else xs[i] = hyper_pair_update(xs[i], b[i], w);
        if constexpr (Write == HyperWrite::Replay) xs[i] = hyper_pair_update(xs[i], mixer[i], mw);
        if constexpr (Write != HyperWrite::Defer) streams[base + c] = xs[i];
      }
      sum += xs[i] * xs[i];
    }
    const float partial = simd_sum(sum);
    if (lane == 0) scratch[sg] = partial;
    // Also finishes all reads of the preceding stream's rounded values.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g];
    const float scale = rsqrt(total / Hidden + kRmsEpsilon);
    device const float *norm_s = norm + s * Hidden;
    device const float *inject_s = inject + s * Hidden;
    for (uint i = 0; i < values; ++i) {
      const uint c = tid + i * kRowThreads;
      const float v = xs[i] * scale * norm_s[c];
      normalized[base + c] = rounded[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject_s[j * width + c] * v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = sg; g < Hidden / 64; g += kSimdgroups)
      prefill_int8_write(rounded[g * 64 + lane], rounded[g * 64 + 32 + lane], lane, codes + base + g * 64,
                         scales + ulong(s * (Hidden / 64) + g) * gguf_prefill_storage_rows(p.rows) + row);
  }
  if (p.inject) {
    reduce_streams(dots, kStreams, scratch, lane, sg);
    device float *out = Write == HyperWrite::Defer ? mixer_weights : weights;
    if (tid < kStreams) out[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
  }
}

template <uint Hidden, bool Combines>
kernel void hyper_norm_int8(HYPER_NORM_ARGUMENTS, device char *codes [[buffer(6)]], device float2 *scales [[buffer(7)]],
    constant HyperConnectionParams &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  // Keep the loaded norm's lane order for both reductions. The quantizer
  // reads contiguous 64-value groups from the rounded stream.
  threadgroup bfloat rounded[Hidden];
  hyper_norm_int8_row<Hidden, Combines, HyperWrite::Direct>(
      streams, norm, inject, normalized, weights, branch, codes, scales, weights, branch,
      p, row, tid, lane, sg, scratch, rounded);
}
using HyperNormInt8 = void(device float *, device const float *, device const float *, device bfloat *, device float *,
                           device const bfloat *, device char *, device float2 *, constant HyperConnectionParams &,
                           uint, uint, uint, uint);
#define HYPER_INT8_WIDTH(w) \
  template [[host_name("hyper_connection_norm_loaded_" #w "_int8")]] kernel HyperNormInt8 hyper_norm_int8<w, false>; \
  template [[host_name("hyper_connection_combine_norm_loaded_" #w "_int8")]] kernel HyperNormInt8 hyper_norm_int8<w, true>;
HYPER_CONNECTION_NORM_WIDTHS(HYPER_INT8_WIDTH)
#undef HYPER_INT8_WIDTH

template <uint Hidden, HyperWrite Write>
kernel void hyper_norm_int8_pair(HYPER_NORM_ARGUMENTS, device char *codes [[buffer(6)]], device float2 *scales [[buffer(7)]],
    device float *mixer_weights [[buffer(8)]], device const bfloat *mixer_output [[buffer(9)]],
    constant HyperConnectionParams &p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  threadgroup bfloat rounded[Hidden];
  hyper_norm_int8_row<Hidden, true, Write>(
      streams, norm, inject, normalized, weights, branch, codes, scales, mixer_weights, mixer_output,
      p, row, tid, lane, sg, scratch, rounded);
}
using HyperNormInt8Pair = void(device float *, device const float *, device const float *, device bfloat *, device float *,
                               device const bfloat *, device char *, device float2 *, device float *, device const bfloat *,
                               constant HyperConnectionParams &, uint, uint, uint, uint);
#define HYPER_INT8_PAIR(w) \
  template [[host_name("hyper_connection_combine_norm_loaded_" #w "_int8_defer")]] \
      kernel HyperNormInt8Pair hyper_norm_int8_pair<w, HyperWrite::Defer>; \
  template [[host_name("hyper_connection_combine_norm_loaded_" #w "_int8_replay")]] \
      kernel HyperNormInt8Pair hyper_norm_int8_pair<w, HyperWrite::Replay>;
HYPER_CONNECTION_NORM_WIDTHS(HYPER_INT8_PAIR)
#undef HYPER_INT8_PAIR

#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_KERNEL_PAIR
#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place, where its
// down projection's tile did not apply it (gguf_epilogue's EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// Each SIMD group owns one complete group of the following INT8 projection.
kernel void hyper_connection_low_int8(device bfloat *low [[buffer(0)]], device char *codes [[buffer(1)]],
    device float2 *scales [[buffer(2)]], constant HyperConnectionParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
  for (uint g = sg; g < p.rank / GGUF_PREFILL_INT8_GROUP; g += sgs) {
    const ulong at = ulong(row) * p.rank + g * 64;
    const bfloat a = bfloat(splash_silu(float(low[at + lane]) / p.streams));
    const bfloat b = bfloat(splash_silu(float(low[at + 32 + lane]) / p.streams));
    low[at + lane] = a;
    low[at + 32 + lane] = b;
    prefill_int8_write(a, b, lane, codes + at, scales + ulong(g) * gguf_prefill_storage_rows(p.rows) + row);
  }
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(device const bfloat *low [[buffer(0)]],
                                         device bfloat *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]],
                                         constant HyperConnectionParams &p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                        bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  mixed[ulong(row) * p.hidden + d] =
      hyper_mix_value(normalized + base, p, [&](uint s) { return gate[base + s * p.hidden]; });
}

kernel void hyper_connection_mix_int8(device const bfloat2 *normalized [[buffer(0)]], device const bfloat2 *gate [[buffer(1)]],
    device bfloat2 *mixed [[buffer(2)]], device char *codes [[buffer(3)]], device float2 *scales [[buffer(4)]],
    constant HyperMixInt8Params &params [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const auto p = params.mix;
  const uint row = group.x, g = group.y * kSimdgroups + sg;
  if (g >= p.hidden / 64) return;
  hyper_mix_int8_write(normalized, mixed, codes, scales, params, row, g, lane,
                       [&](uint, ulong c) { return gate[c]; });
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(device const bfloat *normalized [[buffer(0)]],
                                         device const bfloat *gate [[buffer(1)]],
                                         device bfloat *mixed [[buffer(2)]],
                                         device bfloat *table [[buffer(3)]],
                                         device float *sums [[buffer(4)]],
                                         constant HyperConnectionParams &p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                      values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = hyper_combined(x[s * p.hidden], b, weights[row * p.streams + s]);
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}
