#pragma once

#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/prefill_int8_write.h"

#include <metal_stdlib>

using namespace metal;

// The per-row kernels over a row's hyper-connected streams
// (shared/hyper_connection.metal, shared/ngram_embedding.metal): a
// threadgroup of kRowThreads threads per row, of rows of up to kStreams
// streams.
constant constexpr uint kRowThreads = HYPER_CONNECTION_ROW_THREADS;
constant constexpr uint kSimdgroups = kRowThreads / 32;
constant constexpr uint kStreams = HYPER_CONNECTION_MAXIMUM_STREAMS;

// Mix one channel identically for gates read from the plain projection or computed in a fused up tile.
template <class Gate>
inline bfloat hyper_mix_value(device const bfloat *normalized, constant HyperConnectionParams &p, Gate gate) {
#pragma clang fp reassociate(on)
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[ulong(s) * p.hidden]) * splash_sigmoid(float(gate(s)));
  return bfloat(sum / p.streams);
}

// Mix adjacent pairs in one pass over the streams. Two shuffles then give
// lane i values i and i + 32 of the rounded row for the INT8 quantizer.
template <class Gate>
inline void hyper_mix_int8_write(device const bfloat2 *normalized, device bfloat2 *mixed, device char *codes,
                                 device float2 *scales, constant HyperMixInt8Params &params, uint row, uint g,
                                 uint lane, Gate gate) {
  const auto p = params.mix;
  const uint pairs = p.hidden / 2;
  const ulong base = ulong(row) * p.streams * pairs + g * 32 + lane;
  float2 sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) {
    const ulong c = base + s * pairs;
    const bfloat2 w = gate(s, c);
    sum += float2(normalized[c]) * float2(splash_sigmoid(float(w.x)), splash_sigmoid(float(w.y)));
  }
  const ulong at = ulong(row) * p.hidden + g * 64;
  const bfloat2 y = bfloat2(sum / p.streams);
  mixed[at / 2 + lane] = y;
  const bfloat2 lo = as_type<bfloat2>(simd_shuffle(as_type<uint>(y), lane / 2));
  const bfloat2 hi = as_type<bfloat2>(simd_shuffle(as_type<uint>(y), lane / 2 + 16));
  prefill_int8_write(lo[lane & 1], hi[lane & 1], lane, codes + at, scales + ulong(g) * params.scale_rows + row);
}

// The sums of `values` (one per stream) over the threadgroup, in every thread.
inline void reduce_streams(thread float (&values)[kStreams], uint streams, threadgroup float *scratch,
                           uint lane, uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = simd_sum(values[s]);
    if (lane == 0) scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kStreams + s];
    values[s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
