#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/prefill_int8_write.h"

enum class AttentionRowLayout { Plain, Table16, PrefillInt8 };
template <AttentionRowLayout Layout>
using AttentionTable = conditional_t<Layout == AttentionRowLayout::PrefillInt8, char, bfloat>;
template <AttentionRowLayout Layout>
using AttentionSums = conditional_t<Layout == AttentionRowLayout::PrefillInt8, float2, float>;

// One thread per dimension of a query head. Round the gated (or ungated)
// value to BF16 before writing its output layout. The prepared layouts
// stage the head in pairs[], then one SIMD group writes each 64-element span.
// Every thread in the threadgroup has the same writes predicate.
template <uint QHeads, uint KHeads, uint HeadDim, bool Gated, AttentionRowLayout Layout>
inline void splash_attention_output_row(bfloat value, device const bfloat *packed_qkv, device bfloat *hidden,
                                        device AttentionTable<Layout> *table, device AttentionSums<Layout> *sums,
                                        ulong packed, ulong output, uint rows,
                                        uint query_head, uint dimension, bool writes, threadgroup bfloat *pairs) {
  constexpr uint Width = QHeads * HeadDim;
  static_assert(HeadDim % 64 == 0, "a head's elements fill whole simdgroups of pairs");
  bfloat element = value;
  if constexpr (Gated) {
    constexpr uint PackedStride = QHeads * 2 * HeadDim + 2 * KHeads * HeadDim;
    if (writes) {
      const float gate = float(packed_qkv[packed * PackedStride + query_head * 2 * HeadDim + HeadDim + dimension]);
      element = bfloat(float(value) * splash_sigmoid(gate));
    }
  }
  if (writes && Layout != AttentionRowLayout::PrefillInt8)
    hidden[output * Width + query_head * HeadDim + dimension] = element;
  if constexpr (Layout != AttentionRowLayout::Plain) {
    pairs[dimension] = element;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!writes || dimension >= HeadDim / 2) return;
    if constexpr (Layout == AttentionRowLayout::Table16) {
      const uint first = query_head * HeadDim + 2 * dimension;
      gguf_sg::Table16::write(table + output / 8 * Width * 8,
                              sums + output / 8 * gguf_sg::Table16::sums_per_tile(Width), Width, first / 64,
                              output % 8, dimension % 32, pairs[2 * dimension], pairs[2 * dimension + 1]);
    } else {
      const uint sg = dimension / 32, lane = dimension % 32;
      const uint first = query_head * HeadDim + sg * GGUF_PREFILL_INT8_GROUP;
      prefill_int8_write(pairs[sg * GGUF_PREFILL_INT8_GROUP + lane], pairs[sg * GGUF_PREFILL_INT8_GROUP + 32 + lane],
                         lane, table + output * Width + first,
                         sums + ulong(first / GGUF_PREFILL_INT8_GROUP) * gguf_prefill_storage_rows(rows) + output);
    }
  }
}
