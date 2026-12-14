#pragma once

#include "metal/kernels/common/paged_attention_tile.h"

// Sparse paged attention: a tile of RowsPerTile query rows of one KV head
// attends only to the blocks of SPLASH_ATTENTION_BLOCK_TOKENS tokens its block
// list names, each entry a block and the tile's rows that attend it
// (metal/abi/PagedAttention.h), or, without a list, to every block of its
// history. Its KV layout keeps values token-major like keys
// (kv::Layout::valuesTokenMajor), so each block's keys and values are a
// contiguous run of its page. A step gathers SplashSparseStep::Blocks blocks'
// keys into threadgroup memory, a tile of Tokens tokens, and runs the same
// MPP QK as the page loop on it; the softmax masks each row's tokens in
// blocks it does not attend and past its causal end. PV reads the values
// from the same stage, or from a separate stage on the buffered INT8 tile.
// Splits take equal runs of whole partition units up to the final tail.

// The list entry of a step's slot past the list's end.
constant uint SplashSparseNoEntry = 0xffffffffu;
// Splits take runs of whole units of this many blocks, a multiple of every
// format's step, so that the split and reduce kernels of either format share
// one partition.
constant uint SplashSparsePartitionBlocks = 8;
// A target number of entries per split balances KV traffic against writing
// and reducing partials for every fused row. Shorter lists request up to
// SplashSparseMinimumSplits splits of at least one partition unit each to
// keep more threadgroups busy on a single lane.
constant uint SplashSparseSplitBlocks = SPLASH_SPARSE_SPLIT_BLOCKS;
constant uint SplashSparseMinimumSplits = SPLASH_SPARSE_MINIMUM_SPLITS;
constant uint SplashSparseBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;

template <typename CacheElement> struct SplashSparseStep {
  // A step's staged keys or values take 8 KiB in either format, which leaves
  // the 96-row tile's scores and probabilities room in 32 KiB: 32 INT8 tokens
  // or 16 BF16 ones.
  static constexpr constant uint Blocks =
      is_same<CacheElement, int8_t>::value ? 8 : 4;
  static constexpr constant uint Tokens = Blocks * SplashSparseBlockTokens;
};

static_assert(SplashSparsePartitionBlocks % SplashSparseStep<int8_t>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<bfloat>::Blocks == 0,
              "a partition unit is whole steps of either format");
static_assert(SplashKvPageTokens % SplashSparseBlockTokens == 0,
              "a page holds whole blocks");

// Divide the list across the requested splits, capped at the tile's limit,
// and round the share up to a whole partition unit. Rounding can leave the
// last splits empty. Batching never changes the partition of a lane.
inline uint splash_sparse_split_entries(uint count, uint splits) {
  const uint units = (count + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks;
  const uint used = clamp(max((count + SplashSparseSplitBlocks - 1) / SplashSparseSplitBlocks,
                              min(SplashSparseMinimumSplits, units)),
                          1u, splits);
  const uint share = (count + used - 1) / used;
  return (share + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks *
         SplashSparsePartitionBlocks;
}

inline uint splash_sparse_written_splits(uint count, uint splits) {
  const uint per_split = splash_sparse_split_entries(count, splits);
  return per_split ? (count + per_split - 1) / per_split : 0;
}

// The blocks a tile's rows see without a list: every block up to the last
// row's token.
inline uint splash_sparse_history_blocks(uint first_position, uint active_rows) {
  return (first_position + active_rows + SplashSparseBlockTokens - 1) /
         SplashSparseBlockTokens;
}

// The scratch of a sparse tile: the step's list entries and their pages, its
// staged keys or values [token][dimension] and, for INT8, their scales, and
// the page loop's scores, probabilities and row statistics. A Located tile
// keeps its blocks' places apart (splash_sparse_attention_tile), so that the
// other tiles' scratch is no larger.
template <typename CacheElement, uint M, uint HeadDim, bool Located> struct SplashSparseScratch {
  static constexpr constant uint Blocks = SplashSparseStep<CacheElement>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<CacheElement>::Tokens;
  // The INT8 64-row tile resolves four steps of addresses and scales
  // together. Keep the next four apart from the four being consumed.
  static constexpr constant bool Buffered =
      is_same<CacheElement, int8_t>::value && M == 64 && HeadDim == 256 && !Located;
  static constexpr constant uint Slots = Buffered ? 64 : Blocks;
  uint entries[Slots];
  // Resolved block key addresses on the buffered path, page entries otherwise.
  SplashKvPage pages[Slots];
  alignas(16) CacheElement stage[(Buffered ? 2 : 1) * Tokens * HeadDim];
  alignas(16) float key_scales[Slots * SplashSparseBlockTokens];
  alignas(16) float value_scales[Slots * SplashSparseBlockTokens];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  atomic_uint rescale[Buffered ? 2 : 1];
};

// The buffered G8 entry has no other explicit threadgroup allocations.
// Leave room for both stages on the runtime's minimum 32 KiB devices.
static_assert(sizeof(SplashSparseScratch<int8_t, 64, 256, false>) <= 32 * 1024,
              "the buffered INT8 tile must fit in 32 KiB");

// The place in its page of the block of a step's slot: the block's own, or
// for a Located tile the one its location names.
template <bool Located>
inline uint splash_sparse_place(threadgroup const uint *entries, threadgroup const uint *places, uint slot) {
  if constexpr (Located)
    return places[slot];
  else
    return (entries[slot] >> SPLASH_ATTENTION_BLOCK_ROW_BITS) % (SplashKvPageTokens / SplashSparseBlockTokens);
}

// Copies one tensor's rows of the step's tokens (keys or values, both
// token-major) into the stage, 16 bytes a thread at a time; tokens of a slot
// past the list's end are zero, so that their products are too.
template <uint KVHeads, uint HeadDim, typename CacheElement, uint Tokens, bool Located>
inline void splash_sparse_gather(
    threadgroup CacheElement *stage, threadgroup const uint *entries,
    threadgroup const SplashKvPage *pages, threadgroup const uint *places,
    const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing, bool values,
    uint thread_index) {
  constexpr uint D = HeadDim;
  constexpr uint RowChunks = D * sizeof(CacheElement) / 16;
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += 256) {
    const uint token = chunk / RowChunks;
    const uint slot = token / SplashSparseBlockTokens;
    uint4 data = 0;
    if (entries[slot] != SplashSparseNoEntry) {
      const uint page_token = splash_sparse_place<Located>(entries, places, slot) * SplashSparseBlockTokens +
                              token % SplashSparseBlockTokens;
      const SplashKvPageTensors<CacheElement> tensors = addressing.page(pages[slot]);
      device const CacheElement *row =
          (values ? tensors.values : tensors.keys) + ulong(page_token) * D;
      data = reinterpret_cast<device const uint4 *>(row)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4 *>(stage + token * D)[chunk % RowChunks] = data;
  }
}

// Resolve 32 consecutive list entries on a single SIMD group, one per
// lane. The sparse layout stores every value block at the same byte
// offset from its key block, including across extents.
template <uint KVHeads>
inline void splash_sparse_resolve(
    threadgroup SplashSparseScratch<int8_t, 64, 256, false> &scratch,
    const SplashKvAddressing<KVHeads, 256, int8_t> addressing,
    device const SplashKvPage *page_table, device const uint *list,
    uint index, uint end, uint history, uint slot) {
  constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
  constexpr uint AllRows = (1u << SPLASH_ATTENTION_BLOCK_ROW_BITS) - 1u;
  uint entry = SplashSparseNoEntry;
  if (index < end)
    entry = list ? list[index] : (index << SPLASH_ATTENTION_BLOCK_ROW_BITS) | AllRows;
  const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
  ulong key = 0;
  float4 k(0.0f), v(0.0f);
  if (block < history) {
    const auto tensors = addressing.page(page_table[block / PageBlocks]);
    const uint token = block % PageBlocks * SplashSparseBlockTokens;
    key = reinterpret_cast<ulong>(tensors.keys + token * 256);
    k = *reinterpret_cast<device const float4 *>(tensors.key_scales + token);
    v = *reinterpret_cast<device const float4 *>(tensors.value_scales + token);
  } else {
    entry = SplashSparseNoEntry;
  }
  scratch.entries[slot] = entry;
  scratch.pages[slot] = key;
  reinterpret_cast<threadgroup float4 *>(scratch.key_scales)[slot] = k;
  reinterpret_cast<threadgroup float4 *>(scratch.value_scales)[slot] = v;
}

// Each SIMD group copies one contiguous block, two 16-byte vectors per
// lane. The zero address marks a padded or out-of-history slot.
inline void splash_sparse_transfer(threadgroup int8_t *stage, threadgroup const ulong *addresses,
                                    ulong offset, uint tid) {
  static_assert(SplashSparseStep<int8_t>::Blocks == 8 && SplashSparseBlockTokens == 4,
                "one SIMD group per 1 KiB block");
  const uint group = tid / 32, lane = tid % 32;
  const ulong address = addresses[group];
  uint4 a(0u), b(0u);
  if (address) {
    device const uint4 *block = reinterpret_cast<device const uint4 *>(address + offset);
    a = block[lane];
    b = block[32 + lane];
  }
  threadgroup uint4 *target = reinterpret_cast<threadgroup uint4 *>(stage) + group * 64;
  target[lane] = a;
  target[32 + lane] = b;
}

// One softmax lane of a step: eight consecutive tokens (two blocks) of one
// fused row, whose key-scaled scores become value-scaled bf16 probabilities
// as in splash_attention_page_softmax. A token counts when the row's
// bit of its block's entry is set and it is not past the row's causal end,
// nor, for a tree's row (SplashAttentionTree), a row of its block off its
// path or, through a list, one its row mask (`attended`, the indexer's of
// the tile's rows) leaves out; rows past the tile's active ones mirror the
// last active row.
template <uint QueryHeadsPerKVHead, uint Tokens, uint HeadDim, bool Quantized>
inline void splash_sparse_softmax_lane(
    threadgroup const float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    threadgroup const float *key_scales, threadgroup const float *value_scales,
    threadgroup const uint *entries, uint first_position, uint active_rows,
    SplashAttentionTree tree, device const uint *attended, uint lane_index) {
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = Tokens / TokensPerLane;
  constexpr float Scale = splash_attention_scale<HeadDim>();
  static_assert(TokensPerLane == 2 * SplashSparseBlockTokens, "a lane's tokens are two blocks");
  static_assert(LanesPerRow == 2 || LanesPerRow == 4, "a row's lanes shuffle as a pair or a quad");
  const uint fused_row = lane_index / LanesPerRow;
  const uint column = lane_index % LanesPerRow * TokensPerLane;
  const uint row = min(fused_row / QueryHeadsPerKVHead, active_rows - 1);
  const uint causal_end = first_position + row + 1;
  const uint first_slot = column / SplashSparseBlockTokens;
  const uint earlier = (tree.rows ? min(tree.anchor, first_position) : first_position) / SplashSparseBlockTokens;
  const uint low = entries[first_slot], high = entries[first_slot + 1];
  uint allowed = 0;
  // A whole block before the tile (or tree) has one visibility bit for
  // all four tokens. A missing slot also fails the block number check.
  constexpr bool FastMask = Quantized && QueryHeadsPerKVHead == 8;
  if (FastMask && (max(low, high) >> SPLASH_ATTENTION_BLOCK_ROW_BITS) < earlier) {
    const uint bits = ((low >> row) & 1u) | (((high >> row) & 1u) << SplashSparseBlockTokens);
    allowed = bits * ((1u << SplashSparseBlockTokens) - 1u);
  } else {
    // Of a tree's block, the row's path, through a list only its rows in
    // blocks the row attends: every other token sees all of it.
    const uint anchor = tree.rows ? tree.anchor : causal_end;
    const uint ancestors = tree.rows ? tree.rows[row].ancestors & (attended ? attended[row] : ~0u) : 0u;
#pragma unroll
    for (uint slot = 0; slot < 2; ++slot) {
      const uint entry = entries[first_slot + slot];
      if (entry == SplashSparseNoEntry || !((entry >> row) & 1u))
        continue;
      const uint first = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * SplashSparseBlockTokens;
#pragma unroll
      for (uint t = 0; t < SplashSparseBlockTokens; ++t)
        if (first + t < causal_end &&
            (first + t < anchor || ((ancestors >> min(first + t - anchor, 31u)) & 1u)))
          allowed |= 1u << (slot * SplashSparseBlockTokens + t);
    }
  }
  float score[TokensPerLane];
  if constexpr (FastMask) {
    threadgroup const float4 *dots = reinterpret_cast<threadgroup const float4 *>(
        scores + fused_row * Tokens + column);
    threadgroup const float4 *keys = reinterpret_cast<threadgroup const float4 *>(key_scales + column);
#pragma unroll
    for (uint k = 0; k < 2; ++k) {
      const float4 scaled = (dots[k] * keys[k]) * Scale;
#pragma unroll
      for (uint j = 0; j < 4; ++j)
        score[k * 4 + j] = (allowed >> (k * 4 + j)) & 1u ? scaled[j] : -INFINITY;
    }
  } else {
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j) {
      float value = scores[fused_row * Tokens + column + j];
      if constexpr (Quantized)
        value *= key_scales[column + j];
      score[j] = (allowed >> j) & 1u ? value * Scale : -INFINITY;
    }
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  if (LanesPerRow == 4)
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  if (LanesPerRow == 4)
    local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  if constexpr (FastMask) {
    threadgroup const float4 *values = reinterpret_cast<threadgroup const float4 *>(value_scales + column);
    threadgroup bfloat4 *target = reinterpret_cast<threadgroup bfloat4 *>(
        probabilities + fused_row * Tokens + column);
#pragma unroll
    for (uint k = 0; k < 2; ++k) {
      const float4 scales = values[k];
      float4 weighted;
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const uint i = k * 4 + j;
        weighted[j] = (allowed >> i) & 1u ? probability[i] * scales[j] : 0.0f;
      }
      target[k] = bfloat4(weighted);
    }
  } else {
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j) {
      float weighted = probability[j];
      if constexpr (Quantized)
        weighted = (allowed >> j) & 1u ? weighted * value_scales[column + j] : 0.0f;
      probabilities[fused_row * Tokens + column + j] = bfloat(weighted);
    }
  }
}

// One tile over its split's run of its block list (`list`, `count` entries),
// or with a null list over its history's blocks, writing the split's partials
// and statistics as the page loop does. The tile's rows are at first_position
// on, a tree's (`tree`) each masked to its path's rows of its block and,
// through a list, to those of them its row mask holds (`attended`, a word
// per row of the tile, null without a list); queries are its fused rows
// [row][query head][dimension] of one KV head.
// A Located tile reads an entry's block where the list's `locations`
// (metal/abi/PagedAttention.h) name, a place in a page of location_pages,
// unless the location is SPLASH_ATTENTION_PAGED, and keeps each step block's
// place in its page in `places`, threadgroup memory for a step's blocks;
// another tile takes no locations or places. An entry past the tile's
// history counts as none, so no list makes the tile read past its page table.
// The unbuffered path has five barriers per step. They publish the entries
// and pages before the gather, the staged keys and scales before QK, the
// scores before softmax, and the probabilities and values before PV. The
// last barrier releases the shared stage for the following step's keys.
// The buffered path primes the first metadata window and keys with two
// barriers. It then needs only the barriers after QK and softmax because
// consecutive PV and QK calls read disjoint stages.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          typename CacheElement, bool Located = false>
inline void splash_sparse_attention_tile(
    device bfloat *tile_queries, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint first_position, uint active_rows,
    device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, threadgroup uint *places, uint splits,
    uint split, device float *partials, device float *statistics, ulong slot,
    threadgroup SplashSparseScratch<CacheElement, RowsPerTile * QueryHeadsPerKVHead, HeadDim, Located> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint thread_index) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr ushort N = SplashSparseStep<CacheElement>::Tokens;
  constexpr uint Blocks = SplashSparseStep<CacheElement>::Blocks;
  constexpr ushort D = HeadDim;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr bool Buffered = SplashSparseScratch<CacheElement, M, HeadDim, Located>::Buffered;
  constexpr uint AllRows = (1u << RowsPerTile) - 1u;
  static_assert(RowsPerTile <= SPLASH_ATTENTION_BLOCK_ROW_BITS, "an entry has a bit per row");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }

  auto qt = tensor(tile_queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  // Separate values let the buffered tile start QK immediately after PV.
  // Both stages have the same [token][dimension] layout.
  tensor<threadgroup CacheElement, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  constexpr uint ValueBase = Buffered ? N * D : 0;
  tensor<threadgroup CacheElement, dextents<int, 2>, tensor_inline> value_stage(
      scratch.stage + ValueBase, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto values0 = value_stage.template slice<D, N>(0, 0);
  auto q0 = qt.slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(values0), float>();
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  if constexpr (Buffered) {
    static_assert(QueryHeadsPerKVHead == 8 && RowsPerTile == 8, "one softmax lane per thread");
    if (thread_index < 32)
      splash_sparse_resolve(scratch, addressing, page_table, list, begin + thread_index, end,
                            history, thread_index);
    if (thread_index == 0)
      atomic_store_explicit(scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    splash_sparse_transfer(scratch.stage, scratch.pages, 0, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint step = begin; step < end; step += Blocks) {
    const uint cursor = Buffered ? (step - begin) % 64 : 0;
    const uint parity = Buffered ? (cursor / Blocks) % 2 : 0;
    if constexpr (!Buffered) {
      if (thread_index < Blocks) {
        constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
        const uint index = step + thread_index;
        uint entry = SplashSparseNoEntry;
        if (index < end)
          entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
        if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
          entry = SplashSparseNoEntry;
        const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        scratch.entries[thread_index] = entry;
        if constexpr (Located) {
          const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
          const bool paged = location == SPLASH_ATTENTION_PAGED;
          scratch.pages[thread_index] =
              entry == SplashSparseNoEntry ? SplashKvPage(0)
              : paged                      ? page_table[block / PageBlocks]
                                           : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
          places[thread_index] = (paged ? block : location) % PageBlocks;
        } else {
          scratch.pages[thread_index] =
              entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
        }
      }
      if (thread_index == 0)
        atomic_store_explicit(scratch.rescale, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      splash_sparse_gather<KVHeads, HeadDim, CacheElement, N, Located>(scratch.stage, scratch.entries, scratch.pages,
                                                                        places, addressing, false, thread_index);
      if constexpr (Quantized) {
        if (thread_index < N) {
          const uint slot_index = thread_index / SplashSparseBlockTokens;
          const uint entry = scratch.entries[slot_index];
          float key_scale = 0.0f, value_scale = 0.0f;
          if (entry != SplashSparseNoEntry) {
            const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot_index]);
            const uint page_token =
                splash_sparse_place<Located>(scratch.entries, places, slot_index) * SplashSparseBlockTokens +
                thread_index % SplashSparseBlockTokens;
            key_scale = tensors.key_scales[page_token];
            value_scale = tensors.value_scales[page_token];
          }
          scratch.key_scales[thread_index] = key_scale;
          scratch.value_scales[thread_index] = value_scale;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (Buffered) {
      // PV reads only values and probabilities, QK only keys and queries.
      // This barrier after QK has released both stages. Fill the current
      // values and the next keys before the softmax's barrier, then run
      // PV and the next QK back-to-back. The two flags alternate so this
      // step can clear the next one after the previous PV has finished.
      if (thread_index == 0)
        atomic_store_explicit(scratch.rescale + (parity ^ 1u), 0u, memory_order_relaxed);
      splash_sparse_transfer(scratch.stage + ValueBase, scratch.pages + cursor,
                             addressing.values_offset, thread_index);
      if (step + Blocks < end)
        splash_sparse_transfer(scratch.stage, scratch.pages + (cursor + Blocks) % 64, 0, thread_index);
      // On the first of four steps, refill the other half. Neither this
      // step nor its successor uses it. The prior softmax released it.
      if (cursor % 32 == 0 && step + 32 < end && thread_index < 32)
        splash_sparse_resolve(scratch, addressing, page_table, list, step + 32 + thread_index,
                              end, history, (cursor ^ 32u) + thread_index);
    } else {
      // The values replace the keys in the stage while the softmax reads only
      // the scores and scales.
      splash_sparse_gather<KVHeads, HeadDim, CacheElement, N, Located>(scratch.stage, scratch.entries, scratch.pages,
                                                                        places, addressing, true, thread_index);
    }
    for (uint lane = thread_index; lane < M * N / 8; lane += 256)
      splash_sparse_softmax_lane<QueryHeadsPerKVHead, N, HeadDim, Quantized>(
          scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, scratch.rescale + parity, scratch.key_scales + cursor * SplashSparseBlockTokens,
          scratch.value_scales + cursor * SplashSparseBlockTokens, scratch.entries + cursor,
          first_position, active_rows, tree, attended, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(scratch.rescale + parity, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[coordinates[1]];
      }
    }
    pv.run(p0, values0, running);
    if constexpr (!Buffered)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(slot * M + thread_index) * 2] = scratch.row_max[thread_index];
    statistics[(slot * M + thread_index) * 2 + 1] = scratch.row_sum[thread_index];
  }
}
