// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"

// An expert pass decodes its tensors' formats alone, function constants 0 and 1 for the down pass (routed, shared) and
// 0-3 for the gate/up pass (ops/MoE.cpp: each once in ascending order, the last repeated past them): the GPU compiler
// builds the loops of every format a pipeline decodes, for each of its live-row matmuls, and a cold 32-row down
// pipeline took 68 s to build with all 44 on the M5 Max, 0.25 s with one. moe_formats<Count> runs body(F()) with the
// format type of `format`, one body per distinct format; an id the pipeline does not decode decodes as its first, so
// every id runs one body.
constant uint kMoeFormat0 [[function_constant(0)]];
constant uint kMoeFormat1 [[function_constant(1)]];
constant uint kMoeFormat2 [[function_constant(2)]];
constant uint kMoeFormat3 [[function_constant(3)]];
constexpr bool quant_format_is_codebook(uint format) {
  return format == GGUF_FMT_IQ4XS || format == GGUF_FMT_IQ4NL || format == GGUF_FMT_MXFP4 ||
         format == GGUF_FMT_NVFP4 || format == GGUF_FMT_NVFP464;
}
#define MOE_CHECK_CODEBOOK(F, name) static_assert(quant_format_is_codebook(F::Id) == (F::Kind == QuantCodebook));
QUANT_FORMATS(MOE_CHECK_CODEBOOK)
#undef MOE_CHECK_CODEBOOK

constant bool kMoeDownHasCodebook = quant_format_is_codebook(kMoeFormat0) || quant_format_is_codebook(kMoeFormat1);
constant bool kMoeGateUpHasCodebook =
    kMoeDownHasCodebook || quant_format_is_codebook(kMoeFormat2) || quant_format_is_codebook(kMoeFormat3);

template <uint Count> struct moe_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMoeFormat3 != kMoeFormat2 && format == kMoeFormat3) return quant_format_switch(kMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMoeFormat2 != kMoeFormat1 && format == kMoeFormat2) return quant_format_switch(kMoeFormat2, body);
    if (kMoeFormat1 != kMoeFormat0 && format == kMoeFormat1) return quant_format_switch(kMoeFormat1, body);
    quant_format_switch(kMoeFormat0, body);
  }
};

// Function constant 4, which production never defines, so that kMoeColumnTiles folds to true and an expert's only
// tile of at most GGUF_COLUMN_ROWS live rows runs the column tile. The instrumented backend defines it true
// (metal/BackendInstrumentation.hpp: stageExpertTiles): every tile then runs the staged tile, whose 8-, 16-, 32- and
// 64-row matmuls give a row the same bits (gguf-moe), so that a route's output depends on its own row alone, not on how
// many rows its step routes to its expert (moe_expert_slab.h).
constant bool kMoeStagedOnly [[function_constant(4)]];
constant bool kMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;

// The down pass of the MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): projection 2 of the
// tiles' experts over the intermediate, the routed ones in the chunks of the table at the index after the parameters
// (metal/abi/MoE.h), times their down scales, into bf16 outputs (moe_gguf_expert_tile).
template <ushort Rows, uint Shared, ushort Partitions>
kernel void moe_expert_gguf_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Shared, 2, Partitions>(input, tiles, tile_count, sw0, sw1, smeta, slots, expert_scales, p, chunks,
                                        group, simd_lane, simd_group, stage, tl,
                                        [&](ulong o, float v) { output[o] = bfloat(v); }, moe_formats<2>(),
                                        kMoeColumnTiles);
}
using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device bfloat *, device const uint *,
                                 device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2, uint,
                                 uint);
template [[host_name("moe_expert_gguf_m8_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 1, 1>;
template [[host_name("moe_expert_gguf_m16_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 1, 1>;
template [[host_name("moe_expert_gguf_m32_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 1, 1>;
template [[host_name("moe_expert_gguf_m8_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 2, 1>;
template [[host_name("moe_expert_gguf_m16_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 2, 1>;
template [[host_name("moe_expert_gguf_m32_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 2, 1>;
template [[host_name("moe_expert_gguf_m8_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 0, 1>;
template [[host_name("moe_expert_gguf_m16_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<16, 0, 1>;
template [[host_name("moe_expert_gguf_m32_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<32, 0, 1>;
// The 8-row passes of two K partitions (moe_gguf_expert_tile), decode steps' (ops::MoeConfig::gateUpPartitions, downPartitions).
template [[host_name("moe_expert_gguf_m8k2_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 1, 2>;
template [[host_name("moe_expert_gguf_m8k2_down_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 2, 2>;
template [[host_name("moe_expert_gguf_m8k2_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<8, 0, 2>;
// The 64-row passes, here and below, of a routing of one shared slice or none: two slices' (Flint's), whose prefill
// chunks average at most 48 routes an expert (ops::selectMoe), run none (ops::MoePlan refuses them).
template [[host_name("moe_expert_gguf_m64_down")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<64, 1, 1>;
template [[host_name("moe_expert_gguf_m64_down_s0")]] kernel MoeExpertGgufKernel moe_expert_gguf_down<64, 0, 1>;

// The gate and up passes in one (ops/MoE.cpp): threadgroup (x, y) runs a gate simdgroup and an up simdgroup on the same
// 32 columns of tile y, grid (N / 32, tiles), each through its own stage in its own pass's formats, as in
// moe_gguf_expert_tile. Every pass ends in a tail that leaves cores idle; one pass of gate and up has one tail, which
// runs 1-5% faster than the two passes from two lanes or 16-row chunks up. Where gate and up share their routed and
// their shared formats the two read one pair table, otherwise (_gate_up_mixed: a GGUF may store a shared expert's gate
// and up in different formats) each its own, a kilobyte more threadgroup memory that costs up to 5%. Every thread fills
// the tables before one barrier (none without a table), so the simdgroups' walks, of different formats, meet no barrier
// but their own. Each simdgroup parks bf16 of its sums in its stage, which its loop no longer reads, and the up
// simdgroup writes bf16(up) * silu(gate) as gguf_epilogue<EpUpWithGate> does, so the intermediate is bitwise that of
// the gate and up passes apart (moe_gguf_expert_tile of projections 0 and 1), which gguf-moe's reference runs. Each
// simdgroup's sums are its expert's scale of its projection (moe_expert_scale, `scale`) times the products'.
// Activation: the up simdgroup's output, Activation::value(up, gate) of the bf16 up and gate values: MoeSiluGate's
// bf16(up) * silu(gate), as gguf_epilogue<EpUpWithGate>, or a compiled routing's (kernels/common/softcapped_swiglu.h).
struct MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
};
// The input rows of a column tile's live rows: its grouped rows, or a narrow step's rows in place
// (moe_expert_gguf_gate_up).
struct MoeColumnRows {
  device bfloat *row[GGUF_COLUMN_ROWS];
};
// The gate/up pass's column tile (moe_column_tile): a simdgroup's sums of its 32 columns over groups [g_begin, g_end)
// of K, out of line: inlined in every format, it grew the 32-row kernel until a 10-core M4 (Apple9) under shader
// validation summed one element of the staged accumulator wrongly, the same kernel right without validation.
__attribute__((noinline)) void moe_gate_up_column(MoeColumnRows x, uint rows, uint K, MoeGgufSegment s, uint column,
                                                  uint g_begin, uint g_end, threadgroup half2 *table,
                                                  thread float (&sums)[GGUF_COLUMN_ROWS]) {
  moe_formats<4>()(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS>([&](uint r) { return x.row[r]; }, rows, K, s.w0, s.w1, s.meta,
                                                   column, g_begin, g_end, table, sums);
  });
}
// A gate/up simdgroup's staged tile of R rows in format F over steps [step_begin, step_end) of K
// (moe_expert_gguf_gate_up), out of line as the column tile is, parking its sums in `park`, its stage, which its
// loop no longer reads: times `scale` as bf16 where it sums all of K, as they are in fp32 where it sums a partition
// (Partial). Inlined in the pass, a 10-core M4 (Apple9) under shader validation summed one element of the shared
// expert's staged accumulator wrongly once the pass decoded its formats alone (moe_formats).
template <class F, ushort R, bool Partial>
__attribute__((noinline)) void moe_gate_up_staged(device bfloat *x, MoeGgufSegment s, float scale, uint K,
                                                  uint origin, threadgroup half *my, threadgroup half2 *table,
                                                  uint simd_lane, uint step_begin, uint step_end) {
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
  gguf_zero(acc);
  staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, s.w0, s.w1, s.meta, K, origin, my, table,
                                                                 simd_lane, step_begin, step_end, step_begin, acc);
  if constexpr (Partial)
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + column] = v;
    });
  else
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup bfloat *>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
}
// The gate and up passes in one over a tile's K partitions (Partitions, MoeConfig::gateUpPartitions, downPartitions): threadgroup (x, y)
// runs 2 * Partitions simdgroups on the same 32 columns of tile y, simdgroup s the gate (s % 2 == 0) or the up of
// partition s / 2 of K (moe_partition_first), each in its own stage. One partition: the gate simdgroup parks bf16 of
// its sums times its scale in its stage (`gate`), and the up simdgroup writes Activation::value of its own and the
// gate's. More: every simdgroup parks its fp32 sums in its stage, and after a barrier the partition-0 gate
// simdgroup parks bf16 of the partitions' sum in order times its scale past the sums it read (`gate`, a stage's
// second half), and after another the partition-0 up simdgroup writes the activation of its partitions' sum.
template <ushort Rows, ushort Tables, uint Shared, class Activation, ushort Partitions>
kernel void moe_expert_gguf_gate_up(device bfloat *input [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                    device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                    device const uint *slots [[buffer(10)]],
                                    device const float *expert_scales [[buffer(11)]],
                                    device const uint *grouped_routes [[buffer(12)]],
                                    constant MoeGgufGateUpParams &p [[buffer(13)]],
                                    constant ulong *chunks [[buffer(14)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const bool up = simd_group % 2 == 1;
  const uint partition = simd_group / 2;
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint thread_index = simd_group * 32 + simd_lane;
  bool tables = false;
  moe_formats<4>()(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, Partitions * GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_formats<4>()(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index,
                                                Partitions * GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const uint K = p.input_size, N = p.output_size;
  const uint steps = K / GGUF_STAGED_STEP, first = moe_partition_first(steps, partition, Partitions),
             last = moe_partition_first(steps, partition + 1, Partitions);
  // The input row of the tile's live row `row`: of its grouped row, or a narrow step's row of its route in place.
  const auto input_row = [&](uint row) -> uint {
    return p.input_rows ? grouped_routes[tile.first_row + row] / p.routes_per_row : tile.first_row + row;
  };
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate =
      reinterpret_cast<threadgroup bfloat *>(stage + (Partitions > 1 ? kStagedSimdgroupStage / 2 : 0));
  // The tile's live rows, live row `row` at sum row at(row): the gate's sums times its scale parked as bf16, then
  // the up's activation written.
  const auto finish = [&](uint rows, auto sum, auto at) {
    if (partition == 0 && !up)
      for (uint row = 0; row < rows; ++row)
        gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sum(at(row)) * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition == 0 && up)
      for (uint row = 0; row < rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
            float(bfloat(sum(at(row)) * scale)), float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
  };
  const auto parked = [&](uint row) { return moe_partition_total<Partitions>(stage, up ? 1 : 0, row, simd_lane); };
  if (kMoeColumnTiles && moe_column_tile(tiles, t)) {
    MoeColumnRows x;
    for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row)
      x.row[row] = input + ulong(input_row(min(row, tile.rows - 1))) * K;
    float sums[GGUF_COLUMN_ROWS];
    moe_gate_up_column(x, tile.rows, K, s, origin + simd_lane, first, last, table, sums);
    if constexpr (Partitions > 1) {
      for (uint row = 0; row < tile.rows; ++row)
        reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      finish(tile.rows, parked, [](uint row) { return row; });
    } else {
      finish(tile.rows, [&](uint row) { return sums[row]; }, [](uint row) { return row; });
    }
    return;
  }
  // The staged tile's matmul runs the tile's grouped rows, or a narrow step's input rows, all of them in one 8- or
  // 16-row matmul, of which the up simdgroup stores its routes' rows: a row's sums are the same bits on every tile's
  // matmul (moe_live_rows).
  device bfloat *x = input + (p.input_rows ? 0 : ulong(tile.first_row) * K);
  const auto at = [&](uint row) { return p.input_rows ? input_row(row) : row; };
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the gate fits a stage");
    moe_formats<4>()(s.format, [&](auto f) {
      moe_gate_up_staged<decltype(f), R, (Partitions > 1)>(x, s, scale, K, origin, my, table, simd_lane, first,
                                                          last);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Partitions > 1) {
      static_assert(R * GGUF_STAGED_COLUMNS * (sizeof(float) + sizeof(bfloat)) <= kStagedSimdgroupStage * sizeof(half),
                    "a partition's sums and the gate fit a stage");
      finish(tile.rows, parked, at);
    } else if (up) {
      // Each simdgroup parked bf16 of its sums times its scale in its stage: the gate's is `gate`.
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Activation::value(
            float(park[at(row) * GGUF_STAGED_COLUMNS + simd_lane]),
            float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
    }
  };
  if (p.input_rows)
    moe_live_rows<(Rows > MOE_NARROW_ROWS ? Rows : MOE_NARROW_ROWS)>(p.input_rows, run);
  else
    moe_live_rows<Rows>(tile.rows, run);
}
using MoeExpertGgufGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device bfloat *, device const uint *, device const float *,
                                       device const uint *, constant MoeGgufGateUpParams &, constant ulong *, uint2,
                                       uint, uint);
// Up to 8 live rows, both K partitions fit in one fragment. The epilogue
// can add their sums after one barrier, with no extra threadgroup memory.
constant constexpr uint kMoeMatrixSplits = 2, kMoeFragment = 16 * 32;
inline float moe_matrix_total(threadgroup const float *parts, uint rows, uint i) {
  return rows <= 8 ? parts[kMoeFragment / 2 + i] + parts[i] : parts[i];
}
// Instrumentation can force staged arithmetic. Stage only the live input
// rows per step, so a compact caller also needs no padding in this mode.
template <class F, bool Indexed>
inline void moe_matrix_staged(device bfloat *x, uint rowIndex, MoeGgufSegment s, uint k, uint origin, uint rows,
                              uint first, uint end, uint lane, threadgroup half2 *table, threadgroup half *stage,
                              thread float (&own)[16]) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  threadgroup bfloat *xs = reinterpret_cast<threadgroup bfloat *>(stage + 32 * 32);
  auto a = tensor(xs, extents<int, 32, 16>());
  auto b = tensor(stage, extents<int, 32, 32>());
  auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  gguf_zero(acc);
  StagedColumn<F> weight;
  weight.begin(s.w0, s.w1, s.meta, k, origin, lane, first, true);
  for (uint step = first; step < end; ++step) {
    weight.stage(step, table, stage, lane);
    for (uint r = 0; r < 16; ++r) {
      const uint source = Indexed ? simd_shuffle(rowIndex, r) : r;
      xs[r * 32 + lane] = r < rows ? x[ulong(source) * k + step * 32 + lane] : bfloat(0);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < end) weight.load(step, step + 1);
    op.run(a, b, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto parked = reinterpret_cast<threadgroup float *>(stage);
  gguf_elements(acc, [&](uint r, uint c, float v) { parked[r * 32 + c] = v; });
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < rows; ++r) own[r] = parked[r * 32 + lane];
}

template <uint Formats, bool Indexed>
inline void moe_matrix_parts(device bfloat *x, uint rowIndex, MoeGgufSegment s, uint k,
                             uint origin, uint rows, bool column, uint stagedSplits, uint part, uint lane,
                             threadgroup half2 *table, threadgroup float *parts, threadgroup half *stage) {
  const uint2 xy = uint2(matrix_coord(lane));
  const auto index = [&](uint e) {
    if (column) return e * 32 + lane;
    return (xy.y + 8 * ((e >> 2) & 1)) * 32 + xy.x + 16 * (e >> 3) + (e & 3);
  };
  float own[16];
  moe_formats<Formats>()(s.format, [&](auto f) {
    using F = decltype(f);
    if (!kMoeColumnTiles) {
      // The instrumented backend reproduces the staged pass with its original
      // split and row order. The specialized production pipeline omits its stage.
      if (part < stagedSplits)
        moe_matrix_staged<F, Indexed>(x, rowIndex, s, k, origin, rows, moe_partition_first(k / 32, part, stagedSplits),
            moe_partition_first(k / 32, part + 1, stagedSplits), lane, table, stage, own);
      else
        for (uint r = 0; r < rows; ++r) own[r] = 0;
    } else if (column) {
      float sums[GGUF_COLUMN_ROWS];
      column_dot_rows<F, GGUF_COLUMN_ROWS>([&](uint r) { return x + ulong(Indexed ? simd_shuffle(rowIndex, r) : r) * k; },
          rows, k, s.w0, s.w1, s.meta, origin + lane, moe_partition_first(k / 32, part, 2),
          moe_partition_first(k / 32, part + 1, 2), table, sums);
      for (uint r = 0; r < rows; ++r) own[r] = sums[r];
    } else {
      matrix_sums<F, 1, Indexed>(x, k, s.w0, s.w1, s.meta, origin, part, k / 32, 2, table, lane,
          [&](ushort, auto elements) {
            uint e = 0;
            elements([&](uint, uint, float sum) { own[e++] = sum; });
          }, uint2(simd_shuffle(rowIndex, xy.y), simd_shuffle(rowIndex, xy.y + 8)));
    }
  });
  const uint elements = column ? rows : 16;
  if (rows <= 8) {
    // Park after format selection. Direct stores from the column helper
    // lost down sums on repeated one- and two-row tiles under validation.
    // Bit 2 selects the matrix fragment's second eight rows.
    threadgroup float *halfRows = parts + part * (kMoeFragment / 2);
    for (uint e = 0; e < elements; ++e)
      if (column || !(e & 4)) halfRows[index(e)] = own[e];
  } else {
    if (part == 1)
      for (uint e = 0; e < elements; ++e) parts[index(e)] = own[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0)
      for (uint e = 0; e < elements; ++e) parts[index(e)] += own[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template [[host_name("moe_expert_gguf_m8_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate, 1>;
// The 16-row passes, a decode step's of 9 to 16 rows on a GPU whose narrow
// steps hold them (ops::selectMoe).
template [[host_name("moe_expert_gguf_m16_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m16_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<16, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 2, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 1, 1, MoeSiluGate, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 2, 1, MoeSiluGate, 1>;
// A compiled routing's softcapped activation (ops::kCompiledMoeRoutings), without a shared expert.
template [[host_name("moe_expert_gguf_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 1, 0, SoftcappedSwiglu<4, 25>, 1>;
template [[host_name("moe_expert_gguf_m64_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<64, 2, 0, SoftcappedSwiglu<4, 25>, 1>;
// The 8-row passes of two K partitions, decode steps' (ops::MoeConfig::gateUpPartitions, downPartitions).
template [[host_name("moe_expert_gguf_m8k2_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2, MoeSiluGate, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 0, SoftcappedSwiglu<4, 25>, 2>;
template [[host_name("moe_expert_gguf_m8k2_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 0, SoftcappedSwiglu<4, 25>, 2>;

// Order each block of 32 descriptor launches by work, without moving
// any tile or changing its predecessor. The shared descriptor goes first,
// then matrices, two-row columns and single-row columns in their own order.
// The resident M8 grid has at least the shared tile and starts at zero.
inline uint moe_gate_priority(device const MoeTileDescriptor *tiles, uint y, uint end, uint lane) {
  const uint base = y & ~31u, slot = base + lane;
  const uint index = slot ? min(slot - 1, end - 1) : end - 1;
  const uint rows = tiles[index].rows;
  const uint kind = !slot ? 0u : rows > 2 ? 1u : rows == 2 ? 2u : 3u;
  const uint shift = kind * 6, flag = 1u << shift;
  const uint value = slot < end ? flag : 0u;
  // Four six-bit SIMD counters cannot carry. Sum the earlier counters
  // into the fourth digit, then add the number of earlier peers.
  const uint prefix = simd_prefix_exclusive_sum(value);
  const uint counts = simd_shuffle(prefix + value, 31);
  const uint earlier = counts & (flag - 1u);
  const uint rank = (((earlier * 0x41041u) >> 18) & 63u) + ((prefix >> shift) & 63u);
  return simd_sum(slot < end && rank == y - base ? index : 0u);
}

template <uint Shared, class Activation, bool Priority = false>
kernel void moe_expert_matrix_gate_up(device bfloat *input [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                    device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                    device const uint *slots [[buffer(10)]],
                                    device const float *expert_scales [[buffer(11)]],
                                    device const uint *routes [[buffer(12)]],
                                    constant MoeGgufGateUpParams &p [[buffer(13)]],
                                    constant ulong *chunks [[buffer(14)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint end = moe_end_tile(tile_count, p.tiles);
  uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= end) return;
  if constexpr (Priority)
    if (kMoeColumnTiles && p.tiles == MOE_TILES_ALL) t = moe_gate_priority(tiles, group.y, end, simd_lane);
  const MoeTileDescriptor tile = tiles[t];
  const uint side = simd_group / kMoeMatrixSplits, part = simd_group % kMoeMatrixSplits;
  const uint tid = simd_group * 32 + simd_lane, origin = group.x * 32;
  const auto segment = [&](uint projection) {
    return moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
        projection ? p.up_routed_format : p.gate_routed_format, projection ? p.up_shared_format : p.gate_shared_format,
        slots, chunks, p.floor_slots, p.chunk_slots, projection, projection ? usw0 : gsw0,
        projection ? usw1 : gsw1, projection ? usmeta : gsmeta);
  };
  const MoeGgufSegment s = segment(side);
  threadgroup half2 tables[2][kQuantPairTableEntries];
  threadgroup half2 *table = kMoeGateUpHasCodebook ? tables[side] : nullptr;
  if (kMoeGateUpHasCodebook) {
    // Gate and up may use different codebooks. Both sides meet after filling their own table.
    moe_formats<4>()(s.format, [&](auto f) { quant_pair_entries<decltype(f)>(table, tid % 64, 64); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float parts[2][kMoeFragment];
  // Lanes 0..15 each read one live route once. All K steps reuse those
  // row indices through SIMD shuffles, with no shared index array.
  const uint rowIndex = simd_lane >= tile.rows ? 0 :
      p.input_rows ? routes[tile.first_row + simd_lane] / p.routes_per_row : simd_lane;
  device bfloat *x = input + (p.input_rows ? 0 : ulong(tile.first_row) * p.input_size);
  const auto project = [&](threadgroup half *stage) {
    moe_matrix_parts<4, true>(x, rowIndex, s, p.input_size, origin, tile.rows,
      !kMoeColumnTiles || moe_column_tile(tiles, t), p.column_partitions, part, simd_lane, table, parts[side],
      stage);
  };
  if (kMoeColumnTiles) project(nullptr);
  else {
    threadgroup half staged[4 * kStagedSimdgroupStage];
    project(staged + simd_group * kStagedSimdgroupStage);
  }
  const float gs = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
  const float us = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
  for (uint i = tid; i < tile.rows * 32; i += 128) {
    const float gate = float(bfloat(moe_matrix_total(parts[0], tile.rows, i) * gs));
    const float up = float(bfloat(moe_matrix_total(parts[1], tile.rows, i) * us));
    output[ulong(tile.first_row + i / 32) * p.output_size + origin + i % 32] = bfloat(Activation::value(up, gate));
  }
}

// A SIMD group can finish sixteen down columns, both K partitions
// included, for the resident 512 x 2048 experts with up to eight rows.
// It needs no exchange with the other three groups of its column tile.
template <class F>
inline void moe_down_eight(device bfloat *x, device bfloat *output, MoeTileDescriptor tile,
                           MoeGgufSegment s, float scale, uint column0, uint lane, bool column) {
  static_assert(F::Id == GGUF_FMT_AF5G64 || F::Id == GGUF_FMT_AF8G128);
  static_assert(GGUF_COLUMN_ROWS == 2 && kMoeMatrixSplits == 2 && QUANT_TILE_ROWS == 64);
  constexpr uint K = 512, N = 2048, T = QUANT_TILE_ROWS;
  x += tile.first_row * K;
  output += tile.first_row * N + column0;
  if (column) {
    // Contiguous K halves in opposite groups of sixteen lanes. As in
    // moe_matrix_total, add partition 1 to partition 0 before scaling.
    const uint part = lane / 16;
    float sums[GGUF_COLUMN_ROWS];
    column_dot<F, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, column0 + lane % 16,
                                    part * (K / 64), (part + 1) * (K / 64), nullptr, sums);
#pragma unroll
    for (uint r = 0; r < GGUF_COLUMN_ROWS; ++r) {
      if (r >= tile.rows) break;
      const float total = simd_shuffle_xor(sums[r], 16) + sums[r];
      if (lane < 16) output[r * N + lane] = bfloat(total * scale);
    }
    return;
  }

  // Stack the even and odd 32-input groups vertically on the left and
  // horizontally on the right. Each diagonal holds the same interleaved
  // 16-input MPP products as its partition of the original fragment.
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto lo = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto hi = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums = op.template get_destination_cooperative_tensor<decltype(a), decltype(lo), float>();
  gguf_zero(sums);
  const ushort2 xy = matrix_coord(ushort(lane));
  const uint source = min(uint(xy.y), tile.rows - 1u);
  const device bfloat4 *input = reinterpret_cast<device const bfloat4 *>(x + source * K + xy.x);
  const uint base = column0 / T * (K / 32), row = column0 % T + xy.y;
#pragma clang loop unroll(disable)
  for (uint g = 0; g < K / 32; g += 2) {
    typename F::Chunk chunks[2][2];
    typename F::Meta meta[2];
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
      const uint within = row + j * 8;
      meta[j] = F::loadMeta(s.meta + ((base + g) / F::MetaGroups * T + within) * F::MetaBytes);
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const uint offset = (base + g + h) * T + within;
        chunks[j][h] = F::loadChunk(s.w0 + offset * F::P0, s.w1 + offset * F::P1, xy.x / 4);
      }
    }
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
      // Both groups share their column's BF16 scale and bias.
      const QuantCoef coeff = F::coef(meta[j], ushort(0));
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        half4 left, right;
        dequant_chunk<F>(chunks[j][h], coeff, nullptr, left, right);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          lo[8 * h + 4 * j + i] = left[i];
          hi[8 * h + 4 * j + i] = right[i];
        }
      }
    }
#pragma unroll
    for (uint step = 0; step < 2; ++step) {
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const bfloat4 v = input[(g + h) * 8 + step * 4];
#pragma unroll
        for (ushort i = 0; i < 4; ++i) a[4 * h + i] = v[i];
      }
      if (step == 0) op.run(a, lo, sums);
      else op.run(a, hi, sums);
    }
  }
  // The same lane owns the upper left and lower right results. Elements
  // 0–3 are the even groups and 12–15 the odd groups (matrix_coord).
  if (xy.y < tile.rows) {
    bfloat4 result;
#pragma unroll
    for (ushort i = 0; i < 4; ++i) result[i] = bfloat((float(sums[12 + i]) + float(sums[i])) * scale);
    *reinterpret_cast<device bfloat4 *>(output + xy.y * N + xy.x) = result;
  }
}

template <uint Shared, bool Paired = false>
kernel void moe_expert_matrix_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const auto s = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format,
      p.shared_format, slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  if constexpr (Paired) {
    if (kMoeColumnTiles) {
      const uint column0 = group.x * 64 + simd_group * 16;
      const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
      const bool column = moe_column_tile(tiles, t);
      if (tile.expert < p.experts)
        moe_down_eight<FmtAF5G64>(input, output, tile, s, scale, column0, simd_lane, column);
      else
        moe_down_eight<FmtAF8G128>(input, output, tile, s, scale, column0, simd_lane, column);
      return;
    }
  }
  const uint side = simd_group / kMoeMatrixSplits, part = simd_group % kMoeMatrixSplits;
  const uint origin = group.x * 64 + side * 32;
  threadgroup half2 entries[kQuantPairTableEntries];
  threadgroup half2 *table = kMoeDownHasCodebook ? entries : nullptr;
  if (kMoeDownHasCodebook)
    moe_formats<2>()(s.format, [&](auto f) { quant_pair_table<decltype(f)>(table, simd_group * 32 + simd_lane, 128); });
  threadgroup float parts[2][kMoeFragment];
  const auto project = [&](threadgroup half *stage) {
    moe_matrix_parts<2, false>(input + ulong(tile.first_row) * p.input_size, 0, s, p.input_size, origin,
      tile.rows, !kMoeColumnTiles || moe_column_tile(tiles, t), p.column_partitions, part, simd_lane, table, parts[side],
      stage);
  };
  if (kMoeColumnTiles) project(nullptr);
  else {
    threadgroup half staged[4 * kStagedSimdgroupStage];
    project(staged + simd_group * kStagedSimdgroupStage);
  }
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  for (uint i = part * 32 + simd_lane; i < tile.rows * 32; i += 64)
    output[ulong(tile.first_row + i / 32) * p.output_size + origin + i % 32] =
        bfloat(moe_matrix_total(parts[side], tile.rows, i) * scale);
}
template [[host_name("moe_expert_matrix_m16_down")]] kernel MoeExpertGgufKernel moe_expert_matrix_down<1>;
template [[host_name("moe_expert_matrix_m8_down")]] kernel MoeExpertGgufKernel moe_expert_matrix_down<1, true>;
template [[host_name("moe_expert_matrix_m16_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_matrix_gate_up<1, MoeSiluGate>;
template [[host_name("moe_expert_matrix_m8_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_matrix_gate_up<1, MoeSiluGate, true>;
template [[host_name("moe_expert_matrix_m16_down_s2")]] kernel MoeExpertGgufKernel moe_expert_matrix_down<2>;
template [[host_name("moe_expert_matrix_m16_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_matrix_gate_up<2, MoeSiluGate>;
template [[host_name("moe_expert_matrix_m16_down_s0")]] kernel MoeExpertGgufKernel moe_expert_matrix_down<0>;
template [[host_name("moe_expert_matrix_m16_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_matrix_gate_up<0, SoftcappedSwiglu<4, 25>>;
