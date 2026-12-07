// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill's int8 tile
// (kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each tile's expert
// reached through its own routed or shared planes (moe_gguf_segment).
#include "metal/abi/MoE.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

// Copies each grouped row's codes and scales from its chunk row's, so every expert tile is a dense matrix of its
// live rows. Threadgroup (tile, part) copies the part's 256 codes of the tile's rows, sixteen rows at once, each
// thread sixteen codes of one row, and its four 64-input groups' scales.
kernel void moe_gather_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const uint *grouped_routes [[buffer(2)]],
                            device const MoeTileDescriptor *tiles [[buffer(3)]],
                            device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                            device float2 *grouped_scales [[buffer(6)]],
                            constant MoeGatherInt8Params &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// Gate and up each own one SIMD group of the same 32-column tile. Down uses
// both groups across 64 columns. These widths match the grouping's indirect grids.
constant uint routed0 [[function_constant(0)]], shared0 [[function_constant(1)]];
constant uint routed1 [[function_constant(2)]], shared1 [[function_constant(3)]];

// With 64-row route descriptors, the second set of column groups owns rows 32..63.
inline MoeTileDescriptor int8_strip(MoeTileDescriptor tile, uint columns, thread uint &column) {
  if (column >= columns) {
    column -= columns;
    const uint skip = min(tile.rows, GGUF_PREFILL_INT8_ROWS);
    tile.first_row += skip;
    tile.rows -= skip;
  }
  tile.rows = min(tile.rows, GGUF_PREFILL_INT8_ROWS);
  return tile;
}

template <class Store>
inline void expert_project(device const char *codes, device const float2 *scales, MoeTileDescriptor tile,
                           constant MoeInt8ExpertParams &p, MoeGgufSegment s, uint column, ushort lane,
                           float scale, Store store) {
  const auto project = [&](auto format) {
    prefill_int8_project<decltype(format)::value>(
        codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1, s.meta, store,
        {p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size}, uint2(column / 2, 0),
        lane, ushort(column % 2), scale);
  };
  switch (s.format) {
    case GGUF_FMT_AF4G64: return project(integral_constant<uint, GGUF_FMT_AF4G64>{});
    case GGUF_FMT_AF5G64: return project(integral_constant<uint, GGUF_FMT_AF5G64>{});
    case GGUF_FMT_AF8G64: return project(integral_constant<uint, GGUF_FMT_AF8G64>{});
    case GGUF_FMT_AF8G128: return project(integral_constant<uint, GGUF_FMT_AF8G128>{});
  }
}

kernel void moe_expert_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device uchar *gw0 [[buffer(3)]], device uchar *gw1 [[buffer(4)]],
    device uchar *gm [[buffer(5)]], device uchar *uw0 [[buffer(6)]], device uchar *uw1 [[buffer(7)]],
    device uchar *um [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], constant MoeInt8ExpertParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(GGUF_STAGED_COLUMNS == kInt8FragN && GGUF_PREFILL_INT8_SIMDGROUPS == 2);
  uint column = group.x;
  const MoeTileDescriptor tile = int8_strip(tiles[group.y], p.output_size / GGUF_STAGED_COLUMNS, column);
  if (!tile.rows) return;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      sg ? routed1 : routed0, sg ? shared1 : shared0, slots, chunks, p.floor_slots, p.chunk_slots, sg,
      sg ? uw0 : gw0, sg ? uw1 : gw1, sg ? um : gm);
  threadgroup bfloat gate[kInt8RowFrags * kInt8Elements][32];
  bfloat values[kInt8RowFrags * kInt8Elements];
  expert_project(codes, scales, tile, p, s, column, lane, moe_expert_scale(expert_scales, tile.expert, p.experts, sg),
                 [&](int i, ulong, float v) {
                   if (sg == 0) gate[i][lane] = bfloat(v);
                   else values[i] = bfloat(v);
                 });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) return;
  const PrefillInt8Shape shape{p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size};
  output += ulong(tile.first_row) * p.output_size;
  prefill_int8_elements(0, column * kInt8FragN, shape, prefill_int8_coord(lane), [&](int i, int e, ulong o) {
    const uint j = i * kInt8Elements + e;
    output[o] = bfloat(float(values[j]) * splash_silu(float(gate[j][lane])));
  });
}

kernel void moe_expert_int8_down(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *sm [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeInt8ExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  uint column = group.x;
  const MoeTileDescriptor tile = int8_strip(tiles[group.y], p.output_size / GGUF_TILE_COLUMNS, column);
  if (!tile.rows) return;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      routed0, shared0, slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, sm);
  expert_project(codes, scales, tile, p, s, 2 * column + sg, lane, moe_expert_scale(expert_scales, tile.expert, p.experts, 2),
                 [&](int, ulong o, float v) { output[ulong(tile.first_row) * p.output_size + o] = bfloat(v); });
}
