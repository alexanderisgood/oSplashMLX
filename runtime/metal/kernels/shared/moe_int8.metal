// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill's int8 tile
// (kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each tile's expert
// reached through its own routed or shared planes (moe_gguf_segment).
#include "metal/kernels/common/moe_int8_expert_tile.h"
#include "metal/kernels/common/prefill_int8_write.h"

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

// Each pair of SIMD groups computes gate and up over half a 64-column tile.
constant uint routed0 [[function_constant(0)]], shared0 [[function_constant(1)]];
constant uint routed1 [[function_constant(2)]], shared1 [[function_constant(3)]];

kernel void moe_expert_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device uchar *gw0 [[buffer(3)]], device uchar *gw1 [[buffer(4)]],
    device uchar *gm [[buffer(5)]], device uchar *uw0 [[buffer(6)]], device uchar *uw1 [[buffer(7)]],
    device uchar *um [[buffer(8)]], device char *out_codes [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], constant MoeInt8ExpertParams &p [[buffer(12)]],
    constant ulong *chunks [[buffer(13)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(GGUF_TILE_COLUMNS == GGUF_PREFILL_INT8_GROUP && GGUF_TILE_COLUMNS == 2 * kInt8FragN);
  uint column = group.x;
  const MoeTileDescriptor tile = int8_strip(tiles[group.y], p.output_size / GGUF_TILE_COLUMNS, column);
  if (!tile.rows) return;
  const uint half_tile = sg >> 1, up = sg & 1;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      up ? routed1 : routed0, up ? shared1 : shared0, slots, chunks, p.floor_slots, p.chunk_slots, up,
      up ? uw0 : gw0, up ? uw1 : gw1, up ? um : gm);
  // Fragment lanes cover eight rows at four columns spaced two banks apart.
  // A 72-BF16 stride starts the even rows eight banks apart. Shifting odd
  // rows by one more bank gives their four columns the other bank parity.
  constexpr uint act_stride = GGUF_TILE_COLUMNS + 8;
  threadgroup bfloat act[GGUF_PREFILL_INT8_ROWS * act_stride];
  const short2 coord = prefill_int8_coord(lane);
  threadgroup bfloat *act_fragment = act + 2 * (coord.y & 1);
  bfloat values[kInt8RowFrags * kInt8Elements];
  expert_project(codes, scales, tile, p, s, 2 * column + half_tile, act_stride, lane,
                 moe_expert_scale(expert_scales, tile.expert, p.experts, up),
                 [&](int j, ulong o, float v) {
                   if (up) values[j] = bfloat(v);
                   else act_fragment[o - column * GGUF_TILE_COLUMNS] = bfloat(v);
                 });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Visit the same live fragment coordinates in the threadgroup-local tile.
  const PrefillInt8Shape shape{p.input_size, tile.rows, p.routes, act_stride, 0, p.input_size};
  if (up)
    prefill_int8_elements(0, half_tile * kInt8FragN, shape, coord, [&](int i, int e, ulong o) {
      act_fragment[o] = bfloat(float(values[i * kInt8Elements + e]) * splash_silu(float(act_fragment[o])));
    });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float2 *out_scales =
      reinterpret_cast<device float2 *>(out_codes + moe_int8_scales_offset(p.output_size, p.routes));
  for (uint r = sg; r < tile.rows; r += 4) {
    const uint row = tile.first_row + r;
    threadgroup const bfloat *act_row = act + r * act_stride + 2 * (r & 1);
    prefill_int8_write(act_row[lane], act_row[32 + lane], lane,
                       out_codes + ulong(row) * p.output_size + column * GGUF_TILE_COLUMNS,
                       out_scales + ulong(column) * p.routes + row);
  }
}

kernel void moe_expert_int8_down(device const char *codes [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]], device uchar *sw0 [[buffer(2)]], device uchar *sw1 [[buffer(3)]],
    device uchar *sm [[buffer(4)]], device bfloat *output [[buffer(5)]], device const uint *slots [[buffer(6)]],
    device const float *expert_scales [[buffer(7)]], constant MoeInt8ExpertParams &p [[buffer(8)]],
    constant ulong *chunks [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  uint column = group.x;
  const MoeTileDescriptor tile = int8_strip(tiles[group.y], p.output_size / GGUF_TILE_COLUMNS, column);
  if (!tile.rows) return;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      routed0, shared0, slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, sm);
  device const float2 *scales =
      reinterpret_cast<device const float2 *>(codes + moe_int8_scales_offset(p.input_size, p.routes));
  expert_project(codes, scales, tile, p, s, 2 * column + sg, p.output_size, lane, moe_expert_scale(expert_scales, tile.expert, p.experts, 2),
                 [&](int, ulong o, float v) { output[ulong(tile.first_row) * p.output_size + o] = bfloat(v); });
}
