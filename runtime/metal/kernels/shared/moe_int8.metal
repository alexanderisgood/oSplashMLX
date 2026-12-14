// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill's int8 tile
// (kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each tile's expert
// reached through its own routed or shared planes (moe_gguf_segment).
#include "metal/kernels/common/moe_int8_expert_tile.h"
#include "metal/kernels/common/prefill_int8_write.h"

// Each pair of SIMD groups computes gate and up over half a 64-column tile.
constant uint routed0 [[function_constant(0)]], shared0 [[function_constant(1)]];
constant uint routed1 [[function_constant(2)]], shared1 [[function_constant(3)]];

// A 72-BF16 stride starts even rows eight banks apart. Shifting odd rows
// by one more bank gives their four columns the other bank parity.
constant constexpr uint act_stride = GGUF_TILE_COLUMNS + 8;

inline void moe_int8_gate_up(device const char *codes, device const float2 *scales,
    MoeTileDescriptor descriptor, device uchar *gw0, device uchar *gw1, device uchar *gm,
    device uchar *uw0, device uchar *uw1, device uchar *um, device char *out_codes, device const uint *slots,
    device const float *expert_scales, device const uint *grouped_routes, constant MoeInt8ExpertParams &p,
    constant ulong *chunks, uint column, ushort lane, ushort sg, threadgroup bfloat *act) {
  static_assert(GGUF_TILE_COLUMNS == GGUF_PREFILL_INT8_GROUP && GGUF_TILE_COLUMNS == 2 * kInt8FragN);
  const MoeTileDescriptor tile = int8_strip(descriptor, p.output_size / GGUF_TILE_COLUMNS, column);
  if (!tile.rows) return;
  const uint half_tile = sg >> 1, up = sg & 1;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      up ? routed1 : routed0, up ? shared1 : shared0, slots, chunks, p.floor_slots, p.chunk_slots, up,
      up ? uw0 : gw0, up ? uw1 : gw1, up ? um : gm);
  // Fragment lanes cover eight rows at four columns spaced two banks apart.
  const short2 coord = prefill_int8_coord(lane);
  threadgroup bfloat *act_fragment = act + 2 * (coord.y & 1);
  bfloat values[kInt8RowFrags * kInt8Elements];
  expert_project(codes, scales, tile, p, s, 2 * column + half_tile, act_stride, lane,
                 moe_expert_scale(expert_scales, tile.expert, p.experts, up),
                 [&](int j, ulong o, float v) {
                   if (up) values[j] = bfloat(v);
                   else act_fragment[o - column * GGUF_TILE_COLUMNS] = bfloat(v);
                 }, grouped_routes);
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

inline void moe_int8_down(device const char *codes, MoeTileDescriptor descriptor, device uchar *sw0,
    device uchar *sw1, device uchar *sm, device bfloat *output, device const uint *slots,
    device const float *expert_scales, constant MoeInt8ExpertParams &p, constant ulong *chunks,
    uint column, ushort lane, ushort sg) {
  const MoeTileDescriptor tile = int8_strip(descriptor, p.output_size / GGUF_TILE_COLUMNS, column);
  if (!tile.rows) return;
  const MoeGgufSegment s = moe_gguf_segment<2>(tile.expert, p.experts, p.input_size, p.output_size,
      routed0, shared0, slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, sm);
  device const float2 *scales =
      reinterpret_cast<device const float2 *>(codes + moe_int8_scales_offset(p.input_size, p.routes));
  expert_project(codes, scales, tile, p, s, 2 * column + sg, p.output_size, lane, moe_expert_scale(expert_scales, tile.expert, p.experts, 2),
                 [&](int, ulong o, float v) { output[ulong(tile.first_row) * p.output_size + o] = bfloat(v); });
}

// The full and resident indirect grids start at descriptor zero. The
// loaded grids start after the resident descriptors, shared slices
// included. Only the descriptor index changes, never its first_row.
#define MOE_INT8_GROUP                                                                               \
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],          \
    ushort sg [[simdgroup_index_in_threadgroup]]
#define MOE_INT8_GATE_UP_BUFFERS                                                                     \
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                \
    device const MoeTileDescriptor *tiles [[buffer(2)]], device uchar *gw0 [[buffer(3)]],             \
    device uchar *gw1 [[buffer(4)]], device uchar *gm [[buffer(5)]],                                   \
    device uchar *uw0 [[buffer(6)]], device uchar *uw1 [[buffer(7)]], device uchar *um [[buffer(8)]], \
    device char *out_codes [[buffer(9)]], device const uint *slots [[buffer(10)]],                     \
    device const float *expert_scales [[buffer(11)]], device const uint *grouped_routes [[buffer(12)]]

kernel void moe_expert_int8_gate_up(MOE_INT8_GATE_UP_BUFFERS, constant MoeInt8ExpertParams &p [[buffer(13)]],
    constant ulong *chunks [[buffer(14)]], MOE_INT8_GROUP) {
  threadgroup bfloat act[GGUF_PREFILL_INT8_ROWS * act_stride];
  moe_int8_gate_up(codes, scales, tiles[group.y], gw0, gw1, gm, uw0, uw1, um, out_codes, slots,
                   expert_scales, grouped_routes, p, chunks, group.x, lane, sg, act);
}

kernel void moe_expert_int8_loaded_gate_up(MOE_INT8_GATE_UP_BUFFERS, device const MoeTileCount *count [[buffer(13)]],
    constant MoeInt8ExpertParams &p [[buffer(14)]], constant ulong *chunks [[buffer(15)]], MOE_INT8_GROUP) {
  threadgroup bfloat act[GGUF_PREFILL_INT8_ROWS * act_stride];
  moe_int8_gate_up(codes, scales, tiles[count->resident + group.y], gw0, gw1, gm, uw0, uw1, um, out_codes, slots,
                   expert_scales, grouped_routes, p, chunks, group.x, lane, sg, act);
}
#undef MOE_INT8_GATE_UP_BUFFERS

#define MOE_INT8_DOWN_BUFFERS                                                                        \
    device const char *codes [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],      \
    device uchar *sw0 [[buffer(2)]], device uchar *sw1 [[buffer(3)]], device uchar *sm [[buffer(4)]], \
    device bfloat *output [[buffer(5)]], device const uint *slots [[buffer(6)]],                      \
    device const float *expert_scales [[buffer(7)]]

kernel void moe_expert_int8_down(MOE_INT8_DOWN_BUFFERS, constant MoeInt8ExpertParams &p [[buffer(8)]],
    constant ulong *chunks [[buffer(9)]], MOE_INT8_GROUP) {
  moe_int8_down(codes, tiles[group.y], sw0, sw1, sm, output, slots, expert_scales, p, chunks, group.x, lane, sg);
}

kernel void moe_expert_int8_loaded_down(MOE_INT8_DOWN_BUFFERS, device const MoeTileCount *count [[buffer(8)]],
    constant MoeInt8ExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]], MOE_INT8_GROUP) {
  moe_int8_down(codes, tiles[count->resident + group.y], sw0, sw1, sm, output, slots, expert_scales,
                p, chunks, group.x, lane, sg);
}
#undef MOE_INT8_DOWN_BUFFERS
#undef MOE_INT8_GROUP
