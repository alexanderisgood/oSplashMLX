// The unfused 32-column INT8 gate/up reference materializes its rounded SwiGLU rows.
#include "metal/kernels/common/moe_int8_expert_tile.h"
constant uint routed0 [[function_constant(0)]], shared0 [[function_constant(1)]];
constant uint routed1 [[function_constant(2)]], shared1 [[function_constant(3)]];

kernel void gguf_moe_test_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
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
  expert_project(codes, scales, tile, p, s, column, p.output_size, lane, moe_expert_scale(expert_scales, tile.expert, p.experts, sg),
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
