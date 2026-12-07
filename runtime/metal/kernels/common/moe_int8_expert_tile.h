#pragma once

#include "metal/abi/MoE.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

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
                           constant MoeInt8ExpertParams &p, MoeGgufSegment s, uint column, uint out_stride, ushort lane,
                           float scale, Store store) {
  const auto project = [&](auto format) {
    prefill_int8_project<decltype(format)::value>(
        codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1, s.meta, store,
        {p.input_size, tile.rows, p.routes, out_stride, 0, p.input_size}, uint2(column / 2, 0),
        lane, ushort(column % 2), scale);
  };
  switch (s.format) {
    case GGUF_FMT_AF4G64: return project(integral_constant<uint, GGUF_FMT_AF4G64>{});
    case GGUF_FMT_AF5G64: return project(integral_constant<uint, GGUF_FMT_AF5G64>{});
    case GGUF_FMT_AF6G64: return project(integral_constant<uint, GGUF_FMT_AF6G64>{});
    case GGUF_FMT_AF8G64: return project(integral_constant<uint, GGUF_FMT_AF8G64>{});
    case GGUF_FMT_AF8G128: return project(integral_constant<uint, GGUF_FMT_AF8G128>{});
  }
}
