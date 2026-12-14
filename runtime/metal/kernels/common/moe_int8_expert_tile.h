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
                           float scale, Store store, device const uint *grouped_routes = nullptr) {
  // One lane per row of the 32-row strip resolves the token once. In the
  // down pass the intermediate already has one contiguous row per route.
  const uint first = grouped_routes ? 0 : tile.first_row;
  const uint stride = grouped_routes ? p.rows : p.routes;
  const uint source = grouped_routes ? grouped_routes[tile.first_row + min(uint(lane), tile.rows - 1)] / p.routes_per_row : 0;
  const auto input_row = [&](int row) {
    return grouped_routes ? int(simd_shuffle(source, ushort(row))) : row;
  };
  const auto strip = [&](auto format, auto fragments) {
    prefill_int8_project<decltype(format)::value, decltype(fragments)::value>(
        codes + ulong(first) * p.input_size, scales + first, s.w0, s.w1, s.meta, store,
        {p.input_size, tile.rows, stride, out_stride, 0, p.input_size}, uint2(column / 2, 0),
        lane, ushort(column % 2), scale, input_row);
  };
  // All lanes see the same live count. Keep the 32-row route descriptor and skip the unused
  // activation loads, integer products and affine fold in strips ending in their first fragment.
  const auto project = [&](auto format) {
    if (tile.rows <= uint(kInt8FragM)) return strip(format, integral_constant<int, 1>{});
    return strip(format, integral_constant<int, kInt8RowFrags>{});
  };
  switch (s.format) {
    case GGUF_FMT_AF4G64: return project(integral_constant<uint, GGUF_FMT_AF4G64>{});
    case GGUF_FMT_AF5G64: return project(integral_constant<uint, GGUF_FMT_AF5G64>{});
    case GGUF_FMT_AF6G64: return project(integral_constant<uint, GGUF_FMT_AF6G64>{});
    case GGUF_FMT_AF8G64: return project(integral_constant<uint, GGUF_FMT_AF8G64>{});
    case GGUF_FMT_AF8G128: return project(integral_constant<uint, GGUF_FMT_AF8G128>{});
  }
}
