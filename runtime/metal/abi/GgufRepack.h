#pragma once

// Weight preparation's repack of native GGUF rows into the MDGG0001 planes
// (kernels/shared/gguf_repack.metal), shared by the host executor
// (model/GgufPreparation.cpp) and the kernel. The host stages a chunk of
// rows in image order. The general kernels take 32 columns per thread,
// gguf_repack_af5g64 takes 128. All write plane0 at 0, then plane1 and meta.
#include "metal/abi/QuantFormat.h"

struct GgufRepackParams {
  uint32_t rows;          // rows of the chunk (a multiple of QUANT_TILE_ROWS)
  uint32_t input_size;    // K of the chunk (a multiple of the format's quant_column_unit)
  uint32_t fmt;           // GGUF_FMT_*
  uint32_t src_row_bytes; // native bytes per row, excluding any padding between source planes
  uint32_t dst_plane1;    // byte offsets in the output buffer
  uint32_t dst_meta;
};
static_assert(sizeof(GgufRepackParams) == 24, "GGUF repack parameters are 24 bytes on both sides");

// File page boundaries need not coincide across the three MLX affine
// planes. The kernel takes the byte offset of each plane in staging.
struct GgufAffineRepackParams {
  GgufRepackParams repack;
  uint32_t src_codes, src_scales, src_biases;
};
static_assert(sizeof(GgufAffineRepackParams) == 36, "MLX affine repack parameters are 36 bytes on both sides");
