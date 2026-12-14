#pragma once
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"

// What both GGUF GEMM families (kernels/shared/gguf_linear.metal and
// kernels/decode/linear_gguf_sgmatrix.metal) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at], or silu of the bf16-rounded v over the streams, a hyper-connection mix's low step as
// hyper_connection_low computes it from the bf16 row, as the destination's type Out: bf16, or fp32 (the plain
// epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat> inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[at]));
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  return Out(v);
}

// Uniform across the whole threadgroup, before any barrier or plane read.
// Some searches inspect a key before they check the mask. Write positive
// zero at every skipped score so earlier uses of the arena cannot leak in.
inline bool gguf_head_active(constant GgufMaskedHeadParams &p, device float *output, uint tile, uint sg, uint lane) {
  static_assert(GGUF_COLUMN_COLUMNS == 32);
  if (p.tiles[tile / 32] & (1u << (tile % 32))) return true;
  for (uint row = sg; row < p.plain.rows; row += GGUF_COLUMN_SPLITS)
    output[ulong(row) * p.plain.out_stride + tile * GGUF_COLUMN_COLUMNS + lane] = 0.0f;
  return false;
}
