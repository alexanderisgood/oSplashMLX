// Int8-activation prefill GEMMs for QUANT_PREFILL_INT8_FORMATS (ops::LinearTile::GgufPrefillInt8). Each 64-input
// group g of a chunk row is quantized to int8 codes qa with its own scale sa_g, and with w = s * q + z per affine
// weight group:
//
//   y[m][n] = sum_g ( (sa_g[m] s_g[n]) sum_{k in g} qa[m][k] q[n][k]  +  z_g[n] (sa_g[m] sum_{k in g} qa[m][k]) )
//
// where 8-bit codes q, unsigned, enter the int8 matmul as q - 128 with z + 128 s in z's place;
// and with w = d * q per Q8_0 32-group h of g (its codes int8 already):
//
//   y[m][n] = sum_g sa_g[m] sum_{h < 2} d_{g,h}[n] sum_{k in h} qa[m][k] q[n][k]
//
// The weights' codes feed int8 16x32x16 matmul2d fragments straight from the planes; each group's int32 sums (each
// Q8_0 32-group's) fold into fp32 once. The weights are exact; only the activations round, per row and group.
//
// The fragment schedule and the activations' slot order are adapted from oMLX's oQ A8 kernel (Apache-2.0 notice in
// THIRD_PARTY_NOTICES): in fragment step t (0-3) of a group, lane column x (coord.x / 4) supplies inputs
// 16x + 4t .. 16x + 4t + 3, 32-group x >> 1, chunk 2 (x & 1) + (t >> 1) of the planes (each weight column's 16 codes
// of the lane are one uint2 of its 4-bit plane), nibbles (word >> 4 (t & 1)) & 0x0f0f0f0f: chunk slots {0, 4, 1, 5}
// or {2, 6, 3, 7} (metal/abi/QuantFormat.h). The quantizer writes each 32-group in that order. Q8_0's tile reads the
// same codes in another schedule, so that a fused projection of both quantizes its rows once: steps 2h and 2h + 1
// take 32-group h alone, lane column x the inputs at 32h + 8x + 4 (t & 1) .. +3, chunk x of the 32-group's plane
// record (one uint2 of its bytes, chunk slots {0, 4, 1, 5} from it in the even step, {2, 6, 3, 7} in the odd one).
// AF8 keeps Q8_0's byte planes and uses the affine schedule, summing four steps per 64 inputs before the fold.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/prefill_int8_write.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// grid (groups / GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS, rows): simdgroup s of threadgroup (b, row) quantizes group
// b * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + s of the row by the int8-activation rule
// (kernels/common/int8_activations.h), lane l its inputs l and 32 + l, and stores the group's scale and the scale
// times its codes' sum.
kernel void gguf_prefill_int8_quantize(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                       device float2 *scales [[buffer(2)]],
                                       constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                       uint2 tid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint g = tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group, row = tid.y;
  if (g >= p.input_size / GGUF_PREFILL_INT8_GROUP || row >= p.rows) return;
  const ulong at = ulong(row) * p.input_size + g * GGUF_PREFILL_INT8_GROUP;
  const bfloat b0 = input[at + lane], b1 = input[at + 32 + lane];
  prefill_int8_write(b0, b1, lane, codes + at, scales + ulong(g) * p.storage_rows + row);
}

// The (column tile, row tile) of tile index `at` of grid.x column tiles by grid.y row tiles:
// GGUF_PREFILL_INT8_WALK row tiles take each column tile in turn before the next column tile, the last block of row
// tiles its remainder.
inline uint2 prefill_int8_walk(uint at, uint2 grid) {
  constexpr uint S = GGUF_PREFILL_INT8_WALK;
  const uint block = at / (S * grid.x), height = min(S, grid.y - block * S), i = at - block * S * grid.x;
  return uint2(i / height, block * S + i % height);
}

// On a 2048-row chunk each panel owns Columns whole 64-column tiles,
// with 64 row tiles of 32 rows each. Walk down Strip row tiles on each
// column tile before advancing to the next strip in the same panel.
// This permutes only the launch order. No K step or output tile changes.
template <uint Columns, uint Strip>
inline uint2 prefill_int8_panel(uint at) {
  static_assert(GGUF_PREFILL_INT8_ROWS == 32 && 64 % Strip == 0);
  const uint block = at / (64 * Columns), i = at % (64 * Columns);
  return uint2(block * Columns + i / Strip % Columns, i / (Strip * Columns) * Strip + i % Strip);
}

inline uint2 prefill_int8_panel_walk(uint at, uint k) {
  return k == 2048 ? prefill_int8_panel<4, 4>(at) : prefill_int8_panel<2, 16>(at);
}

// grid (GGUF_PREFILL_INT8_WALK, its tiles / GGUF_PREFILL_INT8_WALK rounded up), GGUF_PREFILL_INT8_THREADS threads:
// threadgroup (x, y) takes tile index y GGUF_PREFILL_INT8_WALK + x of the segment's column tiles by the chunk's row
// tiles of GGUF_PREFILL_INT8_ROWS (prefill_int8_walk), and those past the tiles none. A run of 16 threadgroups along
// x is so one column tile's row tiles of a block, whatever the column count; a grid of (column tiles, row tiles)
// kept them together only where the column tiles were a multiple of 16 (M6: 260 column tiles took 29% longer than
// 256 at 2048 rows). aux (buffer 6) is the residual or the gate, the output for the plain epilogue, which reads none.
#define GGUF_PREFILL_INT8_KERNEL(F, f, ep, Ep, Strips, Panel)                                                          \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                               \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                      \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                     \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                         \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                           \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                          \
    constexpr uint strips = Strips;                                                                                    \
    const uint height = GGUF_PREFILL_INT8_ROWS * strips, rows = (p.rows + height - 1) / height;                        \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                            \
    if (at >= p.column_tiles * rows) return;                                                                           \
    uint2 tile = Panel ? prefill_int8_panel_walk(at, p.input_size)                                                     \
                       : prefill_int8_walk(at, uint2(p.column_tiles, rows));                                           \
    if constexpr (strips == 2) {                                                                                       \
      tile.y = tile.y * 2 + simd_group / GGUF_PREFILL_INT8_SIMDGROUPS;                                                 \
      if (tile.y * GGUF_PREFILL_INT8_ROWS >= p.rows) return;                                                           \
    }                                                                                                                  \
    prefill_int8_project<F>(codes, scales, w0, w1, meta, [&](int, ulong o, float v) {                                  \
                               output[o] = gguf_epilogue<Ep>(v, aux, o);                                               \
                             },                                                                                        \
                             {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size},   \
                             tile, lane, strips == 1 ? simd_group : simd_group % GGUF_PREFILL_INT8_SIMDGROUPS);        \
  }
#define GGUF_PREFILL_INT8_FORMAT(F, f)                                                                                 \
  GGUF_PREFILL_INT8_KERNEL(F, f, a, EpNone, 1, false)                                                                  \
  GGUF_PREFILL_INT8_KERNEL(F, f, r, EpResidual, 1, false)                                                              \
  GGUF_PREFILL_INT8_KERNEL(F, f, g, EpUpWithGate, 1, false)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_FORMAT)
GGUF_PREFILL_INT8_KERNEL(GGUF_FMT_AF6G64, af6g64, a_panel, EpNone, 1, true)
GGUF_PREFILL_INT8_KERNEL(GGUF_FMT_AF8G64, af8g64, a_panel, EpNone, 1, true)
// Four SIMD groups cover two 32-row strips of the same weight tile.
// gguf-projection checks these candidates against the production walk.
#define GGUF_INT8_WIDE(F, f)                                                                                           \
  GGUF_PREFILL_INT8_KERNEL(F, f, a_m64, EpNone, 2, false)                                                              \
  GGUF_PREFILL_INT8_KERNEL(F, f, r_m64, EpResidual, 2, false)                                                          \
  GGUF_PREFILL_INT8_KERNEL(F, f, g_m64, EpUpWithGate, 2, false)
GGUF_INT8_WIDE(GGUF_FMT_AF8G64, af8g64)
GGUF_INT8_WIDE(GGUF_FMT_AF8G128, af8g128)
#undef GGUF_INT8_WIDE
#undef GGUF_PREFILL_INT8_FORMAT
#undef GGUF_PREFILL_INT8_KERNEL

// Eight SIMD groups project the 4 streams of one 32-row, 64-channel tile.
// Round each gate to BF16 in the tile, then let each group mix complete
// rows in stream order and quantize them before the tile is discarded.
template <uint F>
kernel void hyper_up_mix_int8(
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]], device const uchar *meta [[buffer(4)]],
    device const bfloat2 *normalized [[buffer(5)]], device bfloat2 *mixed [[buffer(6)]],
    device char *out_codes [[buffer(7)]], device float2 *out_scales [[buffer(8)]],
    constant HyperMixInt8Params &params [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint height = GGUF_PREFILL_INT8_ROWS, width = GGUF_TILE_COLUMNS;
  constexpr uint groups = kStreams * GGUF_PREFILL_INT8_SIMDGROUPS;
  static_assert(width == GGUF_PREFILL_INT8_GROUP && width == 2 * kInt8FragN);
  const auto p = params.mix;
  const uint columns = p.hidden / width, rows = (p.rows + height - 1) / height;
  const uint at = group.y * GGUF_PREFILL_INT8_WALK + group.x;
  if (at >= columns * rows) return;
  const uint2 tile = prefill_int8_walk(at, uint2(columns, rows));
  const uint first = tile.y * height, live = min(height, p.rows - first);
  const uint stream = sg / GGUF_PREFILL_INT8_SIMDGROUPS, column = stream * columns + tile.x;
  // The fragment's even rows start 8 banks apart. The extra pair on odd
  // rows gives those columns the opposite bank parity.
  constexpr uint stride = width + 8;
  threadgroup bfloat2 gates[kStreams][height * stride / 2];
  threadgroup bfloat *gateTile = reinterpret_cast<threadgroup bfloat *>(gates[stream]) +
                                 2 * (prefill_int8_coord(lane).y & 1);
  prefill_int8_project<F>(
      codes + ulong(first) * p.rank, scales + first, w0, w1, meta,
      [&](int, ulong o, float v) { gateTile[o - column * width] = bfloat(v); },
      {p.rank, live, gguf_prefill_storage_rows(p.rows), stride, 0, p.rank},
      uint2(column, 0), lane, sg % GGUF_PREFILL_INT8_SIMDGROUPS);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < live; r += groups) {
    const uint i = r * (stride / 2) + (r & 1) + lane;
    hyper_mix_int8_write(normalized, mixed, out_codes, out_scales, params, first + r, tile.x, lane,
                         [&](uint s, ulong) { return gates[s][i]; });
  }
}
using HyperUpMixInt8 = void(device const char *, device const float2 *, device const uchar *, device const uchar *,
                            device const uchar *, device const bfloat2 *, device bfloat2 *, device char *,
                            device float2 *, constant HyperMixInt8Params &, uint2, ushort, ushort);
template [[host_name("hyper_up_mix_int8_af6g64")]] kernel HyperUpMixInt8 hyper_up_mix_int8<GGUF_FMT_AF6G64>;
template [[host_name("hyper_up_mix_int8_af8g64")]] kernel HyperUpMixInt8 hyper_up_mix_int8<GGUF_FMT_AF8G64>;
