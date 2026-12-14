#pragma once
// Int8-activation tile shared by dense prefill and the MoE expert passes.
// kernels/prefill/gguf_prefill_int8.metal describes its arithmetic and fragment schedules.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// What a tile reads and writes: K inputs a row, `rows` rows of codes from the codes' start (the scales' row stride
// storage_rows), destination rows of out_stride columns from out_offset on, and planes of plane_input_size inputs a
// row.
struct PrefillInt8Shape {
  uint input_size, rows, storage_rows, out_stride, out_offset, plane_input_size;
};

constant constexpr int kInt8FragM = 16, kInt8FragN = 32, kInt8FragK = 16, kInt8RowFrags = 2, kInt8Elements = 16;

// This lane's (column, row) in matmul2d's int8 16x16 fragment layout, the operands' and the destination's, which
// gguf-projection checks on each family. Taking the destination's from get_multidimensional_index instead loads each
// element's scales alone: up to 25% more time (16-core M5 Pro, measured).
inline short2 prefill_int8_coord(ushort lane) {
  const short qid = lane >> 2;
  return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// One byte holds the fifth bits of two steps. Copy its nibbles to bits 0 and 8,
// ignoring the overlap in bits 4..7. Copies shifted by 2 and 17 now put slots
// {0, 4, 1, 5} at bit 2 of each byte and slots {2, 6, 3, 7} at bit 4.
inline uint prefill_int8_fifth(uint b, bool odd) {
  const uint spread = (b | (b << 4)) * 0x00020004u;
  return (odd ? spread : spread << 2) & 0x10101010u;
}

// Spread a 6-bit chunk's high pairs once for both steps. Shifting by 14 puts pairs 1 and 5 at bits 16 and 24,
// with the odd step's pairs four bits above the even step's. Neither step reads the overlap at bits 14 and 15.
inline uint prefill_int8_high2(uint h, bool odd) {
  const uint spread = h | (h << 14);
  return (odd ? spread : spread << 4) & 0x30303030u;
}

// Visit this lane's live output elements in fragment order, including partial row tiles.
template <int RowFrags = kInt8RowFrags, class Store>
inline void prefill_int8_elements(uint row_base, uint col_base, PrefillInt8Shape p, short2 coord, Store store) {
#pragma unroll
  for (int i = 0; i < RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const uint row = row_base + coord.y + i * kInt8FragM + ((e & 7) >> 2) * 8;
      if (row >= p.rows) continue;
      const uint col = col_base + coord.x + (e & 3) + 16 * (e >> 3);
      store(i, e, ulong(row) * p.out_stride + p.out_offset + col);
    }
}

// A dense tile reads its own rows. A routed tile can map each row to a token
// once before the loop over groups of 64, for both codes and scales.
struct PrefillInt8LinearRows {
  int operator()(int row) const { return row; }
};

// A tile of GGUF_PREFILL_INT8_SIMDGROUPS simdgroups, each 32 rows (two 16-row fragments) by 32 columns, at (column
// tile, row tile) `tile`, its sums times `scale` (an expert pass's expert scale, moe_int8.metal) before the epilogue,
// of weights in format F (GGUF_FMT_*, one of QUANT_PREFILL_INT8_FORMATS).
// A final partial expert strip can project its first fragment alone. Keep the tile pitch at 32.
template <uint F, int RowFrags = kInt8RowFrags, class Store, class InputRow = PrefillInt8LinearRows>
inline void prefill_int8_project(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, Store store, PrefillInt8Shape p, uint2 tile, ushort lane,
                              ushort simd_group, float scale = 1.0f, InputRow input_row = InputRow()) {
  using namespace mpp::tensor_ops;
  // The codes' width; an affine format's group of 64 holds one s and z, Q8_0's 32-groups a d each.
  constexpr bool kAffine = quant_affine_format(F);
  constexpr int BITS = kAffine ? int(quant_affine_bits(F)) : 8;
  constexpr int BM = kInt8RowFrags * kInt8FragM, BN = GGUF_TILE_COLUMNS;
  static_assert(BN == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover the column tile");
  static_assert(BM == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  static_assert(RowFrags == 1 || RowFrags == 2);
  constexpr uint T = QUANT_TILE_ROWS;
  const int K = int(p.input_size), M = int(p.rows), groups = K / GGUF_PREFILL_INT8_GROUP;
  constexpr uint kMetaGroups = kQuantFormats[F].meta_groups;
  constexpr uint kGroupShift = kMetaGroups == 4 ? 1 : 0;
  const uint plane_groups32 = p.plane_input_size / 32, plane_units = plane_groups32 / kMetaGroups;
  const int row_base = int(tile.y) * BM, col_base = int(tile.x) * BN + simd_group * kInt8FragN;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float cf[RowFrags][kInt8Elements];
#pragma unroll
  for (int i = 0; i < RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  // The lane's weight column n_lane + 8 (q & 1) + 16 (q >> 1) for right-operand run q, all in one plane tile (a
  // 64-column tile never straddles one), its record record0 of 32-group 0, a 32-group T records further on.
  const uint n_lane = uint(col_base + coord.y);
  const ulong record0 = ulong(n_lane / T) * plane_groups32 * T + n_lane % T;
  // Sub-byte formats load two chunks from each 32-group. Each chunk holds four nibble
  // bytes in plane0 and, in plane1, one byte of fifth bits or two bytes of high bit pairs.
  device const uchar *wl0 = w0 + record0 * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1;
  if constexpr (BITS == 5) wl1 = w1 + record0 * 4 + 2 * (cx & 1);
  if constexpr (BITS == 6) wl1 = w1 + record0 * 8 + 4 * (cx & 1);
  const int h32 = cx >> 1;
  // Meta (s, z as bf16 in one uint) of the lane's destination columns n_run + 16h + j: 4 consecutive records (an
  // affine format's; Q8_0's d are halves).
  const uint n_run = uint(col_base + coord.x);
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const int m_base = row_base + coord.y;
  int m_idx[RowFrags][2];
  // Load one lane's consecutive fragment steps together. Scratch views have
  // the alignment of the original scalar code words.
  using CodeWords __attribute__((aligned(alignof(uint)))) = conditional_t<kAffine, uint4, uint2>;
  constexpr uint group_words = GGUF_PREFILL_INT8_GROUP / sizeof(uint);
  device const uint *row_ptr[RowFrags][2];
#pragma unroll
  for (int i = 0; i < RowFrags; ++i)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      m_idx[i][r] = input_row(min(m_base + i * kInt8FragM + r * 8, M - 1));
      device const uint *row = reinterpret_cast<device const uint *>(codes + ulong(m_idx[i][r]) * K);
      row_ptr[i][r] = row + cx * (kAffine ? 4 : 2);
    }
  // An affine format's fold of group g: its int32 sums times s and the scales of the lane's four rows, plus z times
  // their scales times their codes' sums, with the s, z of the lane's two runs of four columns. The tile multiplies
  // 8-bit codes q as q - 128, so theirs take z + 128 s: s q + z = s (q - 128) + (z + 128 s).
  const auto affine_fold = [&](int g) __attribute__((always_inline)) {
    const uint4 mv0 = *((device const uint4 *)(ml + ulong(g >> kGroupShift) * T));
    const uint4 mv1 = *((device const uint4 *)(ml + ulong(g >> kGroupShift) * T + 16));
    float2 sa[RowFrags][2];
#pragma unroll
    for (int i = 0; i < RowFrags; ++i)
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sa[i][r] = scales[ulong(g) * p.storage_rows + m_idx[i][r]];
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int r = (e & 7) >> 2;
      const uint mt = (e >> 3) ? mv1[e & 3] : mv0[e & 3];
      const float s = float(as_type<bfloat>(ushort(mt & 0xFFFF))), bias = float(as_type<bfloat>(ushort(mt >> 16)));
      const float z = BITS == 8 ? fma(128.0f, s, bias) : bias;
      cf[0][e] = fma(sa[0][r].x * s, float(acc0[e]), fma(z, sa[0][r].y, cf[0][e]));
      if constexpr (RowFrags == 2) cf[1][e] = fma(sa[1][r].x * s, float(acc1[e]), fma(z, sa[1][r].y, cf[1][e]));
    }
  };

  if constexpr (BITS == 8) {
    // Q8_0 folds each 32-group separately, one chunk per lane column x and two steps per chunk.
    // AF8 folds once over 64 inputs. As for sub-byte formats, x owns both chunks of the 16 inputs
    // starting at 16x. All four steps' activation and weight words can each load together.
    using WeightWords __attribute__((aligned(alignof(uint2)))) = conditional_t<kAffine, uint4, uint2>;
    constexpr int halves = kAffine ? 1 : 2, steps = kAffine ? 4 : 2;
    device const uchar *wq = w0 + record0 * 32 + (kAffine ? 16 * (cx & 1) : 8 * cx);
    device const half *mq = (device const half *)(meta) + ulong(n_run / T) * plane_groups32 * T + n_run % T;
    constexpr uint flip = kAffine ? 0x80808080u : 0u;
    for (int g = 0; g < groups; ++g) {
      float sa[RowFrags][2];
      if constexpr (!kAffine) {
#pragma unroll
        for (int i = 0; i < RowFrags; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sa[i][r] = scales[ulong(g) * p.storage_rows + m_idx[i][r]].x;
      }
#pragma unroll
      for (int h = 0; h < halves; ++h) {
        const ulong g32 = ulong(2 * g + (kAffine ? h32 : h)) * T;
        CodeWords av[RowFrags][2];
#pragma unroll
        for (int i = 0; i < RowFrags; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
            av[i][r] = *reinterpret_cast<device const CodeWords *>(row_ptr[i][r] + g * group_words + h * 8);
        WeightWords wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const WeightWords *)(wq + (g32 + q * 8) * 32)) ^ flip;
#pragma unroll
        for (int t = 0; t < steps; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q][t & ~1]), hi = as_type<char4>(wv[q][t | 1]);
            const int base = q * 4;
            ct_b[base + 0] = (t & 1) ? lo.z : lo.x; ct_b[base + 1] = (t & 1) ? hi.z : hi.x;
            ct_b[base + 2] = (t & 1) ? lo.w : lo.y; ct_b[base + 3] = (t & 1) ? hi.w : hi.y;
          }
#pragma unroll
          for (int hf = 0; hf < RowFrags; ++hf) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(av[hf][r][t]);
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) {
              if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
            } else {
              if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        if constexpr (!kAffine) {
          // The 32-group's d of the lane's two runs of four columns.
          const half4 d0 = *((device const half4 *)(mq + g32)), d1 = *((device const half4 *)(mq + g32 + 16));
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2;
            const float d = float((e >> 3) ? d1[e & 3] : d0[e & 3]);
            cf[0][e] = fma(sa[0][r] * d, float(acc0[e]), cf[0][e]);
            if constexpr (RowFrags == 2) cf[1][e] = fma(sa[1][r] * d, float(acc1[e]), cf[1][e]);
          }
        }
      }
      if constexpr (kAffine) affine_fold(g);
    }
  } else {
    for (int g = 0; g < groups; ++g) {
      const ulong g32 = ulong(2 * g + h32) * T;
      uint4 av[RowFrags][2];
#pragma unroll
      for (int i = 0; i < RowFrags; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          av[i][r] = *reinterpret_cast<device const CodeWords *>(row_ptr[i][r] + g * group_words);
      uint2 wv[4];
      uint hb[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int off = (q & 1) * 8 + (q >> 1) * 16;
        wv[q] = *((device const uint2 *)(wl0 + (g32 + off) * 16));
        if constexpr (BITS == 5) hb[q] = *((device const ushort *)(wl1 + (g32 + off) * 4));
        if constexpr (BITS == 6) hb[q] = *((device const uint *)(wl1 + (g32 + off) * 8));
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
          if constexpr (BITS == 5) bits |= prefill_int8_fifth((hb[q] >> (8 * (t >> 1))) & 0xFFu, t & 1);
          if constexpr (BITS == 6) bits |= prefill_int8_high2((hb[q] >> (16 * (t >> 1))) & 0xFFFFu, t & 1);
          const char4 quad = as_type<char4>(bits);
          const int base = (q >> 1) * 8 + (q & 1) * 4;
          ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
        }
#pragma unroll
        for (int hf = 0; hf < RowFrags; ++hf) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 quad = as_type<char4>(av[hf][r][t]);
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) { if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
          else { if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1); }
        }
      }
      affine_fold(g);
    }
  }
  prefill_int8_elements<RowFrags>(row_base, col_base, p, coord, [&](int i, int e, ulong o) {
    store(i * kInt8Elements + e, o, cf[i][e] * scale);
  });
}
