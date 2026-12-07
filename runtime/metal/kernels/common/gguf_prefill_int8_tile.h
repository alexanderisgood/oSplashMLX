#pragma once
// The int8-activation tile for the formats it decodes (QUANT_PREFILL_INT8_FORMATS: MLX affine 4-, 5- and 8-bit weights
// in groups of 64 or 128 and Q8_0), which the dense prefill GEMMs (kernels/prefill/gguf_prefill_int8.metal) and the MoE
// experts' prefill passes (kernels/shared/moe_int8.metal) run: see gguf_prefill_int8.metal for its arithmetic and
// fragment schedules.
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

// Four 5-bit codes: the step's nibbles and the fifth bits of chunk byte `b` at slots {0, 4, 1, 5} (or, shifted by
// two, {2, 6, 3, 7}) moved to bit 4 of each byte.
inline uint prefill_int8_fifth(uint b) {
  return ((b & 1u) | ((b & 0x10u) << 4) | ((b & 2u) << 15) | ((b & 0x20u) << 19)) << 4;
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

// Each SIMD group projects RowFrags consecutive 16-row fragments onto its 32 columns.
// Expert passes apply their expert scale before the epilogue.
template <uint F, int RowFrags = kInt8RowFrags, int Accumulators = 2, class Store>
inline void prefill_int8_project(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, Store store, PrefillInt8Shape p, uint2 tile, ushort lane,
                              ushort simd_group, float scale = 1.0f) {
  using namespace mpp::tensor_ops;
  // The codes' width; an affine format's group of 64 holds one s and z, Q8_0's 32-groups a d each.
  constexpr bool kAffine = quant_affine_format(F);
  constexpr int BITS = kAffine ? int(quant_affine_bits(F)) : 8;
  constexpr int BM = RowFrags * kInt8FragM, BN = GGUF_TILE_COLUMNS;
  static_assert(BN == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover the column tile");
  static_assert((RowFrags == 2 || RowFrags == 4) && (Accumulators == 2 || Accumulators == 4));
  static_assert(RowFrags % Accumulators == 0);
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

  auto acc2 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc3 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(0, acc0);
    fn(1, acc1);
    if constexpr (Accumulators == 4) {
      fn(2, acc2);
      fn(3, acc3);
    }
  };
  float cf[RowFrags][kInt8Elements] = {};
  // The lane's weight column n_lane + 8 (q & 1) + 16 (q >> 1) for right-operand run q, all in one plane tile (a
  // 64-column tile never straddles one), its record record0 of 32-group 0, a 32-group T records further on. MLX
  // affine: plane0 records of 16 bytes, plane1 of 4; the lane reads bytes 8 (x & 1) .. +7 of 32-group 2g + (x >> 1).
  const uint n_lane = uint(col_base + coord.y);
  const ulong record0 = ulong(n_lane / T) * plane_groups32 * T + n_lane % T;
  device const uchar *wl0 = w0 + record0 * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1 + record0 * 4 + 2 * (cx & 1);
  const int h32 = cx >> 1;
  // Meta (s, z as bf16 in one uint) of the lane's destination columns n_run + 16h + j: 4 consecutive records (an
  // affine format's; Q8_0's d are halves).
  const uint n_run = uint(col_base + coord.x);
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const int m_base = row_base + coord.y;
  // An affine format's fold of group g: its int32 sums times s and the scales of the lane's four rows, plus z times
  // their scales times their codes' sums, with the s, z of the lane's two runs of four columns. The tile multiplies
  // 8-bit codes q as q - 128, so theirs take z + 128 s: s q + z = s (q - 128) + (z + 128 s).
  device const uchar *wq = w0 + record0 * 32 + 8 * cx;
  device const half *mq = (device const half *)meta + ulong(n_run / T) * plane_groups32 * T + n_run % T;
  for (int g = 0; g < groups; ++g) {
    // Both row batches reuse these packed weights and column coefficients.
    uint2 packed[BITS == 8 ? 2 : 1][4];
    uint fifth[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint off = (q & 1) * 8 + (q >> 1) * 16;
      if constexpr (BITS == 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const ulong record = ulong(2 * g + h) * T + off;
          packed[h][q] = *reinterpret_cast<device const uint2 *>(wq + record * 32) ^ (kAffine ? 0x80808080u : 0u);
        }
      } else {
        const ulong record = ulong(2 * g + h32) * T + off;
        packed[0][q] = *reinterpret_cast<device const uint2 *>(wl0 + record * 16);
        if constexpr (BITS == 5) fifth[q] = *reinterpret_cast<device const ushort *>(wl1 + record * 4);
      }
    }
    float s_col[8], z_col[8];
    if constexpr (kAffine) {
      device const uint *unit = ml + ulong(g >> kGroupShift) * T;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 meta4 = *reinterpret_cast<device const uint4 *>(unit + 16 * h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = 4 * h + j;
          s_col[c] = float(as_type<bfloat>(ushort(meta4[j])));
          const float bias = float(as_type<bfloat>(ushort(meta4[j] >> 16)));
          z_col[c] = BITS == 8 ? fma(128.0f, s_col[c], bias) : bias;
        }
      }
    }
#pragma unroll
    for (int batch = 0; batch < RowFrags; batch += Accumulators) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          char4 quad;
          if constexpr (BITS == 8) {
            const uint2 pair = packed[t / 2][q];
            const char4 lo = as_type<char4>(pair.x), hi = as_type<char4>(pair.y);
            quad = t & 1 ? char4(lo.z, hi.z, lo.w, hi.w) : char4(lo.x, hi.x, lo.y, hi.y);
          } else {
            uint bits = (packed[0][q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
            if constexpr (BITS == 5) bits |= prefill_int8_fifth(fifth[q] >> (8 * (t >> 1) + 2 * (t & 1)));
            quad = as_type<char4>(bits);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) ct_b[q * 4 + j] = quad[j];
        }
        const int input = BITS == 8 ? 32 * (t >> 1) + cx * 8 + (t & 1) * 4 : cx * 16 + t * 4;
        each([&](int f, thread auto &acc) __attribute__((always_inline)) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int m = min(m_base + (batch + f) * kInt8FragM + r * 8, M - 1);
            const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + input;
            const char4 quad = *reinterpret_cast<device const char4 *>(codes + at);
#pragma unroll
            for (int j = 0; j < 4; ++j) ct_a[r * 4 + j] = quad[j];
          }
          if (t == 0 || (!kAffine && t == 2)) op_set.run(ct_a, ct_b, acc);
          else op.run(ct_a, ct_b, acc);
        });
        if ((kAffine && t != 3) || (!kAffine && !(t & 1))) continue;
        float ds[8];
        if constexpr (!kAffine) {
          device const half *unit = mq + ulong(2 * g + (t >> 1)) * T;
#pragma unroll
          for (int c = 0; c < 8; ++c) ds[c] = float(unit[(c / 4) * 16 + c % 4]);
        }
        each([&](int f, thread auto &acc) __attribute__((always_inline)) {
          const int i = batch + f;
          float2 sa[2];
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sa[r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)];
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2, c = 4 * (e >> 3) + (e & 3);
            if constexpr (kAffine)
              cf[i][e] = fma(sa[r].x * s_col[c], float(acc[e]), fma(z_col[c], sa[r].y, cf[i][e]));
            else
              cf[i][e] = fma(sa[r].x * ds[c], float(acc[e]), cf[i][e]);
          }
        });
      }
    }
  }
  prefill_int8_elements<RowFrags>(row_base, col_base, p, coord, [&](int i, int e, ulong o) {
    store(i * kInt8Elements + e, o, cf[i][e] * scale);
  });
}
