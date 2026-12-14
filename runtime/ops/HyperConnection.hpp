#pragma once

// Hyper-connections (kernels/shared/hyper_connection.metal): a residual of
// several parallel fp32 streams per row, which a mix (norm, low, mix) joins
// into a block's input in place of a norm, and to which the block's output
// is added back, scaled by each stream's injection weight (combine, or the
// next mix's norm).
// The Qwen4 architecture's target (model/Qwen4ExpTarget.cpp) composes them
// with the mixes' projections, which run through ops::Linear.

#include "metal/CommandGraph.hpp"
#include "metal/abi/HyperConnection.h"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <cstdint>
#include <string>

namespace splash::ops {

// `streams` streams of `hidden` values per row, and a mix's low rank.
struct HyperShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t rank = 0;
  [[nodiscard]] constexpr uint32_t width() const noexcept { return hidden * streams; }
};

// The mix norm kernel addNorm runs for `hidden` values per stream: the
// quarters kernel (an injecting mix of decode's few rows) or the loaded one,
// of the pair that first combines a block's output into the streams or the
// other.
[[nodiscard]] std::string hyperNormKernel(bool quarters, uint32_t hidden, bool combines = false);

// A looped Qwen4's entry into a pass after the first
// (kernels/shared/loop_adapter.metal): `streams` the pass before's exit,
// which it keeps in `exits` for the pass's mixers, and then the entry; the
// streams that entered the loop's first pass; the projection of the exit's
// and the anchor's norms (fp32 rows of the streams' width); the exit's norm
// weights; and the pass's state and mix gates (fp32 [streams][hidden]).
struct HyperLoopEntry final {
  metal::MetalBuffer streams, exits, anchor, delta;
  NormWeights exitNorm;
  metal::MetalBuffer stateGate, mixGate;
};

// Two INT8 norms in one layer can share a single stream write. The mixer
// norm saves its weights here, leaving the input streams, branch and weights
// intact. The FFN norm takes both fields and applies the two updates in order.
struct HyperMixPair final {
  metal::MetalBuffer mixerWeights;
  metal::MetalBuffer mixerOutput;
};

struct HyperConnection final {
  // streams[r] = rows of fp32 [streams][hidden], each a copy of embedding[r].
  static void addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                      HyperShape shape, uint32_t rows);
  // The normalized streams (bf16) and, with inject, the injection weights
  // (fp32 [rows][streams]), of a shape its kernels are compiled for
  // (hyper_connection_norm_compiled). With `branch`, the streams first take
  // the block output `branch` by the injection weights `weights` holds, as
  // addCombine adds it, in the same dispatch. A register-tile projection
  // reading the output prepares its own table. PrefillInt8 emits codes and scales for down.
  static PreparedInput addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                      metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                      HyperShape shape, uint32_t rows, metal::MetalBuffer branch = {},
                      LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain, HyperMixPair pair = {});
  // silu(low / streams) in place (plus codes and scales with PrefillInt8), or into
  // Table16 alone: a mix's low step, where its down
  // projection does not apply it (LinearEpilogue::HyperLow).
  static PreparedInput addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape, uint32_t rows,
                              LinearScratch scratch = {}, LinearInput layout = LinearInput::Plain);
  // The block's input: the mean of the normalized streams gated by sigmoid of
  // the mix's up projection.
  static PreparedInput addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized, metal::MetalBuffer gate,
                              metal::MetalBuffer mixed, HyperShape shape, uint32_t rows, LinearScratch scratch = {},
                              LinearInput layout = LinearInput::Plain, uint32_t scaleRows = 0);
  // Encode an unsplit af6g64 or af8g64 up projection and plain four-stream mix together if supported.
  static bool addUpMix(metal::CommandGraph &graph, metal::MetalBuffer low, const Projection &up,
                       const LinearPlan &plan, metal::MetalBuffer normalized, metal::MetalBuffer mixed, HyperShape shape);
  // For an INT8 prefill up projection and mix, prepare low in lowTable,
  // then write the mixed BF16 rows and their INT8 table in one dispatch.
  // lowTable and mixTable must be disjoint for the duration of the dispatch.
  static bool addPrefillUpMix(metal::CommandGraph &graph, metal::MetalBuffer low, const Projection &up,
                              const LinearPlan &plan, metal::MetalBuffer normalized, metal::MetalBuffer mixed,
                              HyperShape shape, const LinearScratch &lowTable, const LinearScratch &mixTable,
                              uint32_t scaleRows = 0);
  // Every stream plus the block's output scaled by the stream's injection
  // weight.
  static void addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                         metal::MetalBuffer weights, HyperShape shape, uint32_t rows);
  // The mean of each of `rows` rows' streams, as bf16 into `destination` at
  // `to`: Qwen3.8-Flash-Next's capture of a layer's output for its DFlash2
  // draft.
  static void addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer destination,
                            RowRegion to, HyperShape shape, uint32_t rows);
  // A looped Qwen4's entry (HyperLoopEntry), and a mixer of the streams:
  // kappa streams + gamma delta, delta scaled to each stream's RMS, kappa and
  // gamma fp32 [streams][hidden]; of a shape the norm's kernels are compiled for.
  static void addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape, uint32_t rows);
  static void addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                           metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape, uint32_t rows);
};

} // namespace splash::ops
