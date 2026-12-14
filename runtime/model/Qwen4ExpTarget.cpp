#include "model/Qwen4ExpTarget.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram};
}

// The QSA indexer's fp32 query and key projections of `rows` rows, one float
// segment each (Qwen4Exp.cpp readIndexer), each on the float tile of its own
// width, in one dispatch when the two take the same tile. Until some
// row must select a subset of its blocks, only the keys feed later work.
// Keep them even on a fully causal step so future sparse rows can use them.
void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows, bool sparse) {
  const auto projection = [&](const ops::Projection &weights, metal::MetalBuffer output) {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                                linear.ggufFloatTile(rows, weights.outputSize, segments.front().formatId)};
  };
  const std::array<ops::FloatProjection, 2> projections{projection(indexer.query, std::move(query)),
                                                        projection(indexer.key, std::move(key))};
  ops::addGgufFloat(graph, std::move(input), std::span(projections).last(sparse ? 2 : 1), rows,
                    ops::FloatOutput::Float32);
}

// A prompt chunk's rows as its layout holds them
// (QwenTargetPrefillBuffers::laneRows): its sequences' `rows` rows, each at
// most the longest's.
ops::LayoutRows promptRows(std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows) {
  uint32_t longest = 0;
  for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
  return {static_cast<uint32_t>(sequences.size()), rows, longest};
}

// Where each attention layer's QSA index sits in the extents of `kv` that
// index tables reach (kv::PageStorage::writeIndexEntries).
std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The draft's capture of a layer's output: the mean of its output streams,
// `rows` rows from row `sourceRow` of `streams`, into capture slot `slot` of
// the captured hidden rows from row `destinationRow`.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

} // namespace

Qwen4ExpTarget::Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                               metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                               uint32_t prefillChunks, const metal::MetalBuffer &shared)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(weights, geometry_, backend, prefillChunks, shared) {
  static_assert(Qwen4ExpLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  const LayerLoop loop = weights.layout.loop();
  if (weights.layers.size() != loop.weightLayers || weights.loop.has_value() != weights.layout.looped())
    throw std::invalid_argument("Qwen4 weights do not match their layout's loop");
  for (uint32_t application = 0; application < loop.applications(); ++application)
    applications_.push_back(&weights.layers[loop.weightLayer(application)]);
  requireLayers(applications_.size(),
                static_cast<size_t>(std::ranges::count_if(applications_, [](const Qwen4ExpLayerWeights *layer) {
                  return std::holds_alternative<QwenAttentionWeights>(layer->mixer);
                })));
  requireSharedAttention();
  requireDraftRows(false, false);
}

QwenTargetScratchBytes Qwen4ExpTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<uint32_t> Qwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  // The inputs of the chunks' rows are written once, for their first layer.
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    step.singleChunk = steps.size() == 1;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      // A decode step's inputs are its lanes' (prepareVerifyLane,
      // addVerifyInput): the QSA blocks a lane's rows may complete from its
      // position.
      step.scratch = steps_.verifyScratch(decodeStorageRows(geometry_.lanes));
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane)
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
    } else {
      step.scratch = steps_.prefillScratch(index);
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .residual = step.scratch.zeros,
                .output = step.buffers.hidden[step.decode ? 1 : 0],
                .scratch = step.buffers.moe};
    // Each prefill chunk's hidden[1] holds the paired mixer output
    // through replay, then the compact codes and scales through its
    // expert passes. The final mix writes it after the last expert.
    // The FFN mix can use the layer workspace while it writes its INT8
    // table. As with a group, the mix has finished reading hidden[1]
    // before writing that table. Decode uses the staged expert passes.
    if (!step.decode && (steps.size() > 1 || steps_.borrowsTransient()) && step.moe->configuration().int8Passes) {
      const auto hidden = step.buffers.hidden[1];
      // The BF16 FFN mix and the compact table are simultaneous outputs.
      // Keep the table in Hidden1 and put the BF16 rows over the retired
      // branch. The router, any prediction and both expert ranges finish
      // before the combine writes the next branch into Hidden0.
      if (step.buffers.normalized.sameView(hidden)) {
        if (hidden.sameView(step.ffn.output))
          throw std::logic_error("Qwen4 INT8 prefill needs two hidden buffers");
        step.ffn.input = step.ffn.output;
      }
      const auto codes = gguf_prefill_int8_table_bytes(geometry_.hiddenSize, step.rows);
      const auto scales = gguf_prefill_int8_scale_bytes(geometry_.hiddenSize, step.rows);
      step.ffn.scratch.inputCodes = backend_.view(hidden, 0, codes);
      step.ffn.scratch.inputScales = backend_.view(hidden, codes, scales);
    }
    // A prompt's embedding in hidden[0] dies at addInit. A verify uses
    // hidden[1] for its branch and writes its final mix to d->finalHidden.
    // Each pass starts with the preceding updates already in the streams.
    step.scratch.branch = {};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  if (begins && !chunks.front().decode) steps_.readAhead(chunks);
  // Each next-mix capture, including a possible penultimate layer id,
  // precedes the final QSA and KV stores. Keep the last chunk's complete
  // routing so a staged expert keeps its original column or matrix tile.
  const bool lastOnly = layers.lastChunkOutputOnly && layers.end == geometry_.layers && steps.size() > 1 &&
                        weights_.layout.family == kQwen4_35BLayout.family && !weights_.layout.looped() &&
                        geometry_.layers == kQwen4_35BLayout.layers && !geometry_.kvLayout.windowTokens &&
                        geometry_.draftReadsNextMix && !geometry_.captureSlot(layers.end - 1) &&
                        attends(layers.end - 1) && !spilled.active() && !steps.front().aneFfn &&
                        std::ranges::all_of(steps, [&](const PrefillStep &step) {
                          return !step.decode && step.sequences.size() == 1 &&
                                 step.sequences.front().lane == steps.back().sequences.front().lane;
                        });
  auto outputs = addPrefillLayers(std::span(steps), *this, layers, lastOnly);
  if (layers.end < geometry_.layers)
    for (const auto &step : steps)
      if (const auto &branch = step.scratch.branch)
        ops::HyperConnection::addCombine(graph, step.scratch.streams, branch, step.scratch.weights,
                                         hyperShape(geometry_), step.rows);
  return outputs;
}

namespace {

ops::PreparedInput addHyperMix(auto &step, const metal::MetalBackend &backend, const ops::Linear &linear,
                               ops::HyperShape hs, const Qwen4HyperWeights &hyper, metal::MetalBuffer output,
                               bool combines, ops::LinearInput outputLayout, const ops::LinearScratch &mixScratch,
                               uint32_t scaleRows = 0, ops::HyperMixPair pair = {}) {
  auto &graph = step.graph;
  const Qwen4Scratch &h = step.scratch;
  const auto &scratch = step.buffers.linearScratch;
  const uint32_t rows = step.outputRows();
  // The down projection's plan runs the low step as its epilogue where its
  // tile takes it and the up projection reads the low rows plain: the low
  // step of its own took 1.0 us a mix at 16 rows on a 16-core M5 Pro, its
  // dispatch. Else it runs apart, into the up projection's table where that
  // reads one.
  // A compact final mix keeps the full chunk's tile and activation format.
  const auto downPlan = linear.plan(hyper.down, rows, ops::LinearEpilogue::None, nullptr, step.rows);
  const auto upPlan = linear.plan(hyper.up, rows, ops::LinearEpilogue::None, nullptr, step.rows);
  const ops::PreparedInput normalized = ops::HyperConnection::addNorm(
      graph, h.streams, hyper.norm, hyper.inject, h.normalized, h.weights, hs, rows,
      combines ? h.branch : metal::MetalBuffer{}, scratch, downPlan.preparedLayout(), std::move(pair));
  const bool lowInDown =
      upPlan.preparedLayout() == ops::LinearInput::Plain && ops::Linear::takesHyperLow(downPlan, hyper.down);
  linear.add(graph, {.input = h.normalized, .output = h.low, .scratch = scratch, .prepared = normalized}, hyper.down,
             lowInDown ? linear.plan(hyper.down, rows, ops::LinearEpilogue::HyperLow, nullptr, step.rows) : downPlan);
  // The fused up tile reads the low table while writing the next input
  // table. The unused gate buffer holds both planes of the low table.
  if (!step.decode && outputLayout == ops::LinearInput::PrefillInt8 &&
      upPlan.preparedLayout() == ops::LinearInput::PrefillInt8) {
    const auto size = upPlan.scratchSize();
    if (size.input + size.sums <= h.gate.sizeBytes()) {
      // All layers of this chunk use the same gate allocation. Reuse its
      // two views as long as the projection's table layout is unchanged.
      auto &lowTable = step.lowTable;
      if (!lowTable.input || lowTable.input.sizeBytes() != size.input || lowTable.sums.sizeBytes() != size.sums)
        lowTable = {backend.view(h.gate, 0, size.input), backend.view(h.gate, size.input, size.sums), {}, {}};
      if (ops::HyperConnection::addPrefillUpMix(graph, h.low, hyper.up, upPlan, h.normalized, output, hs,
                                                lowTable, mixScratch, scaleRows))
        return {std::move(output), outputLayout};
    }
  }
  ops::PreparedInput prepared =
      lowInDown ? ops::PreparedInput{}
                : ops::HyperConnection::addLow(graph, h.low, hs, rows, scratch, upPlan.preparedLayout());
  if (step.decode && outputLayout == ops::LinearInput::Plain &&
      ops::HyperConnection::addUpMix(graph, h.low, hyper.up, upPlan, h.normalized, output, hs))
    return {};
  linear.add(graph, {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
             hyper.up, upPlan);
  return ops::HyperConnection::addMix(graph, h.normalized, h.gate, std::move(output), hs, rows, mixScratch,
                                      outputLayout, scaleRows);
}

} // namespace

ops::PreparedInput Qwen4ExpTarget::addMix(PrefillStep &step, const Qwen4HyperWeights &hyper,
                                          metal::MetalBuffer output, bool combines,
                                          const ops::Projection *next) const {
  const auto &linear = this->linear(step);
  const auto layout = next ? linear.plan(*next, step.rows).preparedLayout() : ops::LinearInput::Plain;
  return addHyperMix(step, backend_, linear, hyperShape(geometry_), hyper, std::move(output), combines, layout,
                     step.buffers.linearScratch);
}

void Qwen4ExpTarget::addPrefillBegin(PrefillStep &step) const {
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
}

bool Qwen4ExpTarget::attends(uint32_t index) const {
  return std::holds_alternative<QwenAttentionWeights>(applications_[index]->mixer);
}

bool Qwen4ExpTarget::defersCombine(const PrefillStep &, uint32_t index) const {
  const bool next = index + 1 < applications_.size();
  const bool readsStreams = next && (applications_[index + 1]->ple || loops(index + 1));
  return !readsStreams && (geometry_.draftReadsNextMix || !geometry_.captureSlot(index));
}

bool Qwen4ExpTarget::canCompactLastRow(const PrefillStep &step, uint32_t index,
                                       const QwenAttentionWeights &mixer) const {
  if (index + 1 != geometry_.layers || !geometry_.draftReadsNextMix || geometry_.captureSlot(index) ||
      weights_.layout.family != kQwen4_35BLayout.family || weights_.layout.looped() ||
      !step.singleChunk || step.spilled.active() || step.sequences.size() != 1)
    return false;
  // The full model first runs INT8 experts at 192 rows (six routes per
  // expert). Keep that lower bound for pruned checkpoints too.
  constexpr uint32_t minimumRows = 192;
  const auto &sequence = step.sequences.front();
  if (step.rows < minimumRows || sequence.rowBegin || sequence.rows != step.rows ||
      sequence.chunk.chunk_tokens != step.rows)
    return false;
  // Float segments choose their own tile by row count. The compact path
  // must use the same arithmetic as the full chunk on every projection.
  const auto int8 = [&](const ops::Projection &p) {
    return !p.rotation && p.destination == ops::FloatOutput::BFloat16 &&
           linear(step).plan(p, step.rows).preparedLayout() == ops::LinearInput::PrefillInt8 &&
           std::ranges::none_of(p.blocks().segments, &ops::QuantizedSegment::isFloat);
  };
  const auto &ffn = applications_[index]->ffnHyper;
  return int8(mixer.outputProjection) && int8(ffn.down) && int8(ffn.up) &&
         int8(weights_.finalHyper.down) && int8(weights_.finalHyper.up);
}

void Qwen4ExpTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const auto f32Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<float>(buffer, begin, count, width);
  };
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<uint16_t>(buffer, begin, count, width);
  };
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  addLoop(step, index);
  if (layer.ple) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
    const ops::Linear &linear = this->linear(step);
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    linear.addProjection(step.graph, h.pleRows, ple.key, h.gate, rows, b.linearScratch);
    // The gate consumes the value before the first mix of this layer
    // writes the normalized target rows.
    linear.addProjection(step.graph, h.pleRows, ple.value, b.normalized, rows, b.linearScratch);
    ops::NgramEmbedding::addGate(step.graph, h.gate, b.normalized, h.streams, ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    // Every sequence's rows after its history in one dispatch, by the step's
    // layout: a prompt sequence's in order, writing its history after them
    // (and a state captured inside the command the history after its row),
    // a decode lane's each along its path of the lane's tree, whose commit
    // writes the history after the path it accepts.
    std::vector<metal::MetalBuffer> historyIn, historyOut;
    ops::LayoutRows layoutRows;
    metal::MetalBuffer tree;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      historyIn.push_back(sequence.auxiliaryIn);
      if (!step.decode) historyOut.push_back(sequence.auxiliaryOut);
    }
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      layoutRows = {d->step.lanes, d->step.rows, d->step.laneCap};
      tree = d->tree;
    } else {
      layoutRows = promptRows(step.sequences, rows);
    }
    ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), historyIn,
                                        historyOut, ple.convolution, f32Rows(h.pleGated, 0, rows, ps.width()),
                                        f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, layoutRows, tree);
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }
  // The paired FFN norm reads the old branch in hidden[0] and the
  // mixer output in hidden[1]. It uses the linear scratch for its own
  // table. Only the following up/mix writes the MoE table to hidden[1]
  // in a group, and only addRouting overwrites the mixer weights.
  // A plan with fewer routes than streams takes the two ordinary norms.
  step.ffn.inputQuantized = step.moe->configuration().int8Passes;
  const auto &plans = linear(step);
  const uint64_t mixerWeightBytes = uint64_t{rows} * geometry_.hyperConnections * sizeof(float);
  const bool pair = !step.decode && h.branch && step.ffn.inputQuantized &&
                    step.moe->workspace().routingWeightsBytes >= mixerWeightBytes &&
                    layer.mixerHyper.inject && layer.ffnHyper.inject &&
                    plans.plan(layer.mixerHyper.down, rows).preparedLayout() == ops::LinearInput::PrefillInt8 &&
                    plans.plan(layer.ffnHyper.down, rows).preparedLayout() == ops::LinearInput::PrefillInt8;
  const auto mixerOutput = pair ? b.hidden[1] : step.ffn.output;
  auto mixerWeights = pair ? step.ffn.scratch.routingWeights : metal::MetalBuffer{};
  std::visit(
      [&](const auto &mixer) {
        const auto layout = plans.plan(mixer.inputProjection, rows).preparedLayout();
        const ops::PreparedInput input = addHyperMix(step, backend_, plans, hyperShape(geometry_), layer.mixerHyper,
                                                     b.normalized, static_cast<bool>(h.branch), layout,
                                                     b.linearScratch, 0, {mixerWeights, {}});
        if (!pair) step.scratch.branch = step.ffn.output;
        // A family whose drafts read the next layer's mix (draftReadsNextMix)
        // captures the previous layer's id from the rows this mix wrote,
        // which its plain and table layouts both write.
        if (geometry_.draftReadsNextMix && index) addDraftCapture(step, index - 1, b.normalized);
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>)
          addPrefillMixer(step, mixer, input, {mixerOutput, {}});
        else {
          // QSA, the QKV projection and KV stores still see step.rows.
          if (pair && canCompactLastRow(step, index, mixer)) step.readRows.push_back(rows - 1);
          addPrefillMixer(step, mixer, input, {mixerOutput, {}},
                          step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer));
        }
      },
      layer.mixer);
  if (step.stateOnly) return;
  if (!step.readRows.empty()) {
    // The mixer output is compact at row zero. Replay still needs the last
    // original stream, previous branch and both sets of injection weights.
    const uint32_t last = step.readRows.front();
    step.scratch.streams = f32Rows(h.streams, last, 1, geometry_.streamWidth());
    step.scratch.weights = f32Rows(h.weights, last, 1, geometry_.hyperConnections);
    step.scratch.branch = u16Rows(h.branch, last, 1, geometry_.hiddenSize);
    mixerWeights = f32Rows(mixerWeights, last, 1, geometry_.hyperConnections);
    // The router may read 16 BF16 rows. The preceding full mixer or
    // pending full branch initialized them, and only row zero routes.
    step.moe = ops::MoE::plan(step.moe->shape(), step.outputRows(), step.moe->configuration());
  }
  if (step.ffn.inputQuantized) {
    const ops::LinearScratch table{step.ffn.scratch.inputCodes, step.ffn.scratch.inputScales, {}, {}};
    addHyperMix(step, backend_, plans, hyperShape(geometry_), layer.ffnHyper, step.ffn.input, true,
                ops::LinearInput::PrefillInt8, table, step.outputRows(),
                {mixerWeights, pair ? mixerOutput : metal::MetalBuffer{}});
    if (pair) step.scratch.branch = step.ffn.output;
  } else {
    addMix(step, layer.ffnHyper, b.normalized, true);
  }
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe);
}

bool Qwen4ExpTarget::loops(uint32_t index) const {
  if (!weights_.loop) return false;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index);
  const auto &mixers = weights_.loop->mixers;
  return loop.isLoopLayer(layer) &&
         (layer == loop.first ||
          (loop.pass(index) && std::ranges::find(mixers, layer, &Qwen4LoopMixer::layer) != mixers.end()));
}

void Qwen4ExpTarget::addLoop(PrefillStep &step, uint32_t index) const {
  if (!loops(index)) return;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index), pass = loop.pass(index), rows = step.rows;
  const Qwen4Scratch &h = step.scratch;
  const Qwen4LoopWeights &adapter = *weights_.loop;
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t width = geometry_.streamWidth();
  // The fp32 streams copied bit for bit, two bf16 words a value.
  if (pass == 0) {
    if (layer == loop.first)
      ops::RowCopy::add(step.graph, h.streams, {0, 2 * width, 0}, h.loopAnchor, {0, 2 * width, 0}, rows, 2 * width);
    return;
  }
  const Qwen4LoopPass &gates = adapter.passes[pass - 1];
  if (layer == loop.first) {
    // The entry's projection input: the exit's norm, then the anchor's.
    ops::HyperConnection::addNorm(step.graph, h.streams, adapter.exitNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, 0}, rows, width);
    ops::HyperConnection::addNorm(step.graph, h.loopAnchor, adapter.anchorNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, width}, rows, width);
    addLoopProjection(step, h.loopInput, adapter.entryDown, adapter.entryUp);
    ops::HyperConnection::addLoopEntry(step.graph,
                                       {h.streams, h.loopExit, h.loopAnchor, h.loopDelta, adapter.exitNorm,
                                        gates.entry.first, gates.entry.second},
                                       hs, rows);
  }
  const auto mixer = std::ranges::find(adapter.mixers, layer, &Qwen4LoopMixer::layer);
  if (mixer == adapter.mixers.end()) return;
  const Qwen4LoopGates &mixerGates = gates.mixers[static_cast<size_t>(mixer - adapter.mixers.begin())];
  ops::HyperConnection::addNorm(step.graph, h.loopExit, mixer->norm, {}, h.normalized, {}, hs, rows);
  addLoopProjection(step, h.normalized, mixer->down, mixer->up);
  ops::HyperConnection::addLoopMixer(step.graph, h.streams, h.loopDelta, mixerGates.first, mixerGates.second, hs,
                                     rows);
}

void Qwen4ExpTarget::addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                                       const ops::Projection &up) const {
  const ops::Linear &linear = this->linear(step);
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    return projection.blocks().segments.front();
  };
  ops::addGgufFloat(step.graph, std::move(input), segment(down), step.scratch.low, step.rows, down.outputSize, 0,
                    ops::FloatOutput::BFloat16, linear.ggufFloatTile(step.rows, down.outputSize, segment(down).formatId));
  ops::addGgufFloat(step.graph, step.scratch.low, segment(up), step.scratch.loopDelta, step.rows, up.outputSize, 0,
                    ops::FloatOutput::Float32, linear.ggufFloatTile(step.rows, up.outputSize, segment(up).formatId));
}

const ops::BlockMoeWeights *Qwen4ExpTarget::moe(uint32_t index) const { return &applications_[index]->ffn; }

void Qwen4ExpTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  ops::MoE::addRouted(step.graph, step.ffn, applications_[index]->ffn, *step.moe);
  if (!defersCombine(step, index)) {
    ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), step.rows);
    step.scratch.branch = {};
  }
  // The draft reads a decode step's every row of the layers it captures: the
  // mean of their streams, unless it reads the next layer's mix
  // (addPrefillLayer).
  if (geometry_.draftReadsNextMix) return;
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addStreamCapture(step.graph, geometry_, slot, rowsOf<float>(h.streams, source, rows, geometry_.streamWidth()),
                     step.buffers.captured, destination, rows);
  });
}

// A decode step's head reads every row of the final mix, which takes the
// table the head's plan reads where it runs in one pass (addHead).
metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {
  const bool combines = static_cast<bool>(step.scratch.branch);
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Projection *head = step.rows <= ops::kMaximumDecodeTileRows ? &vocabularyProjection() : nullptr;
    const auto prepared = addMix(step, weights_.finalHyper, d->finalHidden, combines, head);
    if (!d->deferHead)
      addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, prepared);
    return d->finalHidden;
  }
  // Scoring, constrained prompts and initial sampling all use the
  // original last-row offset, even after a compact final layer.
  auto destination = step.buffers.hidden[1];
  if (!step.readRows.empty())
    destination = rowsOf<uint16_t>(destination, step.readRows.front(), 1, geometry_.hiddenSize);
  addMix(step, weights_.finalHyper, destination, combines);
  return step.buffers.hidden[1];
}

// The indexer projects every sequence's rows in one dispatch, by the chunk's
// layout; then each sequence's QSA is a dispatch of one: it pools the blocks
// its rows complete and keeps the keys of the block they leave open, and
// those of any state captured inside them; a sequence whose rows attend
// sparsely then selects their blocks, its lists after those of the sequences
// before it.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  // A sequence's rows are the whole of the views of them each dispatch takes.
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[layer],
                                topBlocks,
                                h.maskWords,
                                h.scoreStride};
  };
  const bool sparse =
      !step.stateOnly && std::ranges::any_of(step.sequences, [&](const QwenTargetPrefillSequence &sequence) {
        return ops::BlockIndexer::sparse(sequence.chunk.committed_tokens, sequence.rows, topBlocks);
      });
  addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows, sparse);
  ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth),
                                rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth), b.laneRows,
                                promptRows(step.sequences, step.rows), sparse);
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  uint32_t lists = 0;
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const metal::MetalBuffer keys = u16Rows(h.qsaKeys, sequence, keyWidth);
    const metal::MetalBuffer pending = steps_.qsaPending(sequence.auxiliaryIn, layer);
    ops::IndexerSequence rows = qsaRows(sequence);
    ops::BlockIndexer::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, keys, pending},
                               indexer.keyNorm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(),
                               rows);
    ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(sequence.auxiliaryOut, layer),
                                  rows.firstPosition, sequence.rows);
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
      ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(capture.auxiliary, layer),
                                    rows.firstPosition, capture.row);
    if (!sparse || !ops::BlockIndexer::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
    const auto batch = h.prefillScores(ops::BlockIndexer::completeBlocks(rows.firstPosition, sequence.rows));
    rows.scoreStride = batch.stride;
    ops::BlockIndexer::addSelect(step.graph, u16Rows(h.qsaQueries, sequence, queryWidth), h.qsaScores, batch.rows,
                                 rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
    blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
    lists += step.attention->sequences()[index].tiles();
  }
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {b.laneRows, step.rows},
                                       {h.qsaLists, h.qsaListCounts, h.listStride, 0});
  return blocks;
}

void Qwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                       metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void Qwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                      metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.prefillScratch(0), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void Qwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) {
  steps_.prepareVerifyLane(lane, position, request);
}

void Qwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

// Every lane's QSA in one dispatch of each kernel, over its rows as the
// step lays them out on the device: a row that completes a block keeps the
// block, pooled from its path, as its block key, and a lane's rows select
// from the blocks complete before its anchor and their paths' block keys.
// Once a lane's rows attend sparsely, every lane's attends through its
// list: a lane's rows that keep every block select them all.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> indexTables;
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    indexTables[lane] = step.sequences[lane].indexTable;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows, sparse);
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {std::span(indexTables).first(lanes), step.indexOffsets[layer]},
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  // The layer's keys and block keys, which the commit reads after the last
  // layer, and each lane's pending keys before the step.
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
  for (uint32_t lane = 0; lane < lanes; ++lane) pending[lane] = steps_.qsaPending(step.sequences[lane].auxiliaryIn, layer);
  ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs), queries, keys,
                                b.laneRows, {lanes, step.rows, laneCap}, sparse);
  ops::BlockIndexer::addTreePool(step.graph,
                                 {step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                                  step.laneBlocks.laneRecords, keys, std::span(pending).first(lanes)},
                                 blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                 geometry_.ropeScaling.attentionFactor(), tree);
  if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree);
  // A lane's tiles at the lane cap take their lists after the lanes before
  // it, as a prompt chunk's sequences' do, a tile past its rows an empty one.
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].tiles();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                  metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Qwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                    const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  // Every lane's PLE history after its accepted path in one dispatch, from
  // the convolution inputs its verify wrote of its rows, by the step's
  // layout.
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                 std::span(buffers.auxiliaryIn).first(lanes),
                                 std::span(buffers.auxiliaryOut).first(lanes), buffers.retainedRows, shape,
                                 buffers.laneRows, rows);
  // Each lane's blocks its accepted path completes into the index, and its
  // QSA pending keys after the path.
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> in, out;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    in[lane] = steps_.qsaPending(buffers.auxiliaryIn[lane], 0, layers);
    out[lane] = steps_.qsaPending(buffers.auxiliaryOut[lane], 0, layers);
  }
  const auto positions = steps_.verifyPositions(lanes);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       std::span(in).first(lanes), std::span(out).first(lanes),
                                       std::span(buffers.indexTables).first(lanes), buffers.indexLayerBytes});
}

void Qwen4ExpTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                  const ops::StepRows &step) const {
  QwenTarget::addStateFold(graph, buffers, rows, step);
  // The lane's PLE history and pending keys of every attention layer after
  // its path's first `rows` rows, from the convolution inputs and raw keys
  // its verify wrote of its block, as addStateCommit's dispatches write them
  // where the lane retained exactly those rows.
  const ops::NgramShape shape = ngramShape(geometry_);
  const Qwen4Scratch scratch = steps_.verifyScratch(step.rows);
  ops::NgramEmbedding::addFold(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, step.rows, shape.width()),
                               buffers.auxiliaryIn, buffers.foldAuxiliary, buffers.retainedRows, shape,
                               buffers.laneRows, step.rows, rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const std::array<uint32_t, 1> anchor{buffers.position};
  const std::array<metal::MetalBuffer, 1> in{steps_.qsaPending(buffers.auxiliaryIn, 0, layers)},
      out{steps_.qsaPending(buffers.foldAuxiliary, 0, layers)};
  ops::BlockIndexer::addFold(graph,
                             {.keys = scratch.qsaKeys,
                              .blockKeys = scratch.qsaBlockKeys,
                              .layers = layers,
                              .layerRows = scratch.keyLayerRows,
                              .paths = buffers.retainedRows,
                              .laneRows = buffers.laneRows,
                              .anchors = anchor,
                              .pendingIn = in,
                              .pendingOut = out},
                             rows);
}

void Qwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  // A decode step's stage, whose beside dispatches end here
  // (Qwen4Steps::addVerifyInput).
  graph.joinHost();
  // At most `count` distinct rows, each slot below it: the gather of the
  // table's rows with the staging as a table of `count` rows, so a row's
  // values are computed exactly as from the table.
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights) {
  const auto hyper = [&](const Qwen4HyperWeights &mix) {
    geometry.include(mix.down);
    geometry.include(mix.up);
  };
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    hyper(layer.mixerHyper);
    hyper(layer.ffnHyper);
    if (layer.indexer) {
      geometry.include(layer.indexer->query);
      geometry.include(layer.indexer->key);
    }
    if (layer.ple) {
      geometry.include(layer.ple->key);
      geometry.include(layer.ple->value);
    }
  }
  hyper(weights.finalHyper);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks, const metal::MetalBuffer &shared) {
  return std::make_unique<Qwen4ExpTarget>(weights, geometry, backend, operators, prefillChunks, shared);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  // Each chunk finishes its mixes and QSA selection before the next
  // chunk starts. The load and expert passes read only carried inputs,
  // including the INT8 table in hidden[1], and finish before the next mix.
  // A partial group uses the same arena as a full one.
  const bool share = (prefillChunks == 1 || prefillChunks == kPrefillGroupChunks) && !layout.looped() &&
                     layout.family == kQwen4_35BLayout.family;
  return Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, layout.looped(), share);
}

// A stage takes a prefill chunk's table rows, pleHeads() for each of its
// rows (Qwen4Steps::preparePrefill), and the read-ahead of the next prefill
// command, a group's chunks at most (Qwen4Steps::readAhead), may have them
// queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout) {
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
