#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "TestModel.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/Qwen4Steps.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/RuntimeArenas.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// The devices stream 13.5 GB/s a core, the plain read the backend measures on the 12-core M6 (161.9 GB/s), which
// the matrix tile's split law reads (KernelCalibration::memoryBytesPerSecond).
constexpr uint64_t kBytesPerSecondPerCore = 13'500'000'000;

using namespace splash;

using splash::test::rejects;
using splash::test::require;

// A family's layout check: its architecture's own where it has one, else the
// Qwen hybrid's.
template <class Layout> void requireLayout(const Layout &layout) { model::requireQwenLayout(layout); }
void requireLayout(const model::Inkling2LoopLayout &layout) { model::requireInkling2Layout(layout); }

template <class Weights>
model::DFlashDraftLayout draftOf() {
  if constexpr (std::is_same_v<Weights, model::Qwen3_6MoeWeights>)
    return test::qwen3_6MoeDraft();
  else if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>)
    return test::flashNextDraft();
  else if constexpr (std::is_same_v<Weights, model::FlintWeights>)
    return test::flintDraft();
  else if constexpr (std::is_same_v<Weights, model::Inkling2LoopWeights>)
    return test::inkling2Draft();
  else
    return test::qwen3_8Draft();
}

// A target of Weights' architecture at the sizes of `family`, its first
// family's by default, its projections in `format`, paired with `draft`.
template <class Weights>
model::LoadedModel loadedModel(const decltype(Weights::layout) &family = {},
                               const model::DFlashDraftLayout &draft = draftOf<Weights>(),
                               uint32_t format = GGUF_FMT_Q4K) {
  model::LoadedModel result;
  Weights target;
  target.layout = family;
  const auto projection = [format](uint32_t n, uint32_t k) {
    return ops::Projection(n, k, ops::BlockWeights{{ops::QuantizedSegment::planes(format, n, k, {}, {}, {})}});
  };
  const auto &layout = target.layout;
  target.logitsProjection = projection(layout.vocabularySize, layout.hiddenSize);
  if constexpr (std::is_same_v<Weights, model::Inkling2LoopWeights>) {
    const auto floatProjection = [](uint32_t n, uint32_t k) {
      return ops::Projection(n, k, ops::BlockWeights{{ops::QuantizedSegment::floats(n, k, {})}});
    };
    const uint32_t taps =
        (layout.convolutionTapsWidth() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    target.layers.resize(layout.weightLayers);
    for (uint32_t i = 0; i < layout.weightLayers; ++i) {
      auto &layer = target.layers[i];
      layer.mixer.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
      layer.mixer.key = projection(layout.kvWidth(), layout.hiddenSize);
      layer.mixer.value = projection(layout.kvWidth(), layout.hiddenSize);
      layer.mixer.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
      if (layout.slides(i)) {
        layer.inputs = model::Inkling2LoopSlidingInputs{};
      } else {
        layer.inputs = model::Inkling2LoopFullInputs{.keyTaps = floatProjection(taps, layout.hiddenSize),
                                                     .valueTaps = floatProjection(taps, layout.hiddenSize)};
      }
      if (layout.schedule().isLoopLayer(i)) {
        model::Inkling2LoopMessageWeights messages;
        for (auto &gate : messages.gates) {
          gate.down = floatProjection(layout.loopGateRank, 2 * layout.hiddenSize);
          gate.forget = floatProjection(layout.hiddenSize, layout.loopGateRank);
          gate.gain = floatProjection(layout.hiddenSize, layout.loopGateRank);
        }
        layer.messages = std::move(messages);
      }
    }
  } else {
    // Qwen3.8-Flash-Next's hyper-connection mixes, QSA indexers and PLE layer.
    const auto hyper = [&] {
      return model::Qwen4HyperWeights{.norm = {}, .down = projection(layout.hyperRank, layout.streamWidth()),
                                      .up = projection(layout.streamWidth(), layout.hyperRank), .inject = {}};
    };
    target.layers.resize(layout.layers);
    for (uint32_t i = 0; i < layout.layers; ++i) {
      auto &layer = target.layers[i];
      if (layout.isFullAttentionLayer(i)) {
        model::QwenAttentionWeights attention;
        attention.inputProjection = projection(layout.packedFullWidth, layout.hiddenSize);
        attention.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
        layer.mixer = std::move(attention);
      } else {
        model::QwenGdnWeights gdn;
        gdn.inputProjection = projection(layout.packedGdnWidth, layout.hiddenSize);
        gdn.outputProjection = projection(layout.hiddenSize, layout.attentionWidth);
        layer.mixer = std::move(gdn);
      }
      if constexpr (std::is_same_v<Weights, model::Qwen3_8Weights>) {
        layer.gateProjection = projection(layout.intermediateSize, layout.hiddenSize);
        layer.upProjection = layer.gateProjection;
        layer.downProjection = projection(layout.hiddenSize, layout.intermediateSize);
      }
      if constexpr (std::is_same_v<Weights, model::FlintWeights>) {
        if (i < layout.leadingDenseLayers) {
          layer.ffn = model::FlintDenseFfnWeights{
              .gate = projection(layout.intermediateSize, layout.hiddenSize),
              .up = projection(layout.intermediateSize, layout.hiddenSize),
              .down = projection(layout.hiddenSize, layout.intermediateSize)};
        } else {
          layer.ffn = ops::BlockMoeWeights{};
        }
      }
      if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>) {
        layer.mixerHyper = hyper();
        layer.ffnHyper = hyper();
        if (layout.isFullAttentionLayer(i))
          layer.indexer = model::Qwen4IndexerWeights{
              .query = projection(layout.indexerHeads * layout.indexerHeadDimension, layout.hiddenSize),
              .key = projection(layout.indexerHeadDimension, layout.hiddenSize), .queryNorm = {}, .keyNorm = {}};
        if (i == layout.pleLayer)
          layer.ple = model::Qwen4PleWeights{.key = projection(layout.hiddenSize, layout.pleWidth()),
                                             .value = projection(layout.hiddenSize, layout.pleWidth()),
                                             .keyNorm = {}, .queryNorm = {}, .convolutionNorm = {},
                                             .convolution = {}};
      }
    }
    if constexpr (std::is_same_v<Weights, model::Qwen4ExpWeights>)
      target.finalHyper = hyper();
  }
  ops::VisionLayout vision;
  vision.outputHiddenSize = target.layout.hiddenSize;
  result.descriptor = model::makeModelDescriptor(
      "operator workspace test", target.layout, draft, vision,
      model::TargetSource::Safetensors, model::VisionSource::Safetensors);
  result.target = std::move(target);
  result.draft.layout = draft;
  return result;
}

// A layer's gate and up projections run as one gate/up plan, so their shapes
// must match, though not their formats: a pair with an F16 tensor, which the
// Apple9 register tile does not take, stages on Apple9 and runs the matrix
// tile on Apple10 and Apple11, as every pair does there. The vocabulary head reserves
// workspace only in decode, and the arenas hold a gate/up layer's decode and
// short-prefill plans and a mixed pair's decode plans at the rows they store.
void checkGateUpLayers() {
  auto dense = loadedModel<model::Qwen3_8Weights>();
  auto &target = std::get<model::Qwen3_8Weights>(dense.target);
  const ops::Projection up = target.layers.front().upProjection;
  target.layers.front().upProjection = ops::Projection(
      up.outputSize, up.inputSize + 256,
      ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_Q4K, up.outputSize, up.inputSize + 256, {}, {}, {})}});
  rejects([&] { static_cast<void>(model::qwenTargetGeometry(target, dense.draft.layout.targetLayerIds())); },
          "fused gate/up projections must have matching shapes", "mismatched fused gate/up shapes reached execution");
  target.layers.front().upProjection = up;
  // The last layer's gate in F16 and its up in Q8_0.
  const auto planes = [&](uint32_t format) {
    return ops::Projection(
        up.outputSize, up.inputSize,
        ops::BlockWeights{{ops::QuantizedSegment::planes(format, up.outputSize, up.inputSize, {}, {}, {})}});
  };
  auto &mixed = target.layers.back();
  mixed.gateProjection = planes(GGUF_FMT_F16);
  mixed.upProjection = planes(GGUF_FMT_Q80);
  for (uint32_t family : {9U, 10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 16;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    for (const uint32_t runtimeLanes : {model::ExecutionLimits::defaultLanes, model::kLaneCount}) {
      const auto geometry = model::RuntimeGeometry::from(dense, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                         model::StreamedParts::loaded(dense), runtimeLanes);
      const auto head = target.logitsProjection.shape();
      const auto containsHead = [&](const auto &shapes) {
        return std::find(shapes.begin(), shapes.end(), head) != shapes.end();
      };
      require(!containsHead(geometry.target.prefillProjections) &&
                  containsHead(geometry.target.decodeProjections),
              "vocabulary head must reserve workspace only in decode");
      const auto scratch = model::DecodeArena::linearScratchSize(geometry, plans);
      for (uint32_t lanes = 1; lanes <= runtimeLanes; ++lanes) {
        // A step's rows, a verify block a lane: a gate/up pair on the decode
        // tiles, past them the up-with-gate pass after the gate's
        // (Linear::addSwiGlu), each the plan it runs.
        const uint32_t rows = model::ExecutionLimits::stepRows(lanes);
        const auto plan = plans.decodeLinear().plan({{up.outputSize, up.inputSize}, rows,
            rows <= ops::kMaximumDecodeTileRows ? ops::LinearEpilogue::GateUp : ops::LinearEpilogue::UpWithGate}, up);
        const uint64_t gate = plan.gateScratchBytes();
        const auto required = plan.scratchSize();
        require(scratch.input >= required.input && scratch.sums >= required.sums &&
                    scratch.partials >= required.partials && scratch.counters >= required.counters,
                "the decode arena is below a gate/up layer's scratch");
        require(model::DecodeArena::gateScratchBytes(geometry, plans) >= gate, "the gate/up workspace is too small");
        // The F16 and Q8_0 pair stages on Apple9 and runs the matrix tile on
        // Apple10 and Apple11, at rows the storage of the target's projections
        // over a step's rows holds (ops::Linear::storageRows).
        if (rows > ops::kMaximumDecodeTileRows) continue;
        const auto pair = plans.decodeLinear().plan(mixed.upProjection, rows,
                                                    ops::LinearEpilogue::GateUp, &mixed.gateProjection);
        const auto paired = pair.scratchSize();
        uint32_t storage = 0;
        for (const auto &shape : geometry.target.decodeProjections)
          storage = std::max(storage, plans.decodeLinear().storageRows(rows, shape));
        require(pair.configuration().tile ==
                        (family == 9 ? ops::LinearTile::GgufStaged : ops::LinearTile::GgufMatrix) &&
                    pair.storageRows() <= storage,
                "a gate/up pair with an F16 gate did not run its device's tile within the decode storage");
        require(scratch.input >= paired.input && scratch.sums >= paired.sums && scratch.partials >= paired.partials &&
                    scratch.counters >= paired.counters &&
                    model::DecodeArena::gateScratchBytes(geometry, plans) >= pair.gateScratchBytes(),
                "the arenas are below a gate/up pair in two formats");
      }
      const auto sizes = model::prefillTensorBytes(geometry, plans);
      for (uint32_t rows : {1U, 8U, 17U, 32U, 33U, 48U, 64U}) {
        const auto required = plans.linear().plan({{up.outputSize, up.inputSize}, rows,
            ops::LinearEpilogue::None}, up).scratchSize();
        require(sizes[uint32_t(model::PrefillTensor::LinearPartials)] >= required.partials &&
                    sizes[uint32_t(model::PrefillTensor::LinearCounters)] >= required.counters,
                "the short-prefill split scratch is too small");
      }
    }
  }
}

// A decode arena's gate scratch holds its draft's gate/up pair, af4g64 planes
// (DraftCheckpoint) of 8 rows a lane, on the tile their format takes, at every
// lane count of every runtime: a MoE target adds no bound of its own, and one
// lane's pair stores 16 rows where it runs two passes on the 16-row tile.
void checkDraftGateScratch(const model::LoadedModel &loaded) {
  const auto &d = loaded.draft.layout;
  const ops::Projection up(d.intermediateSize, d.hiddenSize,
                           ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, d.intermediateSize,
                                                                            d.hiddenSize, {}, {}, {})}});
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {8U, 10U, 12U, 14U, 16U, 18U, 20U, 30U, 32U, 40U, 60U, 80U}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      for (uint32_t runtimeLanes = 1; runtimeLanes <= model::kLaneCount; ++runtimeLanes) {
        const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts,
                                                           runtimeLanes);
        const uint64_t held = model::DecodeArena::gateScratchBytes(geometry, plans);
        for (uint32_t lanes = 1; lanes <= runtimeLanes; ++lanes)
          require(held >= plans.draftLinear()
                              .plan(up, lanes * model::kDraftRows, ops::LinearEpilogue::GateUp, &up)
                              .gateScratchBytes(),
                  "the decode arena's gate scratch is below its draft's pair of " + std::to_string(lanes) +
                      " lanes on Apple" + std::to_string(family) + " of " + std::to_string(cores) + " cores");
      }
    }
}

// The prefill arena holds the int8 prefill tile's codes and scales of a full
// chunk of the target's widest projection the tile takes, wherever the family
// runs it with int8 activations on, and none for the draft, which prefills on
// the bf16 tiles, beside the tables of its plans of up to 32 rows on the
// decode tiles (Apple9's register tile): a GGUF target holds those tables
// alone, and Qwen3.8-27B MLX 4-bit its down projection's codes (17408 inputs),
// not its draft's context projection's (25600).
void checkPrefillInt8Scratch() {
  for (uint32_t family : {9U, 10U, 11U})
    for (const ops::Int8Activations setting : {ops::Int8Activations::On, ops::Int8Activations::Off}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = 20;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, setting);
      // The arena's codes and scales for `loaded`, and the tables of its plans
      // on the decode tiles.
      const auto int8Scratch = [&](const model::LoadedModel &loaded) {
        const auto sizes = model::prefillTensorBytes(
            model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32), plans);
        return std::pair{sizes[uint32_t(model::PrefillTensor::LinearTable)],
                         sizes[uint32_t(model::PrefillTensor::LinearSums)]};
      };
      const auto tables = [&](const model::LoadedModel &loaded) {
        const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
        ops::LinearScratchSize bound;
        for (const auto &shape : geometry.target.prefillProjections)
          bound.include(plans.linear().scratchSize(shape, ops::kMaximumDecodeTileRows));
        const auto &draft = geometry.draft;
        for (const ops::ProjectionShape shape : {ops::ProjectionShape{draft.hiddenSize, draft.targetHiddenSize()},
                                                 {draft.contextKvSize(), draft.hiddenSize}})
          bound.include(plans.draftLinear().scratchSize(shape, ops::kMaximumDecodeTileRows));
        return std::pair{bound.input, bound.sums};
      };
      for (const model::LoadedModel &gguf :
           {loadedModel<model::Qwen3_8Weights>(), loadedModel<model::Qwen3_6MoeWeights>()})
        require(int8Scratch(gguf) == tables(gguf), "the prefill arena of a GGUF target holds int8 prefill scratch");
      const uint32_t down = model::Qwen3_8Layout{}.intermediateSize;
      const model::LoadedModel mlx = loadedModel<model::Qwen3_8Weights>({}, test::qwen3_8Draft(), GGUF_FMT_AF4G64);
      const auto [table, sums] = int8Scratch(mlx);
      const auto [decodeTable, decodeSums] = tables(mlx);
      const bool int8 = family >= 10 && setting == ops::Int8Activations::On;
      require(table == std::max<uint64_t>(decodeTable, int8 ? gguf_prefill_int8_table_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0) &&
                  sums == std::max<uint64_t>(decodeSums, int8 ? gguf_prefill_int8_scale_bytes(down, SPLASH_PREFILL_TOKEN_BUDGET) : 0),
              "the prefill arena of an MLX target holds other int8 prefill scratch than its down projection's");
    }
}

// Without --activations, Inkling-2 and non-affine Qwen4-35B-A3B checkpoints
// use bf16. All others use auto. On a GPU with int8-activation paths (Apple10,
// Apple11) Inkling-2's plans by default run an af4g64 projection's 2048-row chunk on the bf16 prefill tile and score
// no INT8 queries after 32K tokens, --activations auto gives it both as it gives every family, and a Qwen
// target's default takes both as it did.
void checkFamilyActivations() {
  uint32_t families = 0;
  model::forEachFamily([&](const auto &layout) {
    model::ModelDescriptor descriptor;
    descriptor.target = layout;
    const bool bf16 = std::is_same_v<std::decay_t<decltype(layout)>, model::Inkling2LoopLayout> ||
                      std::string_view(layout.family) == std::string_view(model::kQwen4_35BLayout.family);
    require(descriptor.activations() == (bf16 ? ops::Int8Activations::Off : ops::Int8Activations::On),
            std::string(layout.family) + " has another default of --activations than its family's");
    descriptor.mlxAffine = true;
    const bool inkling = std::is_same_v<std::decay_t<decltype(layout)>, model::Inkling2LoopLayout>;
    require(descriptor.activations() == (inkling ? ops::Int8Activations::Off : ops::Int8Activations::On),
            std::string(layout.family) + " has the wrong affine MLX activation default");
    ++families;
  });
  require(families == std::tuple_size_v<decltype(model::kFamilies)>, "a family's activations were not read");
  model::ModelDescriptor inkling, qwen;
  inkling.target = model::Inkling2LoopLayout{};
  qwen.target = model::Qwen3_8Layout{};
  const ops::Projection af4(5120, 17408,
                            ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, 5120, 17408, {}, {}, {})}});
  const kv::Layout layout{1, 2, 256};
  const std::array sequence{ops::PagedAttention::chunkParams(32768, 64, 64, (32768 + 64 + 31) / 32)};
  for (uint32_t family : {9U, 10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    // Whether the plans of a start that gave `given`, or nothing, take the int8 paths.
    const auto int8Paths = [&](std::optional<ops::Int8Activations> given, const model::ModelDescriptor &model) {
      const ops::ExecutionPlans plans(device, given.value_or(model.activations()));
      const bool tile = plans.linear().plan(af4, 2048, ops::LinearEpilogue::Residual).configuration().tile ==
                        ops::LinearTile::GgufPrefillInt8;
      const bool queries = plans.attention(sequence, 16, layout, plans.sequenceAttentionWorkspace(16, layout))
                               .splitPipeline()
                               .find("q8q") != std::string::npos;
      require(tile == queries && tile == (plans.linear().int8Activations() != ops::Int8Activations::Off && family >= 10),
              "the int8 prefill tile and INT8 queries do not follow the plans' activations");
      return tile;
    };
    const bool int8 = family >= 10;
    require(!int8Paths({}, inkling) && int8Paths(ops::Int8Activations::On, inkling) == int8 &&
                int8Paths(ops::Int8Activations::OnStreamed, inkling) == int8 &&
                !int8Paths(ops::Int8Activations::Off, inkling),
            "Inkling-2 took int8 activations by default, or --activations auto did not give it them");
    require(int8Paths({}, qwen) == int8 && int8Paths(ops::Int8Activations::On, qwen) == int8 &&
                !int8Paths(ops::Int8Activations::Off, qwen),
            "a Qwen target's default left the int8 activations it took, or bf16 did not turn them off");
  }
}

// A decode arena, of four lanes or eight, serves every lane count up to its
// own, and a staged plan's partials grow with its rows. It must hold every lane's plan of every target
// projection and the draft's context projections, over a lane's most rows,
// and of the draft's own and of its head over its subset of the vocabulary
// (DFlashDraft), over its block's, at the measured core counts and an M3
// Ultra's 80: there the register tile splits K for the subset head's 2,322
// column tiles and not for the whole head's 3,880, whose plan takes no
// partials.
void checkLaneScratch(const model::LoadedModel &loaded) {
  for (const uint32_t runtimeLanes : {model::ExecutionLimits::defaultLanes, model::kLaneCount}) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded), runtimeLanes);
  const auto &d = geometry.draft;
  const auto &target = geometry.target;
  // Each matrix with the rows a lane gives it.
  std::vector<std::pair<ops::LinearMatrix, uint32_t>> matrices{
      {{d.dynamicSize, d.hiddenSize}, model::kDraftRows},       {{d.qkvSize, d.hiddenSize}, model::kDraftRows},
      {{d.hiddenSize, d.attentionSize}, model::kDraftRows},     {{d.intermediateSize, d.hiddenSize}, model::kDraftRows},
      {{d.hiddenSize, d.intermediateSize}, model::kDraftRows},  {{d.selectorRank, d.hiddenSize}, model::kDraftRows},
      {{d.contextKvSize(), d.hiddenSize}, model::kDecodeRows}, {{d.hiddenSize, d.targetHiddenSize()}, model::kDecodeRows},
      {{target.draftVocabulary.columns(target.vocabularySize), target.hiddenSize}, model::kDraftRows}};
  for (const auto &p : target.decodeProjections)
    matrices.push_back({{p.outputSize, p.inputSize}, model::kDecodeRows});
  for (uint32_t family : {9U, 10U, 11U})
    for (uint32_t cores : {12U, 20U, 40U, 80U}) {
      DeviceCapabilities device;
      device.appleGpuFamily = family;
      device.gpuCoreCount = cores;
      device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
      const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
      const auto scratch = model::DecodeArena::linearScratchSize(geometry, plans);
      for (const auto &[matrix, laneRows] : matrices)
        for (uint32_t lanes = 1; lanes <= runtimeLanes; ++lanes)
          for (auto epilogue : {ops::LinearEpilogue::None, ops::LinearEpilogue::Residual,
                                ops::LinearEpilogue::GateUp}) {
            const uint32_t rows = std::min(lanes * laneRows, geometry.target.stepRows());
            if (epilogue == ops::LinearEpilogue::GateUp && rows > ops::kMaximumDecodeTileRows) continue;
            const auto need = plans.decodeLinear().plan({matrix, rows, epilogue}).scratchSize();
            require(scratch.input >= need.input && scratch.sums >= need.sums && scratch.partials >= need.partials &&
                        scratch.counters >= need.counters,
                    "decode arena scratch below a lane's plan");
          }
    }
  }
}

// A decode step of any rows its lanes may give it, up to 128 at eight lanes,
// finds its MoE plan's workspace in the decode arena: past 32 rows the 35B's
// and the 122B's plans take 32-row expert tiles, whose 274 tiles at 64 rows a
// bound of four lanes of 8 rows did not hold.
void checkDecodeStepMoe(const model::LoadedModel &loaded) {
  for (const auto &[lanes, stepRows] : {std::pair{4U, 64U}, {8U, 128U}})
  for (uint32_t family : {9U, 10U, 11U}) {
    const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                       model::StreamedParts::loaded(loaded), lanes);
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 20;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    const model::TargetRows step = model::decodeTargetRows(geometry, plans);
    require(step.rows == stepRows, "the decode arena does not hold a step's rows");
    for (uint32_t rows = 1; rows <= step.rows; ++rows) {
      const ops::MoeWorkspace need =
          plans.moe(geometry.target.moeBlockShape(), geometry.target.moeRouterFormat, rows, ops::StepKind::Decode).workspace();
      for (const auto field : ops::kMoeWorkspaceFields)
        require(step.moe.*field >= need.*field,
                "the decode arena does not hold the MoE plan of a step of " + std::to_string(rows) + " rows");
    }
  }
}

// A decode step holds a verify block a lane (ExecutionLimits::stepRows), 64 rows
// at four lanes; past one decode tile's 64 its projections run the staged
// tile's two row groups, which store 96 rows at five and six lanes and 128 at
// seven and eight, so the decode arena's row tensors and its target tensors
// hold the storage of every plan over the step's rows on a decode step's
// plans: the target's projections, the vocabulary head and the draft's context
// projections, on every device family.
void checkDecodeStepRows(const model::LoadedModel &loaded) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  for (uint32_t family : {9U, 10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 20;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    for (uint32_t lanes = 1; lanes <= model::kLaneCount; ++lanes) {
      const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts,
                                                         lanes);
      const uint32_t rows = model::ExecutionLimits::stepRows(lanes);
      const uint32_t held = model::decodeTargetRows(geometry, plans).rows;
      require(held == model::decodeTensorLanes(model::DecodeTensor::CapturedTargetHidden, lanes, lanes) *
                          model::kDecodeRows &&
                  (lanes > 4 || held == rows),
              "a decode step of " + std::to_string(lanes) + " lanes holds other rows than its verify blocks'");
      uint32_t storage = 0;
      for (const auto &p : geometry.target.decodeProjections)
        storage = std::max(storage, plans.decodeLinear().storageRows(rows, p));
      const auto &d = geometry.draft;
      for (const ops::ProjectionShape p : {ops::ProjectionShape{d.hiddenSize, d.targetHiddenSize()},
                                           ops::ProjectionShape{d.contextKvSize(), d.hiddenSize}})
        storage = std::max(storage, plans.draftDecodeLinear().storageRows(rows, p));
      require(storage <= held, "the decode arena does not hold the storage of a step of " + std::to_string(lanes) +
                                   " lanes' plans on Apple" + std::to_string(family));
    }
  }
}

// A MoE plan runs its experts' int8 passes only where the block's experts
// take them (MoeShape::int8Experts), int8 activations are on, the device's
// dense prefill runs the int8 tile and the chunk has more rows than the
// decode tiles' 64. The kernel-selection golden pins the plan lines of each
// device, format set and row count with them on; this checks what it does
// not hold: auto's streamed experts take no int8 passes, and `--activations bf16`
// keeps a chunk the passes would take on its staged experts' exact
// activations, with no int8 scratch.
void checkMoeInt8Passes(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  // Experts in the int8 tile's formats take the passes as the start keeps
  // them resident and not as it streams them, whether the geometry comes
  // from the files or from the model as it loaded: both go through
  // RuntimeGeometry::from with the start's streamed parts.
  for (const bool streamed : {false, true}) {
    model::QwenTargetGeometry target = geometry.target;
    target.moeInt8Experts = true;
    const auto planned = model::RuntimeGeometry::from(loaded.descriptor, loaded.draft.layout, target,
                                                      kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                      {.experts = streamed});
    require(planned.target.moeShape().int8Experts == !streamed,
            streamed ? "a start that streams its experts plans their int8 passes"
                     : "a start that keeps its experts resident plans no int8 passes");
  }
  for (uint32_t family : {10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 20;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::Off), int8(device, ops::Int8Activations::On);
    ops::MoeShape shape = geometry.target.moeBlockShape();
    shape.int8Experts = true;
    // The final row can retain its chunk's router while selecting experts
    // and storing the compact activation table for only one row.
    const auto tail = ops::MoE::plan(shape, 1, {.expertTile = ops::MoeExpertTile::M32,
                                               .ggufRouterTile = ops::FloatTile::NeuralAccelerator,
                                               .int8Passes = true});
    const auto &workspace = tail.workspace();
    require(tail.rows() == 1 && tail.inputRows() == 16 &&
                workspace.groupedInputBytes == 16ull * shape.routerWidth() * sizeof(float) &&
                workspace.selectedExpertsBytes == shape.routesPerToken() * sizeof(uint32_t) &&
                workspace.routingWeightsBytes == shape.routesPerToken() * sizeof(float) &&
                workspace.inputCodesBytes == gguf_prefill_int8_table_bytes(shape.hiddenSize, 1) &&
                workspace.inputScalesBytes == gguf_prefill_int8_scale_bytes(shape.hiddenSize, 1),
            "one-row MoE tail changed the router or live row extents");
    // Every chunk the passes take with int8 activations on, the largest
    // among them.
    uint32_t taken = 0;
    for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
      if (!int8.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill).configuration().int8Passes) continue;
      ++taken;
      const ops::MoePlan plan = plans.moe(shape, geometry.target.moeRouterFormat, rows, ops::StepKind::Prefill);
      require(!plan.configuration().int8Passes && plan.workspace().inputCodesBytes == 0 &&
                  plan.workspace().inputScalesBytes == 0,
              "a MoE plan of Apple" + std::to_string(family) + " with bf16 activations of " +
                  std::to_string(rows) + " rows runs int8 passes");
    }
    require(taken && int8.moe(shape, geometry.target.moeRouterFormat, SPLASH_PREFILL_TOKEN_BUDGET, ops::StepKind::Prefill)
                         .configuration()
                         .int8Passes,
            "no chunk of Apple" + std::to_string(family) + " takes the int8 passes with int8 activations on");
  }
}

// Qwen3.6 and Qwen4 35B both route 8 of 256 experts. Give each block
// eligible format metadata, as a header-only startup plan would.
template <class Weights> void setAffineExpertFormats(Weights &weights) {
  for (auto &layer : weights.layers) {
    layer.ffn.gate.routed.formatId = GGUF_FMT_AF4G64;
    layer.ffn.up.routed.formatId = GGUF_FMT_AF5G64;
    layer.ffn.down.routed.formatId = GGUF_FMT_AF6G64;
    for (auto *projection : {&layer.ffn.gate, &layer.ffn.up, &layer.ffn.down})
      projection->shared.formatId = GGUF_FMT_AF8G128;
  }
}

template <class Weights> void checkStreamedInt8Experts(model::LoadedModel loaded) {
  using Mode = ops::Int8Activations;
  auto &weights = std::get<Weights>(loaded.target);
  setAffineExpertFormats(weights);
  constexpr model::StreamedParts parts{.experts = true};
  constexpr auto kvFormat = kv::Format::Int8;
  constexpr auto states = ops::GdnStateFormat::Float32;
  const auto target = model::qwenTargetGeometry(weights, loaded.draft.layout.targetLayerIds());
  require(target.moeInt8Experts, "the mixed affine fixture lost its resident INT8 path");
  const auto geometry = [&](Mode mode) {
    return model::RuntimeGeometry::from(loaded, kvFormat, loaded.descriptor.stateLayout.target, parts, 4, mode);
  };
  const auto streamed = geometry(Mode::OnStreamed);
  const auto staged = geometry(Mode::On);
  require(streamed.streamedExperts && streamed.prefillChunks == model::kPrefillGroupChunks &&
              streamed.target.moeShape().int8Experts && !staged.target.moeShape().int8Experts &&
              !geometry(Mode::Off).target.moeShape().int8Experts,
          "streamed activation opt-in changed residency or the legacy policies");
  for (uint32_t family : {9u, 10u, 11u}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 16;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans optIn(device, Mode::OnStreamed), automatic(device, Mode::On);
    const auto router = target.moeRouterFormat;
    for (uint32_t rows : {1u, 64u, 65u, 191u, 192u, 193u, 2048u}) {
      const auto actual = optIn.moe(streamed.target.moeShape(), router, rows, ops::StepKind::Prefill);
      const auto resident = automatic.moe(target.moeShape(), router, rows, ops::StepKind::Prefill);
      const auto legacy = automatic.moe(staged.target.moeShape(), router, rows, ops::StepKind::Prefill);
      require(actual.configuration() == resident.configuration() && actual.workspace() == resident.workspace() &&
                  actual.configuration().int8Passes == (family >= 10 && rows >= 192) &&
                  !legacy.configuration().int8Passes && !legacy.workspace().inputCodesBytes,
              "a streamed plan differs from resident INT8 or changed auto");
    }
    const auto decode = optIn.moe(streamed.target.moeShape(), router, 64, ops::StepKind::Decode);
    require(decode.configuration() ==
                automatic.moe(staged.target.moeShape(), router, 64, ops::StepKind::Decode).configuration() &&
                !decode.configuration().int8Passes,
            "streamed INT8 prefill changed decode");
    if (family != 10) continue;
    const auto files = model::plannedRuntimeMemory(loaded.descriptor, target, optIn, kvFormat, states, parts, 4);
    const auto asLoaded = model::plannedRuntimeMemory(loaded, optIn, kvFormat, states, parts, 4);
    const auto size = model::plannedPrefillBytes(streamed, optIn);
    const auto rows = model::prefillTargetRows(streamed, optIn);
    const auto layout = model::targetArenaLayout(streamed.target, rows);
    const auto hidden = static_cast<uint32_t>(model::TargetTensor::Hidden1);
    require(files.sharedPrefillPlannedAllocatedBytes == size && asLoaded.sharedPrefillPlannedAllocatedBytes == size &&
                files.sharedDecodePlannedAllocatedBytes == asLoaded.sharedDecodePlannedAllocatedBytes &&
                rows.moe.inputCodesBytes && rows.moe.inputScalesBytes &&
                layout.sizes[hidden] / rows.chunks >= rows.moe.inputCodesBytes + rows.moe.inputScalesBytes &&
                layout.offsets[hidden] + layout.sizes[hidden] <= layout.transientBegin,
            "the header, loaded and execution arenas disagree or overlap a carried INT8 table");
  }
  weights.layers.back().ffn.down.routed.formatId = GGUF_FMT_Q80;
  require(!geometry(Mode::OnStreamed).target.moeInt8Experts, "an unsupported routed projection took INT8");
  weights.layers.back().ffn.down.routed.formatId = GGUF_FMT_AF6G64;
  weights.layers.front().ffn.gate.shared.formatId = GGUF_FMT_Q80;
  require(!geometry(Mode::OnStreamed).target.moeInt8Experts, "a non-affine shared projection took INT8");
}

// The decode arena's plan counts each buffer it allocates in whole host
// pages, as Metal allocates them and the memory ledger charges them: one
// request's KV capacity rests on it, and a plan of the scratch fields' sum
// left Qwen3.8-Flash-Next's context a KV extent more than a request could
// use (RuntimeArenas.cpp, decodeArenaBytes).
void checkDecodeArenaPages(const model::LoadedModel &loaded) {
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  for (uint32_t family : {9U, 10U, 11U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = 20;
    device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
    const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
    const ops::LinearScratchSize linear = model::DecodeArena::linearScratchSize(geometry, plans);
    uint64_t pages = model::decodeArenaBaseBytes(geometry, plans);
    for (const uint64_t scratch : {model::DecodeArena::gateScratchBytes(geometry, plans), linear.input, linear.sums,
                                   linear.partials, linear.counters, linear.rotated})
      pages += alignUp(scratch);
    require(model::decodeArenaBytes(geometry, plans) == pages,
            "the decode arena's plan does not count each of its buffers in whole host pages");
  }
}

// An execution plan and its prefill arena must keep the same scan even
// if a caller changes the environment while loading the model.
void checkGdnPlan() {
  using ops::GdnScan;
  constexpr const char *key = "OSPLASH_GDN_WY";
  const auto geometry = model::RuntimeGeometry::from(loadedModel<model::Qwen3_8Weights>(), kv::Format::Int8,
                                                     ops::GdnStateFormat::Float32);
  for (uint32_t family : {9U, 10U, 11U, 12U}) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    for (const auto &[setting, scan] : std::array{std::pair{"serial", GdnScan::Sequential},
                                                  std::pair{"compact", GdnScan::ChunkedWYCompact},
                                                  std::pair{"compact64", GdnScan::ChunkedWYCompactR64},
                                                  std::pair{"fp32", GdnScan::ChunkedWY}}) {
      require(setenv(key, setting, 1) == 0, "could not select a GDN scan");
      const ops::ExecutionPlans plans(device, ops::Int8Activations::Off);
      const auto expected = family < 10 ? GdnScan::Sequential : scan;
      require(setenv(key, expected == GdnScan::Sequential ? "fp32" : "serial", 1) == 0,
              "could not change the GDN scan");
      const auto shape = model::prefillTargetRows(geometry, plans);
      uint64_t largest = 0;
      for (uint32_t rows = 1; rows <= shape.rows; ++rows)
        largest = std::max(largest, ops::GDN::prefillScratchBytes(geometry.target.gdnShape(), rows, expected));
      require(plans.gdnPrefillScan() == expected && shape.gdnWyBytes == largest,
              "GDN scan or arena changed after planning on Apple" + std::to_string(family));
    }
  }
  // Remaining tests pin the default configuration in this process.
  require(unsetenv(key) == 0, "could not select the default GDN scan");
}

// A runtime's arenas hold its lanes: eight lanes' more than the default's
// four, each lane's tensors, its GDN tape and its logits most, and a step's
// rows to a verify block a lane (ExecutionLimits::stepRows); a runtime of more
// lanes than a step holds is refused.
//
// A default runtime's arenas are pinned to the byte: `decode`, Apple9's and
// Apple10's (Apple11 plans as Apple10), includes the standalone decode
// arena's transient region. At four lanes its attention phase holds its
// logits and fits in prefill, so a runtime subtracts that region. The
// prefill totals are Apple9's, Apple10's and Apple11's on 20 cores.
// A dense target's prefill arena holds its two half
// chunks' group cell, one GDN layer's state (3.26 MB on Qwen3.8-27B). The
// 20-core Apple10 (an M5 Pro) runs a MoE target's chunks whose routes average
// 64 an expert on 64-row expert tiles (the 35B's 2048 rows), whose scratch
// holds 32 grouped rows more past the routes than the 32-row tiles' (160 KiB).
void checkArenasHoldTheirLanes(const char *name, const model::LoadedModel &loaded, std::array<uint64_t, 2> decode,
                               std::array<uint64_t, 3> prefill) {
  const model::StreamedParts parts = model::StreamedParts::loaded(loaded);
  const auto four = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  const auto eight = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, 8);
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  require(four.target.lanes == model::ExecutionLimits::defaultLanes &&
              model::plannedDecodeBytes(eight, plans) > model::plannedDecodeBytes(four, plans) &&
              model::plannedPrefillBytes(eight, plans) >= model::plannedPrefillBytes(four, plans),
          std::string(name) + "'s eight lanes' arenas hold no more than four's");
  rejects([&] { static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                               parts, model::ExecutionLimits::maximumBatchWidth + 1)); },
          "invalid model runtime lanes", "a runtime of more lanes than a step holds was planned");
  for (uint32_t family : {9U, 10U, 11U}) {
    device.appleGpuFamily = family;
    const ops::ExecutionPlans familyPlans(device, ops::Int8Activations::On);
    const auto shape = model::prefillTargetRows(four, familyPlans);
    uint64_t largest = 0;
    if (family >= 10 && four.target.stateLayout.layers) {
      const auto scan = ops::GDN::configuredPrefillScan();
      for (uint32_t rows = 1; rows <= shape.rows; ++rows)
        largest = std::max(largest, ops::GDN::prefillScratchBytes(four.target.gdnShape(), rows, scan));
    }
    const auto sizes = model::targetTensorBytes(four.target, shape);
    require(shape.gdnWyBytes == largest && sizes[static_cast<uint32_t>(model::TargetTensor::GdnHidden)] >= largest &&
                !model::decodeTargetRows(four, familyPlans).gdnWyBytes,
            std::string(name) + " did not plan the largest WY run in the prefill arena alone");
    const auto target = model::targetArenaLayout(four.target, model::decodeTargetRows(four, familyPlans));
    const uint64_t borrowed = target.bytes - target.transientBegin;
    require(model::plannedDecodeBytes(four, familyPlans) == decode[family == 9 ? 0 : 1] - borrowed &&
                model::plannedPrefillBytes(four, familyPlans) == prefill[family - 9],
            std::string(name) + "'s default arenas are not the base's on Apple" + std::to_string(family) + " (" +
                std::to_string(model::plannedDecodeBytes(four, familyPlans)) + " and " +
                std::to_string(model::plannedPrefillBytes(four, familyPlans)) + " bytes)");
  }
  // One to eight lanes on every device family: arenas that grow with the
  // lanes, decode tensors of at least the lanes (the default's four at four),
  // and a step of a verify block a lane.
  for (uint32_t family : {9U, 10U, 11U}) {
    device.appleGpuFamily = family;
    const ops::ExecutionPlans familyPlans(device, ops::Int8Activations::On);
    uint64_t fewer = 0;
    for (uint32_t lanes = 1; lanes <= model::ExecutionLimits::maximumBatchWidth; ++lanes) {
      const auto geometry =
          model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, lanes);
      const uint64_t decode = model::plannedDecodeBytes(geometry, familyPlans);
      const uint32_t held = model::decodeArenaLanes(geometry, familyPlans);
      // A padded draft has no pending GDN path, penalty words or page tables
      // for its extra rows. The tape is the last tensor in the allocation.
      using D = model::DecodeTensor;
      const auto arena = model::decodeArenaLayout(geometry, familyPlans);
      const uint32_t tape = static_cast<uint32_t>(D::GdnTape);
      require(arena.bytes == arena.offsets[tape] + alignUp(arena.sizes[tape] * lanes) &&
                  model::decodePageTableBytes(geometry, 1) ==
                      alignUp(uint64_t{lanes} * model::kMaximumPageTableEntries * sizeof(SplashKvPage)),
              std::string(name) + "'s state tensors include padded draft lanes");
      require(decode >= fewer && held >= lanes && held <= model::ExecutionLimits::maximumBatchWidth &&
                  (lanes != model::ExecutionLimits::defaultLanes || held == lanes) &&
                  model::decodeTargetRows(geometry, familyPlans).rows >= geometry.target.stepRows(),
              std::string(name) + "'s arenas of " + std::to_string(lanes) + " lanes on Apple" +
                  std::to_string(family) + " do not hold their lanes");
      fewer = decode;
    }
  }
}

// A model served with YaRN reaches the runtime's geometry with its scaling
// and the window it serves, which everything sized by the context follows; a
// descriptor whose window is not the one its scaling serves is refused.
void checkYarnGeometry() {
  auto loaded = loadedModel<model::Qwen3_6MoeWeights>();
  loaded.descriptor = model::servedFor(std::move(loaded.descriptor), 524'288);
  const auto geometry = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  require(geometry.target.ropeScaling == loaded.descriptor.ropeScaling &&
              geometry.target.contextTokens() == 524'288 && geometry.target.nativeContextTokens == 262'144,
          "the runtime's geometry does not serve YaRN's window");
  loaded.descriptor.capabilities.maximumContextTokens = 262'144;
  rejects([&] {
    static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32));
  }, "invalid model runtime geometry", "a geometry serving another window than the model's was accepted");
}

// A decode tensor's bytes per lane in a runtime of `geometry`, on an M5's
// plans.
uint64_t decodeBytes(const model::RuntimeGeometry &geometry, model::DecodeTensor tensor) {
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  return model::decodeTensorBytes(geometry, ops::ExecutionPlans(device, ops::Int8Activations::On))[static_cast<uint32_t>(tensor)];
}

// A block-sparse target selects its blocks through index tables of their
// own, a lane's beside its page table (kv::PageStorage::writeIndexEntries);
// a target without a block index has none, and its arenas are as they were.
void checkIndexTables() {
  const auto geometry = [](const model::LoadedModel &loaded) {
    return model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32);
  };
  require(decodeBytes(geometry(loadedModel<model::Qwen4ExpWeights>()), model::DecodeTensor::IndexTable) ==
                  model::kMaximumPageTableEntries * sizeof(SplashKvPage) &&
              !decodeBytes(geometry(loadedModel<model::Qwen3_8Weights>()), model::DecodeTensor::IndexTable) &&
              !decodeBytes(geometry(loadedModel<model::Qwen3_6MoeWeights>()), model::DecodeTensor::IndexTable),
          "a lane's index table is not its block index's alone");
}

// A runtime whose K/V spills (one given the readers of spilled K/V,
// model::RuntimeContext) runs its prefill commands as groups, which read an
// attention layer's spilled history once each, and its decode arena holds
// where its verify's listed blocks are: a lane's list, a verify block's 16
// rows of 512 blocks and the block of each row's tail. The K/V of a target
// without a block index cannot spill.
void checkSpilledKvGeometry() {
  const auto flash = loadedModel<model::Qwen4ExpWeights>();
  const auto resident = model::RuntimeGeometry::from(flash, kv::Format::Int8, ops::GdnStateFormat::Float32);
  const auto spilled = model::RuntimeGeometry::from(flash, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                    model::StreamedParts::loaded(flash, true));
  require(resident.prefillChunks == 1 && !resident.spilledKv &&
              spilled.prefillChunks == model::kPrefillGroupChunks && spilled.spilledKv == test::sparseKvShape(),
          "a runtime's prefill groups do not follow whether its K/V spills");
  require(!decodeBytes(resident, model::DecodeTensor::Locations) &&
              decodeBytes(spilled, model::DecodeTensor::Locations) == uint64_t{16} * (512 + 1) * sizeof(uint32_t),
          "a runtime's decode arena does not hold its spilled blocks' locations exactly when its K/V spills");
  for (const model::LoadedModel &loaded :
       {loadedModel<model::Qwen3_8Weights>(), loadedModel<model::Qwen3_6MoeWeights>()})
    rejects([&] {
      static_cast<void>(model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                     model::StreamedParts::loaded(loaded, true)));
    }, "invalid model runtime geometry", "the K/V of a target without a block index was let spill");
}

// A target without GDN layers (model::GdnStateLayout without layers) has no
// GDN scratch: its arenas leave out exactly the GDN layers' tensors, the
// decode tape among them, and a prefill group's scratch cell, whose cell
// holds nothing, and size every other tensor as a hybrid target's.
void checkArenasWithoutGdnLayers() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  // Streamed experts make a prefill command a group, which a hybrid target's
  // scratch cell serves.
  model::StreamedParts parts = model::StreamedParts::loaded(sparse);
  parts.experts = true;
  const auto hybrid = model::RuntimeGeometry::from(sparse, kv::Format::Int8, ops::GdnStateFormat::Float32, parts);
  auto attentionOnly = hybrid;
  attentionOnly.target.stateLayout = {};
  require(hybrid.prefillChunks > 1 && attentionOnly.target.stateLayout.valid() &&
              !attentionOnly.target.stateLayout.cellBytes(),
          "the arenas' geometries are not a prefill group's with and without GDN layers");
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  // Whether `bytes` are the hybrid's but for the GDN tensors, which only the
  // hybrid's arena holds.
  const auto withoutGdn = [](const auto &hybridBytes, const auto &bytes, const auto &gdnTensors) {
    using Tensor = typename std::decay_t<decltype(gdnTensors)>::value_type;
    for (uint32_t index = 0; index < hybridBytes.size(); ++index) {
      const bool gdn = std::ranges::find(gdnTensors, static_cast<Tensor>(index)) != gdnTensors.end();
      if (gdn ? !hybridBytes[index] || bytes[index] : bytes[index] != hybridBytes[index]) return false;
    }
    return true;
  };
  using model::DecodeTensor;
  using model::PrefillTensor;
  using model::TargetTensor;
  constexpr std::array gdnTarget{TargetTensor::GdnPacked, TargetTensor::GdnQueries, TargetTensor::GdnKeys,
                                 TargetTensor::GdnValues, TargetTensor::GdnDecay,   TargetTensor::GdnBeta,
                                 TargetTensor::Recurrent, TargetTensor::GdnHidden,  TargetTensor::GdnOutput};
  constexpr std::array gdnPrefill{PrefillTensor::GroupCell};
  constexpr std::array gdnDecode{DecodeTensor::GdnTape};
  for (const auto rows : {model::prefillTargetRows, model::decodeTargetRows})
    require(withoutGdn(model::targetTensorBytes(hybrid.target, rows(hybrid, plans)),
                       model::targetTensorBytes(attentionOnly.target, rows(attentionOnly, plans)), gdnTarget),
            "the target step tensors without GDN layers are not a hybrid's without its GDN scratch");
  require(withoutGdn(model::prefillTensorBytes(hybrid, plans), model::prefillTensorBytes(attentionOnly, plans),
                     gdnPrefill),
          "the prefill arena without GDN layers is not a hybrid's without its GDN scratch");
  require(withoutGdn(model::decodeTensorBytes(hybrid, plans), model::decodeTensorBytes(attentionOnly, plans),
                     gdnDecode),
          "the decode arena without GDN layers is not a hybrid's without its GDN scratch");
}

// A dense target's prefill commands run in two chunks of half the rows, the steps its Neural Engine split pipelines
// (ops::AneFfn::firstStepRows): a command still holds kPrefillRows rows, its group tensors hold no more than one chunk
// of them would, and its group cell holds one GDN layer's state and the auxiliary, which the second chunk reads within
// the layer the first wrote it (PrefillArena::groupCell). A MoE target's commands stay one chunk.
void checkDenseHalves() {
  const auto dense = model::RuntimeGeometry::from(loadedModel<model::Qwen3_8Weights>(), kv::Format::Int8,
                                                  ops::GdnStateFormat::Float32);
  const auto moe = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                ops::GdnStateFormat::Float32);
  require(dense.prefillChunks == 2 && dense.prefillChunkRows == model::kPrefillRows / 2 &&
              model::commandLimits(dense, 0).commandRows == model::kPrefillRows && moe.prefillChunks == 1 &&
              model::commandLimits(moe, 0).commandRows == model::kPrefillRows,
          "a dense target's commands are not two chunks of half the rows, or a MoE target's not one");
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  auto single = dense;
  single.prefillChunks = 1;
  single.prefillChunkRows = model::kPrefillRows;
  const auto halves = model::targetTensorBytes(dense.target, model::prefillTargetRows(dense, plans)),
             whole = model::targetTensorBytes(single.target, model::prefillTargetRows(single, plans));
  for (uint32_t index = 0; index < halves.size(); ++index)
    require(halves[index] >= whole[index] && halves[index] - whole[index] < 2 * kHostPageBytes,
            "a dense target's tensor " + std::to_string(index) + " holds more than a chunk of its command's rows");
  const auto prefill = model::prefillTensorBytes(dense, plans);
  const model::GdnStateLayout &state = dense.target.stateLayout;
  require(prefill[static_cast<uint32_t>(model::PrefillTensor::GroupCell)] ==
              state.convolutionLayerBytes() + state.recurrentLayerBytes() + alignUp(state.auxiliaryBytes),
          "a dense target's group cell does not hold one GDN layer's state");
}

// Arenas are sized from the projections the weights hold, so each must have
// sizes; an empty one would drop its workspace from the bound silently.
void checkUnsizedProjection() {
  auto broken = loadedModel<model::Qwen3_8Weights>();
  std::get<model::Qwen3_8Weights>(broken.target).layers.back().downProjection = ops::Projection();
  rejects([&] {
    static_cast<void>(model::RuntimeGeometry::from(broken, kv::Format::Int8, ops::GdnStateFormat::Float32));
  }, "invalid model runtime geometry", "a target projection without sizes reached arena sizing");
}

// The target layers the draft reads are the target's, ascending: arena
// sizing refuses a draft reading past the last one or one twice.
void checkCaptureLayers() {
  const auto refuses = [](uint32_t index, uint32_t layer, const std::string &what) {
    auto model = loadedModel<model::Qwen3_8Weights>();
    model.draft.layout.targetLayers[index] = layer;
    rejects([&] {
      static_cast<void>(model::RuntimeGeometry::from(model, kv::Format::Int8, ops::GdnStateFormat::Float32));
    }, "invalid model runtime geometry", what + " reached arena sizing");
  };
  refuses(4, 64, "a draft reading past the target's last layer");
  refuses(1, 5, "a draft reading a layer twice");
}

// The GDN value rows are sized with attentionWidth, so a layout whose value
// heads span another width is refused before loading. Arena sizing checks
// the GDN shape, whose packed rows must also hold the two gates of every
// value head.
void checkGdnWidths() {
  const auto sparse = loadedModel<model::Qwen3_6MoeWeights>();
  const auto sizeArenas = [&](const model::Qwen3_6MoeLayout &layout) {
    auto candidate = sparse;
    std::get<model::Qwen3_6MoeWeights>(candidate.target).layout = layout;
    static_cast<void>(model::RuntimeGeometry::from(candidate, kv::Format::Int8, ops::GdnStateFormat::Float32));
  };
  // The shipped sparse layout passes both checks.
  const model::Qwen3_6MoeLayout shipped;
  model::requireQwenLayout(shipped);
  sizeArenas(shipped);
  auto narrowValues = shipped;
  narrowValues.gdnValueHeads = narrowValues.gdnKeyHeads;
  narrowValues.convolutionDimension = 3 * narrowValues.gdnKeyHeads * narrowValues.gdnHeadDimension;
  rejects([&] { model::requireQwenLayout(narrowValues); }, "Qwen target layout is inconsistent",
          "a GDN value width other than attentionWidth was accepted");
  auto withoutGates = shipped;
  withoutGates.packedGdnWidth = shipped.convolutionDimension + shipped.attentionWidth;
  rejects([&] { sizeArenas(withoutGates); }, "invalid model runtime geometry",
          "packed GDN rows without the gates reached arena sizing");
  // Every family's layout, the 122B's among them, passes its architecture's
  // layout check.
  model::forEachFamily([](const auto &family) { requireLayout(family); });
  // A layout without GDN layers sets none of the GDN dimensions.
  auto strayGdn = model::FlintLayout{};
  strayGdn.gdnKeyHeads = 16;
  rejects([&] { model::requireQwenLayout(strayGdn); }, "Qwen target layout is inconsistent",
          "a layout without GDN layers was accepted with a GDN dimension");
  // The dense layout is checked like the sparse one: its convolution width
  // against its GDN heads.
  const model::Qwen3_8Layout dense;
  model::requireQwenLayout(dense);
  auto convolutionMismatch = dense;
  convolutionMismatch.convolutionDimension += dense.gdnHeadDimension;
  rejects([&] { model::requireQwenLayout(convolutionMismatch); }, "Qwen target layout is inconsistent",
          "an inconsistent dense layout was accepted");
}

// A family's drafts' subset of its vocabulary (draftVocabulary) lies in it,
// whole tiles of its head's rows, or the layout is refused before loading,
// rather than its logits width wrapping: the Qwen subset over a vocabulary
// of 1,024 tokens, a part of half a tile and parts that cross. The whole
// vocabulary fits any.
void checkDraftVocabulary() {
  const model::Qwen3_8Layout shipped;
  auto small = shipped;
  small.vocabularySize = 1024;
  rejects([&] { model::requireQwenLayout(small); }, "Qwen target layout is inconsistent",
          "a subset past the vocabulary was accepted");
  small.draftVocabulary = {};
  model::requireQwenLayout(small);
  auto halfTile = shipped;
  halfTile.draftVocabulary.leading += QUANT_TILE_ROWS / 2;
  rejects([&] { model::requireQwenLayout(halfTile); }, "Qwen target layout is inconsistent",
          "a subset of part of a tile was accepted");
  auto crossed = shipped;
  crossed.draftVocabulary = {512, 448};
  rejects([&] { model::requireQwenLayout(crossed); }, "Qwen target layout is inconsistent",
          "a subset whose parts cross was accepted");
}

// Both prefill layouts can borrow the layer workspace. Streaming only the
// PLE table still runs one chunk and requires its own staging.
void checkQwen4SharedScratch() {
  auto loaded = loadedModel<model::Qwen4ExpWeights>(model::kQwen4_35BLayout, test::qwen4_35bDraft());
  setAffineExpertFormats(std::get<model::Qwen4ExpWeights>(loaded.target));
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  const auto runtime = [&](model::StreamedParts parts) {
    return model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, parts, 5);
  };
  const auto geometry = runtime({});
  const auto &target = geometry.target;
  const auto scratch = geometry.targetScratch;
  const auto staged = runtime({.tableRowBytes = 256}).targetScratch;
  require(geometry.prefillChunks == 1 && scratch.shared && staged.shared == scratch.shared &&
              staged.prefill > scratch.prefill && staged.decode > scratch.decode,
          "Qwen4 keeps streamed PLE staging separate from the shared workspace");
  const auto plain = runtime({.experts = true}).targetScratch;
  const auto chunks = model::kPrefillGroupChunks;
  for (const auto parts : {model::StreamedParts{.experts = true}, model::StreamedParts{.kv = true},
                           model::StreamedParts{.experts = true, .tableRowBytes = 256, .kv = true}}) {
    const auto group = runtime(parts);
    const auto &size = group.targetScratch;
    const auto extra = parts.tableRowBytes ? chunks * (staged.prefill - scratch.prefill) : 0;
    require(group.prefillChunks == chunks && group.prefillChunkRows == model::kPrefillRows &&
                size.shared == scratch.shared && size.prefill == plain.prefill + extra &&
                size.decode == (parts.tableRowBytes ? staged.decode : scratch.decode),
            "Qwen4 group must share one workspace and preserve each chunk's PLE staging");
  }
  using Mode = ops::Int8Activations;
  for (const auto activations : {Mode::Off, Mode::On, Mode::OnStreamed}) {
    const ops::ExecutionPlans plans(device, activations);
    const auto shape = model::prefillTargetRows(geometry, plans);
    const auto layout = model::targetArenaLayout(target, shape);
    constexpr uint32_t hidden = static_cast<uint32_t>(model::TargetTensor::Hidden1);
    const bool int8 = activations != Mode::Off;
    const auto codes = gguf_prefill_int8_table_bytes(target.hiddenSize, shape.rows);
    const auto scales = gguf_prefill_int8_scale_bytes(target.hiddenSize, shape.rows);
    const auto decode = plans.moe(target.moeShape(), target.moeRouterFormat, target.stepRows(), ops::StepKind::Decode);
    require(shape.moe.inputCodesBytes == (int8 ? codes : 0) && shape.moe.inputScalesBytes == (int8 ? scales : 0) &&
                !decode.configuration().int8Passes && layout.sizes[hidden] >= codes + scales &&
                layout.offsets[hidden] + layout.sizes[hidden] <= layout.transientBegin,
            "Qwen4 resident INT8 scratch differs from the activation policy");

    // An extra page above every other phase must increase the combined
    // charge by exactly one page, even on a padded 80-row decode.
    const auto arena = model::prefillArenaLayout(geometry, plans);
    const auto prefill = model::plannedPrefillBytes(geometry, plans);
    auto larger = geometry;
    larger.targetScratch.shared = arena.transientBytes + kHostPageBytes;
    require(arena.transientBytes >= scratch.shared && prefill == arena.bytes + scratch.prefill &&
                model::plannedPrefillBytes(larger, plans) == prefill + kHostPageBytes &&
                model::plannedDecodeBytes(larger, plans) == model::plannedDecodeBytes(geometry, plans),
            "Qwen4 should charge the shared floor once in prefill");

    // Exercise the store policy and the shared arena together.
    const bool groupInt8 = activations == Mode::OnStreamed;
    const auto group = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                    {.experts = true, .tableRowBytes = 256}, 4, activations);
    auto own = group;
    own.targetScratch = model::Qwen4Steps::scratchBytes(group.target, 256, group.prefillChunks, false);
    const auto total = [&](const auto &g) {
      return model::plannedPrefillBytes(g, plans) + model::plannedDecodeBytes(g, plans);
    };
    // With serial GDN the smaller staged expert workspace no longer
    // covers the shared QSA scratch. Charge the excess exactly once.
    const auto privateBytes = own.targetScratch.prefill + own.targetScratch.decode;
    const auto sharedBytes = group.targetScratch.prefill + group.targetScratch.decode;
    const auto existing = model::prefillArenaLayout(own, plans).transientBytes;
    const auto excess = std::max(existing, group.targetScratch.shared) - existing;
    const auto grouped = model::prefillTargetRows(group, plans);
    require(grouped.reuseQwen4Gather == !groupInt8 && shape.reuseQwen4Gather == !int8 &&
                !model::decodeTargetRows(group, plans).reuseQwen4Gather &&
                !model::prefillTargetRows(runtime({.kv = true}), plans).reuseQwen4Gather,
            "Qwen4 grouped row reuse escaped staged prefill");
    const auto tensors = model::targetArenaLayout(group.target, grouped);
    const auto checkRows = [](const auto &g, auto rows, bool int8) {
      const auto before = model::targetArenaLayout(g.target, rows);
      require(rows.reuseQwen4Rows, "Qwen4-35B prefill missed its carried row reuse");
      rows.reuseQwen4Rows = false;
      const auto separate = model::targetArenaLayout(g.target, rows);
      using T = model::TargetTensor;
      const auto offset = [&](T tensor) { return before.offsets[static_cast<uint32_t>(tensor)]; };
      const uint64_t bytes = uint64_t{rows.chunks} * rows.chunkRows * g.target.hiddenSize * sizeof(uint16_t);
      const auto saving = bytes * (int8 ? 1 : 2);
      require(before.sizes == separate.sizes && separate.transientBegin == before.transientBegin + saving &&
                  separate.bytes == before.bytes + saving && offset(T::Normalized) == offset(T::Hidden1) &&
                  offset(T::Hidden1) == offset(T::Hidden0) + (int8 ? bytes : 0),
              "Qwen4 did not preserve the expected carried rows per chunk");
    };
    checkRows(geometry, shape, int8);
    checkRows(group, grouped, groupInt8);
    require(!model::decodeTargetRows(group, plans).reuseQwen4Rows &&
                !model::prefillTargetRows(runtime({.kv = true}), plans).reuseQwen4Rows,
            "decode or spilled KV used the prompt row layout");
    require(grouped.chunks == chunks && tensors.sizes[hidden] / chunks >= codes + scales &&
                grouped.moe.inputCodesBytes == (groupInt8 ? codes : 0) &&
                grouped.moe.inputScalesBytes == (groupInt8 ? scales : 0) &&
                tensors.offsets[hidden] + tensors.sizes[hidden] <= tensors.transientBegin &&
                model::prefillArenaLayout(group, plans).transientBytes >= group.targetScratch.shared &&
                privateBytes > sharedBytes + (120u << 20) &&
                total(group) + privateBytes == total(own) + sharedBytes + excess &&
                total(group) + (100u << 20) < total(own),
            "Qwen4 group lost a carried INT8 table or retained the private workspace");
  }
}

// A target arena overlays mutually exclusive transient layer phases (GDN,
// attention, dense FFN and MoE FFN) past the carried group tensors: every
// separately allocated tensor stays disjoint from every other live tensor,
// every tensor is page-aligned and fits within the
// arena's bytes, and any model with two non-empty transient phases uses less
// memory than placing all tensors end to end.
void checkTargetArenaTransientAliasing(const char *name, const model::LoadedModel &loaded) {
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  const auto checkShape = [&](const model::RuntimeGeometry &geometry, const model::TargetRows &shape,
                              const char *kind) {
    const model::TargetArenaLayout layout = model::targetArenaLayout(geometry.target, shape);
    const auto fieldIndex = [](auto member) {
      const auto &fields = ops::kMoeScratchFields;
      const auto field = std::ranges::find(fields, member, &ops::MoeScratchField::buffer);
      require(field != fields.end(), "missing MoE pass tensor");
      return static_cast<uint32_t>(model::moeScratchTensor<model::TargetTensor>(field - fields.begin()));
    };
    const auto gather = fieldIndex(&ops::MoeScratch::groupedInput);
    const auto output = fieldIndex(&ops::MoeScratch::expertOutput);
    if (shape.reuseQwen4Gather) {
      auto own = shape;
      own.reuseQwen4Gather = false;
      const auto separate = model::targetArenaLayout(geometry.target, own);
      require(layout.sizes == separate.sizes && layout.transientBegin == separate.transientBegin &&
                  layout.bytes <= separate.bytes && layout.sizes[output] &&
                  layout.sizes[output] <= layout.sizes[gather] && layout.offsets[gather] == layout.offsets[output],
              "the staged output does not fit its gathered rows");
    }
    if (geometry.target.hyperConnected()) {
      // Every view must still cover its chunk, including decode padding.
      using T = model::TargetTensor;
      const uint64_t needed = uint64_t{shape.chunkRows} * geometry.target.hiddenSize * sizeof(uint16_t);
      for (const auto tensor : {T::Hidden0, T::Hidden1, T::Normalized})
        require(model::targetTensorPhase(tensor) == model::TargetPhase::Carried &&
                    layout.sizes[static_cast<uint32_t>(tensor)] / shape.chunks >= needed,
                std::string(name) + " " + kind + " lacks whole carried target rows");
    }
    require(layout.bytes == model::TargetArena::bytes(geometry.target, shape),
            std::string(name) + " " + kind + ": target arena bytes disagree with its layout");
    // Large dense chunks hold both the gate rows and the up projection's
    // output through the multiplication. Decode takes its gate elsewhere.
    constexpr auto gate = model::TargetTensor::PrefillGate;
    constexpr auto up = model::TargetTensor::Intermediate;
    const uint64_t gateBytes = shape.rows == model::kPrefillRows
                                   ? uint64_t{shape.rows} * geometry.target.intermediateSize * sizeof(uint16_t)
                                   : 0;
    require(layout.sizes[static_cast<uint32_t>(gate)] == gateBytes &&
                model::targetTensorPhase(gate) == model::TargetPhase::DenseFfn &&
                model::targetTensorPhase(up) == model::TargetPhase::DenseFfn,
            std::string(name) + " " + kind + " has incorrect dense FFN scratch");
    uint64_t unaliased = 0;
    using Row = model::TargetTensor;
    const bool reuse = shape.reuseQwen4Rows;
    const bool single = reuse && !shape.moe.inputCodesBytes && !shape.moe.inputScalesBytes;
    const auto owner = [&](uint32_t index) {
      if ((reuse && index == static_cast<uint32_t>(Row::Normalized)) ||
          (single && index == static_cast<uint32_t>(Row::Hidden1)))
        return static_cast<uint32_t>(single ? Row::Hidden0 : Row::Hidden1);
      return index;
    };
    std::array<uint64_t, static_cast<uint32_t>(model::TargetPhase::Count)> phaseBytes{};
    for (uint32_t i = 0; i < model::targetTensorCount; ++i) {
      const uint64_t size = layout.sizes[i];
      if (!size) continue;
      const uint64_t start = layout.offsets[i], end = start + alignUp(size);
      require(start % kHostPageBytes == 0 && end <= layout.bytes,
              std::string(name) + " " + kind + ": target tensor is misaligned or past the arena");
      unaliased += alignUp(size);
      const model::TargetPhase phase = model::targetTensorPhase(static_cast<model::TargetTensor>(i));
      if (owner(i) == i && !(shape.reuseQwen4Gather && i == output))
        phaseBytes[static_cast<uint32_t>(phase)] += alignUp(size);
      for (uint32_t j = i + 1; j < model::targetTensorCount; ++j) {
        if (!layout.sizes[j]) continue;
        if (owner(i) == owner(j)) {
          require(start == layout.offsets[j] && size == layout.sizes[j],
                  std::string(name) + " " + kind + ": incomplete Qwen4 row overlap");
          continue;
        }
        const model::TargetPhase other = model::targetTensorPhase(static_cast<model::TargetTensor>(j));
        if (shape.reuseQwen4Gather && i == gather && j == output) continue;
        const bool mustDisjoint = phase == model::TargetPhase::Carried || other == model::TargetPhase::Carried ||
                                  phase == other;
        if (!mustDisjoint) continue;
        const uint64_t otherStart = layout.offsets[j], otherEnd = otherStart + alignUp(layout.sizes[j]);
        require(end <= otherStart || otherEnd <= start,
                std::string(name) + " " + kind + ": carried or same-phase target tensors overlap");
      }
    }
    require(layout.transientBegin == phaseBytes[0] &&
                layout.bytes == phaseBytes[0] + *std::max_element(phaseBytes.begin() + 1, phaseBytes.end()),
            std::string(name) + " " + kind + " did not charge each physical target buffer exactly once");
    // The step tensors may reuse transient scratch only outside the
    // target layers. Check every pair and the exact saving, including
    // when a padded draft's logits extend past the layer scratch.
    const auto checkStep = [&](const auto &step, const auto &outside, auto shares) {
      using Tensor = typename std::decay_t<decltype(outside)>::value_type;
      const uint64_t carried = phaseBytes[static_cast<uint32_t>(model::TargetPhase::Carried)];
      uint64_t separate = layout.bytes, shared = 0;
      const auto bytes = [&](uint32_t i) { return alignUp(step.sizes[i] * shares(static_cast<Tensor>(i))); };
      for (uint32_t i = 0; i < step.sizes.size(); ++i) {
        if (!step.sizes[i]) continue;
        const bool overlaps = std::ranges::find(outside, static_cast<Tensor>(i)) != outside.end();
        const uint64_t begin = step.offsets[i], end = begin + bytes(i);
        const uint64_t boundary = carried + step.transientBytes;
        require(begin % kHostPageBytes == 0 && begin >= (overlaps ? carried : boundary) &&
                    end <= (overlaps ? boundary : step.bytes),
                std::string(name) + " " + kind + ": invalid step tensor placement");
        for (uint32_t j = 0; j < i; ++j)
          if (step.sizes[j])
            require(end <= step.offsets[j] || step.offsets[j] + bytes(j) <= begin,
                    std::string(name) + " " + kind + ": step tensors overlap");
        separate += bytes(i);
        if (overlaps) shared += bytes(i);
      }
      const uint64_t own = std::max(shared, layout.bytes - carried);
      const bool prompt = shape.kind == ops::StepKind::Prefill;
      const uint64_t needed = prompt ? std::max({own, model::decodeArenaLayout(geometry, plans).transientBytes,
                                                  geometry.targetScratch.shared})
                                     : own;
      require(shared && step.transientBegin == carried && step.transientBytes == needed &&
                  step.bytes == separate - shared - (layout.bytes - carried) + needed,
              std::string(name) + " " + kind + ": incorrect shared transient region");
      if (!prompt)
        require(model::plannedDecodeBytes(geometry, plans) + own ==
                    model::decodeArenaBytes(geometry, plans) + geometry.targetScratch.decode,
                std::string(name) + " " + kind + ": transient storage charged twice");
    };
    if (shape.rows == model::kPrefillRows) {
      using T = model::PrefillTensor;
      checkStep(model::prefillArenaLayout(geometry, plans),
                std::array{T::ContextProjected, T::ContextHidden, T::ContextKv}, [](T) { return 1u; });
    } else {
      using T = model::DecodeTensor;
      const uint32_t held = model::decodeArenaLanes(geometry, plans);
      checkStep(model::decodeArenaLayout(geometry, plans), std::array{T::Logits}, [&](T tensor) {
        if (tensor == T::PageTable || tensor == T::IndexTable || tensor == T::PenaltyState || tensor == T::GdnTape)
          return geometry.target.lanes;
        return model::decodeTensorLanes(tensor, held, geometry.target.lanes);
      });
    }
    uint32_t nonEmptyTransient = 0;
    for (uint32_t p = 1; p < phaseBytes.size(); ++p) nonEmptyTransient += phaseBytes[p] != 0;
    require(nonEmptyTransient < 2 || layout.bytes < unaliased,
            std::string(name) + " " + kind + ": mutually exclusive transient phases did not share memory");
  };
  const model::StreamedParts loadedParts = model::StreamedParts::loaded(loaded);
  const auto four = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts);
  const auto one =
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts, 1);
  checkShape(one, model::decodeTargetRows(one, plans), "decode-1L");
  checkShape(four, model::prefillTargetRows(four, plans), "prefill");
  checkShape(four, model::decodeTargetRows(four, plans), "decode-4L");
  if (four.target.hyperConnected()) {
    const auto five =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts, 5);
    checkShape(five, model::decodeTargetRows(five, plans), "decode-5L");
  }
  const auto eight =
      model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, loadedParts, 8);
  checkShape(eight, model::decodeTargetRows(eight, plans), "decode-8L");
  checkShape(eight, model::prefillTargetRows(eight, plans), "prefill-8L");
  if (four.target.ffnKind == model::QwenFfnKind::SparseMoe) {
    model::StreamedParts streamed = loadedParts;
    streamed.experts = true;
    const auto grouped =
        model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32, streamed);
    checkShape(grouped, model::prefillTargetRows(grouped, plans), "prefill-group");
  }
  if (four.target.hyperConnected()) {
    // Spilled KV with resident INT8 experts runs the paired norms over a
    // group. Each chunk carries both the mixer's weights in routingWeights
    // until replay and the FFN codes and scales in Hidden1 until its experts.
    auto grouped = model::RuntimeGeometry::from(loaded, kv::Format::Int8, ops::GdnStateFormat::Float32,
                                                 model::StreamedParts::loaded(loaded, true));
    grouped.target.moeInt8Experts = true;
    const auto shape = model::prefillTargetRows(grouped, plans);
    checkShape(grouped, shape, "prefill-group-int8");
    const auto &fields = ops::kMoeScratchFields;
    const auto field = std::ranges::find(fields, &ops::MoeScratch::routingWeights, &ops::MoeScratchField::buffer);
    require(field != fields.end(), "no MoE routing weights in the scratch layout");
    const auto weights = model::moeScratchTensor<model::TargetTensor>(field - fields.begin());
    const auto hidden = model::TargetTensor::Hidden1;
    const auto layout = model::targetArenaLayout(grouped.target, shape);
    const uint64_t table = shape.moe.inputCodesBytes + shape.moe.inputScalesBytes;
    const uint64_t needed = uint64_t{shape.rows} * grouped.target.hyperConnections * sizeof(float);
    require(shape.chunks > 1 && table && model::targetGroupTensor(weights) && model::targetGroupTensor(hidden) &&
                shape.moe.routingWeightsBytes >= needed &&
                layout.sizes[static_cast<uint32_t>(weights)] / shape.chunks >= needed &&
                layout.sizes[static_cast<uint32_t>(hidden)] / shape.chunks >= table,
            std::string(name) + " lacks per-chunk paired mixer weights or an INT8 table");
  }
}

} // namespace

// A prefill chunk's attention plan follows the history its chunk committed:
// a short chunk after a long cached prefix shares its tiles' pages out over
// more splits than the same chunk after none.
void checkPrefillAttentionHistory() {
  const auto geometry = model::RuntimeGeometry::from(loadedModel<model::Qwen3_6MoeWeights>(), kv::Format::Int8,
                                                     ops::GdnStateFormat::Float32);
  DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  device.memoryBytesPerSecond = kBytesPerSecondPerCore * device.gpuCoreCount;
  const ops::ExecutionPlans plans(device, ops::Int8Activations::On);
  const uint32_t heads = geometry.target.attentionQueryHeads;
  const kv::Layout &layout = geometry.target.kvLayout;
  const auto splitsAfter = [&](uint32_t history) {
    const std::array chunk{ops::PagedAttention::chunkParams(history, 300, 320, (history + 300 + 31) / 32)};
    return plans.attention(chunk, heads, layout, plans.sequenceAttentionWorkspace(heads, layout))
        .sequences()[0]
        .splits;
  };
  require(splitsAfter(65'536) > splitsAfter(0), "a chunk's attention plan does not follow its history");
}

int main() {
  try {
    checkGdnPlan();
    checkPrefillAttentionHistory();
    checkUnsizedProjection();
    checkCaptureLayers();
    checkGdnWidths();
    checkDraftVocabulary();
    checkGateUpLayers();
    checkDraftGateScratch(loadedModel<model::Qwen3_8Weights>());
    checkDraftGateScratch(loadedModel<model::Qwen3_6MoeWeights>());
    checkDraftGateScratch(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    checkDraftGateScratch(loadedModel<model::Qwen4ExpWeights>());
    checkYarnGeometry();
    checkIndexTables();
    checkSpilledKvGeometry();
    checkArenasWithoutGdnLayers();
    checkDenseHalves();
    checkPrefillInt8Scratch();
    checkFamilyActivations();
    checkLaneScratch(loadedModel<model::Qwen3_8Weights>());
    checkLaneScratch(loadedModel<model::Qwen3_6MoeWeights>());
    checkLaneScratch(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    // The logits and the draft's prefill context projections share their
    // arenas' transient regions before and after the target layers.
    checkArenasHoldTheirLanes("Qwen3.8-27B", loadedModel<model::Qwen3_8Weights>(), {379'830'272, 361'103'360},
                              {395'755'520, 409'255'936, 409'255'936});
    checkArenasHoldTheirLanes("Qwen3.6-35B-A3B", loadedModel<model::Qwen3_6MoeWeights>(), {206'602'240, 199'983'104},
                              {288'833'536, 282'378'240, 282'214'400});
    // QSA selection, PLE and the two hyper mixes share their transient region.
    checkArenasHoldTheirLanes("Qwen3.8-Flash-Next", loadedModel<model::Qwen4ExpWeights>(),
                              {308'903'936, 300'974'080}, {606'846'976, 598'917'120, 598'917'120});
    checkArenasHoldTheirLanes("Inkling-2-Mini", loadedModel<model::Inkling2LoopWeights>(),
                              {131'694'592, 128'368'640}, {566'296'576, 563'183'616, 562'970'624});
    checkTargetArenaTransientAliasing("Qwen3.8-27B", loadedModel<model::Qwen3_8Weights>());
    checkTargetArenaTransientAliasing("Qwen3.6-35B-A3B", loadedModel<model::Qwen3_6MoeWeights>());
    checkTargetArenaTransientAliasing("Qwen3.5-122B",
                                      loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout,
                                                                            test::qwen3_5_122BDraft()));
    checkTargetArenaTransientAliasing("Qwen3.8-Flash-Next", loadedModel<model::Qwen4ExpWeights>());
    checkQwen4SharedScratch();
    checkTargetArenaTransientAliasing(
        "Qwen4-35B-A3B", loadedModel<model::Qwen4ExpWeights>(model::kQwen4_35BLayout, test::qwen4_35bDraft()));
    checkTargetArenaTransientAliasing("Flint", loadedModel<model::FlintWeights>());
    checkTargetArenaTransientAliasing("Inkling-2-Mini", loadedModel<model::Inkling2LoopWeights>());
    checkDecodeArenaPages(loadedModel<model::Qwen3_8Weights>());
    checkDecodeArenaPages(loadedModel<model::Qwen3_6MoeWeights>());
    checkDecodeStepRows(loadedModel<model::Qwen3_8Weights>());
    checkDecodeStepRows(loadedModel<model::Qwen3_6MoeWeights>());
    checkDecodeStepMoe(loadedModel<model::Qwen3_6MoeWeights>());
    checkMoeInt8Passes(loadedModel<model::Qwen3_6MoeWeights>());
    checkStreamedInt8Experts<model::Qwen3_6MoeWeights>(loadedModel<model::Qwen3_6MoeWeights>());
    checkStreamedInt8Experts<model::Qwen4ExpWeights>(
        loadedModel<model::Qwen4ExpWeights>(model::kQwen4_35BLayout, test::qwen4_35bDraft()));
    checkDecodeStepMoe(loadedModel<model::Qwen3_6MoeWeights>(model::kQwen3_5_122BLayout, test::qwen3_5_122BDraft()));
    checkDecodeStepMoe(loadedModel<model::Qwen4ExpWeights>());
    checkDecodeStepMoe(loadedModel<model::Inkling2LoopWeights>());
    std::cout << "model execution plans: PASS (four paired geometries)\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
