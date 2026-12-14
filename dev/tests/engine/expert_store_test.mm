// Streamed experts (model::ExpertStore) at four MoE shapes in turn, a small
// one, the 35B's routing, Qwen3.8-Flash-Next's and Flint's: routed experts read from a
// file into slots of one block's experts and three more, which two blocks
// share, run decode steps and prefill chunks bitwise as the resident experts
// do, their slots holding the reference repack's planes, in as many rounds as
// the staging needs, and read ahead the next round's experts or the next
// block's a long chunk routes or a load of a decode cycle's rows at most
// predicts, a decode step's from its lanes' rows, also where they hold fewer
// rows than the step; a decode step's
// experts outlive long chunks of other blocks; the union of a block's steps
// loads at once, the steps sharing their expert passes' scratch as a prefill
// group's chunks do; a size of one block holds every expert, through a release
// and a restore; long chunks load in rounds through half the staging, also
// across a release while the next block's experts are read ahead, and so
// does a decode step of four lanes of 16 rows after a release; a read
// ahead that fails fails no load that does not route its expert, a read of a
// routed expert that fails fails the load, and a source written since it was
// opened fails the load's command, which the store reports; a command buffer
// that fails before a load's first round fails its command with its own error
// alone, the load's later rounds not run; memory one byte short of a block's
// slots is refused; a size keeps its slots in a floor chunk and smaller
// elastic chunks, the last of fewer slots, bitwise, through a release and a
// restore; a size gives its elastic chunks back one at a time down to its floor
// and takes them back, bitwise at every step, its slot tables and address
// tables never naming a chunk given back, also while a read-ahead still reads,
// through an idle release, a restore at the cap, refused and granted regrows, a
// restore refused past an elastic chunk and a release to the floor at once; two
// sizes beside a size of one block give their chunks back and take them again
// by their shares above their floors, which take more than one chunk each; a
// load whose host steps do not run after a shrink repacks nothing; a size of
// one block is its floor chunk alone, refused when the largest buffer does not
// hold it; and a size that would take more chunks than the expert kernels'
// address table holds is refused.
#include "MoeStep.hpp"
#include "MoeFixture.hpp"
#include "TestAdmission.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestMethodReplacement.hpp"
#include "TestStderr.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ExpertLoadPolicy.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Model.hpp"
#include "model/ModelPools.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include "ops/MoE.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::AllocationFailure;
using splash::metal::AllocationResult;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBackendError;
using splash::metal::MetalBuffer;
using splash::model::ExpertStore;
using splash::model::ExpertStoreOptions;
using splash::model::ExpertStoreStats;
using splash::model::StreamedBlocks;
using splash::ops::BlockExpertProjection;
using splash::ops::BlockMoeWeights;
using splash::ops::MoE;
using splash::ops::MoeConfig;
using splash::ops::MoeExpertTile;
using splash::ops::MoeLoadPart;
using splash::ops::MoePlan;
using splash::ops::MoeScratch;
using splash::ops::MoeShape;
using splash::ops::QuantizedSegment;
using splash::test::MethodReplacement;
using splash::test::require;
using namespace gguf_reference;
using namespace moe_fixture;

// The shapes the store runs at: 16 experts, top 4, hidden 1024, 512 wide; the
// 35B's 256 experts, top 8, at hidden 256 and 512 wide; Qwen3.8-Flash-Next's
// 512 experts, top 10, hidden 256, 640 wide; and Flint's 256 experts, top 6
// by a sigmoid router, 512 wide, with a shared expert of two ungated slices,
// at hidden 256.
constexpr MoeShape kShapes[] = {{1024, 16, 4, 512},
                                {256, 256, 8, 512},
                                {256, 512, 10, 640},
                                {.hiddenSize = 256,
                                 .experts = 256,
                                 .expertsPerToken = 6,
                                 .expertIntermediateSize = 512,
                                 .router = splash::ops::MoeRouter::SigmoidNormalized,
                                 .sharedSlices = 2,
                                 .sharedGate = false}};

// Qwen3.8-Flash-Next's expert itself, hidden 2560 and 640 wide, in its Q2_0
// (with fewer experts): a row's 80 and 20 groups are spans of the expert
// load's (MOE_EXPERT_LOAD_SPAN) and parts of one, which the shapes above, of
// 8 to 32 groups, are not. Rows are whole tiles at every shape: a valid
// MoeShape's hidden and intermediate sizes are multiples of 64.
constexpr MoeShape kFlashNextExperts{2560, 16, 4, 640};

// Memory a store gets past the slots a test asks for, less than any slot
// takes: the store, which takes the most slots its memory holds, takes
// exactly those.
constexpr uint64_t kSpareBytes = 4096;

// The rows of a decode lane's verify block.
constexpr uint32_t kLaneRows = splash::model::ExecutionLimits::targetVerifyRows;

// A step a block runs: the plan of its rows and, of a decode step, its
// lanes, whose rows (ops::MoeBuffers::lanes), which alone route, make its
// loads a decode step's; a prefill chunk has none.
struct StepPlan final {
  MoePlan plan;
  uint32_t lanes = 0;
  // Each lane's rows of the step.
  std::array<SplashLaneRows, splash::model::ExecutionLimits::maximumBatchWidth> blocks{};
};

// A decode step of `lanes` lanes of `laneRows` rows each, on 8-row tiles.
StepPlan decodeStep(const MoeShape &shape, uint32_t lanes, uint32_t laneRows = kLaneRows) {
  StepPlan step{MoE::plan(shape, lanes * laneRows, MoeConfig{}), lanes, {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) step.blocks[lane] = {lane * laneRows, laneRows};
  return step;
}

// A decode step of 16 rows whose two lanes hold 5 and 3 of them, its other 8
// rows of no lane (VerifyRowsParams), which route no expert.
StepPlan shortLanesStep(const MoeShape &shape) {
  StepPlan step{MoE::plan(shape, 16, MoeConfig{}), 2, {}};
  step.blocks[0] = {0, 5};
  step.blocks[1] = {5, 3};
  return step;
}

// A prefill chunk of `rows` rows on the staged 32-row tiles.
StepPlan prefillStep(const MoeShape &shape, uint32_t rows) {
  return {MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M32})};
}

// A model's routed experts' native rows written to `file`, gate, up and down
// back to back as a GGUF holds them, and the two blocks of them a store
// streams, two layers of a target.
// Whether an MLX checkpoint stores rows of format f, as its planes.
bool mlxFormat(int f) { return quant_affine_format(f) || f == MXFP4 || f == MXFP8; }

// The planes an MLX checkpoint stores native rows of format f as, which
// readSafetensorsRows interleaves back (model/GgufPreparation.cpp): an
// affine group's codes, its bf16 scale and its bias; an MXFP4 block's codes
// as MLX packs them (element e in bits 4 (e % 2) of byte e / 2) and its E8M0
// scale; an MXFP8 block's E4M3 values and its E8M0 scale.
std::array<std::vector<uint8_t>, 3> mlxPlanes(int f, const std::vector<uint8_t> &native) {
  const uint32_t block = kQuantFormats[f].block_bytes;
  std::array<std::vector<uint8_t>, 3> planes;
  for (size_t at = 0; at < native.size(); at += block) {
    const uint8_t *blk = native.data() + at;
    if (quant_affine_format(f)) {
      planes[0].insert(planes[0].end(), blk + 4, blk + block);
      planes[1].insert(planes[1].end(), blk, blk + 2);
      planes[2].insert(planes[2].end(), blk + 2, blk + 4);
      continue;
    }
    planes[1].push_back(blk[0]);
    if (f == MXFP8) {
      planes[0].insert(planes[0].end(), blk + 1, blk + block);
      continue;
    }
    // A native block_mxfp4's byte l holds element l (low nibble) and l + 16.
    const auto element = [&](uint32_t e) { return e < 16 ? blk[1 + e] & 15 : blk[1 + e - 16] >> 4; };
    for (uint32_t e = 0; e < 32; e += 2) planes[0].push_back(uint8_t(element(e) | element(e + 1) << 4));
  }
  return planes;
}

// The routed experts of a model in a file: each projection's native rows, or
// with `mlx` the planes an MLX checkpoint stores each projection of an MLX
// format as (stacked [experts, rows, ...], as switch_mlp's tensors).
struct ExpertFile {
  ExpertFile(const Model &m, std::filesystem::path file, bool mlx = false, uint32_t prefix = 0)
      : path(std::move(file)) {
    std::vector<uint8_t> bytes(prefix, 0xa5);
    std::array<uint64_t, 3> offsets{};
    std::array<std::array<uint64_t, 3>, 3> planeOffsets{};
    std::array<std::array<std::vector<uint8_t>, 3>, 3> planes;
    for (size_t p = 0; p < 3; ++p) {
      offsets[p] = bytes.size();
      if (!mlx || !mlxFormat(m.formats[p])) {
        bytes.insert(bytes.end(), m.routed[p].native.begin(), m.routed[p].native.end());
        continue;
      }
      planes[p] = mlxPlanes(m.formats[p], m.routed[p].native);
      for (size_t plane = 0; plane < 3; ++plane) {
        planeOffsets[p][plane] = bytes.size();
        bytes.insert(bytes.end(), planes[p][plane].begin(), planes[p][plane].end());
      }
    }
    splash::test::writeFile(path, bytes);
    source = std::make_shared<splash::model::WeightSource>(path);
    splash::model::gguf::StreamedExperts experts;
    for (size_t p = 0; p < 3; ++p) {
      const Tensor &t = m.routed[p];
      const Fmt f = m.formats[p];
      splash::model::gguf::Repack &repack = experts.projections[p];
      repack.format = f;
      repack.rows = t.rows;
      repack.columns = t.columns;
      repack.sources.push_back({"experts-" + std::to_string(p), kQuantFormats[f].ggml_type, offsets[p], t.rows,
                                rowBytes(f, t.columns), {}, source.get()});
      if (planes[p][0].empty()) continue;
      for (size_t plane = 0; plane < 3; ++plane)
        tensors[p][plane] = {source.get(), "", {}, planeOffsets[p][plane], planes[p][plane].size()};
      repack.sources.back().safetensors = {&tensors[p][0], &tensors[p][1],
                                           planes[p][2].empty() ? nullptr : &tensors[p][2]};
    }
    blocks.blocks = {experts, experts};
    blocks.sources = source;
    blocks.checks = {[file = source.get()] { file->checkUnchanged(); }};
  }
  ExpertFile(const ExpertFile &) = delete;
  ExpertFile &operator=(const ExpertFile &) = delete;

  std::filesystem::path path;
  std::shared_ptr<splash::model::WeightSource> source;
  std::array<std::array<splash::model::SourceTensor, 3>, 3> tensors;
  StreamedBlocks blocks;
};

// The bytes of `slots` experts of the model's formats in one chunk, each
// plane in a region of its own (model/ExpertStore.cpp), which a size's
// chunks of those slots take as well.
uint64_t arenaBytes(const Model &m, uint64_t slots) {
  uint64_t bytes = 0;
  for (size_t p = 0; p < 3; ++p) {
    const splash::model::GgufPlaneBytes planes = splash::model::ggufPlaneBytes(
        kQuantFormats[m.formats[p]], m.routed[p].rows / m.shape.experts, m.routed[p].columns);
    for (const uint64_t plane : {planes.plane0, planes.plane1, planes.meta})
      bytes += splash::model::alignWeightOffset(slots * plane);
  }
  return bytes;
}

// The readers every store of the test reads on.
const std::shared_ptr<splash::model::SsdReaders> &readers() {
  static const auto shared = std::make_shared<splash::model::SsdReaders>(splash::model::kSsdReaders);
  return shared;
}

// The options of a store of `blocks` whose chunks hold `arena` bytes of slots
// (ExpertStoreOptions::memoryBytes: the slots, its staging and tables).
ExpertStoreOptions storeOptions(uint64_t arena, const StreamedBlocks &blocks, const MoeShape &shape) {
  return {.memoryBytes = arena + ExpertStore::fixedBytes(blocks, shape), .readers = readers()};
}

// A store built at its floor taken to its cap, as the engine's ledger takes
// it before Ready (MemoryGovernor::growToTargets): the cases that load into
// every slot start from it.
void growToCap(ExpertStore &store) {
  while (store.stats().growUnitBytes)
    require(static_cast<bool>(store.growTowardCap(splash::test::admitAll)), "a store's growth to its cap was refused");
}

// Whether a load of `rows` rows is a long chunk's (ExpertStore.cpp's
// kLongChunkRoutes), which reads ahead into the full staging buffer.
bool longChunk(const MoeShape &shape, uint32_t rows) {
  return uint64_t{rows} * shape.expertsPerToken >= 3ULL * shape.experts;
}

// Host steps with standard staging. Compact AF5G64 staging is checked
// separately in compactMlxStaging. The standard staging places
// the experts of a block a decode cycle's rows may route, and at least two; a
// load of at most a cycle's rows, which they hold, stages them all in one
// round, any other load half of them a round. A long chunk's load whose next
// block streams (`nextStreams`) reads it ahead in one step more.
uint32_t loadSteps(const MoeShape &shape, uint32_t rows, bool nextStreams) {
  // The store's (ExpertStore.cpp's kCycleRows), fewer than four 16-row lanes'.
  constexpr uint32_t cycleRows = 32;
  const uint64_t places =
      std::max<uint64_t>(2, std::min<uint64_t>(shape.experts, uint64_t{cycleRows} * shape.expertsPerToken));
  const uint64_t routable = std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken);
  const uint64_t perRound = rows <= cycleRows ? places : places / 2;
  return static_cast<uint32_t>((routable + perRound - 1) / perRound) + (longChunk(shape, rows) && nextStreams);
}

// A step's rows of input and residual and its output, fresh.
void freshRows(MetalBackend &backend, Buffers &b, const MoeShape &shape) {
  b.input = activations(uint64_t{kMaximumRows} * shape.hiddenSize);
  b.residual = activations(uint64_t{kMaximumRows} * shape.hiddenSize);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * shape.hiddenSize * 2, "moe-output");
}

// A step's buffers routing its decode lanes' rows, or none.
void verifyLanes(MetalBackend &backend, Buffers &b, const StepPlan &step) {
  b.moe.lanes = step.lanes;
  b.moe.laneRows =
      step.lanes ? upload(backend, step.blocks.data(), step.blocks.size() * sizeof(SplashLaneRows), "lane-rows")
                 : MetalBuffer{};
}

// The output rows of one MoE dispatch of `weights` over the first rows of a
// step's input, routing a decode step's lanes' verify blocks.
std::vector<uint16_t> runWeights(MetalBackend &backend, const BlockMoeWeights &weights, Buffers &b,
                                 const StepPlan &step, const char *expectedLoad = nullptr) {
  const MoePlan &plan = step.plan;
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  verifyLanes(backend, b, step);
  CommandGraph graph;
  splash::test::addMoeStep(graph, b.moe, weights, plan);
  if (expectedLoad) {
    bool found = false;
    for (const auto &dispatch : graph.dispatches()) {
      if (!dispatch.pipelineName.starts_with("moe_expert_load")) continue;
      require(dispatch.pipelineName == expectedLoad && dispatch.indirectThreadgroups.buffer &&
                  dispatch.addresses.writes && dispatch.threadgroups.x == 32 && dispatch.threadgroups.y == 8 &&
                  dispatch.threadgroups.z == 3 && dispatch.threadsPerThreadgroup.x == MOE_EXPERT_LOAD_THREADS,
              std::string("expected the 35B expert load grid for ") + expectedLoad + ", got " + dispatch.pipelineName);
      found = true;
    }
    require(found, "the streamed AF5 step did not schedule an expert load");
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
  return {output, output + uint64_t{plan.rows()} * plan.shape().hiddenSize};
}

// The chunk of `chunks` that holds `slot`, and the slot's place in it: the
// floor chunk below floorSlots, an elastic chunk from it on
// (metal/abi/MoE.h).
std::pair<uint32_t, uint32_t> chunkOf(const splash::ops::ExpertChunks &chunks, uint32_t slot) {
  if (slot < chunks.floorSlots()) return {0, slot};
  const uint32_t elastic = slot - chunks.floorSlots();
  return {1 + elastic / chunks.chunkSlots(), elastic % chunks.chunkSlots()};
}

// Every expert the last dispatch routed holds its slot's planes, in the
// slot's chunk, as the reference repacked them: those of every row of a
// prompt chunk, and of a decode step's lanes' rows (b.moe.laneRows), a row
// of no lane routing none.
bool slotsHoldTheirExperts(const Model &m, const BlockMoeWeights &streamed, const Buffers &b, const MoePlan &plan) {
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *table = static_cast<const uint32_t *>(streamed.slotTable.contents());
  const std::vector<MetalBuffer> &chunks = *streamed.chunks.planes();
  const BlockExpertProjection *resident[] = {&m.weights.gate, &m.weights.up, &m.weights.down};
  const auto *lanes = b.moe.lanes ? static_cast<const SplashLaneRows *>(b.moe.laneRows.contents()) : nullptr;
  const auto routed = [&](uint64_t row) {
    bool laid = !lanes;
    for (uint32_t lane = 0; lane < b.moe.lanes; ++lane)
      laid = laid || (row >= lanes[lane].first && row < uint64_t{lanes[lane].first} + lanes[lane].rows);
    return laid;
  };
  for (uint64_t route = 0; route < uint64_t{plan.rows()} * m.shape.routesPerToken(); ++route) {
    const uint32_t expert = selected[route];
    if (expert >= m.shape.experts || !routed(route / m.shape.routesPerToken())) continue;
    if (table[expert] >= streamed.slots) return false;
    const auto [chunk, local] = chunkOf(streamed.chunks, table[expert]);
    if (chunk >= streamed.chunks.liveChunks()) return false;
    for (size_t p = 0; p < 3; ++p) {
      const QuantizedSegment &experts = resident[p]->routed;
      const uint64_t rows = experts.outputSize / m.shape.experts;
      const splash::model::GgufPlaneBytes planes =
          splash::model::ggufPlaneBytes(kQuantFormats[experts.formatId], rows, experts.inputSize);
      const MetalBuffer *want[] = {&experts.plane0, &experts.plane1, &experts.meta};
      const uint64_t bytes[] = {planes.plane0, planes.plane1, planes.meta};
      for (size_t plane = 0; plane < 3; ++plane) {
        if (!bytes[plane]) continue;
        const MetalBuffer &region = chunks[uint64_t{chunk} * MOE_EXPERT_CHUNK_ADDRESSES + p * 3 + plane];
        const auto *got = static_cast<const uint8_t *>(region.contents()) + local * bytes[plane];
        const auto *wanted = static_cast<const uint8_t *>(want[plane]->contents()) + expert * bytes[plane];
        if (std::memcmp(got, wanted, bytes[plane])) return false;
      }
    }
  }
  return true;
}

// A format of experts and whether an MLX checkpoint stores them (its stored planes) rather than a GGUF.
using StreamedFormat = std::pair<int, bool>;
// GGUF experts, then an MLX checkpoint's: affine gate and up in 4 bits in groups of 32 and of 64 (mlx-lm's
// default), 3, 2 and 8 bits (and down in the next affine format that fits), mxfp4's and mxfp8's.
int streamedExperts(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory,
                    std::initializer_list<StreamedFormat> formatList = {
                        {IQ2S, false}, {IQ3S, false}, {IQ3XXS, false}, {Q4K, false}, {Q80, false}, {IQ4NL, false},
                        {MXFP4, false}, {Q20, false}, {GGUF_FMT_AF4G32, true}, {GGUF_FMT_AF4G64, true},
                        {GGUF_FMT_AF3G64, true}, {GGUF_FMT_AF2G64, true}, {GGUF_FMT_AF8G32, true}, {MXFP4, true},
                        {MXFP8, true}}) {
  int failures = 0;
  uint64_t decodePrefetched = 0;
  for (const auto [f, mlx] : formatList) {
    const Model m = makeModel(backend, shape, f, true);
    const std::string formats = formatNames(m) + (mlx ? " (MLX)" : "");
    ExpertFile file(m, directory / "experts.bin", mlx);
    const uint64_t slots = shape.experts + 3;
    ExpertStore store(backend, file.blocks, shape,
                      storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape));
    growToCap(store);
    require(store.stats().slots == slots, formats + ": the store holds another number of slots");
    std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
    for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
    Buffers b;
    const int before = failures;
    // Decode steps of one to four lanes, and of lanes that hold fewer rows
    // than their step, and prefill chunks of fresh rows, the two blocks
    // taking turns, so each block's load evicts the other's experts; the long
    // chunks' first blocks read the second's ahead, and the first blocks of
    // steps of at most a cycle's rows (9 and 27) predict it. A decode step's
    // blocks read the same rows, so the first block (the first layer)
    // predicts the second's routes exactly (both have the same router) and
    // reads them ahead.
    const StepPlan plans[] = {decodeStep(shape, 1), decodeStep(shape, 4), prefillStep(shape, 27),
                              prefillStep(shape, kMaximumRows), decodeStep(shape, 3), prefillStep(shape, 9),
                              shortLanesStep(shape), decodeStep(shape, 2), prefillStep(shape, 64)};
    uint32_t index = 0;
    std::array<uint64_t, 2> rounds{};
    for (const StepPlan &step : plans)
      for (uint32_t block = 0; block < 2; ++block, ++index) {
        rounds[step.lanes ? 1 : 0] += loadSteps(shape, step.plan.rows(), block == 0);
        const bool prefill = !step.lanes;
        if (block == 0 || prefill) freshRows(backend, b, shape);
        const std::string label = formats + (prefill ? " prefill rows=" : " decode rows=") +
                                  std::to_string(step.plan.rows()) + " block " + std::to_string(block);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, step);
        const std::vector<uint16_t> got = runWeights(backend, streamed[block], b, step);
        if (got != want) {
          printf("  %s: streamed experts' output differs from the resident experts' FAIL\n", label.c_str());
          ++failures;
        } else if (!slotsHoldTheirExperts(m, streamed[block], b, step.plan)) {
          printf("  %s: a routed expert's slot differs from its reference planes FAIL\n", label.c_str());
          ++failures;
        }
      }
    const ExpertStoreStats stats = store.stats();
    uint64_t loads = 0, routed = 0, read = 0;
    for (const ExpertStoreStats::Use &use : stats.uses) {
      loads += use.loads;
      routed += use.routed;
      read += use.read;
    }
    // Every projection is read from the file as it stores it, an MLX
    // format's planes or native rows, none built on the CPU: the store reads
    // a projection as stored where one of these finds it so (ExpertStore.cpp).
    for (const splash::model::gguf::StreamedExperts &experts : file.blocks.blocks)
      for (const splash::model::gguf::Repack &repack : experts.projections)
        if (!splash::model::storedPlanes(repack) && !splash::model::storedRepackRows(repack, 0, repack.rows)) {
          printf("  %s: a projection's experts are not read as the file stores them FAIL\n", formats.c_str());
          ++failures;
        }
    const ExpertStoreStats::Use &prefill = stats.uses[0], &decode = stats.uses[1];
    decodePrefetched += decode.prefetched;
    // A decode step's prediction names exactly the experts its next block's
    // load routes, a row of no lane's none (a prompt chunk's next block reads
    // fresh rows): where no decode step is a long chunk's, every expert a
    // decode step read ahead whole, that load found read ahead.
    const bool predictsAlone = !longChunk(shape, 4 * kLaneRows);
    if (loads != index || read <= stats.slots || stats.resident > stats.slots || routed < read || !prefill.loads ||
        !decode.loads || !prefill.prefetched || prefill.prefetched > prefill.read || decode.prefetched > decode.read ||
        prefill.readAhead < prefill.prefetched || decode.readAhead < decode.prefetched ||
        (predictsAlone && decode.readAhead != decode.prefetched) || !stats.failure.empty()) {
      printf("  %s: %llu loads routed %llu experts and read %llu (ahead: prefill %llu of %llu, decode %llu of %llu) "
             "into %llu slots%s%s FAIL\n",
             formats.c_str(), (unsigned long long)loads, (unsigned long long)routed, (unsigned long long)read,
             (unsigned long long)prefill.prefetched, (unsigned long long)prefill.readAhead,
             (unsigned long long)decode.prefetched, (unsigned long long)decode.readAhead,
             (unsigned long long)stats.slots, stats.failure.empty() ? "" : ", failed: ", stats.failure.c_str());
      ++failures;
    }
    // Every round of a load is one host step, whose round trip its command's
    // completion reported.
    for (size_t use = 0; use < 2; ++use)
      if (const ExpertStoreStats::Use &counted = stats.uses[use];
          counted.pickup.count != rounds[use] || counted.work.count != rounds[use] ||
          counted.resume.count != rounds[use]) {
        printf("  %s: %llu loads in %llu rounds reported %llu/%llu/%llu host-step round trips FAIL\n",
               formats.c_str(), (unsigned long long)counted.loads, (unsigned long long)rounds[use],
               (unsigned long long)counted.pickup.count, (unsigned long long)counted.work.count,
               (unsigned long long)counted.resume.count);
        ++failures;
      }
    printf("%-26s streamed decode B1-4, prefill 9/27/64/263 over two blocks: %llu of %llu routed experts read in "
           "%llu rounds (ahead: prefill %llu, decode %llu of %llu), %.1f MiB read, bitwise the resident "
           "experts' %s\n",
           formats.c_str(), (unsigned long long)read, (unsigned long long)routed,
           (unsigned long long)(rounds[0] + rounds[1]), (unsigned long long)prefill.prefetched,
           (unsigned long long)decode.prefetched, (unsigned long long)decode.read,
           double(prefill.readBytes + decode.readBytes) / (1 << 20), failures > before ? "FAIL" : "ok");
  }
  // The first block's prediction is exact, and the second block's load
  // follows it by two commands: some of its misses were read ahead whole.
  if (!decodePrefetched) {
    printf("  streamed decode steps never copied a predicted expert read ahead FAIL\n");
    ++failures;
  }
  return failures;
}

// A long prefill chunk's loads are recycled before the experts a decode step
// routed: three blocks share the slots of one block and the decode step's
// experts and three slots, and after a decode step of the last block two
// long chunks of the others load every expert of each, yet the same decode
// step reads nothing again (one recency order would evict its experts for
// the second chunk).
int streamedChunkOrder(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  StreamedBlocks blocks = file.blocks;
  blocks.blocks.push_back(blocks.blocks.front());
  Buffers b;
  const StepPlan decode = decodeStep(shape, 1);
  const StepPlan chunk = prefillStep(shape, kMaximumRows);
  freshRows(backend, b, shape);
  const std::vector<float> decodeInput = b.input, decodeResidual = b.residual;
  // The resident experts' routing of the decode rows.
  static_cast<void>(runWeights(backend, m.weights, b, decode));
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  std::set<uint32_t> routed;
  for (uint32_t route = 0; route < decode.plan.rows() * shape.routesPerToken(); ++route)
    if (selected[route] < shape.experts) routed.insert(selected[route]);
  const uint64_t slots = shape.experts + routed.size() + 3;
  ExpertStore store(backend, blocks, shape, storeOptions(arenaBytes(m, slots) + kSpareBytes, blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 3> streamed{m.weights, m.weights, m.weights};
  for (uint32_t block = 0; block < 3; ++block) store.bind(block, streamed[block]);
  int failures = 0;
  const auto run = [&](uint32_t block, const StepPlan &plan, const std::string &label) {
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    if (runWeights(backend, streamed[block], b, plan) != want) {
      printf("  streamed chunk order, %s: output differs from the resident experts' FAIL\n", label.c_str());
      ++failures;
    }
  };
  const auto decodeAgain = [&](const std::string &label) {
    b.input = decodeInput;
    b.residual = decodeResidual;
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
    b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    run(2, decode, label);
  };
  decodeAgain("decode step");
  const uint64_t decodeRead = store.stats().uses[1].read;
  freshRows(backend, b, shape);
  run(0, chunk, "first chunk");
  freshRows(backend, b, shape);
  run(1, chunk, "second chunk");
  decodeAgain("decode step again");
  const ExpertStoreStats stats = store.stats();
  const uint64_t again = stats.uses[1].read - decodeRead;
  if (stats.slots != slots || decodeRead != routed.size() || again) {
    printf("  streamed chunk order: %llu slots, the decode step read %llu of %zu experts, again %llu FAIL\n",
           (unsigned long long)stats.slots, (unsigned long long)decodeRead, routed.size(), (unsigned long long)again);
    ++failures;
  }
  printf("streamed experts: a decode step's %zu experts outlive two long chunks of other blocks in %llu slots %s\n",
         routed.size(), (unsigned long long)slots, failures ? "FAIL" : "ok");
  return failures;
}

// Steps of one block that share a load and the scratch their expert passes
// gather into and write, as the chunks of a layer-major prefill group do
// (QwenTarget::addPrefillLayers, model::targetGroupTensor): each routes into
// routing scratch of its own, one load of their rows' rounds stages the union
// of their experts beside the first step's work on the experts resident
// before it, and each step's work then runs through its combine before the
// next step's begins, which gives the resident experts' bits. The two blocks
// take turns, so each union evicts the other block's experts; each load
// counts once.
int streamedUnionLoads(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  int failures = 0;
  for (const Fmt f : {Q4K, IQ3XXS}) {
    const Model m = makeModel(backend, shape, f, true);
    ExpertFile file(m, directory / "experts.bin");
    const uint64_t slots = shape.experts + 3;
    ExpertStore store(backend, file.blocks, shape,
                      storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape));
    growToCap(store);
    std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
    for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
    constexpr std::array<uint32_t, 3> kRows{kMaximumRows, 27, 9};
    std::array<Buffers, kRows.size()> steps;
    std::vector<StepPlan> plans;
    for (const uint32_t rows : kRows) plans.push_back(prefillStep(shape, rows));
    const int before = failures;
    for (uint32_t turn = 0; turn < 4; ++turn) {
      // Qwen4-35B reuses the gathered rows for expert output, and each
      // chunk's FFN input for the combined branch. Keep the resident
      // reference separate. The last turn mixes M64, M8 and narrow steps.
      const bool reuse = turn >= 2 && shape.experts == 256 && shape.expertsPerToken == 8;
      if (reuse && turn == 3) {
        plans[0].plan = MoE::plan(shape, kRows[0], {.expertTile = MoeExpertTile::M64});
        for (size_t i = 1; i < plans.size(); ++i)
          plans[i].plan = MoE::plan(shape, kRows[i], {.expertTile = MoeExpertTile::M8});
      }
      const uint32_t block = turn % 2;
      std::vector<std::vector<uint16_t>> want;
      std::vector<MoeLoadPart> parts;
      for (size_t step = 0; step < steps.size(); ++step) {
        Buffers &b = steps[step];
        freshRows(backend, b, shape);
        want.push_back(runWeights(backend, m.weights, b, plans[step]));
        std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
        parts.push_back({&b.moe, &plans[step].plan});
      }
      if (reuse) {
        for (auto &b : steps) b.moe.output = b.moe.input;
        auto &scratch = steps[0].moe.scratch;
        const auto live = scratch.expertOutput.sizeBytes();
        require(live < scratch.groupedInput.sizeBytes(), "the staged gather needs a padded fragment");
        scratch.expertOutput = backend.view(scratch.groupedInput, 0, live);
        std::memset(static_cast<uint8_t *>(scratch.groupedInput.contents()) + live, 0x7b,
                    scratch.groupedInput.sizeBytes() - live);
      }
      // The first step's, of the most rows, is the scratch they share.
      for (size_t step = 1; step < steps.size(); ++step)
        for (const auto shared :
             {&MoeScratch::groupedInput, &MoeScratch::expertIntermediate, &MoeScratch::expertOutput})
          steps[step].moe.scratch.*shared = steps[0].moe.scratch.*shared;
      const ExpertStoreStats::Use used = store.stats().uses[0];
      CommandGraph graph;
      for (size_t step = 0; step < steps.size(); ++step)
        MoE::addRouting(graph, steps[step].moe, streamed[block], plans[step].plan);
      store.addLoad(graph, parts, block,
                    [&] { MoE::addResident(graph, steps[0].moe, streamed[block], plans[0].plan); });
      for (size_t step = 0; step < steps.size(); ++step) {
        if (step) MoE::addResident(graph, steps[step].moe, streamed[block], plans[step].plan);
        MoE::addRouted(graph, steps[step].moe, streamed[block], plans[step].plan);
      }
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      if (reuse) {
        const auto &s = steps[0].moe.scratch;
        const auto *bytes = static_cast<const uint8_t *>(s.groupedInput.contents());
        require(std::all_of(bytes + s.expertOutput.sizeBytes(), bytes + s.groupedInput.sizeBytes(),
                            [](uint8_t value) { return value == 0x7b; }),
                "a staged expert wrote past its live gathered rows");
      }
      for (size_t step = 0; step < steps.size(); ++step) {
        const auto *output = static_cast<const uint16_t *>(steps[step].moe.output.contents());
        if (!std::equal(want[step].begin(), want[step].end(), output) ||
            !slotsHoldTheirExperts(m, streamed[block], steps[step], plans[step].plan)) {
          printf("  %s block %u step of %u rows: a union load's output or slots differ from the resident "
                 "experts' FAIL\n",
                 fmtName(f), block, kRows[step]);
          ++failures;
        }
      }
      const ExpertStoreStats::Use &use = store.stats().uses[0];
      const uint32_t rounds = loadSteps(shape, kRows[0] + kRows[1] + kRows[2], block == 0);
      if (use.loads != used.loads + 1 || use.pickup.count != used.pickup.count + rounds) {
        printf("  %s: a union load counted %llu loads in %llu host steps, not %u FAIL\n", fmtName(f),
               (unsigned long long)(use.loads - used.loads),
               (unsigned long long)(use.pickup.count - used.pickup.count), rounds);
        ++failures;
      }
    }
    printf("%-20s streamed union loads of three steps (263/27/9 rows) over shared expert scratch, two blocks in "
           "turn, one load each: bitwise the resident experts' %s\n",
           fmtName(f), failures > before ? "FAIL" : "ok");
  }
  return failures;
}

// The AF5G64 routed and AF8G128 shared experts of a smaller Qwen-shaped
// block. Two chunks route before a single load and reuse expert scratch.
// The first tests the usual M32 descriptors, the second both M64 strips.
void streamedInt8(MetalBackend &backend, const std::filesystem::path &directory) {
  const splash::ops::Linear linear(backend.capabilities(), splash::ops::Int8Activations::On,
                                  splash::ops::StepKind::Prefill);
  require(linear.calibration().projection.prefillInt8, "INT8 prefill is unavailable");
  constexpr MoeShape shape{.hiddenSize = 256, .experts = 16, .expertsPerToken = 4,
                           .expertIntermediateSize = 512, .int8Experts = true};
  const auto af5 = fmtNamed("af5g64"), af8 = fmtNamed("af8g128");
  const auto m = makeModel(backend, shape, std::array{af5, af5, af5, af8, af8, af8});
  ExpertFile file(m, directory / "int8-experts.bin", true);
  ExpertStore store(backend, file.blocks, shape,
                    storeOptions(arenaBytes(m, shape.experts + 3) + kSpareBytes, file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t b = 0; b < streamed.size(); ++b) store.bind(b, streamed[b]);
  const std::array plans{
      StepPlan{MoE::plan(shape, kMaximumRows, {.expertTile = MoeExpertTile::M32, .int8Passes = true})},
      StepPlan{MoE::plan(shape, 77, {.expertTile = MoeExpertTile::M64, .int8Passes = true})}};
  std::array<Buffers, 2> steps;
  std::array<MoeScratch, 2> reference;
  std::array<std::vector<uint16_t>, 2> expected;
  std::array<MoeLoadPart, 2> parts;
  for (size_t i = 0; i < steps.size(); ++i) {
    freshRows(backend, steps[i], shape);
    expected[i] = runWeights(backend, m.weights, steps[i], plans[i]);
    reference[i] = steps[i].moe.scratch;
    parts[i] = {&steps[i].moe, &plans[i].plan};
  }
  constexpr std::array blocks{0u, 0u, 1u, 0u, 0u};
  for (size_t turn = 0; turn < blocks.size(); ++turn) {
    const uint32_t block = blocks[turn];
    const auto &weights = streamed[block];
    CommandGraph graph;
    for (size_t i = 0; i < steps.size(); ++i) {
      auto &b = steps[i].moe;
      allocate(backend, steps[i], plans[i].plan);
      std::memset(b.output.contents(), 0xff, b.output.sizeBytes());
      if (i)
        for (const auto field : {&MoeScratch::groupedInput, &MoeScratch::expertIntermediate, &MoeScratch::expertOutput})
          b.scratch.*field = steps[0].moe.scratch.*field;
      b.inputQuantized = (turn + i) % 2;
      // On the partial and warm splits combine over the BF16 input.
      // The following turn needs the original BF16 values again.
      if (turn >= 3) b.output = b.input;
      if (b.inputQuantized) {
        // Keep the reference independent so the post-dispatch comparison catches writes to a prepared table.
        for (const auto field : {&MoeScratch::inputCodes, &MoeScratch::inputScales}) {
          const auto &expectedTable = reference[i].*field;
          const auto &prepared = b.scratch.*field;
          require(prepared.sizeBytes() == expectedTable.sizeBytes(), "prepared input table size differs");
          std::memcpy(prepared.contents(), expectedTable.contents(), prepared.sizeBytes());
        }
      }
      MoE::addRouting(graph, b, weights, plans[i].plan);
    }
    auto &first = steps[0].moe;
    auto &count = *static_cast<MoeTileCount *>(first.scratch.tileCount.contents());
    if (!turn) {
      // Even a cold block normally has its shared tiles in the first
      // range. Move them into the second for this run alone. Keep the
      // descriptors, rows and full count intact for the real store.
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      graph = CommandGraph{};
      count.resident = count.resident_gate_up_grid[1] = count.resident_down_grid[1] = 0;
      count.loaded_gate_up_grid[1] = count.loaded_down_grid[1] = count.tiles;
    }
    store.addLoad(graph, parts, block, [&] { MoE::addResident(graph, first, weights, plans[0].plan); });
    for (size_t i = 0; i < steps.size(); ++i) {
      if (i) MoE::addResident(graph, steps[i].moe, weights, plans[i].plan);
      MoE::addRouted(graph, steps[i].moe, weights, plans[i].plan);
    }
    const auto command = graph.command();
    const auto &load = command.events.front();
    const auto passes = command.dispatches;
    require(load.beside == (first.inputQuantized ? 2u : 3u), "unexpected resident dispatch count");
    require(std::ranges::count(passes, "gguf_prefill_int8_quantize", &splash::metal::ComputeDispatch::pipelineName) == 1,
            "the one unprepared chunk needs exactly one quantization");
    const size_t gate = load.before + load.beside - 2;
    require(passes[gate].buffers[10].buffer.sameView(first.scratch.expertSlots) &&
                passes[gate + 1].buffers[6].buffer.sameView(first.scratch.expertSlots) &&
                passes[gate].indirectThreadgroups.offsetBytes == offsetof(MoeTileCount, resident_gate_up_grid) &&
                passes[gate + 1].indirectThreadgroups.offsetBytes == offsetof(MoeTileCount, resident_down_grid),
            "resident grids or slot snapshot differ");
    if (!first.inputQuantized)
      require(passes[load.before].pipelineName == "gguf_prefill_int8_quantize", "input not prepared before grid");
    static_cast<void>(backend.submitCommandAsync(command).wait());
    const uint32_t shared = (kMaximumRows + 31) / 32;
    if (!turn) require(count.resident == 0, "synthetic empty resident grid");
    if (turn == 1 || turn == 4) require(count.resident == count.tiles, "warm block missed an expert");
    if (turn == 2) require(count.resident == shared && count.tiles > shared, "cold grid split");
    if (turn == 3) require(count.resident > shared && count.resident < count.tiles, "partial grid split");
    for (size_t i = 0; i < steps.size(); ++i) {
      const auto &b = steps[i].moe;
      const auto &s = b.scratch;
      require(!std::memcmp(s.inputCodes.contents(), reference[i].inputCodes.contents(), s.inputCodes.sizeBytes()) &&
                  !std::memcmp(s.inputScales.contents(), reference[i].inputScales.contents(), s.inputScales.sizeBytes()),
              "streamed input table differs");
      require(std::equal(expected[i].begin(), expected[i].end(), static_cast<const uint16_t *>(b.output.contents())),
              "streamed INT8 output differs from resident");
      require(slotsHoldTheirExperts(m, weights, steps[i], plans[i].plan), "streamed INT8 slot contents differ");
      if (turn == 3) steps[i].moe.input = bfloatBuffer(backend, steps[i].input, "moe-input");
    }
    printf("INT8 step %zu, %u/%u resident tiles, %s first chunk, two outputs bitwise equal\n",
           turn, count.resident, count.tiles, first.inputQuantized ? "prepared" : "quantized");
  }
}

// Once armed, the command buffer that raises a command's first host step's
// event (its value 1) never raises it and fails once it ends, as a buffer the
// GPU faults in, or whose wait Metal times out, does.
std::atomic<bool> faultFirstStep{false};
std::atomic<void *> faulted{nullptr};
IMP originalSignal = nullptr, originalStatus = nullptr, originalError = nullptr;

void signalUnlessFaulted(id command, SEL selector, id<MTLSharedEvent> event, uint64_t value) {
  if (value != 1 || !faultFirstStep.exchange(false)) {
    reinterpret_cast<void (*)(id, SEL, id<MTLSharedEvent>, uint64_t)>(originalSignal)(command, selector, event, value);
    return;
  }
  [command addCompletedHandler:^(id<MTLCommandBuffer> ended) {
    faulted.store((__bridge void *)ended);
  }];
}

MTLCommandBufferStatus faultedStatus(id command, SEL selector) {
  if ((__bridge void *)command == faulted.load()) return MTLCommandBufferStatusError;
  return reinterpret_cast<MTLCommandBufferStatus (*)(id, SEL)>(originalStatus)(command, selector);
}

NSError *faultedError(id command, SEL selector) {
  if ((__bridge void *)command == faulted.load())
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorTimeout
                           userInfo:@{NSLocalizedDescriptionKey : @"test timeout before a load's first round"}];
  return reinterpret_cast<NSError *(*)(id, SEL)>(originalError)(command, selector);
}

// A command buffer that fails before a load's first round (a GPU fault, or a
// wait Metal times out) leaves the round unrun: the load's later rounds do
// not run either, and the command fails with that buffer's error alone, not
// with a round of the load following another block's load. Block 0's long
// chunk loads, then block 1's, in rounds, with the buffer before its first
// round failing.
int streamedFaultBeforeRound(const std::string &metallibPath, const MoeShape &shape,
                             const std::filesystem::path &directory) {
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  Buffers b;
  freshRows(backend, b, shape);
  const StepPlan chunk = prefillStep(shape, kMaximumRows);
  static_cast<void>(runWeights(backend, streamed[0], b, chunk));
  std::string error;
  {
    id<MTLCommandBuffer> command = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
    MethodReplacement signal(command, @selector(encodeSignalEvent:value:),
                             reinterpret_cast<IMP>(signalUnlessFaulted));
    originalSignal = signal.original;
    MethodReplacement status(command, @selector(status), reinterpret_cast<IMP>(faultedStatus));
    originalStatus = status.original;
    MethodReplacement failure(command, @selector(error), reinterpret_cast<IMP>(faultedError));
    originalError = failure.original;
    faultFirstStep = true;
    try {
      static_cast<void>(runWeights(backend, streamed[1], b, chunk));
    } catch (const MetalBackendError &caught) {
      error = caught.what();
    }
  }
  faultFirstStep = false;
  faulted.store(nullptr);
  const uint32_t rounds = loadSteps(shape, chunk.plan.rows(), false);
  if (rounds < 2 || error.find("test timeout before a load's first round") == std::string::npos ||
      error.find("host step failed") != std::string::npos) {
    printf("  a buffer that failed before block 1's load of %u rounds failed its command with \"%s\" FAIL\n", rounds,
           error.c_str());
    return 1;
  }
  printf("streamed experts: a buffer that fails before a load's first round fails its command alone, the load's %u "
         "rounds not run ok\n",
         rounds);
  return 0;
}

// A size of one block in a format of its own (a layer a dynamic quantization
// gave other formats) holds every one of its experts: the store reads them
// when it is built and again when it is restored, and that block's steps
// load nothing (no host step, no read), while each load of the streamed size
// runs its rounds. It is its floor chunk alone: under a largest buffer of
// exactly its experts' bytes the store takes it, and under one a byte
// smaller refuses it. Each step gives the resident experts' bits.
int streamedLoneBlockSize(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model trunk = makeModel(backend, shape, Q4K, true), head = makeModel(backend, shape, Q80, true);
  ExpertFile trunkFile(trunk, directory / "trunk.bin"), headFile(head, directory / "head.bin");
  StreamedBlocks blocks = trunkFile.blocks;
  blocks.blocks.push_back(headFile.blocks.blocks.front());
  blocks.checks.push_back(headFile.blocks.checks.front());
  const uint64_t trunkSlots = shape.experts + 3;
  ExpertStoreOptions options =
      storeOptions(arenaBytes(trunk, trunkSlots) + arenaBytes(head, shape.experts) + kSpareBytes, blocks, shape);
  options.bufferBytes = arenaBytes(head, shape.experts) - 1;
  splash::test::rejects([&] { ExpertStore refused(backend, blocks, shape, options); },
                        "more than the device's largest buffer",
                        "a size of one block larger than the largest buffer was taken");
  ++options.bufferBytes;
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  require(store.stats().slots == trunkSlots + shape.experts && store.stats().resident == shape.experts,
          "a size of one block holds another number of slots, or not every expert of its block");
  std::array<BlockMoeWeights, 3> streamed{trunk.weights, trunk.weights, head.weights};
  for (uint32_t block = 0; block < 3; ++block) store.bind(block, streamed[block]);
  require(streamed[0].stream && streamed[1].stream && !streamed[2].stream,
          "a block of a size of one block streams, or a streamed block does not");
  const splash::ops::ExpertChunks &lone = streamed[2].chunks;
  require(lone.planes()->size() == MOE_EXPERT_CHUNK_ADDRESSES && lone.floorSlots() == shape.experts,
          "a size of one block is not its floor chunk alone");
  const StepPlan chunk = prefillStep(shape, kMaximumRows);
  const StepPlan decode = decodeStep(shape, 1);
  int failures = 0;
  const struct Step {
    uint32_t block;
    const StepPlan *plan;
    bool restores; // after a release and a restore of the store
  } steps[] = {{0, &chunk, false}, {2, &chunk, false}, {2, &decode, false},
               {1, &chunk, false}, {2, &chunk, true},  {0, &decode, false}};
  for (const Step &step : steps) {
    if (step.restores) {
      store.release();
      require(store.restore(splash::test::admitAll) && store.stats().resident == shape.experts,
              "a restored store does not hold every expert of a size of one block");
    }
    const Model &m = step.block == 2 ? head : trunk;
    Buffers b;
    freshRows(backend, b, shape);
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, *step.plan);
    const ExpertStoreStats before = store.stats();
    const std::vector<uint16_t> got = runWeights(backend, streamed[step.block], b, *step.plan);
    const ExpertStoreStats after = store.stats();
    uint64_t hostSteps = 0, read = 0;
    for (size_t use = 0; use < 2; ++use) {
      hostSteps += after.uses[use].pickup.count - before.uses[use].pickup.count;
      read += after.uses[use].read - before.uses[use].read;
    }
    if (got != want || !slotsHoldTheirExperts(m, streamed[step.block], b, step.plan->plan) ||
        hostSteps != (step.block == 2 ? 0 : loadSteps(shape, step.plan->plan.rows(), step.block == 0)) ||
        (step.block == 2 && read)) {
      printf("  block %u%s: %llu host steps read %llu experts, or its output or slots differ from the resident "
             "experts' FAIL\n",
             step.block, step.restores ? " after a restore" : "", (unsigned long long)hostSteps,
             (unsigned long long)read);
      ++failures;
    }
  }
  printf("streamed experts beside a size of one block, which holds every expert and loads none, before and after "
         "a restore: bitwise the resident experts' %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// Long prefill chunks load in rounds through half the staging each, the
// readers reading the next round's experts ahead into the other half while
// the GPU repacks, and after the last round the next block's: a store of
// two blocks' slots holds both blocks' experts, so a decode step of the first
// chunk's rows after the chunks reads nothing. A release while the
// read-ahead of the second block's experts runs ends it: the chunks after the
// restore read every expert they route again, and so does a decode step of 64
// rows after another release, four lanes of 16 rows, in the rounds its rows
// take. Each step gives the resident experts' bits, and each load's host
// steps are its rounds.
int streamedRounds(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const StepPlan decode = decodeStep(shape, 1);
  const StepPlan wideDecode = decodeStep(shape, splash::model::ExecutionLimits::maximumBatchWidth, 16);
  const StepPlan chunk = prefillStep(shape, kMaximumRows);
  int failures = 0;
  const struct Step {
    uint32_t block;
    const StepPlan &plan;
    bool releases; // before the step, while the read-ahead of a step before runs
    bool reads;    // every expert it routes, of fresh rows; else none, of the first chunk's rows
  } steps[] = {{0, chunk, false, true},  {1, chunk, false, true}, {0, decode, false, false},
               {0, chunk, true, true},   {1, chunk, true, true},  {0, wideDecode, true, true}};
  Buffers b;
  std::vector<float> firstInput, firstResidual;
  for (const Step &step : steps) {
    if (step.releases) {
      store.release();
      require(store.restore(splash::test::admitAll), "the store was not restored");
    }
    const StepPlan &plan = step.plan;
    if (step.reads) {
      freshRows(backend, b, shape);
      if (firstInput.empty()) {
        firstInput = b.input;
        firstResidual = b.residual;
      }
    } else {
      b.input = firstInput;
      b.residual = firstResidual;
      b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
      b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    }
    const size_t useIndex = plan.lanes ? 1 : 0;
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    const ExpertStoreStats::Use used = store.stats().uses[useIndex];
    const std::vector<uint16_t> got = runWeights(backend, streamed[step.block], b, plan);
    const ExpertStoreStats::Use &use = store.stats().uses[useIndex];
    const uint64_t hostSteps = use.pickup.count - used.pickup.count, read = use.read - used.read,
                   routed = use.routed - used.routed;
    const uint32_t rounds = loadSteps(shape, plan.plan.rows(), step.block == 0);
    if (got != want || !slotsHoldTheirExperts(m, streamed[step.block], b, plan.plan) || hostSteps != rounds ||
        read != (step.reads ? routed : 0) || !store.stats().failure.empty()) {
      printf("  block %u %s of %u rows%s: %llu host steps of %u rounds, %llu of %llu routed experts read, or its "
             "output or slots differ from the resident experts' FAIL\n",
             step.block, plan.lanes ? "decode step" : "chunk", plan.plan.rows(),
             step.releases ? " after a release" : "", (unsigned long long)hostSteps, rounds, (unsigned long long)read,
             (unsigned long long)routed);
      ++failures;
    }
  }
  printf("streamed experts loading long chunks in %u rounds through a staging of %llu KiB, across a release, and a "
         "decode step of %u rows in %u: bitwise the resident experts' %s\n",
         loadSteps(shape, chunk.plan.rows(), false), (unsigned long long)(store.stats().stagingBytes >> 10),
         wideDecode.plan.rows(), loadSteps(shape, wideDecode.plan.rows(), true), failures ? "FAIL" : "ok");
  return failures;
}

// A read that fails twice fails a load only when the load routes its
// expert. Of two blocks, the second reads a file whose last bytes were cut,
// so its last expert's rows cannot be read (and those whose rows,
// widened to whole pages, end past the cut). A decode step of the first
// block predicts the second block's routes and reads them ahead, the last
// expert among them, which fails; a chunk of the second block that routes
// none of the experts cut runs as the resident experts do, and the store
// reports no failure; the store then gives a chunk above its floor back. A
// chunk that routes the last expert fails its command and frees the slots it
// claimed; the store, which holds its failure, then neither gives another
// chunk back nor would take one; the backend refuses every later command,
// and the store keeps its failure.
int streamedReadFailures(const std::string &metallibPath, const MoeShape &shape,
                         const std::filesystem::path &directory) {
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile intact(m, directory / "intact.bin"), cut(m, directory / "cut.bin");
  StreamedBlocks blocks;
  blocks.blocks = {intact.blocks.blocks.front(), cut.blocks.blocks.front()};
  const uint64_t slots = 2 * shape.experts;
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots), blocks, shape);
  options.floorBytes = ExpertStore::fixedBytes(blocks, shape) + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  // The down rows are the file's last: cut half of the last expert's.
  const uint64_t fileBytes = std::filesystem::file_size(cut.path);
  const uint64_t downBytes = m.routed[2].native.size() / shape.experts;
  std::filesystem::resize_file(cut.path, fileBytes - downBytes / 2);
  const uint64_t downStart = fileBytes - m.routed[2].native.size();
  constexpr uint64_t kPage = 16 << 10;
  std::set<uint32_t> unreadable;
  for (uint32_t expert = 0; expert < shape.experts; ++expert)
    if ((downStart + (expert + 1) * downBytes + kPage - 1) / kPage * kPage > fileBytes - downBytes / 2)
      unreadable.insert(expert);
  // Fresh rows until the resident experts' routing of `plan`'s rows routes
  // the last expert or, with !last, none of the unreadable ones.
  const auto rowsRouting = [&](Buffers &b, const StepPlan &plan, bool last) {
    for (int attempt = 0; attempt < 1000; ++attempt) {
      freshRows(backend, b, shape);
      static_cast<void>(runWeights(backend, m.weights, b, plan));
      const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      bool routesLast = false, routesUnreadable = false;
      for (uint64_t route = 0; route < uint64_t{plan.plan.rows()} * shape.routesPerToken(); ++route) {
        routesLast |= selected[route] == shape.experts - 1;
        routesUnreadable |= unreadable.contains(selected[route]);
      }
      if (last ? routesLast : !routesUnreadable) return;
    }
    throw std::runtime_error("no rows route as the test needs");
  };
  int failures = 0;
  const StepPlan decode = decodeStep(shape, 1), row = prefillStep(shape, 1);
  Buffers b;
  // The first block's decode step twice: the second finds its experts
  // resident and reads the predicted ones ahead into all but its places.
  rowsRouting(b, decode, true);
  for (int pass = 0; pass < 2; ++pass) static_cast<void>(runWeights(backend, streamed[0], b, decode));
  rowsRouting(b, row, false);
  const std::vector<uint16_t> want = runWeights(backend, m.weights, b, row);
  if (runWeights(backend, streamed[1], b, row) != want || !store.stats().failure.empty()) {
    printf("  streamed read failures: a chunk that routes no expert cut differs or fails (%s) FAIL\n",
           store.stats().failure.c_str());
    ++failures;
  }
  if (!store.releaseAboveFloor() || !store.releaseAboveFloor()) {
    printf("  streamed read failures: the store above its floor gave no chunk back before the failed load FAIL\n");
    ++failures;
  }
  const uint64_t resident = store.stats().resident;
  rowsRouting(b, row, true);
  std::string error;
  try {
    static_cast<void>(runWeights(backend, streamed[1], b, row));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  const ExpertStoreStats stats = store.stats();
  // The store refuses to shrink or grow while it holds a failure: it gives
  // no chunk back, though some lie above its floor, and would take none
  // back, though it gave some.
  if (store.releaseAboveFloor() || store.stats().growUnitBytes || store.stats().chunks != stats.chunks ||
      stats.chunks <= 1) {
    printf("  streamed read failures: the store gave a chunk back or would take one after a failed load FAIL\n");
    ++failures;
  }
  if (error.find("host step failed") == std::string::npos || stats.failure.find("truncated") == std::string::npos ||
      stats.resident != resident) {
    printf("  streamed read failures: a chunk that routes the expert cut did not fail its command (%s), the store "
           "reports \"%s\", or %llu experts are resident, not %llu FAIL\n",
           error.c_str(), stats.failure.c_str(), (unsigned long long)stats.resident, (unsigned long long)resident);
    ++failures;
  }
  error.clear();
  try {
    static_cast<void>(runWeights(backend, streamed[0], b, row));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  if (error.empty() || store.stats().failure.find("truncated") == std::string::npos) {
    printf("  streamed read failures: a load after a failed one ran, or the store forgot its failure FAIL\n");
    ++failures;
  }
  printf("streamed experts: a failed read ahead of an expert no load routes fails nothing; a failed read of a routed "
         "expert fails its command, and the store keeps its failure %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// A store refuses memory a byte short of a block's slots beside its staging
// and tables, and takes exactly that much.
int streamedRefusal(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  ExpertStoreOptions options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
  --options.memoryBytes;
  std::string refusal;
  try {
    ExpertStore refused(backend, file.blocks, shape, options);
  } catch (const std::invalid_argument &error) {
    refusal = error.what();
  }
  ++options.memoryBytes;
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  if (refusal.find("holds fewer slots") == std::string::npos || store.stats().slots != shape.experts) {
    printf("streamed experts: memory a byte short of a block's slots was not refused (%s), or exactly enough holds "
           "%llu slots FAIL\n",
           refusal.c_str(), (unsigned long long)store.stats().slots);
    return 1;
  }
  printf("streamed experts: memory a byte short of a block's slots is refused, exactly enough taken ok\n");
  return 0;
}

// A size keeps its slots in a floor chunk and elastic chunks of about
// ExpertStoreOptions::elasticChunkBytes: two blocks, in memory for both
// blocks' experts but three, with elastic chunks of a fourteenth of those
// slots' bytes, take them in a floor chunk of the floor share, more than a
// block's experts, and three elastic chunks of fewer slots than the floor,
// the last holding fewer, which together take the bytes of one chunk of them
// all and which the blocks share. Decode steps of one to four lanes and
// prefill chunks, the blocks taking turns so that their slots recycle across
// the chunks, give the resident experts' bits, their slots holding their planes
// (gate and up in Q5_K, whose second plane every chunk holds a region of),
// before and after a release, a restore and regrows, the blocks' experts
// sitting in more than one chunk.
int streamedChunks(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q5K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - 3, arena = arenaBytes(m, slots);
  ExpertStoreOptions options = storeOptions(arena + kSpareBytes, file.blocks, shape);
  options.elasticChunkBytes = arenaBytes(m, slots / 14);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const splash::ops::ExpertChunks &chunks = streamed[0].chunks;
  const uint64_t count = chunks.planes()->size() / MOE_EXPERT_CHUNK_ADDRESSES;
  const uint64_t floorSlots = chunks.floorSlots(), chunkSlots = chunks.chunkSlots();
  const uint64_t elastic = slots > floorSlots ? slots - floorSlots : 0;
  uint64_t chunkBytes = arenaBytes(m, std::min(floorSlots, slots));
  for (uint64_t first = floorSlots; first < slots; first += chunkSlots)
    chunkBytes += arenaBytes(m, std::min(chunkSlots, slots - first));
  int failures = 0;
  if (store.stats().slots != slots || count != 4 || floorSlots <= shape.experts || chunkSlots >= floorSlots ||
      !elastic || elastic % chunkSlots == 0 || count != 1 + (elastic + chunkSlots - 1) / chunkSlots ||
      streamed[1].chunks.planes() != chunks.planes() || chunkBytes != arena || store.stats().arenaBytes != arena) {
    printf("  chunks: %llu slots in a floor of %llu and %llu chunks in all of %llu slots, %llu bytes (%llu), not "
           "%llu slots in a floor of more than a block's experts and three smaller elastic chunks ending in a "
           "partial one, of %llu bytes FAIL\n",
           (unsigned long long)store.stats().slots, (unsigned long long)floorSlots, (unsigned long long)count,
           (unsigned long long)chunkSlots, (unsigned long long)store.stats().arenaBytes,
           (unsigned long long)chunkBytes, (unsigned long long)slots, (unsigned long long)arena);
    ++failures;
  }
  std::vector<StepPlan> plans;
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) plans.push_back(decodeStep(shape, lanes));
  for (const uint32_t rows : {9u, 64u, kMaximumRows}) plans.push_back(prefillStep(shape, rows));
  Buffers b;
  for (const bool restored : {false, true}) {
    if (restored) {
      // The restore takes the floor chunk back; regrows take the rest.
      store.release();
      require(store.restore(splash::test::admitAll), "the chunked store did not restore");
      while (store.stats().growUnitBytes)
        require(static_cast<bool>(store.growTowardCap(splash::test::admitAll)), "a regrow after a restore was refused");
    }
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan)) {
          printf("  chunks%s, block %u, %u rows: output or slots differ from the resident experts' FAIL\n",
                 restored ? " after a restore" : "", block, plan.plan.rows());
          ++failures;
        }
      }
  }
  // The blocks' resident experts sit in more than one chunk.
  std::set<uint32_t> named;
  for (const BlockMoeWeights &weights : streamed)
    for (uint32_t expert = 0; expert < shape.experts; ++expert)
      if (const uint32_t slot = static_cast<const uint32_t *>(weights.slotTable.contents())[expert];
          slot != MOE_SLOT_ABSENT)
        named.insert(chunkOf(chunks, slot).first);
  if (named.size() < 2) {
    printf("  chunks: the resident experts sit in one chunk FAIL\n");
    ++failures;
  }
  printf("streamed experts in a floor of %llu slots and %llu chunks in all of %llu, the last of fewer: bitwise the "
         "resident experts', through a restore %s\n",
         (unsigned long long)floorSlots, (unsigned long long)count, (unsigned long long)chunkSlots,
         failures ? "FAIL" : "ok");
  return failures;
}

// A size gives its elastic chunks back one at a time, the last live first, down
// to its floor, and takes them back: two blocks in memory for both blocks'
// experts but an eighth of a block's, with a floor of a block's experts
// (ExpertStoreOptions::floorBytes) and elastic chunks of an eighth of those
// slots' bytes. Each chunk given back returns its bytes; the experts it held
// that fit move below it, a shrink reads nothing, the store keeps as many
// experts as the live slots hold, no slot table names a slot past them, and
// both blocks' chunks name the live chunks alone, one list per count of them
// (the backend refuses a command whose address table reaches memory given
// back). Decode steps and prefill chunks after each step give the resident
// experts' bits, their slots holding their planes. A chunk also goes while a
// read-ahead of the next block's experts still reads into the staging, at once
// after the command whose last host step started it (a long chunk's read of the
// next block, a decode step's of the experts its prediction names), and the
// next block's load takes over what it read where the compaction left its
// slots. At the floor nothing more goes. An idle release after the shrinks
// releases the live chunks and counts none live, and a restore takes back the
// floor chunk and the staging alone, in one admission, leaving the next chunk
// to grow, which regrows take a chunk each; a refused regrow leaves its chunk
// released, granted ones add free slots up to the cap and read nothing; and a
// release to the floor gives every chunk above it back at once.
int streamedElastic(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q5K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = fixed + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  const splash::ops::ExpertChunks &chunks = streamed[0].chunks;
  const uint32_t capChunks = chunks.chunks();
  const uint64_t floorSlots = chunks.floorSlots(), chunkSlots = chunks.chunkSlots();
  // The slots the first `live` chunks hold.
  const auto slotsOf = [&](uint32_t live) {
    return live ? std::min<uint64_t>(slots, floorSlots + uint64_t{live - 1} * chunkSlots) : 0;
  };
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  elastic chunks %s FAIL\n", what.c_str());
    ++failures;
  };
  ExpertStoreStats stats = store.stats();
  if (capChunks < 3 || stats.capChunks != capChunks || stats.chunks != capChunks || stats.slots != slots ||
      floorSlots < shape.experts || stats.capBytes != fixed + arenaBytes(m, slots) ||
      stats.floorBytes != fixed + arenaBytes(m, floorSlots))
    fail("at the cap: " + std::to_string(stats.chunks) + " of " + std::to_string(capChunks) + " chunks of " +
         std::to_string(stats.slots) + " slots in a floor of " + std::to_string(floorSlots) + ", " +
         std::to_string(stats.capBytes) + " bytes at the cap and " + std::to_string(stats.floorBytes) +
         " at the floor, not at least three chunks of " + std::to_string(slots) +
         " slots in a floor of a block's experts");
  // Each count of live chunks has its one list, which both blocks name.
  std::vector<const std::vector<MetalBuffer> *> lists(capChunks + 1, nullptr);
  const auto requireLists = [&](uint32_t live, const std::string &when) {
    const std::vector<MetalBuffer> *list = chunks.planes().get();
    if (!lists[live]) lists[live] = list;
    bool distinct = true;
    for (uint32_t other = 1; other <= capChunks; ++other)
      distinct = distinct && (other == live || lists[other] != list);
    if (chunks.liveChunks() != live || list->size() != uint64_t{live} * MOE_EXPERT_CHUNK_ADDRESSES ||
        streamed[1].chunks.planes() != chunks.planes() || lists[live] != list || !distinct)
      fail(when + ": the blocks' chunks do not name the " + std::to_string(live) + " live chunks in their one list");
  };
  // No slot table names a slot past the live chunks' (an absent expert's
  // entry is MOE_SLOT_ABSENT).
  const auto tablesBelow = [&](uint64_t live) {
    for (const BlockMoeWeights &weights : streamed) {
      const auto *table = static_cast<const uint32_t *>(weights.slotTable.contents());
      for (uint32_t expert = 0; expert < shape.experts; ++expert)
        if (table[expert] != MOE_SLOT_ABSENT && table[expert] >= live) return false;
    }
    return true;
  };
  // Nothing was read since `before`.
  const auto readNothing = [&](const ExpertStoreStats &before) {
    const ExpertStoreStats now = store.stats();
    for (size_t use = 0; use < 2; ++use)
      if (now.uses[use].read != before.uses[use].read || now.uses[use].readBytes != before.uses[use].readBytes)
        return false;
    return true;
  };
  std::vector<StepPlan> plans;
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) plans.push_back(decodeStep(shape, lanes));
  for (const uint32_t rows : {9u, 64u, kMaximumRows}) plans.push_back(prefillStep(shape, rows));
  Buffers b;
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
      }
    if (!tablesBelow(store.stats().slots)) fail(when + ": a load claimed a slot past the live chunks");
  };
  // A chunk goes at once after block 0's `plan` on fresh rows, whose
  // command ended with a read-ahead of block 1's experts started, and block
  // 1's same plan on the same rows takes over what it read (the plan's
  // use's prefetched); where `evicts`, the store is full, so that the
  // compaction evicts experts as well as moving them. Block 0's plan runs
  // twice, and its second load finds every expert it routes resident and
  // stages none: a decode step's read-ahead takes only the places its round
  // left free, and a first load of four lanes at 16 experts stages an expert
  // in every place. A long chunk's read-ahead takes the whole staging for
  // block 1's experts that are not resident: its rows route more than fifteen
  // sixteenths of a block's experts, which block 0 then holds and block 1
  // routes alike (the same rows and router), in fewer slots than twice those,
  // so block 1 lacks some it routes.
  const auto shrinkUnderReadAhead = [&](const StepPlan &plan, bool evicts, const std::string &when) {
    const size_t use = plan.lanes ? 1 : 0;
    freshRows(backend, b, shape);
    const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
    for (uint32_t step = 1; step <= 2; ++step)
      if (runWeights(backend, streamed[0], b, plan) != want)
        fail(when + ", block 0's step " + std::to_string(step) + ": output differs");
    const ExpertStoreStats before = store.stats();
    if (!store.releaseAboveFloor()) fail(when + ": no chunk went");
    const ExpertStoreStats shrunk = store.stats();
    if (evicts && before.resident <= shrunk.slots)
      fail(when + ": the store held " + std::to_string(before.resident) + " experts, which " +
           std::to_string(shrunk.slots) + " slots hold without an eviction");
    if (runWeights(backend, streamed[1], b, plan) != want || !slotsHoldTheirExperts(m, streamed[1], b, plan.plan))
      fail(when + ", block 1: output or slots differ from the resident experts'");
    const ExpertStoreStats after = store.stats();
    if (!tablesBelow(after.slots)) fail(when + ": a slot table names a slot past the live chunks");
    if (after.uses[use].prefetched <= before.uses[use].prefetched)
      fail(when + ": block 1's load took over nothing read ahead");
  };
  const StepPlan longChunk = prefillStep(shape, kMaximumRows);
  requireLists(capChunks, "at the cap");
  run("at the cap");
  shrinkUnderReadAhead(longChunk, true, "a shrink at the cap under a long chunk's read-ahead");
  // Down to the floor, a chunk at a time.
  uint32_t live = capChunks - 1;
  requireLists(live, "after a shrink under a read-ahead");
  stats = store.stats();
  for (uint64_t bytes; (bytes = store.releaseAboveFloor()) != 0;) {
    const ExpertStoreStats before = stats;
    stats = store.stats();
    const std::string when = "after a shrink to " + std::to_string(--live);
    const uint64_t liveSlots = slotsOf(live);
    if (bytes != arenaBytes(m, slotsOf(live + 1) - liveSlots) || stats.chunks != live || stats.slots != liveSlots ||
        stats.arenaBytes != before.arenaBytes - bytes || stats.shrinks != before.shrinks + 1 ||
        stats.resident != std::min(before.resident, liveSlots))
      fail(when + ": gave back " + std::to_string(bytes) + " bytes and holds " + std::to_string(stats.resident) +
           " experts in " + std::to_string(stats.slots) + " slots of " + std::to_string(stats.chunks) +
           " chunks, not its last chunk's bytes and as many of its " + std::to_string(before.resident) +
           " experts as " + std::to_string(liveSlots) + " slots hold");
    if (!readNothing(before)) fail(when + ": the shrink read experts");
    if (!tablesBelow(liveSlots)) fail(when + ": a slot table names a slot past the live chunks");
    requireLists(live, when);
    run(when);
    stats = store.stats();
  }
  if (live != 1 || stats.slots != floorSlots || stats.arenaBytes + fixed != stats.floorBytes ||
      store.releaseAboveFloor() || store.stats().growUnitBytes != arenaBytes(m, slotsOf(2) - floorSlots))
    fail("at the floor: " + std::to_string(live) + " chunks of " + std::to_string(stats.slots) +
         " slots, or it gives more back or would take another chunk than the next");
  // An idle release after the shrinks, which counts nothing live, and a
  // restore of the floor and the staging alone, under one admission, whatever
  // it would admit; regrows take the elastic chunks back, a chunk each.
  store.release();
  stats = store.stats();
  if (!store.released() || stats.chunks || stats.arenaBytes || stats.slots || stats.resident)
    fail("after a release: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots counted live");
  uint32_t admissions = 0;
  const auto counted = [&](uint64_t, const std::function<void()> &allocate) -> AllocationResult {
    ++admissions;
    allocate();
    return {};
  };
  require(store.restore(counted), "the shrunk store did not restore");
  stats = store.stats();
  if (admissions != 1 || stats.chunks != 1 || stats.slots != floorSlots || stats.liveBytes != stats.floorBytes ||
      store.stats().growUnitBytes != arenaBytes(m, slotsOf(2) - floorSlots))
    fail("after a restore: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots, " + std::to_string(stats.liveBytes) + " bytes live after " + std::to_string(admissions) +
         " admissions, not the floor and the staging alone after one, the next chunk to grow");
  requireLists(1, "after a restore");
  for (live = 1; live < capChunks && store.stats().growUnitBytes; ++live)
    if (!store.growTowardCap(splash::test::admitAll) || store.stats().chunks != live + 1)
      fail("a regrow after a restore did not take the next chunk");
  stats = store.stats();
  if (live != capChunks || stats.slots != slots || stats.arenaBytes + fixed != stats.capBytes)
    fail("regrows after a restore took " + std::to_string(stats.chunks) + " chunks of " +
         std::to_string(stats.slots) + " slots, not the cap's");
  requireLists(capChunks, "after regrows from a restore");
  // Block 1 holds no expert after the restore, so block 0's decode step
  // reads ahead the experts its prediction names; then, the store full, a
  // long chunk's.
  shrinkUnderReadAhead(decodeStep(shape, 4), false,
                       "a shrink after a restore under a decode step's read-ahead");
  run("after a restore");
  shrinkUnderReadAhead(longChunk, true, "a shrink after a restore under a long chunk's read-ahead");
  // A refused regrow leaves the next chunk released, granted ones take them
  // back with their slots free.
  live = capChunks - 2;
  const auto refuse = [](uint64_t, const std::function<void()> &) -> AllocationResult {
    return AllocationFailure::EngineBudget;
  };
  stats = store.stats();
  if (store.growTowardCap(refuse).failure != AllocationFailure::EngineBudget || store.stats().chunks != live ||
      store.stats().regrows != stats.regrows)
    fail("a refused regrow did not report its refusal, or took its chunk");
  requireLists(live, "after a refused regrow");
  run("after a refused regrow");
  for (uint64_t bytes; live < capChunks && (bytes = store.stats().growUnitBytes) != 0;) {
    const ExpertStoreStats before = store.stats();
    const std::string when = "after a regrow to " + std::to_string(++live);
    if (!store.growTowardCap(splash::test::admitAll)) fail(when + ": refused under an admission of all");
    stats = store.stats();
    if (bytes != arenaBytes(m, slotsOf(live) - slotsOf(live - 1)) || stats.chunks != live ||
        stats.slots != slotsOf(live) || stats.arenaBytes != before.arenaBytes + bytes ||
        stats.regrows != before.regrows + 1 || stats.resident != before.resident || !readNothing(before))
      fail(when + ": took " + std::to_string(bytes) + " bytes into " + std::to_string(stats.chunks) +
           " chunks of " + std::to_string(stats.slots) + " slots, not the next chunk's free slots alone");
    requireLists(live, when);
    run(when);
  }
  stats = store.stats();
  if (live != capChunks || store.stats().growUnitBytes || !store.growTowardCap(splash::test::admitAll) ||
      store.stats().regrows != stats.regrows)
    fail("at the cap: " + std::to_string(live) + " chunks, or a regrow took one more");
  // Critical pressure gives every chunk above the floor back at once.
  stats = store.stats();
  const uint64_t toFloor = store.releaseToFloor();
  const ExpertStoreStats atFloor = store.stats();
  if (toFloor != arenaBytes(m, slots) - arenaBytes(m, floorSlots) || atFloor.chunks != 1 ||
      atFloor.slots != floorSlots || atFloor.shrinks != stats.shrinks + capChunks - 1 ||
      atFloor.resident != std::min(stats.resident, floorSlots) || store.releaseToFloor() ||
      store.releaseAboveFloor() || !readNothing(stats))
    fail("a release to the floor gave back " + std::to_string(toFloor) + " bytes into " +
         std::to_string(atFloor.chunks) + " chunks of " + std::to_string(atFloor.slots) +
         " slots, not every chunk above the floor at once");
  requireLists(1, "after a release to the floor");
  run("after a release to the floor");
  printf("streamed experts in %u chunks, a floor of %llu slots and %llu-slot elastic chunks: given back down to "
         "the floor and taken back, through a release, a restore of the floor and refused regrows, bitwise the "
         "resident experts' %s\n",
         capChunks, (unsigned long long)floorSlots, (unsigned long long)chunkSlots, failures ? "FAIL" : "ok");
  return failures;
}

// The store as an elastic pool (model::ExpertStorePool). The pool's state
// is the store's statistics: its live bytes, its floor and cap, the next
// chunk a shrink gives back and a regrow takes; release(1) gives the chunk
// releaseAboveFloor() would, as the store logs it, and everything above the
// floor goes in one compaction per size as releaseToFloor() would; a
// refused grow changes nothing and a granted one takes the chunk it named.
int streamedPool(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q5K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = fixed + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  splash::model::ExpertStorePool pool(store);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  expert pool %s FAIL\n", what.c_str());
    ++failures;
  };
  // The state is the store's.
  const auto requireState = [&](const std::string &when) {
    const ExpertStoreStats stats = store.stats();
    const splash::model::PoolState state = pool.state();
    if (state.name != "experts" || state.currentBytes != stats.liveBytes || state.capBytes != stats.capBytes ||
        state.floorBytes != (stats.liveBytes ? stats.floorBytes : 0))
      fail(when + ": its state is not the store's");
    return state;
  };
  Buffers b;
  const auto load = [&](const StepPlan &plan, uint32_t block) {
    freshRows(backend, b, shape);
    static_cast<void>(runWeights(backend, streamed[block], b, plan));
  };
  // A long chunk of block 0 leaves its routed experts resident, which the
  // shrinks below compact.
  load(prefillStep(shape, kMaximumRows), 0);
  // Shrinks: one unit, then everything above the floor at once.
  splash::model::PoolState state = requireState("at the cap");
  if (state.growUnitBytes || !state.releaseUnitBytes) fail("at the cap grows or has no unit to give back");
  ExpertStoreStats before = store.stats();
  uint64_t given = 0;
  const std::string logged = splash::test::capturedStderr([&] { given = pool.release(1); });
  ExpertStoreStats after = store.stats();
  const size_t in = logged.find(" in "), ms = logged.find(" ms:");
  const double took = in != std::string::npos && ms != std::string::npos ? std::stod(logged.substr(in + 4)) : -1;
  if (given != state.releaseUnitBytes || after.shrinks != before.shrinks + 1 || took < 0)
    fail("release(1) gave back " + std::to_string(given) + " bytes, not the chunk it named, or logged no time");
  state = requireState("after a release of one unit");
  before = after;
  const uint64_t aboveFloor = state.currentBytes - state.floorBytes;
  given = pool.release(UINT64_MAX);
  after = store.stats();
  if (given != aboveFloor || after.liveBytes != after.floorBytes || pool.state().releaseUnitBytes ||
      after.shrinks <= before.shrinks || pool.release(1))
    fail("release(UINT64_MAX) gave back " + std::to_string(given) + " bytes, not the " + std::to_string(aboveFloor) +
         " above the floor at once");
  // A refused grow changes nothing; a granted one takes the unit it named.
  state = requireState("at the floor");
  const auto refuse = [](uint64_t, const std::function<void()> &) -> AllocationResult {
    return AllocationFailure::EngineBudget;
  };
  if (pool.grow(refuse).failure != AllocationFailure::EngineBudget || pool.state().currentBytes != state.currentBytes)
    fail("a refused grow changed the store");
  if (!pool.grow(splash::test::admitAll) || pool.state().currentBytes != state.currentBytes + state.growUnitBytes)
    fail("a granted grow did not take the unit it named");
  // Released, it holds nothing.
  store.release();
  if (pool.state().currentBytes || pool.state().floorBytes || pool.state().releaseUnitBytes ||
      pool.state().growUnitBytes || pool.release(UINT64_MAX))
    fail("released, it holds or gives something");
  printf("streamed experts as a pool: state, release by unit and to the floor and grow %s\n", failures ? "FAIL" : "ok");
  return failures;
}

// A size's slot planes as the store's chunk layout takes them
// (model/ExpertChunkLayout.hpp), gate's, up's and down's.
splash::model::ExpertSlotPlanes slotPlanes(const Model &m) {
  splash::model::ExpertSlotPlanes planes{};
  for (size_t p = 0; p < 3; ++p) {
    const splash::model::GgufPlaneBytes bytes = splash::model::ggufPlaneBytes(
        kQuantFormats[m.formats[p]], m.routed[p].rows / m.shape.experts, m.routed[p].columns);
    planes[p] = {bytes.plane0, bytes.plane1, bytes.meta};
  }
  return planes;
}

// A store starts at its floor whatever its cap: its floor chunks live, its
// elastic chunks reserved without memory, so the Metal memory it allocates
// holds none of them; regrows take them back with their slots free, up to
// the cap, and decode steps and prefill chunks give the resident experts'
// bits throughout. The floor is the share of its slots the model's plan
// sets (ExpertStoreOptions::floorShare): at 1.0 every chunk, so the store
// never gives one back; at the default 0.85 it gives chunks back down to it;
// and a floor given in bytes holds whatever the share. At 16 experts the
// elastic chunks fill fewer regions than the floor's.
int streamedStartsAtItsFloor(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  if (shape.experts < 256) return 0;
  const Model m = makeModel(backend, shape, Q5K, true);
  ExpertFile file(m, directory / "start.bin");
  const uint64_t cap = 2 * shape.experts - shape.experts / 8, fixed = ExpertStore::fixedBytes(file.blocks, shape);
  ExpertStoreOptions options = storeOptions(arenaBytes(m, cap) + kSpareBytes, file.blocks, shape);
  options.elasticChunkBytes = arenaBytes(m, shape.experts / 8);
  const splash::model::ExpertChunkLayout layout = splash::model::streamedExpertChunkLayout(
      slotPlanes(m), static_cast<uint32_t>(cap), 0, shape.experts, backend.capabilities().maxBufferLengthBytes,
      options.elasticChunkBytes, splash::model::kExpertFloorShare);
  const uint64_t floorSlots = layout.first(layout.floorChunks);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  a store's start %s FAIL\n", what.c_str());
    ++failures;
  };
  if (layout.chunks < layout.floorChunks + 2) fail("fixture: fewer than two elastic chunks above the floor");
  const uint64_t allocated = backend.memoryStats().allocatedBytes;
  ExpertStore store(backend, file.blocks, shape, options);
  const uint64_t held = backend.memoryStats().allocatedBytes - allocated;
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  ExpertStoreStats stats = store.stats();
  if (stats.capChunks != layout.chunks || stats.chunks != layout.floorChunks || stats.slots != floorSlots ||
      stats.capBytes != fixed + arenaBytes(m, cap) || stats.floorBytes != stats.liveBytes ||
      stats.liveBytes != fixed + arenaBytes(m, floorSlots) || held < stats.liveBytes ||
      held - stats.liveBytes >= stats.capBytes - stats.liveBytes)
    fail("as it starts: " + std::to_string(stats.chunks) + " of " + std::to_string(stats.capChunks) +
         " chunks of " + std::to_string(stats.slots) + " slots, " + std::to_string(stats.liveBytes) +
         " bytes live of " + std::to_string(held) + " allocated, not its floor's " +
         std::to_string(layout.floorChunks) + " chunks of " + std::to_string(floorSlots) + " slots");
  std::vector<StepPlan> plans{decodeStep(shape, 2), prefillStep(shape, 64),
                             prefillStep(shape, kMaximumRows)};
  Buffers b;
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 2; ++block) {
        freshRows(backend, b, shape);
        const std::vector<uint16_t> want = runWeights(backend, m.weights, b, plan);
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(m, streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
      }
  };
  run("as it starts");
  while (store.stats().growUnitBytes)
    if (!store.growTowardCap(splash::test::admitAll)) fail("a regrow from the floor was refused");
  stats = store.stats();
  if (stats.chunks != layout.chunks || stats.slots != cap || stats.liveBytes != stats.capBytes ||
      stats.regrows != layout.chunks - layout.floorChunks)
    fail("after regrows: " + std::to_string(stats.chunks) + " chunks of " + std::to_string(stats.slots) +
         " slots after " + std::to_string(stats.regrows) + " regrows, not the cap");
  run("after regrows to the cap");
  if (!store.releaseToFloor() || store.stats().liveBytes != stats.floorBytes)
    fail("the default floor share's store did not give its chunks back down to its floor");
  ExpertStoreOptions whole = options;
  whole.floorShare = 1.0;
  const ExpertStore pinned(backend, file.blocks, shape, whole);
  const ExpertStoreStats atCap = pinned.stats();
  if (atCap.chunks != atCap.capChunks || atCap.floorBytes != atCap.capBytes || atCap.liveBytes != atCap.capBytes ||
      atCap.releaseUnitBytes)
    fail("a floor share of 1.0 left a chunk to give back: " + std::to_string(atCap.chunks) + " of " +
         std::to_string(atCap.capChunks) + " chunks live, a floor of " + std::to_string(atCap.floorBytes) + " bytes");
  std::array<uint64_t, 2> givenFloors{};
  for (size_t index = 0; index < givenFloors.size(); ++index) {
    ExpertStoreOptions given = options;
    given.floorBytes = fixed + arenaBytes(m, shape.experts + shape.experts / 4) + kSpareBytes;
    given.floorShare = index ? 1.0 : 0.5;
    givenFloors[index] = ExpertStore(backend, file.blocks, shape, given).stats().floorBytes;
  }
  if (givenFloors[0] != givenFloors[1] || givenFloors[0] >= atCap.capBytes)
    fail("a floor given moved with the floor share: " + std::to_string(givenFloors[0]) + " and " +
         std::to_string(givenFloors[1]) + " bytes");
  printf("a store starting at its floor of %llu of %llu slots in %u of %u chunks, taken back to its cap, a floor "
         "share of 1.0 at its cap, a floor given kept: %s\n",
         (unsigned long long)floorSlots, (unsigned long long)cap, layout.floorChunks, layout.chunks,
         failures ? "FAIL" : "ok");
  return failures;
}

// Two streamed sizes beside a size of one block give their chunks back and
// take them again by their shares above their floors: two blocks of Q8_0 and
// two of Q5_K, each size in memory for both blocks' experts but three, and
// one block of IQ2_S, its every expert, under a floor of a block's experts
// and a quarter more of each streamed size, and a largest buffer of the size
// of one block's bytes, which holds less than either streamed size's floor,
// so that each keeps its floor in its floor chunk and the elastic chunks
// after it (ExpertChunkLayout::floorChunks, at least two). The store lays
// them out as streamedExpertChunkLayout does. Each shrink gives back the last
// live chunk of the size with the larger share of its slots above its floor,
// and never the size of one block's; it stops at each size's floor chunks,
// past which no slot table names a slot, the floor's bytes those chunks',
// and the next chunk the size with the smaller share takes back. Each regrow
// takes back the next chunk of that size, and none of the size of one
// block's. After a release, a restore brings every size back at its floor in
// one admission, and regrows bring them back to their caps. Every block's decode steps and
// prefill chunks give the resident experts' bits at every step, their slots
// holding their planes, the size of one block reading nothing.
// Two MLX layouts in one streamed store, their blocks in turn as a checkpoint
// of mixed bit widths by layer holds them (mlx-community's
// Qwen3.8-Flash-Next-OptiQ-2bit: affine 2-bit in most layers, 4-bit in the
// rest), each read as its stored planes into places sized for the larger
// layout: every block's streamed experts compute what its resident ones do,
// and every routed expert's slot holds its planes, over decode steps and
// prefill chunks whose loads evict the other blocks' experts and read the
// next block ahead across layouts.
int streamedMlxLayouts(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model low = makeModel(backend, shape, GGUF_FMT_AF2G64, true), high = makeModel(backend, shape, GGUF_FMT_AF4G64, true);
  ExpertFile lowFile(low, directory / "low.bin", true), highFile(high, directory / "high.bin", true);
  StreamedBlocks blocks = lowFile.blocks;
  blocks.blocks = {lowFile.blocks.blocks[0], highFile.blocks.blocks[0], lowFile.blocks.blocks[1],
                   highFile.blocks.blocks[1]};
  blocks.checks.push_back(highFile.blocks.checks.front());
  const Model *models[] = {&low, &high, &low, &high};
  const uint64_t slots = shape.experts + 3;
  ExpertStore store(backend, blocks, shape,
                    storeOptions(arenaBytes(low, slots) + arenaBytes(high, slots) + kSpareBytes, blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 4> streamed{low.weights, high.weights, low.weights, high.weights};
  for (uint32_t block = 0; block < 4; ++block) store.bind(block, streamed[block]);
  Buffers b;
  int failures = 0;
  const StepPlan plans[] = {decodeStep(shape, 1), decodeStep(shape, 4), prefillStep(shape, 27),
                            decodeStep(shape, 3), prefillStep(shape, 9), shortLanesStep(shape),
                            decodeStep(shape, 2), prefillStep(shape, 64)};
  for (const StepPlan &step : plans)
    for (uint32_t block = 0; block < 4; ++block) {
      const bool prefill = !step.lanes;
      if (block == 0 || prefill) freshRows(backend, b, shape);
      const std::string label = std::string("MLX af2g64/af4g64 blocks ") + (prefill ? "prefill rows=" : "decode rows=") +
                                std::to_string(step.plan.rows()) + " block " + std::to_string(block);
      const std::vector<uint16_t> want = runWeights(backend, models[block]->weights, b, step);
      const std::vector<uint16_t> got = runWeights(backend, streamed[block], b, step);
      if (got != want) {
        printf("  %s: streamed experts' output differs from the resident experts' FAIL\n", label.c_str());
        ++failures;
      } else if (!slotsHoldTheirExperts(*models[block], streamed[block], b, step.plan)) {
        printf("  %s: a routed expert's slot differs from its reference planes FAIL\n", label.c_str());
        ++failures;
      }
    }
  if (!store.stats().failure.empty()) {
    printf("  MLX af2g64/af4g64 blocks: the store failed: %s FAIL\n", store.stats().failure.c_str());
    ++failures;
  }
  printf("%-26s streamed decode B1-4, prefill 9/27/64 over four blocks of two layouts, bitwise the resident experts' "
         "%s\n", "MLX af2g64/af4g64", failures ? "FAIL" : "ok");
  return failures;
}

// The 35B's full expert shape with three chunks of 3, 3, 2 slots.
// Shift every stored plane by a half word, then to the last byte of a
// page. The second decode brings just one expert, the third none.
void directMlxAf5(MetalBackend &backend, const std::filesystem::path &directory) {
  constexpr MoeShape shape{2048, 8, 4, 512};
  Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  std::vector<float> router(shape.experts * shape.hiddenSize, 0.0f);
  for (uint32_t e = 0; e < shape.experts; ++e) router[e * shape.hiddenSize + e] = 1.0f;
  m.weights.router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  Buffers b;
  freshRows(backend, b, shape);
  const StepPlan decode = decodeStep(shape, 1, 8), prompt = prefillStep(shape, 64);
  // The same dimensions and quantization also occur in native rows.
  // Only the separate MLX planes qualify for the direct load.
  for (const auto &[mlx, prefix] : {std::pair{false, 0u}, std::pair{true, 2u}, std::pair{true, 16383u}}) {
    ExpertFile file(m, directory / "direct-mlx-af5.bin", mlx, prefix);
    const char *expectedLoad = mlx ? "moe_expert_load_af5g64" : "moe_expert_load";
    auto options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
    options.bufferBytes = arenaBytes(m, 3);
    ExpertStore store(backend, file.blocks, shape, options);
    require(store.stats().chunks == 3, "the direct AF5 fixture did not split its slots");
    std::array<BlockMoeWeights, 2> blocks{m.weights, m.weights};
    for (uint32_t i = 0; i < 2; ++i) store.bind(i, blocks[i]);
    const auto check = [&](uint32_t block, const StepPlan &step, uint32_t first, uint32_t misses) {
      std::ranges::fill(b.input, 0.0f);
      for (uint32_t row = 0; row < step.plan.rows(); ++row)
        for (uint32_t k = 0; k < 4; ++k)
          b.input[row * shape.hiddenSize + (step.lanes ? first : 4 * (row % 2)) + k] = (k + 1) * 0.25f;
      b.moe.input = bfloatBuffer(backend, b.input, "direct-mlx-af5-input");
      const auto want = runWeights(backend, m.weights, b, step);
      const auto before = store.stats().uses[step.lanes != 0].read;
      require(runWeights(backend, blocks[block], b, step, expectedLoad) == want &&
                  slotsHoldTheirExperts(m, blocks[block], b, step.plan),
              "a direct AF5 projection changed its slot planes or output");
      require(store.stats().uses[step.lanes != 0].read - before == misses, "unexpected direct AF5 job count");
    };
    check(0, decode, 0, 4);
    if (!mlx) continue;
    check(0, decode, 1, 1);
    check(0, decode, 1, 0);
    check(0, prompt, 0, 3);
    check(1, prompt, 0, 8);
  }
}

// The next block decides whether to predict. Three layers read AF5G64
// planes directly. Two read the same weights as native rows and two
// read MLX planes with only the down projection in a different format.
void onDemandMlxDecode(MetalBackend &backend, const std::filesystem::path &directory) {
  constexpr MoeShape shape{256, 16, 4, 512};
  Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  auto formats = m.formats;
  formats[2] = Fmt(GGUF_FMT_AF4G64);
  Model other = makeModel(backend, shape, formats);
  std::vector<float> router(shape.experts * shape.hiddenSize, 0.0f);
  for (uint32_t e = 0; e < shape.experts; ++e) router[e * shape.hiddenSize + e] = 1.0f;
  m.weights.router = other.weights.router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  ExpertFile direct(m, directory / "demand-mlx.bin", true), native(m, directory / "demand-native.bin"),
      mixed(other, directory / "demand-mixed.bin", true);
  const std::array layers{&direct, &native, &direct, &mixed, &native, &mixed, &direct};
  StreamedBlocks blocks;
  for (const auto *file : layers) blocks.blocks.push_back(file->blocks.blocks.front());
  for (const auto *file : {&direct, &native, &mixed}) blocks.checks.push_back(file->blocks.checks.front());
  auto options = storeOptions(arenaBytes(m, 24) + arenaBytes(m, 16) + arenaBytes(other, 16), blocks, shape);
  options.floorBytes = ExpertStore::minimumBytes(blocks, shape);
  options.readers = std::make_shared<splash::model::SsdReaders>(1);
  ExpertStore store(backend, blocks, shape, options);
  std::array<BlockMoeWeights, 7> streamed;
  for (uint32_t i = 0; i < layers.size(); ++i) {
    streamed[i] = layers[i] == &mixed ? other.weights : m.weights;
    store.bind(i, streamed[i]);
  }
  Buffers b;
  freshRows(backend, b, shape);
  const auto decode = decodeStep(shape, 1, 8);
  const auto predicts = [&](ExpertStore &target, uint32_t from, const StepPlan &step) {
    allocate(backend, b, step.plan);
    verifyLanes(backend, b, step);
    CommandGraph graph;
    const MoeLoadPart part{&b.moe, &step.plan};
    target.addLoad(graph, {&part, 1}, from);
    return std::ranges::any_of(graph.dispatches(), [](const auto &d) {
      return d.pipelineName == "moe_route_select_f32";
    });
  };
  require(store.stats().slots == 48 && predicts(store, 1, decode), "the floor used the cap's AF5G64 slots");
  growToCap(store);
  require(store.stats().slots == 56 && !predicts(store, 1, decode) &&
              !predicts(store, 1, decodeStep(shape, 1, 1)) && predicts(store, 1, prefillStep(shape, 8)) &&
              predicts(store, 1, decodeStep(shape, 1, 9)),
          "the AF5G64 store skipped prediction for the wrong phase or row count");

  const auto pass = [&](uint32_t first, uint32_t misses, bool floor) {
    std::ranges::fill(b.input, 0.0f);
    for (uint32_t row = 0; row < decode.plan.rows(); ++row)
      for (uint32_t k = 0; k < shape.expertsPerToken; ++k)
        b.input[row * shape.hiddenSize + first + k] = (k + 1) * 0.25f;
    b.moe.input = bfloatBuffer(backend, b.input, "demand-mlx-input");
    const auto expected = runWeights(backend, m.weights, b, decode);
    const auto mixedExpected = runWeights(backend, other.weights, b, decode);
    for (uint32_t i = 0; i < layers.size(); ++i) {
      const auto &weights = streamed[i];
      const bool predict = i + 1 < layers.size() && (floor || layers[i + 1] != &direct);
      const auto before = store.stats().uses[1];
      allocate(backend, b, decode.plan);
      std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
      CommandGraph graph;
      splash::test::addMoeStep(graph, b.moe, weights, decode.plan);
      // The real selector always runs. Only the next block's is optional.
      require(std::ranges::count(graph.dispatches(), "moe_route_select_f32",
                                 &splash::metal::ComputeDispatch::pipelineName) == (predict ? 2 : 1),
              "the load predicted the wrong layout");
      // The runner starts the read-ahead after releasing the GPU. A
      // subsequent host step orders that start before the marker below.
      graph.host([] {});
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      // One background reader takes batches in order. Every predicted
      // expert has finished reading by the time this marker runs.
      std::promise<void> ready;
      const auto marker = options.readers->start(1, [&](size_t) { ready.set_value(); }, 1);
      const auto status = ready.get_future().wait_for(std::chrono::seconds(5));
      options.readers->stop(*marker);
      require(status == std::future_status::ready, "the expert reader did not reach the marker");

      const auto after = store.stats().uses[1];
      const uint32_t ahead = i && (floor || layers[i] != &direct) ? misses : 0;
      require(after.read - before.read == misses && after.routed - before.routed == 4 &&
                  after.readAhead - before.readAhead == ahead && after.prefetched - before.prefetched == ahead,
              "a follower lost a prediction, read a resident expert or missed a demand load");
      if (!floor && layers[i] == &direct) {
        // Both runs start at a multiple of four. Each projection reads
        // five code pages per expert, one scale page and one bias page.
        const uint64_t pages = misses ? 3 * (5 * misses + 2) : 0;
        require(after.readBytes - before.readBytes == pages * 16384, "incorrect AF5G64 demand byte count");
      }
      const auto &tiles = *static_cast<const MoeTileCount *>(b.moe.scratch.tileCount.contents());
      require(tiles.tiles == 5 && tiles.resident == 5 - misses, "incorrect resident and staged tile split");
      const auto *slots = static_cast<const uint32_t *>(weights.slotTable.contents());
      const auto *loaded = static_cast<const uint32_t *>(weights.loadSlotTable.contents());
      for (uint32_t e = first; e < first + 4; ++e)
        require(slots[e] < (floor ? 16u : weights.slots) && slots[e] == loaded[e], "invalid routed slot");
      const auto &want = layers[i] == &mixed ? mixedExpected : expected;
      require(std::equal(want.begin(), want.end(), static_cast<const uint16_t *>(b.moe.output.contents())) &&
                  slotsHoldTheirExperts(layers[i] == &mixed ? other : m, weights, b, decode.plan),
              "a streamed decode changed the resident output or an expert's planes");
    }
  };
  pass(0, 4, false);
  pass(2, 2, false);
  pass(2, 0, false);
  require(store.releaseToFloor() && store.stats().slots == 48, "could not shrink the AF5G64 store");
  pass(8, 4, true);

  // Eight rows can also be a long chunk, exactly three routes per expert.
  constexpr MoeShape wide{256, 16, 6, 512};
  ExpertStore longStore(backend, direct.blocks, wide, storeOptions(arenaBytes(m, 16), direct.blocks, wide));
  auto pair = std::array{m.weights, m.weights};
  for (uint32_t i = 0; i < pair.size(); ++i) longStore.bind(i, pair[i]);
  require(predicts(longStore, 0, decodeStep(wide, 1, 8)), "a long chunk lost its prediction");
}

// Each AF5G64 scale or bias takes 4 KiB per expert. All sixteen fit in
// four pages of one plane. With no background readers every ahead group is
// untouched, both within block 0 and for the whole next block. Each plane
// must be read only once per page. A block's 16 jobs still fit in one
// takeover of its predicted places after block 0's last repack.
void untouchedMlxPlanes(MetalBackend &backend, const std::filesystem::path &directory) {
  constexpr MoeShape shape{256, 16, 4, 512};
  const Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  ExpertFile file(m, directory / "untouched-mlx.bin", true);
  auto options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
  options.readers = std::make_shared<splash::model::SsdReaders>(0);
  std::atomic<unsigned> checked = 0;
  file.blocks.checks.push_back([&] { ++checked; });
  ExpertStore store(backend, file.blocks, shape, options);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t i = 0; i < 2; ++i) store.bind(i, streamed[i]);
  Buffers b;
  freshRows(backend, b, shape);
  const StepPlan step = prefillStep(shape, kMaximumRows);
  const auto want = runWeights(backend, m.weights, b, step);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto before = store.stats().uses[0];
    checked = 0;
    require(runWeights(backend, streamed[i], b, step) == want &&
                slotsHoldTheirExperts(m, streamed[i], b, step.plan),
            "an untouched MLX prediction changed the routed weights or output");
    const auto after = store.stats().uses[0];
    require(after.read - before.read == shape.experts && !after.prefetched && !after.readAhead,
            "the all-miss MLX fixture did not route the full layer without background reads");
    require(after.readBytes - before.readBytes == file.source->bytes(),
            "untouched MLX predictions read the same boundary pages more than once");
    require(checked.load() == (i ? 1u : 2u), "MLX coalescing deferred jobs to an extra staging round");
  }
}

// Three layers share 32 slots. Each routes its sixteen experts in four
// groups, on 32, 16, 8 and 8 of the 64 prompt rows. The third block
// takes sixteen slots. Both earlier layers should keep their four
// busiest experts (12-15), all the following decode step needs.
void sharedMlxScans(MetalBackend &backend, const std::filesystem::path &directory, bool warmup = false) {
  constexpr MoeShape shape{256, 16, 4, 512};
  Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  std::vector<float> router(shape.experts * shape.hiddenSize, 0.0f);
  for (uint32_t e = 0; e < shape.experts; ++e) router[e * shape.hiddenSize + e] = 1.0f;
  m.weights.router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  ExpertFile file(m, directory / (warmup ? "warm-mlx.bin" : "shared-mlx.bin"), true);
  file.blocks.blocks.push_back(file.blocks.blocks.front());
  auto options = storeOptions(arenaBytes(m, 32), file.blocks, shape);
  options.readers = std::make_shared<splash::model::SsdReaders>(0);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  require(store.stats().slots == 32, "the shared MLX fixture needs exactly 32 slots");
  std::array<BlockMoeWeights, 3> streamed{m.weights, m.weights, m.weights};
  for (uint32_t i = 0; i < 3; ++i) store.bind(i, streamed[i]);
  Buffers b;
  freshRows(backend, b, shape);
  if (warmup) {
    // Synthetic steps twice route four cold experts per early layer.
    // If they stayed in T2 there would only be room to rank three hot
    // scan keys per layer. The real prompt needs four.
    std::ranges::fill(b.input, 0.0f);
    for (uint32_t row = 0; row < 8; ++row)
      for (uint32_t k = 0; k < 4; ++k) b.input[row * shape.hiddenSize + k] = (k + 1) * 0.25f;
    b.moe.input = bfloatBuffer(backend, b.input, "warm-mlx-input");
    const auto step = decodeStep(shape, 1, 8);
    const auto output = runWeights(backend, m.weights, b, step);
    for (int pass = 0; pass < 2; ++pass)
      for (uint32_t i = 0; i < 2; ++i)
        require(runWeights(backend, streamed[i], b, step) == output, "a warmup decode differed");
    const auto bytes = store.readBytes();
    store.finishWarmup();
    require(store.stats().resident == 8 && store.readBytes() == bytes, "warmup reread or discarded weights");
    for (uint32_t i = 0; i < 2; ++i)
      require(slotsHoldTheirExperts(m, streamed[i], b, step.plan), "warmup changed expert planes or slots");
  }
  std::ranges::fill(b.input, 0.0f);
  for (uint32_t row = 0; row < 64; ++row) {
    const uint32_t group = row < 32 ? 3 : row < 48 ? 1 : row < 56 ? 2 : 0;
    for (uint32_t k = 0; k < 4; ++k) b.input[row * shape.hiddenSize + 4 * group + k] = (k + 1) * 0.25f;
  }
  b.moe.input = bfloatBuffer(backend, b.input, "shared-mlx-input");
  const auto prompt = prefillStep(shape, 64);
  const auto want = runWeights(backend, m.weights, b, prompt);
  for (const auto &weights : streamed)
    require(runWeights(backend, weights, b, prompt) == want &&
                slotsHoldTheirExperts(m, weights, b, prompt.plan),
            "ranking a scan changed the prompt's output or expert planes");
  require(store.stats().uses[0].read == (warmup ? 40u : 48u), "the three layers missed their warmup hits");
  for (uint32_t i = 0; i < 2; ++i) {
    const auto *table = static_cast<const uint32_t *>(streamed[i].slotTable.contents());
    for (uint32_t e = 12; e < shape.experts; ++e)
      require(table[e] != MOE_SLOT_ABSENT, "a prompt layer lost its hottest experts");
  }
  const auto decode = decodeStep(shape, 1, 8);
  const auto decoded = runWeights(backend, m.weights, b, decode);
  for (const auto &weights : streamed)
    require(runWeights(backend, weights, b, decode) == decoded &&
                slotsHoldTheirExperts(m, weights, b, decode.plan),
            "retaining a hot expert changed the decoded output or expert planes");
  require(store.stats().uses[1].read == (warmup ? 8u : 0u), "decode missed a layer's hot experts");
}

// Block 0 routes two experts. Its input predicts the lower 64 of block
// 1, leaving one reader up to 62 places to fill. Block 1 routes the
// upper 64 instead and needs every place in its single round.
void saturatedCycle(MetalBackend &backend, const std::filesystem::path &directory) {
  constexpr MoeShape shape{256, 128, 2, 256};
  const Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  ExpertFile file(m, directory / "saturated-mlx.bin", true);
  auto options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
  const StepPlan step = decodeStep(shape, 4, 8);
  std::array<BlockMoeWeights, 2> resident{m.weights, m.weights};
  std::vector<float> router(shape.experts * shape.hiddenSize, 0.0f);
  resident[0].router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  for (uint32_t e = 0; e < shape.experts; ++e) router[e * shape.hiddenSize + e] = 1.0f;
  resident[1].router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  std::array<Buffers, 2> b;
  std::array<std::vector<uint16_t>, 2> want;
  for (uint32_t i = 0; i < 2; ++i) {
    freshRows(backend, b[i], shape);
    std::ranges::fill(b[i].input, 0.0f);
    for (uint32_t e = 0; e < 64; ++e)
      b[i].input[(e / 2) * shape.hiddenSize + i * 64 + e] = 1.0f;
    b[i].moe.input = bfloatBuffer(backend, b[i].input, "saturated-mlx-input");
    want[i] = runWeights(backend, resident[i], b[i], step);
  }
  for (unsigned workers : {0u, 1u}) {
    options.readers = std::make_shared<splash::model::SsdReaders>(workers);
    ExpertStore store(backend, file.blocks, shape, options);
    auto streamed = resident;
    CommandGraph graph;
    for (uint32_t i = 0; i < 2; ++i) {
      store.bind(i, streamed[i]);
      allocate(backend, b[i], step.plan);
      std::memset(b[i].moe.output.contents(), 0xff, b[i].moe.output.sizeBytes());
    }
    for (uint32_t i = 0; i < 2; ++i)
      splash::test::addMoeStep(graph, b[i].moe, streamed[i], step.plan);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    for (uint32_t i = 0; i < 2; ++i)
      require(std::equal(want[i].begin(), want[i].end(), static_cast<const uint16_t *>(b[i].moe.output.contents())) &&
                  slotsHoldTheirExperts(m, streamed[i], b[i], step.plan),
              "a saturated cycle changed the output or a routed expert's planes");
    const auto use = store.stats().uses[1];
    require(use.loads == 2 && use.work.count == 2 && use.routed == 66 && use.read == 66 && !use.prefetched,
            "the disjoint predictions must leave 66 cold routes in two rounds");
    // Each projection holds 40 KiB of codes plus two 2 KiB planes per
    // expert. Demand spans 7 pages then 176. An isolated prediction spans
    // 5 pages. Only one prediction can have been partly read at halt.
    constexpr uint64_t page = 16384;
    constexpr uint64_t demand = 3 * (7 + 176) * page, prediction = 3 * 5 * page;
    const uint64_t whole = demand + use.readAhead * prediction;
    require(use.readAhead <= 62 && use.readBytes >= whole && use.readBytes < whole + prediction &&
                (workers || use.readBytes == demand),
            "the saturated cycle miscounted demand or halted predictions");
    store.release();
    require(store.readBytes() == use.readBytes, "a saturated cycle left uncounted reads at release");
  }
}

// Use compactMlxStaging's identity router and a single block of slots.
// The first load routes every expert, so all eight high IDs the next
// block needs are absent. The ordinary 132 predictions miss them all.
void promptReadAhead(MetalBackend &backend, const Model &m, const StreamedBlocks &source) {
  const auto &shape = m.shape;
  StreamedBlocks layers = source;
  layers.blocks.resize(40, source.blocks.front());
  auto options = storeOptions(arenaBytes(m, shape.experts), layers, shape);
  options.readers = std::make_shared<splash::model::SsdReaders>(1);
  ExpertStore store(backend, std::move(layers), shape, options);
  std::array<BlockMoeWeights, 2> blocks{m.weights, m.weights};
  store.bind(38, blocks[0]);
  store.bind(39, blocks[1]);
  constexpr uint32_t rows = 128;
  const StepPlan step = prefillStep(shape, rows);
  Buffers b;
  freshRows(backend, b, shape);
  using History = std::shared_ptr<ExpertStore::PromptRoutes>;
  History one, other;
  const auto group = [&](History *owner, uint64_t first, uint32_t high, uint32_t predictions, uint32_t hits) {
    for (uint32_t i = 0; i < 2; ++i) {
      store.selectPromptRoutes(owner, first, rows);
      std::ranges::fill(b.input, 0.0f);
      for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t start = i ? high : (row % 32) * 8;
        for (uint32_t k = 0; k < 8; ++k) b.input[row * shape.hiddenSize + start + k] = (k + 1) * 0.25f;
      }
      b.moe.input = bfloatBuffer(backend, b.input, "prompt-route-input");
      const auto want = runWeights(backend, m.weights, b, step);
      allocate(backend, b, step.plan);
      std::memset(b.moe.output.contents(), 0xff, b.moe.output.sizeBytes());
      const auto before = store.stats().uses[0];
      CommandGraph graph;
      splash::test::addMoeStep(graph, b.moe, blocks[i], step.plan);
      graph.host([] {}); // The preceding step's read-ahead has started by now.
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      require(std::equal(want.begin(), want.end(), static_cast<const uint16_t *>(b.moe.output.contents())) &&
                  slotsHoldTheirExperts(m, blocks[i], b, step.plan),
              "prompt read-ahead changed demand output or slot planes");
      const auto after = store.stats().uses[0];
      if (!i) {
        require(after.routed - before.routed == 256 && store.stats().resident == 256,
                "the first block did not fill the slot pool");
        // The sole worker drains all predictions before this marker.
        std::promise<void> ready;
        const auto marker = options.readers->start(1, [&](size_t) { ready.set_value(); }, 1);
        const auto status = ready.get_future().wait_for(std::chrono::seconds(10));
        options.readers->stop(*marker);
        require(status == std::future_status::ready, "the read-ahead did not finish");
      } else {
        require(after.routed - before.routed == 8 && after.read - before.read == 8 &&
                    after.readAhead - before.readAhead == predictions && after.prefetched - before.prefetched == hits,
                "the following block read the wrong experts");
      }
    }
  };
  group(&one, 0, 248, 132, 0);
  require(!one, "warmup retained prompt history");
  store.finishWarmup();
  group(&one, 0, 248, 132, 0);
  group(&one, 128, 248, 8, 8);
  group(&other, 256, 232, 132, 0);
  group(&one, 256, 232, 8, 0); // A changed route loads on demand.
  group(&one, 384, 232, 8, 8);
  group(nullptr, 512, 248, 132, 0);
  group(&one, 512, 232, 8, 8); // A mixed command taught neither request.
  group(&one, 768, 232, 132, 0); // Gap.
  group(&other, 384, 232, 8, 8);
  const std::weak_ptr<ExpertStore::PromptRoutes> ended = other;
  other.reset();
  require(ended.expired(), "the store kept an ended request's history alive");
  store.release();
  require(store.restore(splash::test::admitAll), "prompt read-ahead store failed to restore");
  group(&one, 896, 232, 132, 0);
}

// Check the 35B's actual dimensions without staging a block of its weights.
void compactLoadPolicy() {
  MoeShape shape{2048, 256, 8, 512};
  splash::DeviceCapabilities device;
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  struct Size {
    uint32_t blocks = 40, live = 0;
    bool direct = true;
    uint32_t liveSlots() const { return live; }
    bool isDirectAf5() const { return direct; }
  } size;
  const uint32_t half = size.blocks * shape.experts / 2;
  bool compact = true;
  const auto check = [&](uint32_t rows, bool decode, bool demand, bool wait) {
    const splash::model::detail::ExpertLoadPolicy policy{device, shape, rows, compact, decode,
                                                         rows <= ExpertStore::cycleRows(), longChunk(shape, rows)};
    require(policy.onDemand(size) == demand && policy.waitForSignal(size) == wait,
            "unexpected expert load policy for " + std::to_string(rows) + (decode ? " decode" : " prompt") +
                " rows on Apple" + std::to_string(device.appleGpuFamily) + "/" + std::to_string(device.gpuCoreCount) +
                " with " + std::to_string(size.live) + " live slots");
  };
  for (uint32_t live : {half - 1, half, half + 1}) {
    size.live = live;
    const bool enough = live >= half;
    check(3, true, enough, false);
    for (uint32_t rows : {4u, 8u, 9u, 16u, 17u, 24u, 32u}) {
      check(rows, false, false, false);
      check(rows, true, enough, enough);
    }
    check(33, true, false, false);
    check(33, false, false, true);
    check(128, false, false, true);
  }
  size.live = half;
  const auto fallback = [&] {
    check(8, true, true, false);
    check(9, true, false, false);
    check(32, true, false, false);
    check(33, false, false, false);
  };
  for (const auto &[family, cores] : {std::pair{9u, 20u}, {11u, 20u}, {10u, 16u}, {10u, 32u}, {10u, 0u}}) {
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    fallback();
  }
  device.appleGpuFamily = 10;
  device.gpuCoreCount = 20;
  shape.hiddenSize = 256;
  fallback();
  shape.hiddenSize = 2048;
  shape.expertIntermediateSize = 640;
  fallback();
  shape.expertIntermediateSize = 512;
  compact = false;
  fallback();
  size.direct = false;
  check(8, true, false, false);
}

// Exercise the 128-job boundary and both halves of a cold block. The
// second block's decode prediction comes from the first block's input.
// Rotate the second block's input so that the 128-job case needs exactly
// the other half while its read-ahead may still be writing.
void compactMlxStaging(MetalBackend &backend, const std::filesystem::path &directory) {
  compactLoadPolicy();
  constexpr MoeShape shape{256, 256, 8, 512};
  Model m = makeModel(backend, shape, GGUF_FMT_AF5G64, true, true);
  std::vector<float> router(shape.experts * shape.hiddenSize, 0.0f);
  for (uint32_t e = 0; e < shape.experts; ++e) router[e * shape.hiddenSize + e] = 1.0f;
  m.weights.router = floatSegment(backend, router, shape.experts, shape.hiddenSize);
  ExpertFile file(m, directory / "compact-mlx.bin", true);
  promptReadAhead(backend, m, file.blocks);
  auto options = storeOptions(arenaBytes(m, shape.experts), file.blocks, shape);
  require(options.memoryBytes == ExpertStore::minimumBytes(file.blocks, shape),
          "compact staging changed the minimum independently of the fixed bytes");
  Buffers b;
  freshRows(backend, b, shape);
  {
    // Same 40 weight images, different numbers of applications. A
    // five-pass loop over [12, 28) would use 520 command buffers for
    // expert loads alone if a 32-row cycle took two awake rounds.
    StreamedBlocks looped = file.blocks;
    looped.blocks.resize(40, file.blocks.blocks.front());
    looped.applications = 72;
    const uint64_t compact = ExpertStore::minimumBytes(looped, shape);
    looped.applications = 92;
    require(ExpertStore::minimumBytes(looped, shape) == compact, "a fitting loop lost compact staging");
    looped.applications = 96;
    const uint64_t standard = compact + (256 - 132) * 3ULL * 10 * 16384;
    require(ExpertStore::minimumBytes(looped, shape) == standard, "a loop left no room for spilled KV");
    looped.applications = 104;
    const auto full = storeOptions(arenaBytes(m, shape.experts), looped, shape);
    require(full.memoryBytes == standard, "the loop's fixed bytes omitted the extra places");
    ExpertStore store(backend, looped, shape, full);
    require(store.stats().stagingBytes == 256ULL * 3 * 10 * 16384 && store.stats().slots == shape.experts,
            "the loop did not allocate a full cycle");
    const StepPlan step = decodeStep(shape, 4, 8);
    allocate(backend, b, step.plan);
    verifyLanes(backend, b, step);
    auto weights = m.weights;
    store.bind(39, weights);
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, weights, step.plan);
    require(graph.command().events.size() == 1, "a deep loop scheduled a second cycle round");
  }
  const auto inputs = [&](uint32_t offset) {
    std::ranges::fill(b.input, 0.0f);
    for (uint32_t row = 0; row < kMaximumRows; ++row)
      for (uint32_t k = 0; k < 8; ++k)
        b.input[row * shape.hiddenSize + ((row + offset) % 32) * 8 + k] = (k + 1) * 0.25f;
    b.moe.input = bfloatBuffer(backend, b.input, "compact-mlx-input");
  };
  for (unsigned workers : {0u, 4u}) {
    options.readers = std::make_shared<splash::model::SsdReaders>(workers);
    for (const StepPlan &step : {decodeStep(shape, 1, 8), decodeStep(shape, 2, 8), prefillStep(shape, 17),
                                 decodeStep(shape, 4, 8), prefillStep(shape, 128)}) {
      ExpertStore store(backend, file.blocks, shape, options);
      // Five code pages plus a scale and bias page, each plane with
      // one page of slack, for each of the three projections.
      require(store.stats().stagingBytes == 132ULL * 3 * 10 * 16384 && store.stats().slots == shape.experts,
              "the compact store did not use exactly 132 places beside a block of slots");
      std::array<BlockMoeWeights, 2> blocks{m.weights, m.weights};
      for (uint32_t i = 0; i < 2; ++i) store.bind(i, blocks[i]);
      const auto use = step.lanes ? 1u : 0u;
      const uint32_t routed = std::min(step.plan.rows(), 32u) * 8;
      for (uint32_t i = 0; i < 2; ++i) {
        inputs(i * 16);
        const auto before = store.stats().uses[use];
        const auto want = runWeights(backend, m.weights, b, step);
        require(runWeights(backend, blocks[i], b, step) == want && slotsHoldTheirExperts(m, blocks[i], b, step.plan),
                "a compact round changed an output or a routed expert's planes");
        const auto after = store.stats().uses[use];
        require(after.routed - before.routed == routed && after.read - before.read == routed,
                "the compact fixture did not demand every distinct route");
        const uint32_t rounds = step.plan.rows() <= 16 ? 1 : 2;
        require(after.work.count - before.work.count == rounds + (!i && longChunk(shape, step.plan.rows())),
                "a compact load used the wrong number of host steps");
        if (!workers)
          require(after.readBytes - before.readBytes == file.source->bytes() / shape.experts * routed,
                  "compact staging read a boundary page twice with untouched read-ahead");
        if (i && rounds == 2 && step.plan.rows() <= ExpertStore::cycleRows()) {
          require(runWeights(backend, blocks[i], b, step) == want && slotsHoldTheirExperts(m, blocks[i], b, step.plan),
                  "a warm compact cycle changed its output or a routed expert's planes");
          const auto warm = store.stats().uses[use];
          require(warm.loads == after.loads + 1 && warm.routed == after.routed + routed &&
                      warm.read == after.read && warm.work.count == after.work.count + (step.lanes ? 1u : rounds),
                  "a warm compact cycle reread experts or used the wrong number of host steps");
        }
      }
    }
  }
  // Cold 24- and 32-row decodes with no preceding predictions. The same
  // final dispatch consumes 128 jobs, one overflow job or no jobs.
  options.readers = std::make_shared<splash::model::SsdReaders>(0);
  for (uint32_t lanes : {3u, 4u})
    for (uint32_t distinct : {128u, 129u}) {
      const StepPlan step = decodeStep(shape, lanes, 8);
      std::ranges::fill(b.input, 0.0f);
      for (uint32_t row = 0; row < step.plan.rows(); ++row)
        for (uint32_t k = 0; k < 8; ++k)
          b.input[row * shape.hiddenSize + (8 * row + k) % distinct] = (k + 1) * 0.25f;
      b.moe.input = bfloatBuffer(backend, b.input, "compact-boundary-input");
      const auto want = runWeights(backend, m.weights, b, step);
      ExpertStore store(backend, file.blocks, shape, options);
      auto block = m.weights;
      store.bind(1, block);
      // This smaller hidden size keeps prediction. The two rounds are
      // still conditional, with independent work beside the first only.
      {
        auto first = m.weights;
        store.bind(0, first);
        CommandGraph graph;
        splash::test::addMoeStep(graph, b.moe, first, step.plan);
        const auto events = graph.command().events;
        require(std::ranges::count(graph.dispatches(), "moe_route_select_f32",
                                   &splash::metal::ComputeDispatch::pipelineName) == 2 &&
                    events.size() == 2 && events[0].omitNext && !events[1].omitNext &&
                    events[0].beside && !events[1].beside && !events[0].waitForSignal && !events[1].waitForSignal,
                "compact fallback lost prediction or changed its conditional host pair");
      }
      for (bool warm : {false, true}) {
        const auto before = store.stats().uses[1];
        require(runWeights(backend, block, b, step) == want && slotsHoldTheirExperts(m, block, b, step.plan),
                "a conditional repack changed the compact output or slot planes");
        const auto after = store.stats().uses[1];
        const uint32_t rounds = !warm && distinct > 128 ? 2 : 1;
        require(after.loads - before.loads == 1 && after.routed - before.routed == distinct &&
                    after.read - before.read == (warm ? 0u : distinct) && after.work.count - before.work.count == rounds &&
                    after.pickup.count - before.pickup.count == rounds && after.resume.count - before.resume.count == rounds,
                "a compact load chose the wrong side of the 128-job boundary");
      }
    }
}

int streamedElasticSizes(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  using splash::model::ExpertChunkLayout;
  const Model big = makeModel(backend, shape, Q80, true), small = makeModel(backend, shape, Q5K, true),
              lone = makeModel(backend, shape, IQ2S, true);
  ExpertFile bigFile(big, directory / "big.bin"), smallFile(small, directory / "small.bin"),
      loneFile(lone, directory / "lone.bin");
  StreamedBlocks blocks = bigFile.blocks;
  blocks.blocks.insert(blocks.blocks.end(), smallFile.blocks.blocks.begin(), smallFile.blocks.blocks.end());
  blocks.blocks.push_back(loneFile.blocks.blocks.front());
  blocks.checks.push_back(smallFile.blocks.checks.front());
  blocks.checks.push_back(loneFile.blocks.checks.front());
  const Model *models[] = {&big, &big, &small, &small, &lone};
  const Model *sizes[] = {&big, &small};
  const uint32_t firstBlock[] = {0, 2};
  const uint64_t cap = 2 * shape.experts - 3, fixed = ExpertStore::fixedBytes(blocks, shape);
  // The floor's slots: a block's experts and a quarter more, or more where
  // one slot more of each streamed size would take no more bytes, so that the
  // store's floor share gives exactly those slots.
  uint64_t floor = shape.experts + shape.experts / 4;
  const auto streamedBytes = [&](uint64_t slots) { return arenaBytes(big, slots) + arenaBytes(small, slots); };
  while (streamedBytes(floor + 1) == streamedBytes(floor)) ++floor;
  ExpertStoreOptions options =
      storeOptions(streamedBytes(cap) + arenaBytes(lone, shape.experts) + kSpareBytes, blocks, shape);
  options.floorBytes = fixed + streamedBytes(floor) + arenaBytes(lone, shape.experts);
  options.bufferBytes = arenaBytes(lone, shape.experts);
  options.elasticChunkBytes = options.bufferBytes / 2;
  ExpertStore store(backend, blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 5> streamed{big.weights, big.weights, small.weights, small.weights, lone.weights};
  for (uint32_t block = 0; block < 5; ++block) store.bind(block, streamed[block]);
  int failures = 0;
  const auto fail = [&](const std::string &what) {
    printf("  elastic sizes %s FAIL\n", what.c_str());
    ++failures;
  };
  // Each streamed size's layout, as the store lays it out.
  std::array<ExpertChunkLayout, 2> layouts;
  for (size_t size = 0; size < 2; ++size) {
    layouts[size] = splash::model::streamedExpertChunkLayout(slotPlanes(*sizes[size]), static_cast<uint32_t>(cap),
                                                             static_cast<uint32_t>(floor), shape.experts,
                                                             options.bufferBytes, options.elasticChunkBytes,
                                                             splash::model::kExpertFloorShare);
    const splash::ops::ExpertChunks &chunks = streamed[firstBlock[size]].chunks;
    const ExpertChunkLayout &layout = layouts[size];
    if (streamed[firstBlock[size]].slots != cap || chunks.chunks() != layout.chunks ||
        chunks.floorSlots() != layout.floorSlots || chunks.chunkSlots() != layout.chunkSlots ||
        layout.floorChunks < 2 || layout.chunks <= layout.floorChunks)
      fail("size " + std::to_string(size) + ": " + std::to_string(chunks.chunks()) + " chunks of a floor chunk of " +
           std::to_string(chunks.floorSlots()) + " slots and elastic chunks of " +
           std::to_string(chunks.chunkSlots()) + ", not the layout's " + std::to_string(layout.chunks) +
           " chunks with its floor in " + std::to_string(layout.floorChunks) + ", at least two, and more above it");
  }
  if (failures) return failures;
  const splash::ops::ExpertChunks &loneChunks = streamed[4].chunks;
  const auto liveOf = [&](size_t size) { return streamed[firstBlock[size]].chunks.liveChunks(); };
  // A size's slots above its floor, as many as its live chunks hold.
  const auto aboveFloor = [&](size_t size) {
    return uint64_t{layouts[size].first(liveOf(size))} - layouts[size].first(layouts[size].floorChunks);
  };
  // The streamed size the store shrinks next (the larger share above its
  // floor, the first on a tie), or grows next (the smaller); -1 for none.
  const auto next = [&](bool shrinks) {
    int chosen = -1;
    for (int size = 0; size < 2; ++size) {
      const uint32_t live = liveOf(size);
      if (shrinks ? live <= layouts[size].floorChunks : live == layouts[size].chunks) continue;
      if (chosen < 0 || (shrinks ? aboveFloor(size) > aboveFloor(chosen) : aboveFloor(size) < aboveFloor(chosen)))
        chosen = size;
    }
    return chosen;
  };
  // The bytes of a size's chunk `chunk`.
  const auto chunkBytes = [&](size_t size, uint32_t chunk) {
    return arenaBytes(*sizes[size], layouts[size].held(chunk));
  };
  std::vector<StepPlan> plans{decodeStep(shape, 2), prefillStep(shape, 64),
                             prefillStep(shape, kMaximumRows)};
  Buffers b;
  // Every block's plans, and the address and slot tables of each size naming
  // its live chunks alone.
  const auto run = [&](const std::string &when) {
    for (const StepPlan &plan : plans)
      for (uint32_t block = 0; block < 5; ++block) {
        freshRows(backend, b, shape);
        const std::vector<uint16_t> want = runWeights(backend, models[block]->weights, b, plan);
        const ExpertStoreStats before = store.stats();
        if (runWeights(backend, streamed[block], b, plan) != want ||
            !slotsHoldTheirExperts(*models[block], streamed[block], b, plan.plan))
          fail(when + ", block " + std::to_string(block) + ", " + std::to_string(plan.plan.rows()) +
               " rows: output or slots differ from the resident experts'");
        const ExpertStoreStats after = store.stats();
        if (block == 4 && (after.uses[0].read != before.uses[0].read || after.uses[1].read != before.uses[1].read))
          fail(when + ": the size of one block read experts");
      }
    for (uint32_t block = 0; block < 5; ++block) {
      const splash::ops::ExpertChunks &chunks = streamed[block].chunks;
      const uint64_t live = block == 4 ? shape.experts : layouts[block / 2].first(chunks.liveChunks());
      const auto *table = static_cast<const uint32_t *>(streamed[block].slotTable.contents());
      for (uint32_t expert = 0; expert < shape.experts; ++expert)
        if (table[expert] != MOE_SLOT_ABSENT && table[expert] >= live) {
          fail(when + ", block " + std::to_string(block) + ": its slot table names a slot past its live chunks");
          break;
        }
      if (chunks.planes()->size() != uint64_t{chunks.liveChunks()} * MOE_EXPERT_CHUNK_ADDRESSES)
        fail(when + ", block " + std::to_string(block) + ": its address table names other than its live chunks");
    }
    if (loneChunks.liveChunks() != 1) fail(when + ": the size of one block's chunk went");
  };
  run("at the cap");
  // Down to the floors, a chunk at a time, by the shares above them.
  for (int step = 0;; ++step) {
    const int size = next(true);
    const std::array<uint32_t, 2> before{liveOf(0), liveOf(1)};
    const uint64_t bytes = store.releaseAboveFloor();
    const std::string when = "after shrink " + std::to_string(step);
    if (size < 0) {
      if (bytes) fail(when + ": a size at its floor gave a chunk back");
      break;
    }
    const int other = 1 - size;
    if (liveOf(size) != before[size] - 1 || liveOf(other) != before[other] ||
        bytes != chunkBytes(size, before[size] - 1)) {
      fail(when + ": gave back " + std::to_string(bytes) + " bytes, not size " + std::to_string(size) +
           "'s last live chunk, the larger share above its floor");
      if (!bytes) break;
    }
    run(when);
  }
  ExpertStoreStats stats = store.stats();
  uint64_t floorBytes = fixed + arenaBytes(lone, shape.experts);
  for (size_t size = 0; size < 2; ++size) {
    const ExpertChunkLayout &layout = layouts[size];
    floorBytes += arenaBytes(*sizes[size], layout.first(layout.floorChunks));
    if (liveOf(size) != layout.floorChunks || layout.first(layout.floorChunks) < floor ||
        layout.first(layout.floorChunks - 1) >= floor)
      fail("at the floor: size " + std::to_string(size) + " keeps " + std::to_string(liveOf(size)) +
           " chunks, not the " + std::to_string(layout.floorChunks) + " its floor of " + std::to_string(floor) +
           " slots takes");
  }
  const int grows = next(false);
  if (stats.floorBytes != floorBytes || store.releaseAboveFloor() || grows < 0 ||
      store.stats().growUnitBytes != chunkBytes(grows, liveOf(grows)))
    fail("at the floor: " + std::to_string(stats.floorBytes) + " bytes, not the floor chunks' " +
         std::to_string(floorBytes) + ", or it gives more back or would take another chunk than the next");
  // Back to the caps, a chunk at a time, by the shares above the floors.
  for (int size; (size = next(false)) >= 0;) {
    const std::array<uint32_t, 2> before{liveOf(0), liveOf(1)};
    const int other = 1 - size;
    if (!store.growTowardCap(splash::test::admitAll) || liveOf(size) != before[size] + 1 ||
        liveOf(other) != before[other] || loneChunks.liveChunks() != 1) {
      fail("a regrow took another chunk than size " + std::to_string(size) +
           "'s next, the smaller share above its floor");
      break;
    }
  }
  run("after the regrows");
  if (store.stats().growUnitBytes || liveOf(0) != layouts[0].chunks || liveOf(1) != layouts[1].chunks)
    fail("after the regrows: the sizes are not at their caps");
  // A restore takes back the floors alone, in one admission.
  store.release();
  uint32_t needed = 0;
  const auto admit = [&](uint64_t, const std::function<void()> &allocate) -> AllocationResult {
    ++needed;
    allocate();
    return {};
  };
  require(store.restore(admit), "a restore at the floors did not end");
  if (needed != 1 || liveOf(0) != layouts[0].floorChunks || liveOf(1) != layouts[1].floorChunks ||
      loneChunks.liveChunks() != 1 || store.stats().resident < shape.experts)
    fail("a restore took " + std::to_string(needed) + " admissions, not one for the floors alone");
  run("after a restore at the floors");
  while (store.stats().growUnitBytes)
    if (!store.growTowardCap(splash::test::admitAll)) {
      fail("a regrow after a restore at the floors was refused");
      break;
    }
  if (liveOf(0) != layouts[0].chunks || liveOf(1) != layouts[1].chunks)
    fail("regrows after a restore at the floors did not bring the sizes back to their caps");
  run("after regrows from the floors");
  printf("streamed experts of two sizes in %u and %u chunks, their floors in %u and %u, beside a size of one block: "
         "given back and taken back by their shares above their floors, through a restore at the floors, bitwise "
         "the resident experts' %s\n",
         layouts[0].chunks, layouts[1].chunks, layouts[0].floorChunks, layouts[1].floorChunks,
         failures ? "FAIL" : "ok");
  return failures;
}

// A load whose host steps do not run (one before them threw, as a streamed
// table's stage that fails does) still dispatches its repack, which then
// has no job: a shrink forgot the last load's, whose slots it gave back. Two
// blocks in memory for both blocks' experts but three, with a floor of a
// block's experts and elastic chunks of an eighth of the slots' bytes: block
// 1's long chunk loads into the floor chunk, then block 0's into the elastic
// chunks above it, its last round staging into the last; every chunk above
// the floor goes; then a command whose first host step throws before block
// 0's decode step's load fails with that step's error alone, and leaves the
// floor chunk's bytes and the slot tables as they were (run under
// MTL_SHADER_VALIDATION=1, a repack of the slots given back would also be an
// access out of bounds).
int streamedSkippedLoadAfterShrink(const std::string &metallibPath, const MoeShape &shape,
                                   const std::filesystem::path &directory) {
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = 2 * shape.experts - 3;
  ExpertStoreOptions options = storeOptions(arenaBytes(m, slots) + kSpareBytes, file.blocks, shape);
  options.floorBytes = ExpertStore::fixedBytes(file.blocks, shape) + arenaBytes(m, shape.experts);
  options.elasticChunkBytes = arenaBytes(m, slots / 8);
  ExpertStore store(backend, file.blocks, shape, options);
  growToCap(store);
  std::array<BlockMoeWeights, 2> streamed{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, streamed[block]);
  Buffers b;
  freshRows(backend, b, shape);
  const StepPlan chunk = prefillStep(shape, kMaximumRows), decode = decodeStep(shape, 1);
  static_cast<void>(runWeights(backend, streamed[1], b, chunk));
  static_cast<void>(runWeights(backend, streamed[0], b, chunk));
  if (!store.releaseToFloor() || streamed[0].chunks.liveChunks() != 1) {
    printf("  a skipped load after a shrink: the store gave nothing back FAIL\n");
    return 1;
  }
  // The floor chunk's regions and the slot tables, as they are.
  const auto contents = [](const MetalBuffer &buffer) {
    const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
    return std::vector<uint8_t>(bytes, bytes + buffer.sizeBytes());
  };
  std::vector<std::vector<uint8_t>> regions;
  for (const MetalBuffer &region : *streamed[0].chunks.planes()) regions.push_back(contents(region));
  const std::vector<uint8_t> tables[] = {contents(streamed[0].slotTable), contents(streamed[1].slotTable)};
  allocate(backend, b, decode.plan);
  verifyLanes(backend, b, decode);
  CommandGraph graph;
  graph.host([] { throw std::runtime_error("test step before a load"); });
  splash::test::addMoeStep(graph, b.moe, streamed[0], decode.plan);
  std::string error;
  try {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  bool unchanged = contents(streamed[0].slotTable) == tables[0] && contents(streamed[1].slotTable) == tables[1];
  for (size_t region = 0; region < regions.size(); ++region)
    unchanged = unchanged && contents((*streamed[0].chunks.planes())[region]) == regions[region];
  if (error.find("test step before a load") == std::string::npos || !unchanged) {
    printf("  a load whose host steps did not run after a shrink failed its command with \"%s\", or a repack "
           "wrote the floor chunk or a slot table changed FAIL\n",
           error.c_str());
    return 1;
  }
  printf("streamed experts: a load whose host steps do not run after a shrink repacks nothing ok\n");
  return 0;
}

// A size whose slots would take more than MOE_EXPERT_MAX_CHUNKS chunks of the
// largest buffer, which the expert kernels' address table holds at most, is
// refused: two blocks in memory for a block's experts and three more, under a
// largest buffer of a sixtieth of their bytes.
int streamedChunkLimit(MetalBackend &backend, const MoeShape &shape, const std::filesystem::path &directory) {
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = shape.experts + 3, arena = arenaBytes(m, slots);
  ExpertStoreOptions options = storeOptions(arena + kSpareBytes, file.blocks, shape);
  options.bufferBytes = arena / 60;
  const std::string expected = "takes more than " + std::to_string(MOE_EXPERT_MAX_CHUNKS);
  std::string refusal;
  try {
    ExpertStore refused(backend, file.blocks, shape, options);
  } catch (const std::invalid_argument &error) {
    refusal = error.what();
  }
  if (refusal.find(expected) == std::string::npos) {
    printf("streamed experts: a size of more than %u chunks of the largest buffer was not refused (%s) FAIL\n",
           MOE_EXPERT_MAX_CHUNKS, refusal.c_str());
    return 1;
  }
  printf("streamed experts: a size of more than %u chunks of the largest buffer is refused ok\n",
         MOE_EXPERT_MAX_CHUNKS);
  return 0;
}

// A source written since it was opened fails the load that reads it, which
// fails its command, and every later load; the store reports why.
int streamedSourceChanges(const std::string &metallibPath, const MoeShape &shape,
                          const std::filesystem::path &directory) {
  MetalBackend backend(metallibPath);
  const Model m = makeModel(backend, shape, Q4K, true);
  ExpertFile file(m, directory / "experts.bin");
  const uint64_t slots = shape.experts;
  ExpertStore store(backend, file.blocks, shape, storeOptions(arenaBytes(m, slots), file.blocks, shape));
  growToCap(store);
  std::array<BlockMoeWeights, 2> blocks{m.weights, m.weights};
  for (uint32_t block = 0; block < 2; ++block) store.bind(block, blocks[block]);
  const BlockMoeWeights &streamed = blocks[0];
  Buffers b;
  freshRows(backend, b, shape);
  // A one-row chunk loads top-k of the block's experts, which leaves the long
  // chunk below experts to read; a decode step's rows could route them all.
  static_cast<void>(runWeights(backend, streamed, b, prefillStep(shape, 1)));
  {
    std::ofstream append(file.path, std::ios::binary | std::ios::app);
    append.put(0);
  }
  std::string error;
  try {
    // The chunk's rows route experts that are not resident.
    static_cast<void>(runWeights(backend, streamed, b, prefillStep(shape, kMaximumRows)));
  } catch (const MetalBackendError &caught) {
    error = caught.what();
  }
  const std::string failure = store.stats().failure;
  if (error.find("host step failed") == std::string::npos ||
      error.find("written while the model is loaded") == std::string::npos ||
      failure.find("written while the model is loaded") == std::string::npos) {
    printf("streamed experts: a load of a written source did not fail its command (%s), or the store reports "
           "\"%s\" FAIL\n",
           error.c_str(), failure.c_str());
    return 1;
  }
  printf("streamed experts: a load of a written source fails its command, and the store reports it ok\n");
  return 0;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    const bool int8Only = argc == 3 && !std::strcmp(argv[2], "--int8-stream");
    if (argc != 2 && !int8Only) {
      std::cerr << "usage: expert_store_test <metallib> [--int8-stream]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const splash::test::TemporaryDirectory directory("expert-store");
      if (int8Only || splash::ops::KernelCalibration::of(backend.capabilities()).projection.prefillInt8)
        streamedInt8(backend, directory.path());
      if (int8Only) return 0;
      int failures = 0;
      for (const MoeShape &shape : kShapes) {
        printf("%u experts, top %u, hidden %u, %u wide:\n", shape.experts, shape.expertsPerToken, shape.hiddenSize,
               shape.expertIntermediateSize);
        failures += streamedExperts(backend, shape, directory.path()) +
                    streamedChunkOrder(backend, shape, directory.path()) +
                    streamedUnionLoads(backend, shape, directory.path()) +
                    streamedLoneBlockSize(backend, shape, directory.path()) +
                    streamedRounds(backend, shape, directory.path()) +
                    streamedReadFailures(argv[1], shape, directory.path()) +
                    streamedFaultBeforeRound(argv[1], shape, directory.path()) +
                    streamedRefusal(backend, shape, directory.path()) +
                    streamedChunks(backend, shape, directory.path()) +
                    streamedElastic(backend, shape, directory.path()) +
                    streamedPool(backend, shape, directory.path()) +
                    streamedElasticSizes(backend, shape, directory.path()) +
                    streamedMlxLayouts(backend, shape, directory.path()) +
                    streamedStartsAtItsFloor(backend, shape, directory.path()) +
                    streamedSkippedLoadAfterShrink(argv[1], shape, directory.path()) +
                    streamedChunkLimit(backend, shape, directory.path()) +
                    streamedSourceChanges(argv[1], shape, directory.path());
      }
      printf("%u experts, top %u, hidden %u, %u wide:\n", kFlashNextExperts.experts, kFlashNextExperts.expertsPerToken,
             kFlashNextExperts.hiddenSize, kFlashNextExperts.expertIntermediateSize);
      failures += streamedExperts(backend, kFlashNextExperts, directory.path(), {{Q20, false}});
      sharedMlxScans(backend, directory.path());
      sharedMlxScans(backend, directory.path(), true);
      untouchedMlxPlanes(backend, directory.path());
      onDemandMlxDecode(backend, directory.path());
      compactMlxStaging(backend, directory.path());
      saturatedCycle(backend, directory.path());
      directMlxAf5(backend, directory.path());
      if (failures) {
        std::cerr << "expert_store_test: " << failures << " failures\n";
        return 1;
      }
      std::cout << "expert_store_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
