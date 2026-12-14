#include "ops/HyperConnection.hpp"

#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

void requireShape(HyperShape shape) {
  if (!shape.hidden || !shape.streams || shape.streams > HYPER_CONNECTION_MAXIMUM_STREAMS)
    throw std::invalid_argument("invalid hyper-connection shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

HyperConnectionParams hyperParams(HyperShape shape, uint32_t rows, bool inject = false) {
  return {rows, shape.hidden, shape.streams, shape.rank, inject ? 1u : 0u};
}

// The bytes of `rows` rows of the fp32 streams, of `rows` bf16 rows of
// `width` values, and of `rows` rows' injection weights, an fp32 per stream.
uint64_t streamBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t bfloat16Bytes(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t weightBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.streams * sizeof(float); }

// The loop adapter's kernels are the norm's shapes (hyper_connection_norm_compiled).
void requireLoopShape(HyperShape shape) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no loop adapter kernel for the shape");
}

} // namespace

std::string hyperNormKernel(bool quarters, uint32_t hidden, bool combines) {
  return std::string(combines ? "hyper_connection_combine_norm_" : "hyper_connection_norm_") +
         (quarters ? "quarters_" : "loaded_") + std::to_string(hidden);
}

void HyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                              HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(embedding, bfloat16Bytes(rows, shape.hidden), "hyper-connection embedding");
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  graph.add("hyper_connection_init", {std::move(embedding), std::move(streams)}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

PreparedInput HyperConnection::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                              metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                              HyperShape shape, uint32_t rows, metal::MetalBuffer branch, LinearScratch scratch,
                              LinearInput layout, HyperMixPair pair) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject), combines = static_cast<bool>(branch);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects || combines) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (combines) requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  if (pair.mixerWeights || pair.mixerOutput) {
    if (!injects || !combines || layout != LinearInput::PrefillInt8)
      throw std::invalid_argument("a paired hyper norm requires combining, injecting INT8 mixes");
    requireBytes(pair.mixerWeights, weightBytes(shape, rows), "hyper mixer weights");
    if (pair.mixerOutput)
      requireBytes(pair.mixerOutput, bfloat16Bytes(rows, shape.hidden), "hyper mixer output");
  }
  // A mix binds its norm in the slots it does not use.
  metal::BufferList bindings{std::move(streams), norm.buffer, injects ? inject : norm.buffer, normalized,
                             injects || combines ? weights : norm.buffer, combines ? branch : norm.buffer};
  // An injecting mix of decode's few rows runs a threadgroup of a quarter per
  // stream each, the rest one of kThreads (kernels/shared/hyper_connection.metal).
  if (layout == LinearInput::PrefillInt8) {
    requirePrefillInt8Scratch(scratch, shape.width(), gguf_prefill_storage_rows(rows));
    bindings.push_back(scratch.input);
    bindings.push_back(scratch.sums);
    std::string kernel = hyperNormKernel(false, shape.hidden, combines) + "_int8";
    if (pair.mixerWeights) {
      kernel += pair.mixerOutput ? "_replay" : "_defer";
      bindings.push_back(pair.mixerWeights);
      bindings.push_back(pair.mixerOutput ? pair.mixerOutput : branch);
    }
    graph.add(kernel, std::move(bindings), hyperParams(shape, rows, injects), {rows, 1, 1}, {kThreads, 1, 1});
    return {normalized, layout};
  }
  const bool quarters = injects && rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS;
  graph.add(hyperNormKernel(quarters, shape.hidden, combines), std::move(bindings),
            hyperParams(shape, rows, injects), {rows, 1, 1},
            {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : kThreads, 1, 1});
  return {};
}

PreparedInput HyperConnection::addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_low", {std::move(low)}, hyperParams(shape, rows), {groups(rows * shape.rank), 1, 1},
              {kThreads, 1, 1});
    return {};
  }
  if (layout == LinearInput::PrefillInt8) {
    requirePrefillInt8Scratch(scratch, shape.rank, gguf_prefill_storage_rows(rows));
    const uint32_t threads = std::clamp((shape.rank / GGUF_PREFILL_INT8_GROUP) * 32u, 32u, kThreads);
    graph.add("hyper_connection_low_int8", {low, scratch.input, scratch.sums}, hyperParams(shape, rows),
              {rows, 1, 1}, {threads, 1, 1});
    return {low, layout};
  }
  requireTableScratch(scratch, layout, shape.rank, rows);
  graph.add(std::string("hyper_connection_low") + tableSuffix(layout), {low, scratch.input, scratch.sums},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
  return {std::move(low), layout};
}

PreparedInput HyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized,
                                      metal::MetalBuffer gate, metal::MetalBuffer mixed, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout, uint32_t scaleRows) {
  requireShape(shape);
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(gate, bfloat16Bytes(rows, shape.width()), "hyper-connection gate");
  requireBytes(mixed, bfloat16Bytes(rows, shape.hidden), "hyper-connection mix");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_mix", {std::move(normalized), std::move(gate), std::move(mixed)},
              hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
    return {};
  }
  if (layout == LinearInput::PrefillInt8) {
    if (!scaleRows) scaleRows = gguf_prefill_storage_rows(rows);
    if (scaleRows < rows) throw std::invalid_argument("short hyper INT8 scale stride");
    requirePrefillInt8Scratch(scratch, shape.hidden, scaleRows);
    graph.add("hyper_connection_mix_int8", {normalized, gate, mixed, scratch.input, scratch.sums}, HyperMixInt8Params{hyperParams(shape, rows), scaleRows},
              {rows, groups(shape.hidden / 2), 1}, {kThreads, 1, 1});
    return {mixed, layout};
  }
  // Each threadgroup writes whole spans of its 256 values.
  if (shape.hidden % kThreads) throw std::invalid_argument("a mix table takes whole threadgroups of values");
  requireTableScratch(scratch, layout, shape.hidden, rows);
  graph.add(std::string("hyper_connection_mix") + tableSuffix(layout),
            {std::move(normalized), std::move(gate), mixed, scratch.input, scratch.sums}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
  return {std::move(mixed), layout};
}

bool HyperConnection::addUpMix(metal::CommandGraph &graph, metal::MetalBuffer low, const Projection &up,
                               const LinearPlan &plan, metal::MetalBuffer normalized, metal::MetalBuffer mixed,
                               HyperShape shape) {
  const auto &segments = up.blocks().segments;
  const auto workload = plan.workload();
  const auto tile = plan.configuration().tile;
  const bool column = tile == LinearTile::GgufColumn;
  const bool m32 = workload.rows > kMatrixFragmentRows;
  const uint32_t matrixRows = m32 ? 2 * kMatrixFragmentRows : kMatrixFragmentRows;
  if (shape.streams != 4 || shape.hidden != 2048 || shape.rank != 256 || !workload.rows ||
      workload.rows > (column ? GGUF_COLUMN_ROWS : matrixRows) ||
      (!column && (tile != LinearTile::GgufMatrix || plan.storageRows() < matrixRows)) || plan.configuration().splits != 1 ||
      workload.epilogue != LinearEpilogue::None || plan.destination() != FloatOutput::BFloat16 ||
      up.rotation || up.planeInputs() || segments.size() != 1 || segments.front().isFloat() ||
      segments.front().outputSize != shape.width() ||
      up.inputSize != shape.rank || workload.matrix != LinearMatrix{shape.width(), shape.rank}) return false;
  const auto &w = segments.front();
  if (w.formatId != GGUF_FMT_AF8G64 && w.formatId != GGUF_FMT_AF6G64) return false;
  requireSegmentPlanes(w, "hyper up");
  requireBytes(low, bfloat16Bytes(plan.storageRows(), shape.rank), "hyper up input");
  requireBytes(normalized, bfloat16Bytes(workload.rows, shape.width()), "hyper up normalized");
  requireBytes(mixed, bfloat16Bytes(workload.rows, shape.hidden), "hyper up mix");
  const auto prefix = column ? "hyper_up_mix_column_" : m32 ? "hyper_up_mix_m32_" : "hyper_up_mix_";
  const auto kernel = std::string(prefix) + w.name();
  graph.add(kernel, {low, w.plane0, w.plane1Slot(), w.meta, normalized, mixed}, hyperParams(shape, workload.rows),
            {shape.hidden / GGUF_COLUMN_COLUMNS, 1, 1},
            {column ? GGUF_COLUMN_THREADS : shape.streams * 32, 1, 1});
  return true;
}

bool HyperConnection::addPrefillUpMix(metal::CommandGraph &graph, metal::MetalBuffer low, const Projection &up,
                                      const LinearPlan &plan, metal::MetalBuffer normalized, metal::MetalBuffer mixed,
                                      HyperShape shape, const LinearScratch &lowTable, const LinearScratch &mixTable,
                                      uint32_t scaleRows) {
  const auto &segments = up.blocks().segments;
  const auto workload = plan.workload();
  const uint32_t rows = workload.rows;
  if (!rows || !shape.hidden || shape.hidden % GGUF_TILE_COLUMNS || shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS ||
      !shape.rank || shape.rank % GGUF_PREFILL_INT8_GROUP || plan.preparedLayout() != LinearInput::PrefillInt8 ||
      workload.epilogue != LinearEpilogue::None || plan.destination() != FloatOutput::BFloat16 ||
      up.rotation || up.planeInputs() || segments.size() != 1 || segments.front().isFloat() ||
      segments.front().outputSize != shape.width() || up.inputSize != shape.rank ||
      workload.matrix != LinearMatrix{shape.width(), shape.rank}) return false;
  const auto &w = segments.front();
  if (w.formatId != GGUF_FMT_AF8G64 && w.formatId != GGUF_FMT_AF6G64) return false;
  requireSegmentPlanes(w, "hyper up");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper up normalized");
  requireBytes(mixed, bfloat16Bytes(rows, shape.hidden), "hyper up mix");
  if (!scaleRows) scaleRows = plan.storageRows();
  if (scaleRows < rows) throw std::invalid_argument("short hyper INT8 scale stride");
  requirePrefillInt8Scratch(mixTable, shape.hidden, scaleRows);
  addLow(graph, low, shape, rows, lowTable, LinearInput::PrefillInt8);
  const uint32_t rowTiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  const uint32_t tiles = (shape.hidden / GGUF_TILE_COLUMNS) * rowTiles;
  graph.add(std::string("hyper_up_mix_int8_") + w.name(),
            {lowTable.input, lowTable.sums, w.plane0, w.plane1Slot(), w.meta, normalized, mixed,
             mixTable.input, mixTable.sums},
            HyperMixInt8Params{hyperParams(shape, rows), scaleRows},
            {GGUF_PREFILL_INT8_WALK, (tiles + GGUF_PREFILL_INT8_WALK - 1) / GGUF_PREFILL_INT8_WALK, 1},
            {shape.streams * GGUF_PREFILL_INT8_THREADS, 1, 1});
  return true;
}

void HyperConnection::addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer weights, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  graph.add("hyper_connection_combine", {std::move(streams), std::move(branch), std::move(weights)},
            hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                    metal::MetalBuffer destination, RowRegion to, HyperShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows || uint64_t{to.column} + shape.hidden > to.stride) throw std::invalid_argument("invalid stream mean");
  requireBytes(streams, streamBytes(shape, rows), "stream mean input");
  requireBytes(destination, (uint64_t{to.row} + rows) * to.stride * sizeof(uint16_t), "stream mean output");
  const HyperStreamMeanParams mean{rows, shape.hidden, shape.streams, to.row, to.stride, to.column};
  graph.add("hyper_connection_stream_mean", {std::move(streams), std::move(destination)}, mean,
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  const uint64_t streams = streamBytes(shape, rows), gate = streamBytes(shape, 1);
  requireBytes(entry.streams, streams, "loop entry streams");
  requireBytes(entry.exits, streams, "loop entry exits");
  requireBytes(entry.anchor, streams, "loop entry anchor");
  requireBytes(entry.delta, streams, "loop entry delta");
  if (!entry.exitNorm.float32) throw std::invalid_argument("the loop entry's norm is not F32");
  requireBytes(entry.exitNorm.buffer, gate, "loop entry norm");
  requireBytes(entry.stateGate, gate, "loop entry state gate");
  requireBytes(entry.mixGate, gate, "loop entry mix gate");
  graph.add("loop_adapter_entry_" + std::to_string(shape.hidden),
            {entry.streams, entry.exits, entry.anchor, entry.delta, entry.exitNorm.buffer, entry.stateGate,
             entry.mixGate},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                                   metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "loop mixer streams");
  requireBytes(delta, streamBytes(shape, rows), "loop mixer delta");
  requireBytes(kappa, streamBytes(shape, 1), "loop mixer kappa");
  requireBytes(gamma, streamBytes(shape, 1), "loop mixer gamma");
  graph.add("loop_adapter_mixer_" + std::to_string(shape.hidden),
            {std::move(streams), std::move(delta), std::move(kappa), std::move(gamma)}, hyperParams(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
