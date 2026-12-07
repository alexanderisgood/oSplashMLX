#pragma once

// The input table a producer can write for the projection that consumes it
// (the norm's for the input, gate/up and logits projections; the attention
// gate's and the GDN decode's for the out-projection), prepared by the
// consumer's own kernel: the reference the Metal tests hold the producers that
// write the table themselves to, byte for byte.

#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace splash::test {

// Prepares `lanes` verify blocks of the plain bf16 rows in `input`, `width`
// wide, as the `layout` table and sums, with the dispatch the register tile
// issues when no producer wrote the table (Linear::addGgufRegister in
// ops/LinearGguf.cpp).
inline void addReferencePreparation(metal::CommandGraph &graph, ops::LinearInput layout,
                                    const metal::MetalBuffer &input,
                                    const metal::MetalBuffer &table,
                                    const metal::MetalBuffer &sums, uint32_t width,
                                    uint32_t lanes) {
  if (layout == ops::LinearInput::Plain)
    throw std::invalid_argument("a plain input has no table to prepare");
  graph.add("decode_linear_gguf_prepare", {input, table, sums}, width, {width / 32, lanes, 1}, {128, 1, 1});
}

// Seed the padding too, so comparing the full allocations checks every unwritten row.
inline ops::LinearScratch prefillInt8Scratch(metal::MetalBackend &backend, uint32_t width, uint32_t rows) {
  const uint32_t storage = gguf_prefill_storage_rows(rows);
  ops::LinearScratch scratch{sharedBuffer(backend, gguf_prefill_int8_table_bytes(width, storage)),
                             sharedBuffer(backend, gguf_prefill_int8_scale_bytes(width, storage)), {}, {}};
  for (const auto &buffer : {scratch.input, scratch.sums}) std::memset(buffer.contents(), 0xa5, buffer.sizeBytes());
  return scratch;
}

inline void checkPrefillInt8(metal::MetalBackend &backend, const metal::MetalBuffer &plain,
                             const ops::LinearScratch &actual, uint32_t width, uint32_t rows) {
  const auto expected = prefillInt8Scratch(backend, width, rows);
  metal::CommandGraph graph;
  ops::addGgufPrefillInt8Quantize(graph, plain, expected.input, expected.sums, width, rows,
                                  gguf_prefill_storage_rows(rows));
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  require(!std::memcmp(actual.input.contents(), expected.input.contents(), expected.input.sizeBytes()),
          "fused INT8 codes differ from standalone quantization");
  require(!std::memcmp(actual.sums.contents(), expected.sums.contents(), expected.sums.sizeBytes()),
          "fused INT8 scales or sums differ from standalone quantization");
}

} // namespace splash::test
