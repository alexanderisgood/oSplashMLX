#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "ops/MoE.hpp"

#include <cstdint>

namespace splash::model::detail {

// One load can consult two sizes. Prediction depends on the next
// block's live slots and the wait hint on the current block's.
struct ExpertLoadPolicy final {
  const DeviceCapabilities &device;
  const ops::MoeShape &shape;
  uint32_t rows;
  bool compact, decode, cycle, longChunk;

  // With these projection sizes, the 20-core M5 Pro's resident passes
  // can cover a host wake and demand reads for up to four 8-row lanes.
  [[nodiscard]] bool compactM5() const noexcept {
    return compact && shape.hiddenSize == 2048 && shape.expertIntermediateSize == 512 &&
           device.gpuClass() == GpuClass::Apple10 && device.gpuCoreCount == 20;
  }
  // Read the live chunk count only when this step can skip prediction.
  [[nodiscard]] bool onDemand(const auto &size) const noexcept {
    if (!decode || rows > 32 || (rows > 8 && !compactM5()) || longChunk) return false;
    return 2ULL * size.liveSlots() >= uint64_t{size.blocks} * shape.experts && size.isDirectAf5();
  }
  [[nodiscard]] bool waitForSignal(const auto &size) const noexcept {
    return compactM5() && (decode ? rows >= 4 && onDemand(size) : !cycle);
  }
};

} // namespace splash::model::detail
