#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace splash::engine {

class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// server/server.py's _native_command writes the protocol pinned by
// dev/tests/engine/native_command_golden.txt. See RuntimeResourcesConfig for planning.
struct NativeArguments final {
  std::filesystem::path modelRoot;
  model::ModelDescriptor model; // servedFor applies YaRN past the native window.
  uint32_t maxContext = 0; // Zero selects auto.
  uint32_t relaunchContext = 0; // First engine's served context on every relaunch, else zero.
  uint64_t maxMemoryBytes = 0; // Zero selects auto.
  CacheDiskQuota maxCacheDisk{.automatic = true}; // Auto when MAX_CACHE_DISK_BYTES is absent.
  uint64_t maxCacheDiskWritesBytes = 0; // Average SSD write budget per day, zero for none.
  // Sparse history saves earlier turns at least Cache::kSparseHistoryFloorTokens apart.
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  uint32_t replyCheckpointTokens = kReplyCheckpointTokens; // Zero disables durable checkpoints.
  bool persistentCache = false; // Keep files for the next process.
  std::filesystem::path cacheRoot; // Empty selects ~/Library/Caches/Splash/prefix-cache.
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  bool exactCachedStates = false; // --cached-states exact retains stateFormat.
  double decodeShare = EngineConfig{}.decodeShare;
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  double idleReleaseSeconds = RuntimeResourcesConfig{}.idleReleaseSeconds; // Infinite for off.
  bool preventIdleSleep = true; // --idle-sleep prevent keeps the Mac awake during requests.
  // A dense target can split prefill FFN with the Neural Engine when faster.
  bool neuralEngine = true; // splash serve --disable-ane disables the split.
  bool recalibrateAne = false; // --recalibrate-ane skips this Mac's saved calibration.
  // --ple-memory and --expert-memory budget cached per-layer embedding (PLE)
  // rows and routed MoE experts in bytes. The rest stream from SSD. Auto lets
  // the planner decide, and off loads the whole table or store.
  StreamedSetting pleMemory;
  StreamedSetting expertMemory;
  std::optional<uint64_t> sparseKvMemory; // Auto (unset) uses the hot block cache floor.
  bool kvSpillAlways = false; // --kv-spill always tests SSD spill even where KV fits.
  model::VerifyRows verifyRows = model::VerifyRows::Auto; // Draft rows verified per cycle.
  // --max-concurrent-requests accepts 1 through ExecutionLimits::maximumBatchWidth.
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // --activations auto|bf16|auto-streamed controls int8 rounding. Unset if omitted.
  std::optional<ops::Int8Activations> int8Activations;
  // --weights original keeps the target's 16-bit projections. Auto loads them as Q8_0.
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
};

// Reads `serve-native MODEL_DIRECTORY MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto
// [MAX_CACHE_DISK_BYTES] [--name value]...` after main matches the command.
// Throws UsageError for invalid arguments and ModelRootError if the directory
// lacks target/ or draft/, or model inspection or loop adapter loading fails.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
