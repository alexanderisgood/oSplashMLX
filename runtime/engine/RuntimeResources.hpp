#pragma once

#include "ops/Vision.hpp"
#include "engine/AneFfnStartup.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/Cache.hpp"
#include "engine/CacheDirectory.hpp"
#include "engine/DiskSpace.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/KvPageTier.hpp"
#include "ops/PageStorage.hpp"
#include "model/KvBlockCache.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "engine/MemoryAudit.hpp"
#include "engine/Protocol.hpp"
#include "engine/ReleasableMemory.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/ExecutionPlans.hpp"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace splash::engine {

enum class RuntimeResourceStage {
  Configuration,
  BackendCreation,
  CapabilityValidation,
  ModelLoading,
  MemoryPlanning,
  StorageAllocation,
};

[[nodiscard]] std::string_view runtimeResourceStageName(RuntimeResourceStage stage);

// What /status reports of the loaded model, the build and the KV pages.
// Both digests are SHA-256 in lowercase hex.
struct RuntimeCacheIdentity {
  // The combined manifest of every model the runtime loaded.
  std::string modelLayoutSha256;
  std::string buildId;
  kv::Layout kvLayout;
  // Every cached key uses the target's RoPE scaling.
  model::RopeScaling ropeScaling;
  // The target model's manifest.
  std::string targetModelSha256;
  // Precision of cached data. Models without GDN layers use "none" for states.
  std::string_view cachedStates = "int8";
  ops::Int8Activations activations = ops::Int8Activations::On;
};

[[nodiscard]] RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                                            std::string_view targetManifestSha256,
                                                            std::string_view buildId, kv::Layout targetKvLayout,
                                                            model::RopeScaling ropeScaling);

// Persistent cache directories depend on model identity, KV and state layouts, RoPE scaling,
// activation policy and file format. Builds share a directory until the format changes.
[[nodiscard]] std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                                   const model::CompositeStateLayout &states);

// The persistent tier has one file per kv::Component (base first) and one for states.
struct PersistentCacheFiles final {
  std::unique_ptr<CacheDirectory> directory;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  std::shared_ptr<model::SlotFile> states;
};

// Explain a host reserve or GPU memory refusal and how to recover.
[[nodiscard]] std::string startMemoryRefusal(std::string_view why);

// The memory plan counts each weight category from the loaded model, so
// every category the model has must report its allocation and identity.
void requireLoadedModel(const model::LoadedModel &loaded);

// KV pages and states share --max-cache-disk. Auto needs room for staging and files,
// up to kAutomaticCacheDiskBytes on the volume. An explicit zero disables both.
struct CacheDiskQuota final {
  bool automatic = false;
  uint64_t bytes = 0;
};

struct RuntimeResourcesConfig {
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  // Cached states keep stateFormat rather than codes (--cached-states exact).
  bool exactCachedStates = false;
  std::filesystem::path metallibPath;
  std::filesystem::path modelRoot;
  model::ModelDescriptor model;
  std::string buildId;
  uint64_t maximumMemoryBytes = 0;
  CacheDiskQuota cacheDisk;
  // --max-cache-disk-writes limits daily average writes. Zero is unlimited.
  uint64_t cacheDiskWritesPerDay = 0;
  // --cache-history-spacing controls the spacing of older turns in Cache::sparseHistory.
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  // One directory per persistentCacheNamespace(). Empty disables the root.
  // Startup removes directories unused for two weeks.
  std::filesystem::path cacheRoot;
  // --persistent-cache keeps files under cacheRoot across restarts. Otherwise they are temporary.
  bool persistentCache = false;
  // Auto probes each candidate volume before opening files. DiskSpace then tracks the chosen one.
  std::function<std::optional<DiskVolume>(const std::filesystem::path &directory)> diskVolume = volumeOf;
  // --max-image-patches applies only with vision loaded. The wire parser keeps its own ceiling.
  uint32_t maximumImagePatches = ops::kMaximumImagePatches;
  // --idle-release sets both the wired buffer lifetime after the last command and the idle
  // time without requests before NativeRuntime releases weights and arenas. Infinity keeps both.
  double idleReleaseSeconds = metal::kResidencyKeepAliveSeconds;
  // Reclaimable host memory, sampled at every Metal operation during startup
  // and by the governor afterwards.
  MemoryGovernor::HostMemoryProvider hostMemory = queryHostMemory;
  // --ple-memory sizes the GGUF n-gram row cache. Off or room for the entire table loads it.
  // Auto uses planStreamedMemory. A target without a table ignores the setting with a warning.
  StreamedSetting pleMemory;
  // --expert-memory fixes the stream store's floor and cap, including staging and tables.
  // Auto lets the plan choose the cap and the store choose the floor. Off loads all experts.
  // A size large enough to load them all or a dense model reports the setting as ignored.
  StreamedSetting expertMemory;
  // --sparse-kv-memory sizes the spill reader's hot block cache. Auto keeps its floor.
  std::optional<uint64_t> sparseKvMemory;
  // --kv-spill always exercises spill on every eligible request for validation.
  bool kvSpillAlways = false;
  // --verify-rows all makes benchmark rounds repeatable by verifying each lane's full draft.
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  // --max-concurrent-requests: the lanes the runtime runs and plans for.
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // --activations fixes the eligible int8 paths for the engine's life. Defaults to ModelDescriptor::activations.
  std::optional<ops::Int8Activations> int8Activations;
  // --weights chooses published 16-bit projections or Q8_0 for sizing, geometry and loading.
  // The choice also enters the manifest and persistent cache namespace.
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
  // --disable-ane disables the prefill FFN split. Benchmark rounds reuse the first split.
  AneFfnSetting aneFfn;
  // --relaunch-context preserves the first engine's context if it still fits. Zero is a fresh start.
  // Plan staging normally, but constrain context by free disk space only above this point. Spill
  // opens what the volume can hold. Without --max-context, limit the Neural Engine split to units
  // that leave this context, falling back to GPU alone when none do.
  uint32_t relaunchContext = 0;
  // Sample the process pressure observer at startup Metal boundaries, then on transport control passes.
  std::function<MemoryPressure()> memoryPressure;
  std::function<bool()> cancelled;
};

enum class RuntimeResourceFailure {
  Other,
  HostCapacity,
  EngineCapacity,
  DriverAllocation,
};

[[nodiscard]] constexpr RuntimeResourceFailure resourceAllocationFailure(
    metal::AllocationFailure failure) noexcept {
  switch (failure) {
  case metal::AllocationFailure::HostPressure:
    return RuntimeResourceFailure::HostCapacity;
  case metal::AllocationFailure::EngineBudget:
    return RuntimeResourceFailure::EngineCapacity;
  case metal::AllocationFailure::DriverRejected:
    return RuntimeResourceFailure::DriverAllocation;
  default:
    return RuntimeResourceFailure::Other;
  }
}

// RuntimeBootstrapReport::describe reports the failing stage and what().
class RuntimeResourcesError final : public std::runtime_error {
public:
  RuntimeResourcesError(RuntimeResourceStage stage, std::string message,
                        std::string budgetDescription = {},
                        RuntimeResourceFailure failure = RuntimeResourceFailure::Other,
                        std::optional<protocol::StartShortfall> shortfall = std::nullopt);
  RuntimeResourcesError(RuntimeResourceStage stage, const metal::MetalBackendError &error,
                        std::string budgetDescription = {});

  [[nodiscard]] RuntimeResourceStage stage() const noexcept { return stage_; }
  [[nodiscard]] RuntimeResourceFailure failure() const noexcept { return failure_; }
  [[nodiscard]] const std::string &budgetDescription() const noexcept { return budgetDescription_; }
  // MemoryPlanning reports the minimum required budget on EngineCapacity failures.
  [[nodiscard]] const std::optional<protocol::StartShortfall> &shortfall() const noexcept { return shortfall_; }
  // Metal commands can fail even before warmup (ANE setup or expert fill). Startup reports
  // Internal or, for GPU memory exhaustion, CommandMemory, which it never retries.
  [[nodiscard]] bool commandFailed() const noexcept { return commandFailed_; }
  [[nodiscard]] bool commandOutOfMemory() const noexcept { return commandOutOfMemory_; }

private:
  RuntimeResourceStage stage_;
  RuntimeResourceFailure failure_;
  std::string budgetDescription_;
  std::optional<protocol::StartShortfall> shortfall_;
  bool commandFailed_ = false;
  bool commandOutOfMemory_ = false;
};

// Attribute the limit to --max-memory only when it set the budget.
[[nodiscard]] constexpr protocol::ShortfallBound
memoryBound(uint64_t configuredLimitBytes, uint64_t hardBudgetBytes) noexcept {
  return configuredLimitBytes && hardBudgetBytes == configuredLimitBytes
             ? protocol::ShortfallBound::MaxMemory
             : protocol::ShortfallBound::DeviceMemory;
}

// Owns every process-wide native resource exactly once. Members go in
// reverse declaration order: what the engine gives back while idle -> the
// readers of spilled KV (history stream, hot block cache) -> Neural Engine
// split -> Cache -> KV pool -> the disk tier's space -> KV disk tier -> state
// storage -> KV page storage -> governor -> loaded model -> SSD readers ->
// Metal backend -> a persistent tier's directory, whose lock goes last.
// The readers of spilled KV drain their reads before the cache and the tier
// whose copies they read go, and those drain theirs before the SSD readers
// stop. The tier's files, whose writes hold back for the readers' urgent
// reads, only watch them (SsdReaders::criticalBusyProbe), so they and their
// slots may outlive them. The KV disk tier must go before the KV page
// storage: its IO worker reads and writes pages in place in the extents, and
// its destructor waits for every transfer in flight. A persistent tier's
// files are sealed first, however the process ends, so that the copies the
// cache lets go of stay for the next process.
class RuntimeResources final {
public:
  // The ANE split must leave --max-context (zero for AneFfnOutcome::context) and any
  // relaunch context intact. A persistent tier restores the previous cache before returning.
  [[nodiscard]] static std::unique_ptr<RuntimeResources>
  create(const RuntimeResourcesConfig &config, uint32_t requestedContextTokens);

  RuntimeResources(const RuntimeResources &) = delete;
  RuntimeResources &operator=(const RuntimeResources &) = delete;
  ~RuntimeResources();

  // Ready closes the startup Floor claim and begins the persistent directory's one-minute probation.
  void beginServing();
  // An engine failure during probation clears the persistent tier on the next start.
  void engineFailed() noexcept;
  // After Engine::flushRestorePoints, close the tier, sync files and record a clean end.
  // Returns false on failure, true immediately if there is no persistent tier.
  [[nodiscard]] bool closePersistentCache();

  [[nodiscard]] metal::MetalBackend &backend() noexcept { return *backend_; }
  [[nodiscard]] const EngineMemoryPlan &memoryPlan() const noexcept { return memoryPlan_; }
  [[nodiscard]] MemoryGovernor &memoryGovernor() noexcept { return *memoryGovernor_; }
  [[nodiscard]] engine::Cache &cache() noexcept { return *cache_; }
  // Startup warmup holds its runway (KvPool::RunwayHold).
  [[nodiscard]] KvPool &kvPool() noexcept { return *kvPool_; }
  [[nodiscard]] const RuntimeCacheIdentity &cacheIdentity() const noexcept { return cacheIdentity_; }
  // The larger share the prefill FFN's Neural Engine split runs at, of one
  // step or two, and the least rows of a command it takes; 0 for none.
  [[nodiscard]] double aneFfnShare() const noexcept {
    using Steps = ops::AneFfn::Steps;
    return aneFfn_ ? std::max(aneFfn_->share(Steps::One), aneFfn_->share(Steps::Two)) : 0.0;
  }
  [[nodiscard]] uint32_t aneFfnMinimumRows() const noexcept { return aneFfn_ ? aneFfn_->minimumRows() : 0; }
  // How the start's split came out, and the automatic context.
  [[nodiscard]] const AneFfnOutcome &aneFfnOutcome() const noexcept { return aneFfnOutcome_; }
  // A pending split calibrates on the runtime's prefill buffers with the GPU time of its
  // first full chunk. RuntimeModel::setAneFfn applies the split from the next command.
  [[nodiscard]] bool aneFfnPending() const noexcept { return aneFfnPending_.has_value(); }
  void finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime);
  // The split as it stands now, for /status.
  [[nodiscard]] AneFfnSnapshot aneFfnSnapshot() const;
  // The streamed PLE table's store (--ple-memory), if the model has one.
  [[nodiscard]] std::optional<model::SparseRowStats> streamedTableStats() const;
  // The streamed routed experts' store (--expert-memory), if the model has one.
  [[nodiscard]] std::optional<model::ExpertStoreStats> streamedExpertStats() const;
  // Which requests keep their KV on the SSD cache (EngineConfig::spill).
  [[nodiscard]] EngineSpillConfig spillConfig() const noexcept;
  // What the SSD cache holds and did of spilled KV (Cache::spillSnapshot), for
  // /status, none for a target that keeps its KV in memory; engine thread.
  [[nodiscard]] std::optional<KvSpillSnapshot> kvSpillSnapshot() const;
  // The readers of spilled KV, which only a target whose KV spills has: the
  // hot block cache and the history stream.
  [[nodiscard]] std::optional<model::KvBlockCacheStats> kvBlockCacheStats() const;
  [[nodiscard]] std::optional<model::KvHistoryStreamStats> kvHistoryStreamStats() const;

  [[nodiscard]] model::RuntimeContext modelContext();
  // What the engine gives back while idle (NativeLoopConfig::weights): the
  // weight images, any expert store, the runtime arenas once the start
  // attaches them, and the Neural Engine split's program if it runs one.
  [[nodiscard]] ReleasableMemory &releasableMemory() noexcept { return releasableMemory_; }
  [[nodiscard]] ActualMemoryReport
  actualMemoryReport(const model::ModelMemoryActual &modelMemory) const;

private:

  RuntimeResources(PersistentCacheFiles persistentCache,
                   std::unique_ptr<metal::MetalBackend> backend,
                   std::shared_ptr<model::SsdReaders> readers,
                   model::LoadedModel model, ops::ExecutionPlans operators,
                   EngineMemoryPlan memoryPlan,
                   RuntimeCacheIdentity cacheIdentity,
                   std::unique_ptr<MemoryGovernor> memoryGovernor, ClaimId startClaim,
                   std::unique_ptr<MemoryGovernor::Scope> startScope,
                   std::unique_ptr<kv::PageStorage> kvPages,
                   std::unique_ptr<model::QwenStateStorage> stateStorage,
                   std::unique_ptr<KvPageTier> kvTier,
                   std::unique_ptr<DiskSpace> diskSpace,
                   std::unique_ptr<KvPool> kvPool,
                   std::unique_ptr<engine::Cache> cache,
                   AneFfnStart aneFfn, kv::Format kvFormat, std::string buildId, std::function<bool()> cancelled,
                   std::unique_ptr<model::KvBlockCache> blockCache,
                   std::unique_ptr<model::KvHistoryStream> historyStream, bool spillAlways,
                   model::VerifyRows verifyRows);
  // Takes back the restore points the last process left in a persistent
  // tier (Cache::adopt) and opens its files for this one.
  void adoptPersistentCache();
  void stopProbation() noexcept;

  PersistentCacheFiles persistentCache_;
  std::unique_ptr<metal::MetalBackend> backend_;
  // The engine's one pool of SSD readers: the model's streamed weights, the
  // KV tier and the readers of spilled KV read on it.
  std::shared_ptr<model::SsdReaders> readers_;
  model::LoadedModel model_;
  ops::ExecutionPlans operators_;
  EngineMemoryPlan memoryPlan_;
  RuntimeCacheIdentity cacheIdentity_;
  std::unique_ptr<MemoryGovernor> memoryGovernor_;
  // The start's Floor claim and its scope, from the governor's construction
  // until serving begins; the scope goes before the governor.
  ClaimId startClaim_;
  std::unique_ptr<MemoryGovernor::Scope> startScope_;
  std::unique_ptr<kv::PageStorage> kvPages_;
  std::unique_ptr<model::QwenStateStorage> stateStorage_;
  std::unique_ptr<KvPageTier> kvTier_;
  // What the cache measures the disk tier's volume with (Cache::keepDiskLimit).
  std::unique_ptr<DiskSpace> diskSpace_;
  std::unique_ptr<KvPool> kvPool_;
  std::unique_ptr<engine::Cache> cache_;
  std::unique_ptr<ops::AneFfn> aneFfn_;
  // A spill-capable target's readers of its spilled KV; none for another.
  std::unique_ptr<model::KvBlockCache> blockCache_;
  std::unique_ptr<model::KvHistoryStream> historyStream_;
  // Over model_'s images, its expert store if it has one, and aneFfn_.
  ReleasableMemory releasableMemory_;
  AneFfnOutcome aneFfnOutcome_;
  // The start's split left to set up (aneFfnPending), and what its model
  // needs then: the KV format, the build and the start's cancellation.
  std::optional<AneFfnStart> aneFfnPending_;
  kv::Format kvFormat_;
  std::string buildId_;
  std::function<bool()> cancelled_;
  // --kv-spill always.
  bool spillAlways_ = false;
  // --verify-rows, which modelContext() passes on.
  model::VerifyRows verifyRows_ = model::VerifyRows::Auto;
  // Ends a probation once it has lasted, unless the process stops first.
  std::thread probation_;
  std::mutex probationMutex_;
  std::condition_variable probationWake_;
  bool probationStopped_ = false;
};

// Where the model's side of the split (aneFfnModel) times and prepares it:
// with `buffers`, on the prefill buffers of a dense FFN and the hidden rows
// its layers alternate between that `buffers` hands its use, the engine's
// own; without, on a prefill arena allocated for each call. Its programs wait
// for the ANE's service until `cancelled` returns true.
struct AneFfnTiming final {
  using Use = std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  std::function<bool()> cancelled;
  std::function<void(const Use &)> buffers;
};

// The model's side of the split of `loaded`'s target on `backend`, valid
// while `backend`, `loaded` and `operators` are: it times and prepares the
// split as `timing` says, and its calibrations are remembered beside the
// programs (ane::recall) under its layers' shapes and formats and the
// Int8Activations its GPU part plans with (ops::AneFfn::calibrationKey), the
// device, the macOS version, the engine's `buildId` and the most units the
// plan holds.
[[nodiscard]] AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                      const ops::ExecutionPlans &operators, kv::Format format,
                                      std::string_view buildId, AneFfnTiming timing);

} // namespace splash::engine
