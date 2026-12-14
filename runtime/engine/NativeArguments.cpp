#include "engine/NativeArguments.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace splash::engine {
namespace {

bool parseNumber(std::string_view value, auto &result) {
  const char *end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end;
}

bool parsePositive(std::string_view value, auto &result) {
  return parseNumber(value, result) && result != 0;
}

void parseAutoLimit(std::string_view value, const char *name, auto &result) {
  if (value == "auto")
    result = 0;
  else if (!parsePositive(value, result))
    throw UsageError(std::string(name) + " must be auto or a positive integer");
}

uint32_t parseCount(std::string_view option, std::string_view value, uint32_t most) {
  uint32_t count = 0;
  if (!parsePositive(value, count) || count > most)
    throw UsageError(std::string(option) + " requires an integer in [1, " +
                     std::to_string(most) + "]");
  return count;
}

uint32_t parseReplyCheckpointTokens(std::string_view value) {
  uint32_t tokens = 0;
  if (!parseNumber(value, tokens) || tokens % KvCache::pageTokens)
    throw UsageError("--reply-checkpoint-tokens requires zero or a multiple of " +
                     std::to_string(KvCache::pageTokens));
  return tokens;
}

bool parseFinite(std::string_view value, double &result) {
  return parseNumber(value, result) && std::isfinite(result);
}

StreamedSetting parseStreamedSetting(std::string_view option, std::string_view value) {
  if (value == "auto")
    return {};
  if (value == "off")
    return {StreamedSetting::Mode::Off, 0};
  StreamedSetting result{StreamedSetting::Mode::Size, 0};
  if (!parsePositive(value, result.bytes))
    throw UsageError(std::string(option) + " requires a positive byte count, auto or off");
  return result;
}

std::filesystem::path requireModelRoot(std::string_view argument) {
  std::error_code error;
  const auto root = std::filesystem::canonical(std::filesystem::path(argument), error);
  if (error || !std::filesystem::is_directory(root, error))
    throw ModelRootError("MODEL_DIRECTORY must name an existing directory");
  for (const char *role : {"target", "draft"}) {
    if (!std::filesystem::is_directory(root / role, error))
      throw ModelRootError(
          "MODEL_DIRECTORY must hold the model's target/ and draft/ directories");
  }
  return root;
}

// An invalid loop adapter counts as a model root failure.
model::ModelDescriptor inspectModel(const std::filesystem::path &root,
                                    const std::optional<std::filesystem::path> &loopAdapter) {
  try {
    model::ModelDescriptor model = model::inspectModelRoot(root);
    return loopAdapter ? model::withLoopAdapter(std::move(model), *loopAdapter) : model;
  } catch (const std::exception &error) {
    throw ModelRootError(error.what());
  }
}

} // namespace

NativeArguments parseNativeArguments(int argc, const char *const *argv) {
  if (argc < 5)
    throw UsageError("serve-native requires MODEL_DIRECTORY, MAX_CONTEXT and MAX_MEMORY_BYTES");
  NativeArguments result;
  // Read once the model's own context is known.
  std::optional<std::string_view> relaunchContext;
  std::optional<std::filesystem::path> loopAdapter;
  // The Python server supplies this fallback on first launch and on relaunch.
  const char *launcherReplyInterval = std::getenv("OSPLASHMLX_REPLY_CHECKPOINT_TOKENS");
  int next = 5;
  if (next < argc && !std::string_view(argv[next]).starts_with("--")) {
    const std::string_view quota(argv[next++]);
    result.maxCacheDisk = {};
    if (quota != "0" && !parsePositive(quota, result.maxCacheDisk.bytes))
      throw UsageError("MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  }
  // Options follow as --name value pairs; a missing value fails its check.
  for (; next < argc; next += 2) {
    const std::string_view option(argv[next]);
    const std::string_view value(next + 1 < argc ? argv[next + 1] : "");
    // Return true for the first choice, false for the second. Reject any other value.
    const auto chooseFirst = [option, value](const char *first, const char *second = nullptr) {
      if (value == first) return true;
      if (second && value == second) return false;
      std::string message = std::string(option) + " requires " + first;
      if (second) message += std::string(" or ") + second;
      throw UsageError(message);
    };
    if (option == "--kv-format") {
      result.kvFormat = chooseFirst("int8", "bf16") ? kv::Format::Int8 : kv::Format::BFloat16;
    } else if (option == "--state-format") {
      result.stateFormat = chooseFirst("fp32", "bf16") ? ops::GdnStateFormat::Float32
                                                       : ops::GdnStateFormat::BFloat16;
    } else if (option == "--cached-states") {
      result.exactCachedStates = !chooseFirst("int8", "exact");
    } else if (option == "--decode-share") {
      if (!parseFinite(value, result.decodeShare) || result.decodeShare < 0.0)
        throw UsageError("--decode-share requires a nonnegative number");
    } else if (option == "--max-image-patches") {
      auto &patches = result.maxImagePatches;
      if (!parsePositive(value, patches) || patches % 4 || patches > ops::kMaximumImagePatches)
        throw UsageError("--max-image-patches requires a positive multiple of 4 up to " +
                         std::to_string(ops::kMaximumImagePatches));
    } else if (option == "--persistent-cache") {
      result.persistentCache = chooseFirst("on", "off");
    } else if (option == "--max-cache-disk-writes") {
      if (value != "0" && !parsePositive(value, result.maxCacheDiskWritesBytes))
        throw UsageError("--max-cache-disk-writes requires a nonnegative integer byte count");
    } else if (option == "--cache-history-spacing") {
      if (!parsePositive(value, result.cacheHistorySpacingTokens) ||
          result.cacheHistorySpacingTokens < Cache::kSparseHistoryFloorTokens)
        throw UsageError("--cache-history-spacing requires a token count of at least " +
                         std::to_string(Cache::kSparseHistoryFloorTokens));
    } else if (option == "--reply-checkpoint-tokens") {
      result.replyCheckpointTokens = parseReplyCheckpointTokens(value);
      launcherReplyInterval = nullptr;
    } else if (option == "--cache-dir") {
      if (value.empty())
        throw UsageError("--cache-dir requires a directory");
      result.cacheRoot = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--idle-release") {
      auto &seconds = result.idleReleaseSeconds;
      if (value == "off")
        seconds = std::numeric_limits<double>::infinity();
      else if (!parseFinite(value, seconds) || seconds <= 0.0)
        throw UsageError("--idle-release requires off or a positive number of seconds");
    } else if (option == "--idle-sleep") {
      result.preventIdleSleep = chooseFirst("prevent", "allow");
    } else if (option == "--ple-memory") {
      result.pleMemory = parseStreamedSetting(option, value);
    } else if (option == "--expert-memory") {
      result.expertMemory = parseStreamedSetting(option, value);
    } else if (option == "--sparse-kv-memory") {
      uint64_t bytes = 0;
      if (value != "auto" && !parsePositive(value, bytes))
        throw UsageError("--sparse-kv-memory requires a positive byte count or auto");
      result.sparseKvMemory = bytes ? std::optional<uint64_t>(bytes) : std::nullopt;
    } else if (option == "--kv-spill") {
      result.kvSpillAlways = chooseFirst("always");
    } else if (option == "--ane") {
      result.neuralEngine = chooseFirst("on", "off");
    } else if (option == "--ane-calibration") {
      result.recalibrateAne = chooseFirst("again");
    } else if (option == "--activations") {
      if (value == "auto") result.int8Activations = ops::Int8Activations::On;
      else if (value == "bf16") result.int8Activations = ops::Int8Activations::Off;
      else if (value == "auto-streamed") result.int8Activations = ops::Int8Activations::OnStreamed;
      else throw UsageError("--activations requires auto or bf16 or auto-streamed");
    } else if (option == "--weights") {
      result.weights = chooseFirst("original", "auto") ? model::gguf::Float16Weights::Published
                                                       : model::gguf::Float16Weights::Q8_0;
    } else if (option == "--verify-rows") {
      result.verifyRows = chooseFirst("auto", "all") ? model::VerifyRows::Auto
                                                     : model::VerifyRows::All;
    } else if (option == "--max-concurrent-requests") {
      result.lanes = parseCount(option, value, model::ExecutionLimits::maximumBatchWidth);
    } else if (option == "--relaunch-context") {
      relaunchContext = value;
    } else if (option == "--loop-adapter") {
      loopAdapter = std::filesystem::absolute(std::filesystem::path(value));
    } else {
      throw UsageError("unexpected argument " + std::string(option));
    }
  }
  if (launcherReplyInterval)
    result.replyCheckpointTokens = parseReplyCheckpointTokens(launcherReplyInterval);
  const bool diskDisabled = !result.maxCacheDisk.automatic && !result.maxCacheDisk.bytes;
  if (diskDisabled && result.persistentCache)
    throw UsageError("--persistent-cache requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (diskDisabled && result.maxCacheDiskWritesBytes)
    throw UsageError("--max-cache-disk-writes requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (diskDisabled && result.cacheHistorySpacingTokens != Cache::kSparseHistoryTokens)
    throw UsageError("--cache-history-spacing requires an SSD cache, which MAX_CACHE_DISK_BYTES 0 turns off");
  if (!result.cacheRoot.empty() && !result.persistentCache)
    throw UsageError("--cache-dir requires --persistent-cache on");
  result.modelRoot = requireModelRoot(argv[2]);
  model::ModelDescriptor inspected = inspectModel(result.modelRoot, loopAdapter);
  parseAutoLimit(argv[3], "MAX_CONTEXT", result.maxContext);
  try {
    result.model = model::servedFor(std::move(inspected), result.maxContext);
  } catch (const std::invalid_argument &error) {
    throw UsageError(std::string("MAX_CONTEXT: ") + error.what());
  }
  // The first engine's context cannot exceed MAX_CONTEXT or, for auto, the model limit.
  if (relaunchContext) {
    const uint32_t most =
        result.maxContext ? result.maxContext : result.model.capabilities.maximumContextTokens;
    result.relaunchContext = parseCount("--relaunch-context", *relaunchContext, most);
  }
  parseAutoLimit(argv[4], "MAX_MEMORY_BYTES", result.maxMemoryBytes);
  return result;
}

} // namespace splash::engine
