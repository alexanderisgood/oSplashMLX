#include "engine/Protocol.hpp"
#include "Checked.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace splash::protocol {
namespace {

using engine::EngineFinishReason;
using engine::RequestPriority;
using model::ExecutionLimits;

std::string_view clientFrameName(FrameType type);

constexpr std::array<uint8_t, 4> kMagic{'S', 'P', 'L', 'H'};
constexpr uint64_t kMaskResponseFixedBytes = 24;
constexpr uint64_t kReadyFixedBytes = 21;
constexpr uint64_t kStartFixedBytes = 27;
constexpr uint64_t kPromptProgressFixedBytes = 20;
constexpr uint64_t kTokensFixedBytes = 16;
constexpr uint64_t kMaskRequestFixedBytes = 24;
constexpr uint64_t kDoneFixedBytes = 62;
constexpr uint64_t kErrorFixedBytes = 27;
constexpr uint64_t kStatusJsonFixedBytes = 8;
constexpr uint64_t kStartFailedFixedBytes = 26;
// The most words of a mask response's forced tokens: a row and a token for
// as many tokens as a request simulates, after each of its rows.
uint64_t forcedWords(const ProtocolLimits &limits) {
  // The wire count itself is a u32. A permissive simulation limit
  // cannot admit more words, even if its theoretical maximum overflows.
  constexpr uint64_t maximum = std::numeric_limits<uint32_t>::max();
  const uint64_t tokens = limits.maxSimulationTokens;
  uint64_t words = 0;
  return checkedMultiply(2 * (tokens + 1), tokens, words) ? std::min(words, maximum) : maximum;
}
constexpr uint64_t kWarmingFixedBytes = 8;

ProtocolIssue makeIssue(FailureClass failureClass, IssueCode code,
                        uint64_t requestId, std::string message) {
  return {failureClass, code, requestId, std::move(message)};
}

// A client frame's failure rejects the request it names. One that names none
// cannot be answered as a request's error: the stream closes.
ProtocolIssue requestIssue(IssueCode code, uint64_t requestId,
                           std::string message) {
  return makeIssue(requestId ? FailureClass::RequestError
                             : FailureClass::ProtocolFatal,
                   code, requestId, std::move(message));
}

template <typename T> ProtocolResult<T> success(T value) {
  return {std::move(value), std::nullopt};
}

template <typename T> ProtocolResult<T> failure(ProtocolIssue issue) {
  return {std::nullopt, std::move(issue)};
}

// The parser checks before reserving space. A caller passing a frame
// directly to decodeFrame gets the same check before any payload read.
std::optional<ProtocolIssue>
validatePayloadLength(FrameType type, uint64_t payloadBytes,
                      const ProtocolLimits &limits) {
  uint64_t minimum = 0;
  uint64_t maximum = limits.maxFramePayloadBytes;
  switch (type) {
  case FrameType::Request:
    // Image pixels dominate prompt tokens; the frame limit is the bound.
    minimum = kRequestFixedBytes;
    break;
  case FrameType::Cancel:
  case FrameType::Stop:
  case FrameType::StatusRequest:
  case FrameType::ReleaseRequest:
    minimum = maximum = sizeof(uint64_t);
    break;
  case FrameType::MaskResponse:
    minimum = kMaskResponseFixedBytes;
    // Both counts fit in u32 and their sum is taken in u64.
    maximum = minimum + (limits.maxMaskWords + forcedWords(limits)) * sizeof(uint32_t);
    break;
  default:
    // The engine never receives an event.
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType, 0,
                     "frame type is not a native protocol client frame");
  }
  maximum = std::min(maximum, limits.maxFramePayloadBytes);
  if (payloadBytes >= minimum && payloadBytes <= maximum)
    return std::nullopt;

  std::ostringstream message;
  message << clientFrameName(type) << " payload length " << payloadBytes;
  if (payloadBytes > maximum) {
    message << " exceeds its safe limit " << maximum;
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::FrameTooLarge, 0,
                     message.str());
  }
  message << " is below its required minimum " << minimum;
  return makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                   0, message.str());
}

// A request's prompt starts at payload byte 118. Its words have native
// byte order and memcpy can read them even at this unaligned offset.
static_assert(std::endian::native == std::endian::little);

template <typename T> T load(const uint8_t *bytes) {
  static_assert(std::is_unsigned_v<T>);
  T value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

class Writer {
public:
  explicit Writer(size_t reserveBytes) { bytes_.reserve(reserveBytes); }

  void u8(uint8_t value) { bytes_.push_back(value); }

  void u16(uint16_t value) {
    for (uint32_t index = 0; index < 2; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void u32(uint32_t value) {
    for (uint32_t index = 0; index < 4; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void u64(uint64_t value) {
    for (uint32_t index = 0; index < 8; ++index) {
      u8(static_cast<uint8_t>(value >> (index * 8)));
    }
  }

  void f32(float value) { u32(std::bit_cast<uint32_t>(value)); }

  void raw(std::span<const uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }

  void text(std::string_view value) {
    raw(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t *>(value.data()), value.size()));
  }

  [[nodiscard]] std::vector<uint8_t> take() { return std::move(bytes_); }

private:
  std::vector<uint8_t> bytes_;
};

// A frame's header, in a buffer sized for the payload the caller writes next.
Writer frameWriter(FrameType type, uint64_t payloadBytes) {
  Writer writer(kFrameHeaderBytes + payloadBytes);
  writer.raw(kMagic);
  writer.u16(kProtocolVersion);
  writer.u16(static_cast<uint16_t>(type));
  writer.u64(payloadBytes);
  return writer;
}

class Reader {
public:
  explicit Reader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  bool u8(uint8_t &value) { return read(value); }
  bool u32(uint32_t &value) { return read(value); }
  bool u64(uint64_t &value) { return read(value); }

  bool f32(float &value) {
    uint32_t bits = 0;
    if (!u32(bits))
      return false;
    value = std::bit_cast<float>(bits);
    return true;
  }

  bool skip(uint64_t count) {
    if (count > remaining())
      return false;
    offset_ += static_cast<size_t>(count);
    return true;
  }

  bool words(uint32_t count, std::vector<uint32_t> &values) {
    if (count > remaining() / sizeof(uint32_t))
      return false;
    const size_t bytes = count * sizeof(uint32_t);
    values.resize(count);
    if (bytes)
      std::memcpy(values.data(), bytes_.data() + offset_, bytes);
    offset_ += bytes;
    return true;
  }

  [[nodiscard]] size_t remaining() const { return bytes_.size() - offset_; }

private:
  template <typename T> bool read(T &value) {
    if (remaining() < sizeof(T))
      return false;
    value = load<T>(bytes_.data() + offset_);
    offset_ += sizeof(T);
    return true;
  }

  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

template <typename Enum>
bool validEnum(uint8_t raw, std::initializer_list<Enum> values) {
  return std::any_of(values.begin(), values.end(), [raw](Enum candidate) {
    return raw == static_cast<uint8_t>(candidate);
  });
}

std::optional<ProtocolIssue> validateRequest(const RequestFrame &request,
                                             const ProtocolLimits &limits) {
  auto invalid = [&](IssueCode code, std::string message) {
    return std::optional<ProtocolIssue>(
        requestIssue(code, request.requestId, std::move(message)));
  };
  if (!request.requestId) {
    return invalid(IssueCode::InvalidRequestId, "request id must be non-zero");
  }
  if (!validEnum(static_cast<uint8_t>(request.priority),
                 {RequestPriority::Foreground, RequestPriority::Normal,
                  RequestPriority::Background})) {
    return invalid(IssueCode::InvalidEnumValue,
                   "request priority is not defined by native protocol");
  }
  if (!validEnum(static_cast<uint8_t>(request.constraint),
                 {ConstraintMode::None, ConstraintMode::TokenMask})) {
    return invalid(IssueCode::InvalidEnumValue,
                   "constraint mode is not defined by native protocol");
  }
  if (request.flags & ~(kRequestFlagBits | kReturnProgressFlag)) {
    return invalid(IssueCode::InvalidEnumValue,
                   "request flags are not defined by native protocol");
  }
  if (!request.absoluteDeadlineUnixMicros || !request.remainingDeadlineMicros) {
    return invalid(IssueCode::InvalidDeadline,
                   "absolute and remaining deadlines must be non-zero");
  }
  const bool scoring = !request.scoreTokens.empty();
  if (scoring) {
    if (request.logicalMaxOutputTokens != 0) {
      return invalid(IssueCode::InvalidCount,
                     "score requests must not produce output tokens");
    }
  } else if (!request.logicalMaxOutputTokens ||
             request.logicalMaxOutputTokens > limits.maxLogicalOutputTokens) {
    return invalid(IssueCode::LimitExceeded,
                   "logical max output token count exceeds its limit");
  }
  if (request.promptTokens.empty() ||
      request.promptTokens.size() > limits.maxPromptTokens) {
    return invalid(IssueCode::LimitExceeded,
                   "prompt token count exceeds its limit");
  }
  if (request.imageSpans.size() > limits.maxImageSpans) {
    return invalid(IssueCode::LimitExceeded,
                   "image span count exceeds its limit");
  }
  if (auto error = imageSpansValidationError(request.imageSpans, request.promptTokens.size(),
                                             request.imagePixels.size(), limits.imagePatchPixels)) {
    return invalid(IssueCode::InvalidCount, std::string(*error));
  }
  if (request.generationPromptTokens >= request.promptTokens.size()) {
    return invalid(IssueCode::InvalidCount,
                   "generation prompt must leave a prompt token");
  }
  if (request.headTokens >= request.promptTokens.size()) {
    return invalid(IssueCode::InvalidCount, "head must leave a prompt token");
  }
  if (scoring) {
    if (!request.imageSpans.empty()) {
      return invalid(IssueCode::InvalidCount,
                     "score requests are text-only");
    }
    if (request.scoreTokens.size() < ExecutionLimits::minimumScoreOptions ||
        request.scoreTokens.size() > ExecutionLimits::maximumScoreOptions) {
      return invalid(IssueCode::InvalidCount,
                     "score option count must be in [2, 255]");
    }
    std::vector<uint32_t> distinct(request.scoreTokens.begin(),
                                   request.scoreTokens.end());
    std::sort(distinct.begin(), distinct.end());
    if (std::adjacent_find(distinct.begin(), distinct.end()) !=
        distinct.end()) {
      return invalid(IssueCode::InvalidCount,
                     "score option token ids must be distinct");
    }
  }
  if (auto error = request.sampling.validationError()) {
    return invalid(IssueCode::InvalidSampling, std::string(*error));
  }
  if (scoring) {
    if (request.constraint != ConstraintMode::None) {
      return invalid(IssueCode::InvalidConstraint,
                     "score requests cannot carry a constraint");
    }
    if (!request.sampling.isNeutral()) {
      return invalid(IssueCode::InvalidSampling,
                     "score requests require greedy default sampling");
    }
    if (request.thinkingBudget) {
      return invalid(IssueCode::InvalidCount,
                     "score requests take no thinking budget");
    }
  }
  if (request.thinkingBudget) {
    const std::vector<uint32_t> &end = request.thinkingBudget->end;
    if (end.empty() || end.size() > kMaximumThinkingEndTokens) {
      return invalid(IssueCode::InvalidCount,
                     "thinking end token count must be in [1, " +
                         std::to_string(kMaximumThinkingEndTokens) + "]");
    }
    // Thinking ends where its end does, and nowhere inside it.
    if (const char *reason = request.thinkingBudget->unusable())
      return invalid(IssueCode::InvalidCount, reason);
  }
  // A grammar decides where constrained output ends.
  if ((request.flags & RequestIgnoreEndOfSequence) &&
      (scoring || request.constraint != ConstraintMode::None)) {
    return invalid(IssueCode::InvalidConstraint,
                   "only unconstrained generation can ignore end-of-sequence");
  }
  return std::nullopt;
}

std::optional<ProtocolIssue>
validateMaskResponse(const MaskResponseFrame &response,
                     const ProtocolLimits &limits) {
  if (!response.requestId || !response.maskRequestId) {
    return requestIssue(IssueCode::InvalidRequestId, response.requestId,
                        "mask response request ids must be non-zero");
  }
  if (response.maskWords.empty() ||
      response.maskWords.size() > limits.maxMaskWords) {
    return requestIssue(IssueCode::LimitExceeded, response.requestId,
                        "mask response word count exceeds its limit");
  }
  return std::nullopt;
}

using EncodedEvent = ProtocolResult<std::vector<uint8_t>>;

EncodedEvent invalidEvent(IssueCode code, uint64_t requestId,
                          std::string message) {
  return failure<std::vector<uint8_t>>(makeIssue(
      FailureClass::EngineUnhealthy, code, requestId, std::move(message)));
}

// Each event checks its fields before reserving the frame and writing them.
EncodedEvent encodeEvent(const WarmingEvent &event, const ProtocolLimits &) {
  if (!event.steps || event.stepsDone > event.steps)
    return invalidEvent(IssueCode::InvalidCount, 0, "warming steps are invalid");

  Writer writer = frameWriter(FrameType::Warming, kWarmingFixedBytes);
  writer.u32(event.stepsDone);
  writer.u32(event.steps);
  return success(writer.take());
}

EncodedEvent encodeEvent(const ReadyEvent &event, const ProtocolLimits &) {
  if (!event.maxConcurrentRequests || !event.maxContextTokens ||
      !event.vocabularySize || !event.maskRows || event.stopTokens.empty())
    return invalidEvent(IssueCode::InvalidCount, 0,
                        "ready event capacities and stop tokens must be "
                        "non-zero");
  for (uint32_t token : event.stopTokens)
    if (token >= event.vocabularySize)
      return invalidEvent(IssueCode::InvalidCount, 0,
                          "ready event stop token is outside the vocabulary");

  Writer writer =
      frameWriter(FrameType::Ready,
                  kReadyFixedBytes + event.stopTokens.size() * sizeof(uint32_t));
  writer.u32(event.maxConcurrentRequests);
  writer.u32(event.maxContextTokens);
  writer.u8(event.vision);
  writer.u32(event.vocabularySize);
  writer.u32(event.maskRows);
  writer.u32(static_cast<uint32_t>(event.stopTokens.size()));
  for (uint32_t token : event.stopTokens)
    writer.u32(token);
  return success(writer.take());
}

EncodedEvent encodeEvent(const StartEvent &event, const ProtocolLimits &) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "start event request id must be non-zero");
  }
  if (event.lane >= ExecutionLimits::maximumBatchWidth) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "start event lane is invalid");
  }
  if (static_cast<size_t>(event.reuseEnd) >= engine::kReuseEnds) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "start event reuse end is invalid");
  }

  Writer writer = frameWriter(FrameType::Start, kStartFixedBytes);
  writer.u64(event.requestId);
  writer.u32(event.lane);
  writer.u32(event.matchedPromptTokens);
  writer.u32(event.prefixTokens);
  writer.u8(static_cast<uint8_t>(event.stateSource));
  writer.u8(event.lostState);
  writer.u8(static_cast<uint8_t>(event.reuseEnd));
  writer.u32(event.reuseEndTokens);
  return success(writer.take());
}

EncodedEvent encodeEvent(const PromptProgressEvent &event,
                         const ProtocolLimits &limits) {
  if (!event.requestId || event.processedTokens > limits.maxPromptTokens)
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "prompt progress id or token count is invalid");

  Writer writer =
      frameWriter(FrameType::PromptProgress, kPromptProgressFixedBytes);
  writer.u64(event.requestId);
  writer.u32(event.processedTokens);
  writer.u64(event.elapsedMicros);
  return success(writer.take());
}

EncodedEvent encodeEvent(const TokensEvent &event,
                         const ProtocolLimits &limits) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "tokens event request id must be non-zero");
  }
  if (event.tokens.empty() || event.tokens.size() > limits.maxTokenBatch) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "tokens event batch size exceeds its limit");
  }
  uint64_t end = 0;
  if (!checkedAdd(event.sequenceOffset, event.tokens.size(), end) ||
      end > std::numeric_limits<uint32_t>::max()) {
    return invalidEvent(IssueCode::IntegerOverflow, event.requestId,
                        "tokens event sequence range overflows uint32");
  }

  Writer writer =
      frameWriter(FrameType::Tokens,
                  kTokensFixedBytes + event.tokens.size() * sizeof(uint32_t));
  writer.u64(event.requestId);
  writer.u32(event.sequenceOffset);
  writer.u32(static_cast<uint32_t>(event.tokens.size()));
  for (uint32_t token : event.tokens)
    writer.u32(token);
  return success(writer.take());
}

EncodedEvent encodeEvent(const MaskRequestEvent &event,
                         const ProtocolLimits &limits) {
  if (!event.requestId || !event.maskRequestId) {
    return invalidEvent(IssueCode::InvalidRequestId, event.requestId,
                        "mask request ids must be non-zero");
  }
  // An empty simulation sequence is the initial-anchor request and
  // deliberately produces one mask row. During speculative verification
  // the sequence is the verify block's tree, the pending anchor first, so
  // len+1 rows represent before-anchor and after each token's path.
  if (!event.wordsPerMask ||
      event.simulationTokens.size() > limits.maxSimulationTokens ||
      event.parents.size() != event.simulationTokens.size()) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "mask request dimensions are invalid");
  }
  // The first token is the tree's root, and every other follows one before it.
  for (size_t row = 0; row < event.parents.size(); ++row) {
    if (row ? event.parents[row] >= row : event.parents[row] != kNoMaskParent)
      return invalidEvent(IssueCode::InvalidConstraint, event.requestId,
                          "mask request tokens are not a tree whose parents come first");
  }
  uint64_t maskRows = 0;
  uint64_t totalWords = 0;
  if (!checkedAdd(event.simulationTokens.size(), 1, maskRows) ||
      !checkedMultiply(event.wordsPerMask, maskRows, totalWords) ||
      totalWords > limits.maxMaskWords) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "mask request output would exceed the mask limit");
  }

  Writer writer =
      frameWriter(FrameType::MaskRequest,
                  kMaskRequestFixedBytes +
                      event.simulationTokens.size() * 2 * sizeof(uint32_t));
  writer.u64(event.requestId);
  writer.u64(event.maskRequestId);
  writer.u32(event.wordsPerMask);
  writer.u32(static_cast<uint32_t>(event.simulationTokens.size()));
  for (uint32_t token : event.simulationTokens)
    writer.u32(token);
  for (uint32_t parent : event.parents)
    writer.u32(parent);
  return success(writer.take());
}

EncodedEvent encodeEvent(const DoneEvent &event, const ProtocolLimits &) {
  if (!event.requestId) {
    return invalidEvent(IssueCode::InvalidRequestId, 0,
                        "done event request id must be non-zero");
  }
  if (!validEnum(static_cast<uint8_t>(event.reason),
                 {EngineFinishReason::Stop, EngineFinishReason::Length,
                  EngineFinishReason::Cancelled})) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "done finish reason is invalid");
  }
  if (event.bounded && event.reason != EngineFinishReason::Length) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "only a length-finished done event is bounded");
  }
  const engine::SpeculativeCounts &speculation = event.speculation;
  // Each cycle verified at least one drafted token and accepted at most all.
  if (speculation.acceptedDraftTokens > speculation.draftedTokens ||
      speculation.cycles > speculation.draftedTokens ||
      (speculation.draftedTokens != 0 && speculation.cycles == 0)) {
    return invalidEvent(IssueCode::InvalidCount, event.requestId,
                        "done speculative counts are inconsistent");
  }
  if (!event.optionLogits.empty()) {
    if (event.optionLogits.size() < ExecutionLimits::minimumScoreOptions ||
        event.optionLogits.size() > ExecutionLimits::maximumScoreOptions) {
      return invalidEvent(IssueCode::InvalidCount, event.requestId,
                          "done option logit count must be in [2, 255]");
    }
    if (event.reason != EngineFinishReason::Stop ||
        event.completionTokens != 0 || event.decodeMicros != 0 ||
        speculation.draftedTokens != 0) {
      return invalidEvent(IssueCode::InvalidCount, event.requestId,
                          "scored done events must stop and carry no "
                          "completion or decode activity");
    }
    for (float logit : event.optionLogits) {
      if (!std::isfinite(logit)) {
        return invalidEvent(IssueCode::InvalidCount, event.requestId,
                            "done option logits must be finite");
      }
    }
  }

  Writer writer =
      frameWriter(FrameType::Done,
                  kDoneFixedBytes + event.optionLogits.size() * sizeof(float));
  writer.u64(event.requestId);
  writer.u8(static_cast<uint8_t>(event.reason));
  writer.u8(event.bounded);
  writer.u32(event.promptTokens);
  writer.u32(event.completionTokens);
  writer.u64(event.prefillMicros);
  writer.u64(event.decodeMicros);
  writer.u64(event.wallMicros);
  writer.u32(event.deduplicatedTokens);
  writer.u32(event.speculation.draftedTokens);
  writer.u32(event.speculation.acceptedDraftTokens);
  writer.u32(event.speculation.cycles);
  writer.u32(static_cast<uint32_t>(event.optionLogits.size()));
  for (float logit : event.optionLogits)
    writer.f32(logit);
  return success(writer.take());
}

EncodedEvent encodeEvent(const ErrorEvent &event,
                         const ProtocolLimits &limits) {
  if (!validEnum(static_cast<uint8_t>(event.failureClass),
                 {FailureClass::RequestError, FailureClass::EngineUnhealthy,
                  FailureClass::ProtocolFatal})) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "error event classification is invalid");
  }
  if ((event.failureClass == FailureClass::RequestError && !event.requestId) ||
      (event.failureClass != FailureClass::RequestError && event.requestId)) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only request errors may carry a non-zero request id");
  }
  if (event.code.empty() || event.code.size() > limits.maxErrorStringBytes ||
      event.message.size() > limits.maxErrorStringBytes) {
    return invalidEvent(IssueCode::LimitExceeded, event.requestId,
                        "error code or message exceeds its safe limit");
  }
  if (event.retryAfterSeconds && !event.retryable) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only a retryable error says when to retry");
  }
  using Limit = engine::CapacityLimit;
  if (!validEnum(static_cast<uint8_t>(event.capacity.limit),
                 {Limit::None, Limit::Memory, Limit::ImageMemory,
                  Limit::ClosedDisk, Limit::DiskQuota})) {
    return invalidEvent(IssueCode::InvalidEnumValue, event.requestId,
                        "error event capacity limit is invalid");
  }
  if ((event.capacity.limit != Limit::None &&
       event.failureClass != FailureClass::RequestError) ||
      (event.capacity.fitsTokens && event.capacity.limit == Limit::None)) {
    return invalidEvent(IssueCode::InvalidErrorClassification, event.requestId,
                        "only a request's capacity failure says what fits");
  }

  Writer writer =
      frameWriter(FrameType::Error,
                  kErrorFixedBytes + event.code.size() + event.message.size());
  writer.u8(static_cast<uint8_t>(event.failureClass));
  writer.u8(event.retryable ? 1 : 0);
  writer.u32(event.retryAfterSeconds);
  writer.u64(event.requestId);
  writer.u8(static_cast<uint8_t>(event.capacity.limit));
  writer.u32(event.capacity.fitsTokens);
  writer.u32(static_cast<uint32_t>(event.code.size()));
  writer.u32(static_cast<uint32_t>(event.message.size()));
  writer.text(event.code);
  writer.text(event.message);
  return success(writer.take());
}

EncodedEvent encodeEvent(const StartFailedEvent &event,
                         const ProtocolLimits &limits) {
  using Kind = StartFailureKind;
  using Bound = ShortfallBound;
  if (!validEnum(static_cast<uint8_t>(event.kind),
                 {Kind::Internal, Kind::HostMemory, Kind::DriverAllocation,
                  Kind::MemoryBudget, Kind::ContextBudget, Kind::Configuration,
                  Kind::Model, Kind::Device, Kind::CommandMemory}) ||
      !validEnum(static_cast<uint8_t>(event.shortfall.bound),
                 {Bound::DeviceMemory, Bound::MaxMemory, Bound::Disk})) {
    return invalidEvent(IssueCode::InvalidEnumValue, 0,
                        "start failure kind or bound is invalid");
  }
  if (event.message.size() > limits.maxErrorStringBytes) {
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "start failure message exceeds its safe limit");
  }

  Writer writer = frameWriter(FrameType::StartFailed,
                              kStartFailedFixedBytes + event.message.size());
  writer.u8(static_cast<uint8_t>(event.kind));
  writer.u8(static_cast<uint8_t>(event.shortfall.bound));
  writer.u64(event.shortfall.requiredBytes);
  writer.u64(event.shortfall.budgetBytes);
  writer.u32(event.shortfall.planContextTokens);
  writer.u32(static_cast<uint32_t>(event.message.size()));
  writer.text(event.message);
  return success(writer.take());
}

EncodedEvent encodeEvent(const StatusJsonEvent &event,
                         const ProtocolLimits &limits) {
  if (event.json.empty() || event.json.size() > limits.maxStatusJsonBytes) {
    return invalidEvent(IssueCode::LimitExceeded, 0,
                        "status JSON byte count exceeds its safe limit");
  }

  Writer writer = frameWriter(FrameType::StatusJson,
                              kStatusJsonFixedBytes + event.json.size());
  writer.u64(event.correlationId);
  writer.text(event.json);
  return success(writer.take());
}

ProtocolResult<ClientMessage> decodeRequest(std::vector<uint8_t> &&payload,
                                            const ProtocolLimits &limits) {
  Reader reader(payload);
  RequestFrame request;
  uint8_t priority = 0;
  uint8_t constraint = 0;
  uint32_t promptCount = 0;
  uint32_t imageSpanCount = 0;
  uint32_t scoreCount = 0;
  uint32_t thinkingEndCount = 0;
  ThinkingBudget thinking;
  if (!reader.u64(request.requestId) || !reader.u8(priority) ||
      !reader.u8(constraint) ||
      !reader.u64(request.absoluteDeadlineUnixMicros) ||
      !reader.u64(request.remainingDeadlineMicros) ||
      !reader.u32(request.logicalMaxOutputTokens) || !reader.u32(promptCount) ||
      !reader.u32(imageSpanCount) ||
      !reader.f32(request.sampling.temperature) ||
      !reader.f32(request.sampling.topP) ||
      !reader.u32(request.sampling.topK) ||
      !reader.f32(request.sampling.presencePenalty) ||
      !reader.f32(request.sampling.frequencyPenalty) ||
      !reader.f32(request.sampling.repetitionPenalty) ||
      !reader.f32(request.sampling.minP) ||
      !reader.u64(request.sampling.seed) || !reader.u32(scoreCount) ||
      !reader.u32(request.generationPromptTokens) ||
      !reader.u32(request.flags) || !reader.u64(request.cacheSalt.lo) ||
      !reader.u64(request.cacheSalt.hi) || !reader.u32(thinking.tokens) ||
      !reader.u32(thinkingEndCount) || !reader.u32(thinking.alsoEnds) ||
      !reader.u32(request.headTokens)) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "request fixed payload is truncated"));
  }
  request.priority = static_cast<RequestPriority>(priority);
  request.constraint = static_cast<ConstraintMode>(constraint);
  if (thinking.tokens == kNoThinkingBudget &&
      (thinkingEndCount || thinking.alsoEnds))
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "thinking end tokens need a thinking budget"));
  if (thinkingEndCount > kMaximumThinkingEndTokens) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "thinking end token count exceeds its limit"));
  }
  if (scoreCount > ExecutionLimits::maximumScoreOptions) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidCount, request.requestId,
                     "score option count exceeds its limit"));
  }
  if (promptCount > limits.maxPromptTokens) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, request.requestId,
                     "prompt token count exceeds its limit"));
  }
  if (imageSpanCount > limits.maxImageSpans) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, request.requestId,
                     "image span count exceeds its limit"));
  }
  if (!reader.words(promptCount, request.promptTokens)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidPayloadLength, request.requestId,
                     "prompt count does not match the binary token payload"));
  }
  request.imageSpans.resize(imageSpanCount);
  uint64_t pixelBytes = 0;
  for (ImageSpan &span : request.imageSpans) {
    if (!reader.u32(span.offset) || !reader.u32(span.tokens) ||
        !reader.u32(span.gridHeight) || !reader.u32(span.gridWidth) ||
        !reader.u32(span.contentHeight) || !reader.u32(span.contentWidth) ||
        !reader.u64(span.digestLo) || !reader.u64(span.digestHi) ||
        !checkedAdd(pixelBytes, span.pixelBytes(limits.imagePatchPixels), pixelBytes)) {
      return failure<ClientMessage>(
          requestIssue(IssueCode::InvalidPayloadLength, request.requestId,
                       "image span payload is malformed"));
    }
  }
  const size_t pixelsOffset = payload.size() - reader.remaining();
  const uint64_t wordBytes =
      (uint64_t{scoreCount} + thinkingEndCount) * sizeof(uint32_t);
  if (reader.remaining() != pixelBytes + wordBytes ||
      !reader.skip(pixelBytes) ||
      !reader.words(scoreCount, request.scoreTokens) ||
      !reader.words(thinkingEndCount, thinking.end)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidPayloadLength, request.requestId,
                     "image pixel, score or thinking end payload does not "
                     "match its counts"));
  }
  if (thinking.tokens != kNoThinkingBudget)
    request.thinkingBudget = std::move(thinking);
  // The pixels are most of a large frame, so they stay in its buffer: the
  // words behind them are read, and moving the pixels to its front
  // allocates nothing.
  if (pixelBytes) {
    payload.resize(pixelsOffset + pixelBytes);
    payload.erase(payload.begin(), payload.begin() + pixelsOffset);
    request.imagePixels = std::move(payload);
  }
  if (auto issue = validateRequest(request, limits)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  return success(ClientMessage{std::move(request)});
}

// Exactly one u64, as validatePayloadLength checked. A request id for
// Cancel or Stop must be non-zero. A correlation id may be zero.
template <typename Message>
ProtocolResult<ClientMessage> decodeId(const Frame &frame) {
  const uint64_t id = load<uint64_t>(frame.payload.data());
  if (!id && (frame.type == FrameType::Cancel || frame.type == FrameType::Stop)) {
    return failure<ClientMessage>(requestIssue(
        IssueCode::InvalidRequestId, 0,
        std::string(clientFrameName(frame.type)) + " request id must be non-zero"));
  }
  return success(ClientMessage{Message{id}});
}

ProtocolResult<ClientMessage> decodeMaskResponse(const Frame &frame,
                                                 const ProtocolLimits &limits) {
  Reader reader(frame.payload);
  MaskResponseFrame response;
  uint32_t wordCount = 0, forcedCount = 0;
  if (!reader.u64(response.requestId) || !reader.u64(response.maskRequestId) ||
      !reader.u32(wordCount) || !reader.u32(forcedCount)) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::ProtocolFatal, IssueCode::InvalidPayloadLength,
                  0, "mask response fixed payload is truncated"));
  }
  if (wordCount > limits.maxMaskWords || forcedCount > forcedWords(limits)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::LimitExceeded, response.requestId,
                     "mask response word count exceeds its limit"));
  }
  uint64_t expectedBytes = 0;
  if (!checkedMultiply(uint64_t{wordCount} + forcedCount, sizeof(uint32_t), expectedBytes) ||
      reader.remaining() != expectedBytes ||
      !reader.words(wordCount, response.maskWords) || !reader.words(forcedCount, response.forcedTokens)) {
    return failure<ClientMessage>(
        requestIssue(IssueCode::InvalidPayloadLength, response.requestId,
                     "mask word count does not match the binary payload"));
  }
  if (auto issue = validateMaskResponse(response, limits)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  return success(ClientMessage{std::move(response)});
}

std::string_view clientFrameName(FrameType type) {
  switch (type) {
  case FrameType::Request:
    return "request";
  case FrameType::Cancel:
    return "cancel";
  case FrameType::MaskResponse:
    return "mask_response";
  case FrameType::StatusRequest:
    return "status_request";
  case FrameType::ReleaseRequest:
    return "release_request";
  case FrameType::Stop:
    return "stop";
  default:
    return "unknown";
  }
}

std::string_view failureClassName(FailureClass failureClass) {
  switch (failureClass) {
  case FailureClass::RequestError:
    return "request_error";
  case FailureClass::EngineUnhealthy:
    return "engine_unhealthy";
  case FailureClass::ProtocolFatal:
    return "protocol_fatal";
  }
  return "unknown";
}

} // namespace

std::optional<ProtocolIssue> validateLimits(const ProtocolLimits &limits) {
  if (limits.maxFramePayloadBytes < kRequestFixedBytes ||
      limits.maxFramePayloadBytes > kAbsoluteMaxFramePayloadBytes) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "maxFramePayloadBytes must be in [" +
                         std::to_string(kRequestFixedBytes) + ", 256 MiB]");
  }
  if (limits.maxStatusJsonBytes >
      limits.maxFramePayloadBytes - kStatusJsonFixedBytes) {
    return makeIssue(
        FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
        "status JSON limit does not fit the configured frame limit");
  }
  if (limits.maxErrorStringBytes > limits.maxFramePayloadBytes) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "error string limit exceeds the configured frame limit");
  }
  if (!limits.maxPromptTokens || !limits.maxLogicalOutputTokens ||
      !limits.maxTokenBatch || !limits.maxSimulationTokens ||
      !limits.maxMaskWords || !limits.maxImageSpans || !limits.imagePatchPixels) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::LimitExceeded, 0,
                     "all configured token, mask, and image limits must be "
                     "non-zero");
  }
  return std::nullopt;
}

bool connectionMustClose(FailureClass failureClass) {
  return failureClass != FailureClass::RequestError;
}

std::string_view issueCodeName(IssueCode code) {
  switch (code) {
  case IssueCode::None:
    return "none";
  case IssueCode::BadMagic:
    return "bad_magic";
  case IssueCode::UnsupportedVersion:
    return "unsupported_version";
  case IssueCode::UnknownFrameType:
    return "unknown_frame_type";
  case IssueCode::FrameTooLarge:
    return "frame_too_large";
  case IssueCode::InvalidPayloadLength:
    return "invalid_payload_length";
  case IssueCode::TruncatedFrame:
    return "truncated_frame";
  case IssueCode::InvalidRequestId:
    return "invalid_request_id";
  case IssueCode::InvalidEnumValue:
    return "invalid_enum_value";
  case IssueCode::InvalidDeadline:
    return "invalid_deadline";
  case IssueCode::InvalidSampling:
    return "invalid_sampling";
  case IssueCode::InvalidCount:
    return "invalid_count";
  case IssueCode::InvalidConstraint:
    return "invalid_constraint";
  case IssueCode::InvalidErrorClassification:
    return "invalid_error_classification";
  case IssueCode::LimitExceeded:
    return "limit_exceeded";
  case IssueCode::IntegerOverflow:
    return "integer_overflow";
  case IssueCode::AllocationFailure:
    return "allocation_failure";
  }
  return "unknown";
}

std::string ProtocolIssue::describe() const {
  std::ostringstream out;
  out << failureClassName(failureClass) << ':' << issueCodeName(code);
  if (requestId)
    out << " request=" << requestId;
  if (!message.empty())
    out << ": " << message;
  return out.str();
}

ProtocolResult<ClientMessage> decodeFrame(Frame &&frame,
                                          const ProtocolLimits &limits) {
  if (auto issue =
          validatePayloadLength(frame.type, frame.payload.size(), limits)) {
    return failure<ClientMessage>(std::move(*issue));
  }
  try {
    switch (frame.type) {
    case FrameType::Request:
      return decodeRequest(std::move(frame.payload), limits);
    case FrameType::Cancel:
      return decodeId<CancelFrame>(frame);
    case FrameType::MaskResponse:
      return decodeMaskResponse(frame, limits);
    case FrameType::StatusRequest:
      return decodeId<StatusRequestFrame>(frame);
    case FrameType::ReleaseRequest:
      return decodeId<ReleaseRequestFrame>(frame);
    case FrameType::Stop:
      return decodeId<StopFrame>(frame);
    default:
      break;
    }
  } catch (const std::bad_alloc &) {
    return failure<ClientMessage>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while decoding protocol message"));
  } catch (const std::length_error &) {
    return failure<ClientMessage>(makeIssue(
        FailureClass::EngineUnhealthy, IssueCode::AllocationFailure, 0,
        "container length failed while decoding protocol message"));
  }
  return failure<ClientMessage>(
      makeIssue(FailureClass::ProtocolFatal, IssueCode::UnknownFrameType, 0,
                "frame type is not a native protocol client frame"));
}

ProtocolResult<std::vector<uint8_t>>
serializeEvent(const EngineEvent &event, const ProtocolLimits &limits) {
  try {
    return std::visit(
        [&](const auto &value) { return encodeEvent(value, limits); }, event);
  } catch (const std::bad_alloc &) {
    return failure<std::vector<uint8_t>>(
        makeIssue(FailureClass::EngineUnhealthy, IssueCode::AllocationFailure,
                  0, "allocation failed while serializing protocol frame"));
  } catch (const std::length_error &) {
    return failure<std::vector<uint8_t>>(makeIssue(
        FailureClass::EngineUnhealthy, IssueCode::AllocationFailure, 0,
        "container length failed while serializing protocol frame"));
  }
}

FrameParser::FrameParser(ProtocolLimits limits) : limits_(limits) {}

std::optional<ProtocolIssue> FrameParser::parseHeader() {
  if (!std::equal(kMagic.begin(), kMagic.end(), header_.begin())) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::BadMagic, 0,
                     "frame magic is not SPLH");
  }
  const uint16_t version = load<uint16_t>(header_.data() + 4);
  if (version != kProtocolVersion) {
    return makeIssue(FailureClass::ProtocolFatal, IssueCode::UnsupportedVersion,
                     0, "unsupported native protocol version");
  }
  currentType_ = static_cast<FrameType>(load<uint16_t>(header_.data() + 6));
  expectedPayloadBytes_ = load<uint64_t>(header_.data() + 8);
  if (auto issue =
          validatePayloadLength(currentType_, expectedPayloadBytes_, limits_)) {
    return issue;
  }
  payload_.clear();
  readingPayload_ = true;
  return std::nullopt;
}

ParseStep FrameParser::fail(size_t consumed, ProtocolIssue issue) {
  terminalIssue_ = std::move(issue);
  return {consumed, std::nullopt, terminalIssue_};
}

void FrameParser::resetCurrentFrame() {
  header_.fill(0);
  headerBytes_ = 0;
  readingPayload_ = false;
  expectedPayloadBytes_ = 0;
  payload_.clear();
}

ParseStep FrameParser::consume(std::span<const uint8_t> bytes) {
  if (terminalIssue_)
    throw std::logic_error("native frame parser used after it failed");

  size_t consumed = 0;
  while (consumed < bytes.size()) {
    if (!readingPayload_) {
      size_t count =
          std::min(kFrameHeaderBytes - headerBytes_, bytes.size() - consumed);
      std::memcpy(header_.data() + headerBytes_, bytes.data() + consumed,
                  count);
      headerBytes_ += count;
      consumed += count;
      if (headerBytes_ < kFrameHeaderBytes) {
        return {consumed, std::nullopt, std::nullopt};
      }
      if (auto issue = parseHeader()) {
        return fail(consumed, std::move(*issue));
      }
    }

    size_t needed =
        static_cast<size_t>(expectedPayloadBytes_) - payload_.size();
    size_t count = std::min(needed, bytes.size() - consumed);
    try {
      // The validated frame length is known. Reserve it once to avoid
      // geometric growth copies; each received byte is copied in once.
      if (payload_.capacity() < expectedPayloadBytes_)
        payload_.reserve(static_cast<size_t>(expectedPayloadBytes_));
      const auto received = bytes.subspan(consumed, count);
      payload_.insert(payload_.end(), received.begin(), received.end());
    } catch (const std::bad_alloc &) {
      return fail(consumed,
                  makeIssue(FailureClass::EngineUnhealthy,
                            IssueCode::AllocationFailure, 0,
                            "allocation failed while receiving frame payload"));
    } catch (const std::length_error &) {
      return fail(consumed,
                  makeIssue(FailureClass::EngineUnhealthy,
                            IssueCode::AllocationFailure, 0,
                            "frame payload length is not allocatable"));
    }
    consumed += count;
    if (payload_.size() == expectedPayloadBytes_) {
      Frame frame{currentType_, std::move(payload_)};
      resetCurrentFrame();
      return {consumed, std::move(frame), std::nullopt};
    }
  }
  return {consumed, std::nullopt, std::nullopt};
}

std::optional<ProtocolIssue> FrameParser::finish() {
  if (terminalIssue_)
    throw std::logic_error("native frame parser used after it failed");
  if (!headerBytes_ && !readingPayload_)
    return std::nullopt;

  std::ostringstream message;
  if (!readingPayload_) {
    message << "stream ended after " << headerBytes_ << " of "
            << kFrameHeaderBytes << " frame-header bytes";
  } else {
    message << "stream ended after " << payload_.size() << " of "
            << expectedPayloadBytes_ << ' ' << clientFrameName(currentType_)
            << " payload bytes";
  }
  terminalIssue_ = makeIssue(FailureClass::ProtocolFatal,
                             IssueCode::TruncatedFrame, 0, message.str());
  return terminalIssue_;
}

} // namespace splash::protocol
