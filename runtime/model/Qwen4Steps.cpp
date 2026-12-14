#include "model/Qwen4Steps.hpp"

#include "Checked.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/NgramEmbedding.h"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/NgramEmbedding.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// A prefill reserves at most Flash-Next's 256 rows at 256K tokens,
// about 64 MiB. Verify still scores every lane's rows at once.
constexpr uint32_t kPrefillScoreRows = 256;
constexpr uint32_t kScoreBudgetTokens = 262'144;
constexpr uint32_t kIndexWidth = BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION;

// The QSA blocks whose last row is one of `rows` rows from `position`.
constexpr uint32_t blockCount(uint64_t position, uint32_t rows) noexcept {
  return static_cast<uint32_t>((position + rows) / BLOCK_INDEXER_BLOCK - position / BLOCK_INDEXER_BLOCK);
}
// A prefill chunk's blocks, each sequence's after the one before it: a
// sequence completes at most one block more than its rows hold whole, and a
// chunk holds at most a sequence per lane. A verify lane's: those a path of
// a verify block's most rows may complete.
constexpr uint64_t chunkBlockBytes(const QwenTargetGeometry &g) noexcept {
  return (kChunkRows / BLOCK_INDEXER_BLOCK + g.lanes) * sizeof(BlockIndexerBlock);
}
constexpr uint32_t kBlockRows = ExecutionLimits::targetVerifyRows;
constexpr uint64_t kLaneBlockBytes =
    (kBlockRows + BLOCK_INDEXER_BLOCK - 1) / BLOCK_INDEXER_BLOCK * sizeof(BlockIndexerBlock);

// The words of a row's QSA bitmap in a window of `contextTokens`: a bit per
// block a lane's rows may reach, its anchor at the window's last position
// and a verify block's rows from it into the KV slots past the context
// (SPLASH_SPECULATIVE_SCRATCH_TOKENS), whatever the step's lane cap, and
// the blocks past them that a tile's lists read, as far as the select writes
// (BLOCK_INDEXER_TILE_SLACK): with the context's blocks and the slack alone,
// an 8-row tile's, a 16-row lane at the end of a window of 300,020 tokens
// found its bitmap a block short. A row's scores: one per block its bitmap
// covers. Both follow the window the target serves.
constexpr uint32_t maskWords(uint32_t contextTokens) {
  return ((contextTokens + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / BLOCK_INDEXER_BLOCK + 1 + BLOCK_INDEXER_TILE_SLACK +
          31) /
         32;
}
uint32_t maskWords(const QwenTargetGeometry &g) { return maskWords(g.contextTokens()); }
uint32_t scoreStride(const QwenTargetGeometry &g) { return maskWords(g) * 32; }
// A batch at the widest sequence the model serves, in whole tiles.
uint32_t prefillScoreRows(const QwenTargetGeometry &g) {
  const uint32_t reference = std::min(g.nativeContextTokens, kScoreBudgetTokens);
  const uint64_t scores = uint64_t{kPrefillScoreRows} * maskWords(reference) * 32;
  return static_cast<uint32_t>(scores / scoreStride(g) / BLOCK_INDEXER_SCORE_ROWS * BLOCK_INDEXER_SCORE_ROWS);
}

// The attention's tiles of rows, whose block masks become a block list each
// (ops::PagedAttention::addBlockLists). A prompt row attends at most its top
// blocks and the block of its tail; a verify row its top blocks before its
// lane's anchor's block and, from it on, blocks of its lane's K/V slots,
// which a verify block's rows span (kSlotBlocks, five at 16 rows): no more of
// those than a tile has rows, so a tile's list holds at most this many
// entries, though a tree row alone may list more than its top blocks and one
// (512 and three slot blocks at depth 4 on Qwen3.8-Flash-Next).
constexpr uint32_t kQsaTileRows = SPLASH_ATTENTION_TILE_ROWS;
constexpr uint32_t kSlotBlocks = (SPLASH_TARGET_VERIFY_ROWS + 2 * BLOCK_INDEXER_BLOCK - 2) / BLOCK_INDEXER_BLOCK;
static_assert(kSlotBlocks <= kQsaTileRows, "a tile's list holds its lane's slot blocks beside its rows' top blocks");
uint32_t listStride(const QwenTargetGeometry &g) { return kQsaTileRows * (g.indexerTopBlocks + 1); }

// The tokens before a lane's verify rows that its rows' n-grams reach.
uint32_t priorCount(const QwenTargetGeometry &g) { return g.pleNgram - 1; }

// QSA selects between the mixer and FFN mixes. The mixer reads its input
// from the target arena, so selection can reuse the mixes' scratch. PLE
// runs before either mix and shares their gate for its key projection.
// The convolution is the last reader of gated PLE rows in both modes.
// Keep the injection weights and verify inputs of commit and fold
// separate. The PLE value and branch use the target's own buffers.
enum class Phase { Separate, Gate, Mix, Gather, Ple, LoopInput, LoopDelta, Mask, Queries, Project, Scores, Lists };
// A scratch tensor (Qwen4Scratch): its bytes per row of a step and its fixed
// bytes, and whether a prefill group's chunks each hold their own: the
// residual streams and injection weights, which a layer's combine reads after
// the group's load of the layer's experts (QwenTarget::addPrefill), and the
// inputs the CPU writes before the command runs.
struct Tensor final {
  metal::MetalBuffer Qwen4Scratch::*field;
  uint64_t rowBytes;
  uint64_t fixedBytes;
  bool carried;
  Phase phase = Phase::Separate;
  uint64_t offset = 0;
};

// A step's QSA raw keys: a prefill chunk's of the layer it runs, which its
// pool reads; a decode step's of every attention layer, which its commit
// reads after the last, as it does a decode step's block keys
// (ops::BlockIndexer::addTreePool).
uint64_t keyRowBytes(bool decode) { return decode ? 0 : bytesFor<uint16_t>(BLOCK_INDEXER_DIMENSION); }
uint64_t keyFixedBytes(const QwenTargetGeometry &g, bool decode) {
  return decode ? bytesFor<uint16_t>(uint64_t{g.attentionLayerCount()} * g.stepRows() * BLOCK_INDEXER_DIMENSION) : 0;
}

// A prefill chunk's or a decode step's tensors; a streamed PLE table's rows
// are `pleRowBytes` each (zero for a table in memory).
std::vector<Tensor> tensors(const QwenTargetGeometry &g, uint64_t pleRowBytes, bool decode, bool looped) {
  const uint32_t scoreRows = decode ? g.stepRows() : prefillScoreRows(g);
  std::vector<Tensor> result{
      {&Qwen4Scratch::streams, bytesFor<float>(g.streamWidth()), 0, true},
      {&Qwen4Scratch::normalized, bytesFor<uint16_t>(g.streamWidth()), 0, false, Phase::Mix},
      {&Qwen4Scratch::low, bytesFor<uint16_t>(g.hyperRank), 0, false, Phase::Mix},
      {&Qwen4Scratch::gate, bytesFor<uint16_t>(g.streamWidth()), 0, false, Phase::Gate},
      {&Qwen4Scratch::weights, bytesFor<float>(g.hyperConnections), 0, true},
      {&Qwen4Scratch::zeros, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&Qwen4Scratch::pleIndices, bytesFor<uint32_t>(g.pleHeads()), 0, true},
      // A prefill writes PLE history and its captures in addPrefillLayer
      // before that layer's first mix. The warmup's prepareInsideCapture
      // only prepares pipelines. A verify's commit and fold read these
      // rows again after the last mix, so keep its inputs separate.
      {&Qwen4Scratch::pleConvolution, bytesFor<uint16_t>(g.streamWidth()), 0, false,
       decode ? Phase::Separate : Phase::Ple},
      {&Qwen4Scratch::pleRows, bytesFor<uint16_t>(g.pleWidth()), 0, false, Phase::Gather},
      {&Qwen4Scratch::pleGated, bytesFor<float>(g.streamWidth()), 0, false, Phase::Ple},
      {&Qwen4Scratch::indexerQuery, bytesFor<float>(kIndexWidth), 0, false, Phase::Project},
      {&Qwen4Scratch::indexerKey, bytesFor<float>(BLOCK_INDEXER_DIMENSION), 0, false, Phase::Project},
      {&Qwen4Scratch::qsaQueries, bytesFor<uint16_t>(kIndexWidth), 0, false, Phase::Queries},
      {&Qwen4Scratch::qsaKeys, keyRowBytes(decode), keyFixedBytes(g, decode), false,
       decode ? Phase::Separate : Phase::Queries},
      {&Qwen4Scratch::qsaMask, bytesFor<uint32_t>(maskWords(g)), 0, false, Phase::Mask},
      {&Qwen4Scratch::qsaScores, 0, bytesFor<float>(uint64_t{scoreRows} * scoreStride(g)), false, Phase::Scores},
      // A list of listStride entries per tile of rows, and a word per row
      // for the lists' counts: a step's rows fill whole tiles but the last of
      // each of its sequences (at most one a lane), which may hold fewer.
      {&Qwen4Scratch::qsaLists, bytesFor<uint32_t>(listStride(g) / kQsaTileRows),
       bytesFor<uint32_t>(uint64_t{g.lanes} * listStride(g)), false, Phase::Lists},
      {&Qwen4Scratch::qsaListCounts, bytesFor<uint32_t>(1), bytesFor<uint32_t>(g.lanes), false, Phase::Lists},
  };
  if (decode) {
    // The block keys of every attention layer and each row's mask of its
    // lane's rows it attends (ops::BlockIndexer::addTreeSelect).
    result.push_back({&Qwen4Scratch::qsaBlockKeys, 0, keyFixedBytes(g, true), false});
    result.push_back({&Qwen4Scratch::qsaRowMasks, bytesFor<uint32_t>(1), 0, false});
  }
  // A streamed table's step stages up to every row id's row, each distinct
  // one once, and each id's slot.
  if (pleRowBytes) {
    result.push_back({&Qwen4Scratch::pleSlots, bytesFor<uint32_t>(g.pleHeads()), 0, true});
    result.push_back({&Qwen4Scratch::pleStaging, uint64_t{g.pleHeads()} * pleRowBytes, 0, true});
  }
  if (looped) {
    result.push_back({&Qwen4Scratch::loopAnchor, bytesFor<float>(g.streamWidth()), 0, true});
    result.push_back({&Qwen4Scratch::loopExit, bytesFor<float>(g.streamWidth()), 0, true});
    result.push_back({&Qwen4Scratch::loopInput, bytesFor<uint16_t>(2 * g.streamWidth()), 0, false, Phase::LoopInput});
    result.push_back({&Qwen4Scratch::loopDelta, bytesFor<float>(g.streamWidth()), 0, false, Phase::LoopDelta});
  }
  return result;
}

uint64_t bytesOf(const Tensor &tensor, uint64_t rows) noexcept { return tensor.rowBytes * rows + tensor.fixedBytes; }

// The region after Phase::Separate is dead at every layer boundary.
// A decode between prefill passes may reuse it even with several chunks.
struct Transient final {
  uint64_t start, bytes;
};

// Each chunk runs through its FFN mix before the next one starts its
// mixer. The gate sits at the front of both the PLE and mix workspaces.
// The two PLE projections finish reading the gathered rows before the
// gate writes the gated values and convolution inputs.
Transient place(std::span<Tensor> tensors, uint32_t rows, uint32_t chunks) {
  const auto append = [&](Phase phase, uint64_t cursor) {
    for (Tensor &tensor : tensors) {
      if (tensor.phase != phase) continue;
      tensor.offset = cursor;
      const uint64_t bytes = alignUp(bytesOf(tensor, rows));
      cursor += bytes * (tensor.carried ? chunks : 1);
    }
    return cursor;
  };
  const uint64_t start = append(Phase::Separate, 0);
  const uint64_t pastGate = append(Phase::Gate, start);
  // A loop entry keeps its input beside normalized and low. Its down
  // projection consumes that input before the up projection writes delta.
  // The anchor and exit survive across layers and chunks, separately.
  const uint64_t pastMix = append(Phase::Mix, pastGate);
  const uint64_t loop = std::max(append(Phase::LoopInput, pastMix), append(Phase::LoopDelta, pastMix));
  const uint64_t ple = std::max(append(Phase::Gather, pastGate), append(Phase::Ple, pastGate));
  // Project consumes the float projections before scoring. Queries and
  // prompt keys stay live across every sequence's pool and selection.
  // After the last selection only the mask is needed to build the lists.
  // Attention finishes reading the lists before the FFN mix.
  const uint64_t pastMask = append(Phase::Mask, start);
  const uint64_t pastQueries = append(Phase::Queries, pastMask);
  const uint64_t end = std::max({loop, ple, append(Phase::Project, pastQueries), append(Phase::Scores, pastQueries),
                                 append(Phase::Lists, pastMask)});
  return {start, end - start};
}

// Where the scratch's regions start and the bytes of each of its buffers.
struct Layout final {
  std::vector<Tensor> prefill, decode;
  uint64_t prefillTransient = 0;
  uint64_t transientBytes = 0;
  uint64_t prefillBlocks = 0;
  uint64_t prefillBytes = 0;
  uint64_t decodeBlocks = 0;
  uint64_t decodePrior = 0;
  uint64_t decodeBytes = 0;
};

Layout layout(const QwenTargetGeometry &g, uint64_t pleRowBytes, uint32_t chunks, bool looped, bool share) {
  Layout result;
  result.prefill = tensors(g, pleRowBytes, false, looped);
  result.decode = tensors(g, pleRowBytes, true, looped);
  if (share) {
    if ((chunks != 1 && chunks != kPrefillGroupChunks) || looped)
      throw std::logic_error("invalid shared Qwen4 scratch geometry");
    // The selection ends before the mixer projects QKV. The lists and
    // counts survive into attention, so keep them outside its workspace.
    // The remaining phases end before their corresponding target phase.
    for (auto *step : {&result.prefill, &result.decode})
      for (Tensor &tensor : *step)
        if (tensor.phase == Phase::Lists) tensor.phase = Phase::Separate;
  }
  const auto prefill = place(result.prefill, kChunkRows, chunks);
  const auto decode = place(result.decode, decodeStorageRows(g.lanes), 1);
  // A wide verify scores all its rows at once and can exceed the prefill
  // budget. Keep both commands' block records outside the larger region.
  result.prefillTransient = prefill.start;
  result.transientBytes = std::max(prefill.bytes, decode.bytes);
  result.prefillBlocks = checkedAdd(prefill.start, share ? 0 : result.transientBytes, "Qwen4 step scratch");
  result.prefillBytes = result.prefillBlocks + alignUp(chunkBlockBytes(g)) * chunks;
  result.decodeBlocks = decode.start;
  result.decodePrior = result.decodeBlocks + alignUp(g.lanes * kLaneBlockBytes);
  result.decodeBytes = result.decodePrior + alignUp(bytesFor<uint32_t>(g.lanes * priorCount(g)));
  return result;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) {
  if (!buffer.contents()) throw std::logic_error("Qwen4's step scratch is not CPU-visible");
  return static_cast<T *>(buffer.contents());
}

// The records of the blocks whose last row is one of `rows` rows from
// `position`, each its first token's position and RoPE position.
void writeBlocks(uint64_t position, uint32_t rows, const QwenTargetRequest &request, BlockIndexerBlock *out) {
  for (uint64_t last = position; last < position + rows; ++last) {
    if (last % BLOCK_INDEXER_BLOCK != BLOCK_INDEXER_BLOCK - 1) continue;
    const uint64_t first = last + 1 - BLOCK_INDEXER_BLOCK;
    const std::array<uint32_t, 3> rope = request.rotary(first);
    *out++ = {static_cast<uint32_t>(first), {rope[0], rope[1], rope[2]}};
  }
}

// The bytes of a row the PLE table streams, which a step stages; none for a
// table in memory.
uint64_t pleRowBytes(const Qwen4ExpWeights &weights) {
  return weights.streamedTable ? weights.streamedTable->table().rowBytes : 0;
}

} // namespace

// Only complete blocks have scores. Use a narrower stride for short
// sequences so a long context limit need not add dispatches to them.
Qwen4Scratch::ScoreBatch Qwen4Scratch::prefillScores(uint64_t blocks) const {
  if (keyLayerRows || !blocks || blocks > scoreStride) throw std::invalid_argument("invalid prefill score width");
  if (scoreRows >= kPrefillScoreRows) return {scoreRows, scoreStride};
  // Match the 32-score alignment of scoreStride. The last tile stores
  // only complete blocks. Padding to a whole tile can exceed scoreStride
  // and cost a batch of 128 rows its last 16 at 524,292 tokens.
  const uint32_t stride = static_cast<uint32_t>((blocks + 31) / 32 * 32);
  const uint64_t fit = qsaScores.sizeBytes() / sizeof(float) / stride;
  const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(fit, kPrefillScoreRows));
  return {rows / BLOCK_INDEXER_SCORE_ROWS * BLOCK_INDEXER_SCORE_ROWS, stride};
}

Qwen4Steps::Qwen4Steps(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, uint32_t prefillChunks, const metal::MetalBuffer &shared)
    : weights_(weights), geometry_(geometry), backend_(backend), prefillChunks_(prefillChunks),
      pleRowBytes_(pleRowBytes(weights)), looped_(weights.layout.looped()) {
  // The hash keeps at most NGRAM_EMBEDDING_MAXIMUM_NGRAM tokens of a row's n-grams.
  if (!prefillChunks_ || geometry_.pleNgram < 2 || geometry_.pleNgram > NGRAM_EMBEDDING_MAXIMUM_NGRAM)
    throw std::invalid_argument("invalid Qwen4 step geometry");
  if (shared && weights.layout.family != kQwen4_35BLayout.family)
    throw std::logic_error("invalid shared Qwen4 scratch family");
  borrowsTransient_ = static_cast<bool>(shared);
  const Layout bytes = layout(geometry_, pleRowBytes_, prefillChunks_, looped_, borrowsTransient_);
  prefill_ = backend_.allocateBuffer(bytes.prefillBytes, metal::BufferStorage::Shared, "qwen4-prefill-scratch");
  decode_ = backend_.allocateBuffer(bytes.decodeBytes, metal::BufferStorage::Shared, "qwen4-decode-scratch");
  transient_ = shared ? backend_.view(shared, 0, bytes.transientBytes)
                      : backend_.view(prefill_, bytes.prefillTransient, bytes.transientBytes);
  prefillTransientOffset_ = bytes.prefillTransient;
  prefillBlocksOffset_ = bytes.prefillBlocks;
  decodeBlocksOffset_ = bytes.decodeBlocks;
  decodePriorOffset_ = bytes.decodePrior;
  for (const Tensor &tensor : bytes.prefill)
    prefillTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, tensor.offset});
  for (const Tensor &tensor : bytes.decode)
    decodeTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, tensor.offset});
  // The rows the MoE adds a block's output to.
  for (const metal::MetalBuffer &zeros :
       {prefillScratch(0).zeros, verifyScratch(decodeStorageRows(geometry_.lanes)).zeros})
    std::memset(zeros.contents(), 0, zeros.sizeBytes());
}

QwenTargetScratchBytes Qwen4Steps::scratchBytes(const QwenTargetGeometry &geometry, uint64_t tableRowBytes,
                                                uint32_t prefillChunks, bool looped, bool share) {
  const Layout bytes = layout(geometry, tableRowBytes, prefillChunks, looped, share);
  return {bytes.prefillBytes, bytes.decodeBytes, share ? bytes.transientBytes : 0};
}

QwenTargetScratchBytes Qwen4Steps::allocatedBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes(), borrowsTransient() ? transient_.sizeBytes() : 0};
}

Qwen4Scratch Qwen4Steps::prefillScratch(uint32_t index) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen4 prefill chunk");
  Qwen4Scratch scratch{.scoreRows = prefillScoreRows(geometry_),
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_)};
  for (const Placed &tensor : prefillTensors_) {
    const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
    const uint64_t offset = tensor.offset + (tensor.carried ? index * alignUp(bytes) : 0);
    scratch.*tensor.field = offset >= prefillTransientOffset_
                                ? backend_.view(transient_, offset - prefillTransientOffset_, bytes)
                                : backend_.view(prefill_, offset, bytes);
  }
  return scratch;
}

std::vector<Qwen4Blocks> Qwen4Steps::prefillBlocks(uint32_t index, const QwenTargetPrefillChunk &chunk) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen4 prefill chunk");
  const metal::MetalBuffer records =
      backend_.view(prefill_, prefillBlocksOffset_ + index * alignUp(chunkBlockBytes(geometry_)),
                    chunkBlockBytes(geometry_));
  std::vector<Qwen4Blocks> blocks;
  uint64_t written = 0;
  for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
    const uint32_t count = blockCount(sequence.chunk.committed_tokens, sequence.rows);
    const uint64_t bytes = count * sizeof(BlockIndexerBlock);
    if (sequence.tokens.size() != sequence.rows || uint64_t{sequence.rowBegin} + sequence.rows > chunk.rows ||
        written + bytes > chunkBlockBytes(geometry_))
      throw std::invalid_argument("invalid Qwen4 prefill sequence");
    blocks.push_back(count ? Qwen4Blocks{backend_.view(records, written, bytes), count} : Qwen4Blocks{});
    written += bytes;
  }
  return blocks;
}

std::vector<Qwen4Blocks> Qwen4Steps::preparePrefill(uint32_t index, const QwenTargetPrefillChunk &chunk) {
  const Qwen4Scratch scratch = prefillScratch(index);
  auto *indices = contents<uint32_t>(scratch.pleIndices);
  std::vector<Qwen4Blocks> blocks = prefillBlocks(index, chunk);
  for (size_t at = 0; at < chunk.sequences.size(); ++at) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[at];
    const uint64_t position = sequence.chunk.committed_tokens;
    qwen4PleRows(weights_, position, sequence.tokens, sequence.request.tokens,
                 indices + uint64_t{sequence.rowBegin} * geometry_.pleHeads());
    if (blocks[at].count)
      writeBlocks(position, sequence.rows, sequence.request, contents<BlockIndexerBlock>(blocks[at].records));
  }
  // A chunk's rows at once, so that its lanes share their rows.
  if (weights_.streamedTable)
    stage(*weights_.streamedTable, pleRowBytes_, scratch, chunk.rows * geometry_.pleHeads(), true);
  return blocks;
}

void Qwen4Steps::readAhead(std::span<const QwenTargetPrefillChunk> chunks) {
  if (!weights_.streamedTable) return;
  // Each lane's last sequence of the command, which ends its rows there.
  std::array<const QwenTargetPrefillSequence *, kLanes> last{};
  for (const QwenTargetPrefillChunk &chunk : chunks)
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
      if (sequence.lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 prefill lane");
      last[sequence.lane] = &sequence;
    }
  const uint32_t heads = geometry_.pleHeads();
  ahead_.clear();
  // The next command's rows: a command's chunks of rows at most.
  uint64_t budget = uint64_t{prefillChunks_} * kChunkRows;
  for (const QwenTargetPrefillSequence *sequence : last) {
    if (!sequence) continue;
    const std::span<const uint32_t> prompt = sequence->request.tokens;
    const uint64_t from = sequence->chunk.committed_tokens + sequence->rows;
    const uint64_t end = std::min<uint64_t>(prompt.size(), from + budget);
    if (from >= end) continue;
    const size_t base = ahead_.size();
    ahead_.resize(base + (end - from) * heads);
    qwen4PleRows(weights_, from, prompt.subspan(from, end - from), prompt, ahead_.data() + base);
    budget -= end - from;
    if (!budget) break;
  }
  if (!ahead_.empty()) weights_.streamedTable->prefetch(ahead_);
}

Qwen4Scratch Qwen4Steps::verifyScratch(uint32_t rows) const {
  if (!rows || rows > decodeStorageRows(geometry_.lanes)) throw std::out_of_range("Qwen4 verify rows");
  Qwen4Scratch scratch{.scoreRows = geometry_.stepRows(),
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_),
                       .keyLayerRows = geometry_.stepRows()};
  for (const Placed &tensor : decodeTensors_) {
    // The decode allocation ends its separate tensors where the logical
    // layout starts its transient ones. Commit and fold use only the former.
    const bool shared = tensor.offset >= decodeBlocksOffset_;
    scratch.*tensor.field = backend_.view(shared ? transient_ : decode_,
                                          shared ? tensor.offset - decodeBlocksOffset_ : tensor.offset,
                                          tensor.rowBytes * rows + tensor.fixedBytes);
  }
  return scratch;
}

void Qwen4Steps::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) {
  if (lane >= geometry_.lanes) throw std::invalid_argument("invalid Qwen4 verify lane");
  if (request.tokens.size() < position)
    throw std::logic_error("Qwen4 verify history is shorter than its position");
  const uint32_t prior = priorCount(geometry_);
  uint32_t *before = contents<uint32_t>(priorTokens()) + lane * prior;
  // None before the sequence's start.
  for (uint32_t back = 1; back <= prior; ++back)
    before[back - 1] = position >= back ? request.tokens[position - back] : NGRAM_EMBEDDING_NONE;
  preparedPositions_[lane] = position;
  if (blockCount(position, kBlockRows))
    writeBlocks(position, kBlockRows, request,
                contents<BlockIndexerBlock>(backend_.view(decode_, decodeBlocksOffset_ + lane * kLaneBlockBytes,
                                                          kLaneBlockBytes)));
  // The anchor is known before the draft runs. Warm its table rows while
  // the draft proposes the rest. The GPU still hashes every row and the
  // verify stage reads any misses without waiting for the prefetch.
  if (weights_.streamedTable && request.prefetchAnchor) {
    ahead_.resize(weights_.layout.pleHeads());
    qwen4PleRows(weights_, position, {&*request.prefetchAnchor, 1}, request.tokens, ahead_.data());
    weights_.streamedTable->prefetch(ahead_);
  }
}

Qwen4LaneBlocks Qwen4Steps::verifyBlocks(std::span<const uint32_t> positions) const {
  if (positions.empty() || positions.size() > geometry_.lanes)
    throw std::invalid_argument("invalid Qwen4 lanes");
  Qwen4LaneBlocks blocks{.records = backend_.view(decode_, decodeBlocksOffset_, geometry_.lanes * kLaneBlockBytes),
                         .counts = {},
                         .laneRecords = kLaneBlockBytes / sizeof(BlockIndexerBlock)};
  for (uint32_t lane = 0; lane < positions.size(); ++lane) {
    if (preparedPositions_[lane] != positions[lane])
      throw std::logic_error("a Qwen4 verify lane's inputs were prepared for another position");
    blocks.counts[lane] = blockCount(positions[lane], kBlockRows);
  }
  return blocks;
}

std::array<uint32_t, ExecutionLimits::maximumBatchWidth> Qwen4Steps::verifyPositions(uint32_t lanes) const {
  if (!lanes || lanes > geometry_.lanes) throw std::invalid_argument("invalid Qwen4 lanes");
  std::array<uint32_t, kLanes> positions{};
  for (uint32_t lane = 0; lane < lanes; ++lane) positions[lane] = static_cast<uint32_t>(preparedPositions_[lane]);
  return positions;
}

metal::MetalBuffer Qwen4Steps::qsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer, uint32_t layers) const {
  const uint64_t layerBytes = geometry_.indexerPendingBytes() / geometry_.attentionLayerCount();
  if (!layers || layer + layers > geometry_.attentionLayerCount())
    throw std::out_of_range("Qwen4 QSA pending layers");
  return backend_.view(auxiliary, geometry_.pleHistoryBytes() + layer * layerBytes, layers * layerBytes);
}

metal::MetalBuffer Qwen4Steps::priorTokens() const {
  return backend_.view(decode_, decodePriorOffset_, bytesFor<uint32_t>(geometry_.lanes * priorCount(geometry_)));
}

void Qwen4Steps::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  const Qwen4ExpLayout &layout = weights_.layout;
  const Qwen4PleHash &hash = weights_.pleHash;
  const uint32_t heads = layout.pleHeads();
  if (heads > NGRAM_EMBEDDING_MAXIMUM_HEADS || hash.headVocabularies.size() != heads ||
      hash.headOffsets.size() != heads)
    throw std::logic_error("PLE hash geometry mismatch");
  NgramHashParams params{};
  params.ngram = layout.pleNgram;
  params.heads_per_ngram = layout.pleHeadsPerNgram;
  params.eos = layout.pleEosToken;
  std::copy(hash.multipliers.begin(), hash.multipliers.end(), params.multipliers);
  std::copy(hash.headVocabularies.begin(), hash.headVocabularies.end(), params.vocabularies);
  std::copy(hash.headOffsets.begin(), hash.headOffsets.end(), params.offsets);
  const uint32_t rows = input.step.rows;
  const Qwen4Scratch scratch = verifyScratch(rows);
  ops::NgramEmbedding::addHash(graph, {input.tokens, input.treeRows, input.laneRows, priorTokens(), scratch.pleIndices},
                               params, input.step, heads);
  // A verify step stages a few rows per lane, most of them already in the
  // cache, so its host step is short and keeps the GPU awake
  // (metal::HostStepGpu::Awake). The work after it that reads no staged row
  // runs beside it, up to their gather (Qwen4ExpTarget::addPleGather): the
  // step's RoPE tables and embedding, the streams' start and the layers
  // before the PLE layer, about 0.55 ms of a 16-row stage's 0.9 ms on a
  // 16-core M5 Pro, which the GPU spun through.
  if (weights_.streamedTable)
    graph.hostBeside([store = weights_.streamedTable, rowBytes = pleRowBytes_, scratch,
                      count = rows * heads] { stage(*store, rowBytes, scratch, count, false); },
                     metal::HostStepGpu::Awake, {scratch.pleSlots, scratch.pleStaging});
}

std::vector<uint32_t> Qwen4Steps::verifyPleRows(const ops::LaneRows &rows) const {
  if (uint64_t{rows.first} + rows.rows > geometry_.stepRows()) throw std::out_of_range("Qwen4 verify rows");
  const uint32_t heads = geometry_.pleHeads();
  const auto *indices = contents<const uint32_t>(verifyScratch(geometry_.stepRows()).pleIndices);
  return {indices + uint64_t{rows.first} * heads, indices + (uint64_t{rows.first} + rows.rows) * heads};
}

// The products stay below 2^63 (readPleHash bounds each multiplier by
// INT64_MAX / vocabulary), so the unsigned hash equals the reference's signed
// one.
void qwen4PleRows(const Qwen4ExpWeights &weights, uint64_t position, std::span<const uint32_t> tokens,
                  std::span<const uint32_t> history, uint32_t *out) {
  const Qwen4ExpLayout &layout = weights.layout;
  const Qwen4PleHash &hash = weights.pleHash;
  const uint32_t eos = layout.pleEosToken;
  if (history.size() < position) throw std::logic_error("Qwen4 PLE history is shorter than its position");
  const auto token = [&](uint64_t at) { return at >= position ? tokens[at - position] : history[at]; };
  for (uint32_t row = 0; row < tokens.size(); ++row) {
    std::array<uint64_t, NGRAM_EMBEDDING_MAXIMUM_NGRAM> context{tokens[row]};
    bool cut = false;
    // The sequence's start cuts the window as an EOS does.
    for (uint32_t back = 1; back < layout.pleNgram; ++back) {
      cut = cut || position + row < back || token(position + row - back) == eos;
      context[back] = cut ? eos : token(position + row - back);
    }
    uint32_t *rowHeads = out + uint64_t{row} * layout.pleHeads();
    for (uint32_t gram = 2; gram <= layout.pleNgram; ++gram) {
      uint64_t mixed = context[0] * hash.multipliers[0];
      for (uint32_t j = 1; j < gram; ++j) mixed ^= context[j] * hash.multipliers[j];
      for (uint32_t g = 0; g < layout.pleHeadsPerNgram; ++g) {
        const uint32_t head = (gram - 2) * layout.pleHeadsPerNgram + g;
        rowHeads[head] = static_cast<uint32_t>(mixed % hash.headVocabularies[head] + hash.headOffsets[head]);
      }
    }
  }
}

// The command that reads the staged rows waits for the stage: a prefill's is
// submitted after it returns, a verify's continues past its host step. No
// other command reading the scratch is in flight: the engine runs one command
// at a time. A row that cannot be read throws, before a prefill's command is
// submitted or as its host step's failure, which stops the engine. A
// prefill's stage takes the rows its command's read-ahead brought in.
void Qwen4Steps::stage(SparseRowStore &store, uint64_t rowBytes, const Qwen4Scratch &scratch, uint32_t count,
                       bool prefill) {
  if (scratch.pleIndices.sizeBytes() < bytesFor<uint32_t>(count) ||
      scratch.pleSlots.sizeBytes() < bytesFor<uint32_t>(count) || scratch.pleStaging.sizeBytes() < count * rowBytes)
    throw std::logic_error("PLE staging is smaller than its step");
  store.stage({contents<const uint32_t>(scratch.pleIndices), count},
              {contents<uint8_t>(scratch.pleStaging), count * rowBytes}, {contents<uint32_t>(scratch.pleSlots), count},
              prefill ? SparseRowUse::Prefill : SparseRowUse::Decode, prefill);
}

} // namespace splash::model
