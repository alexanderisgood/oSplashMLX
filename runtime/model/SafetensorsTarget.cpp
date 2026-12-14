#include "model/SafetensorsTarget.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/QuantFormat.h"

#include <cstdlib>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// The native rows of a table that streams from a checkpoint, its shards'
// rows in order (the copies of its image), as one file of rows back to back
// that SparseRowStore reads: each read builds whole rows (readRepackRows)
// from their codes, scales and biases, or from E4M3 values and the table's
// scale.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint,
              uint64_t physicalMemoryBytes)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint),
        rowBytes_(ggufRowBytes(kQuantFormats[table_.format], table_.columns)) {
    if (table_.format != GGUF_FMT_AF5G32 || table_.columns != 128) return;
    // Four BF16 scale/bias pairs per row. Let the system cache these
    // planes only if their full payload fits in 5% of physical memory.
    if (table_.rows > physicalMemoryBytes / 20 / kCoefficientBytesPerRow) return;
    const char *setting = std::getenv("OSPLASHMLX_PLE_FILE_CACHE");
    if (setting && std::string_view(setting) == "0") return;
    // One 16 KiB page can supply scales for 2,048 rows at 8 bytes each.
    // Cache the narrow planes and keep codes on the original files.
    for (const auto &part : table_.sources) {
      for (const auto *plane : {part.safetensors.scales, part.safetensors.biases}) {
        if (!plane || files_.contains(plane->file)) continue;
        auto file = plane->file->openCachedForRandomReads();
        if (!file) {
          files_.clear();
          return;
        }
        files_.emplace(plane->file, std::move(file));
      }
    }
    // A part contributes at most two views. Keep their addresses stable.
    planes_.reserve(2 * table_.sources.size());
    for (auto &part : table_.sources) {
      useCache(part.safetensors.scales);
      useCache(part.safetensors.biases);
    }
  }

  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    readRepackRows(table_, offset / rowBytes_, bytes.size() / rowBytes_, bytes.data());
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }
  [[nodiscard]] uint64_t fileCachePayloadBytes() const noexcept override {
    return files_.empty() ? 0 : table_.rows * kCoefficientBytesPerRow;
  }

private:
  static constexpr uint64_t kCoefficientBytesPerRow = 4 * 2 * sizeof(uint16_t);

  // Only this reader's repack refers to the new views. The checkpoint's
  // tensors keep their source for image restores and change detection.
  void useCache(const SourceTensor *&plane) {
    if (!plane) return;
    auto &view = planes_.emplace_back(*plane);
    view.file = files_.at(plane->file).get();
    plane = &view;
  }

  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  const SafetensorsCheckpoint &checkpoint_;
  uint64_t rowBytes_;
  std::map<const WeightSource *, std::unique_ptr<const WeightSource>> files_;
  std::vector<SourceTensor> planes_;
};

} // namespace

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 const std::filesystem::path &directory,
                                                 const SafetensorsTargetPlan &plan, SparseRowStoreOptions table,
                                                 ExpertStoreOptions experts, gguf::Float16Weights weights)
    : SafetensorsTargetLoader(backend, images, std::make_shared<Planned>(directory), plan, std::move(table),
                              experts, weights) {}

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 std::shared_ptr<Planned> planned, const SafetensorsTargetPlan &plan,
                                                 SparseRowStoreOptions table, ExpertStoreOptions experts,
                                                 gguf::Float16Weights weights)
    : TargetImages(backend, images, std::shared_ptr<std::vector<gguf::Image>>(planned, &planned->images),
                   [planned] { planned->checkpoint.checkUnchanged(); }, plan.layerImages, plan.firstMoeLayer,
                   std::move(table), experts, weights),
      planned_(std::move(planned)), physicalMemoryBytes_(backend.capabilities().physicalMemoryBytes) {
  const gguf::PlanOptions options = readingValues(planOptions());
  SafetensorsTargetPlan::Images plannedImages = plan.images(planned_->checkpoint, options);
  planned_->images = std::move(plannedImages.images);
  float32Norms_ = plannedImages.float32Norms;
}

std::optional<TargetImages::StreamedTable> SafetensorsTargetLoader::streamTable() const {
  const gguf::Image *plan = tablePlan();
  if (!plan || !plan->streamedRows) return std::nullopt;
  const gguf::StreamedRows &rows = *plan->streamedRows;
  const QuantFormat &format = kQuantFormats[rows.format];
  gguf::Repack table;
  table.format = rows.format;
  table.rows = rows.rows;
  table.columns = rows.rowBytes / format.block_bytes * format.block_elements;
  for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  planned_->checkpoint.checkUnchanged();
  auto reader = std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint, physicalMemoryBytes_);
  return StreamedTable{
      std::make_shared<SparseRowStore>(SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
                                       std::move(reader), tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model
