#pragma once

// Source adapter for a Qwen GGUF.

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "model/ExpertStore.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/TargetImages.hpp"

namespace splash::model {

// The .gguf files of a target directory: its one GGUF, or every part of a
// split one, the parts of one name (NAME-0000K-of-0000N.gguf, K = 1..N), in
// split order; and their table file, ple-table, where `splash serve --ple
// FILE` linked FILE (install/assembly.py GGUF_TABLE).
[[nodiscard]] TargetGgufFiles findTargetGgufs(const std::filesystem::path &directory);

// The images, from a GGUF's metadata with what streams: the layers' first.
struct GgufTargetPlan final {
  uint32_t layerImages = 0;
  uint32_t firstMoeLayer = 0;
  std::function<std::vector<gguf::Image>(const GgufFile &, gguf::PlanOptions)> images;
};
// For families gguf::planImages plans; a family that plans its own declares an overload beside its layout.
template <class Layout> [[nodiscard]] GgufTargetPlan ggufTargetPlan(const Layout &layout) {
  return {layout.layers, layout.leadingDenseLayers, [layout](const GgufFile &file, gguf::PlanOptions options) {
            return gguf::planImages(file, Layout::ggufArchitecture, layout, options);
          }};
}

class GgufTargetLoader final : public TargetImages {
public:
  // table.cacheBytes streams the table's rows (streamTable()); experts.memoryBytes streams a MoE
  // target's routed experts (streamedExperts()).
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const TargetGgufFiles &files, const GgufTargetPlan &plan,
                   SparseRowStoreOptions table = {}, ExpertStoreOptions experts = {},
                   gguf::Float16Weights weights = gguf::Float16Weights::Published);

  // None when the table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  [[nodiscard]] const GgufFile &file() const noexcept { return planned_->source.file(); }
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return file().rotation(); }

private:
  struct Planned {
    explicit Planned(const TargetGgufFiles &files) : source(files) {}
    OpenGguf source;
    std::vector<gguf::Image> images;
  };
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                   const GgufTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                   gguf::Float16Weights weights);

  std::shared_ptr<Planned> planned_;
};

} // namespace splash::model
