#pragma once

// Cooked (runtime) asset formats: what the cooker writes and the engine loads.
// They're plain binary dumps of the in-memory structs, so loading is a few big reads with no parsing,
// no image decoding and no mip generation.

#include "ember/asset/Model.h"

#include <filesystem>
#include <optional>

namespace ember::asset {

inline constexpr u32 kCookedModelVersion = 5; // 2: meshlets, 3: cluster LOD DAG, 4: rig + skin weights, 5: streaming pages
inline constexpr u32 kCookedEnvironmentVersion = 1;

// Fills in every image's full mip chain (sRGB-correct filtering for color images).
void generateMipChains(Model& model);

bool writeCookedModel(const std::filesystem::path& path, const Model& model);
// Reads everything but the streaming pages, which stay in the file (Model::pageFile).
std::optional<Model> readCookedModel(const std::filesystem::path& path);
// Reads `size` bytes of a cooked model's pages at file offset `offset` (Model::pageFileOffset +
// LodGroup::pageOffset). Any thread.
bool readCookedPages(const std::filesystem::path& path, u64 offset, u64 size, void* out);

bool writeCookedEnvironment(const std::filesystem::path& path, const HdrImage& image);
std::optional<HdrImage> readCookedEnvironment(const std::filesystem::path& path);

} // namespace ember::asset
