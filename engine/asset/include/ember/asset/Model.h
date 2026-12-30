#pragma once

// CPU-side model data, ready to upload to the GPU. Loaded from glTF for now; in phase 2 the
// cooker will produce this layout offline and the runtime will just read it.

#include "ember/core/Math.h"
#include "ember/core/Memory.h"
#include "ember/core/Types.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ember::asset {

// Asset data is counted under memory::Tag::Asset (see the Memory panel).
template <typename T>
using AssetVector = std::vector<T, memory::TrackedAllocator<T, memory::Tag::Asset>>;

struct Vertex {
    vec3 position;
    vec3 normal;
    vec2 uv;
};
static_assert(sizeof(Vertex) == 32);

struct Image {
    u32 width = 0;
    u32 height = 0;
    u32 mipLevels = 1;      // cooked images carry their whole mip chain
    AssetVector<u8> pixels; // RGBA8, mip 0 first, then each smaller mip right after
    bool srgb = false;      // color data (base color, emissive) vs. linear data (normals, roughness)
    std::string name;
};

enum class AlphaMode : u8 { Opaque, Mask, Blend };

inline constexpr i32 kNoImage = -1;

struct Material {
    vec4 baseColorFactor{1.0f};
    vec3 emissiveFactor{0.0f};
    f32 metallicFactor = 1.0f;
    f32 roughnessFactor = 1.0f;
    f32 normalScale = 1.0f;
    f32 occlusionStrength = 1.0f;
    f32 alphaCutoff = 0.5f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    bool doubleSided = false;
    i32 baseColorImage = kNoImage; // indices into Model::images
    i32 metallicRoughnessImage = kNoImage;
    i32 normalImage = kNoImage;
    i32 occlusionImage = kNoImage;
    i32 emissiveImage = kNoImage;
    std::string name;
};

// A range of the model's index buffer drawn with one material.
struct Primitive {
    u32 firstIndex = 0;
    u32 indexCount = 0;
    u32 firstVertex = 0; // added to every index
    u32 material = 0;
    vec3 boundsMin{0.0f}; // object space
    vec3 boundsMax{0.0f};
    u32 firstMeshlet = 0; // the same triangles, split into meshlets (see buildMeshlets)
    u32 meshletCount = 0;    // level 0 of the cluster LOD DAG: the full-detail mesh
    u32 lodMeshletCount = 0; // every level, level 0 first (== meshletCount when there is no DAG)
    u32 lodLevels = 0;       // levels in the DAG (1 = full detail only)
};

// Meshlets: small clusters of a primitive's triangles, the unit that GPU culling and mesh shaders
// work on. Each is culled on its own (frustum, occlusion, and back-facing via its normal cone).
// Sizes follow the usual mesh shader sweet spot (NVIDIA recommends 64 vertices / 124 triangles).
inline constexpr u32 kMeshletMaxVertices = 64;
inline constexpr u32 kMeshletMaxTriangles = 124;

// Same layout as the shader struct, so the array is uploaded as is.
struct Meshlet {
    vec3 center; // bounding sphere, object space
    f32 radius;
    vec3 coneAxis;      // normal cone: all triangles face away from an eye at `e` when
    f32 coneCutoff;     //   dot(center - e, axis) >= cutoff * |center - e| + radius  (cutoff 1: never)
    u32 vertexOffset;   // into Model::meshletVertices
    u32 triangleOffset; // into Model::meshletTriangles, in bytes
    u32 vertexCount;
    u32 triangleCount;
};
static_assert(sizeof(Meshlet) == 48);

// Where a meshlet sits in its primitive's cluster LOD DAG (see buildMeshlets), one per meshlet.
// Each meshlet was made by simplifying a group of finer meshlets (its "self" group; level 0 has
// none), and is itself merged with its neighbors into a group that is simplified to make the next
// level (its "parent" group). A meshlet is drawn when its self error is small enough on screen and
// its parent's is not. Errors are object-space distances; each group's sphere contains its
// children's spheres and its error is at least theirs, so the projected error only grows towards
// the roots.
struct MeshletLod {
    vec3 center; // self group's bounds (level 0: the meshlet's own sphere)
    f32 radius;
    vec3 parentCenter; // parent group's bounds
    f32 parentRadius;
    f32 error;       // self group's simplification error (0 at level 0)
    f32 parentError; // kLodRootError at the roots: nothing coarser replaces them
    u32 level;       // 0 = full detail
    u32 pad;
};
static_assert(sizeof(MeshletLod) == 48);

inline constexpr f32 kLodRootError = 3.402823466e38f; // FLT_MAX

struct Mesh {
    u32 firstPrimitive = 0;
    u32 primitiveCount = 0;
    std::string name;
};

// A placement of a mesh in the model's scene (from the glTF node hierarchy, flattened).
struct Instance {
    mat4 transform{1.0f};
    u32 mesh = 0;
};

struct Model {
    AssetVector<Vertex> vertices;
    AssetVector<u32> indices;
    std::vector<Primitive> primitives;
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::vector<Material> materials;
    std::vector<Image> images;
    std::string name;

    // Meshlets of every primitive (see Primitive::firstMeshlet). Empty until buildMeshlets runs.
    AssetVector<Meshlet> meshlets;
    AssetVector<u32> meshletVertices; // per meshlet: indices into `vertices` (firstVertex already added)
    AssetVector<u8> meshletTriangles; // per meshlet: 3 bytes per triangle, indices into its own vertex list
    AssetVector<MeshletLod> meshletLods; // per meshlet: its place in the cluster LOD DAG

    // World-space bounds over all instances.
    vec3 boundsMin() const;
    vec3 boundsMax() const;
};

// Loads a .gltf or .glb file, decoding all images. Returns nullopt (and logs why) on failure.
std::optional<Model> loadGltf(const std::filesystem::path& path);

// The separate files a glTF model needs (.bin buffers, textures), relative to its folder: what to
// copy along with a .gltf. Empty for a self-contained .glb. Nullopt (and a log) if it can't be parsed.
std::optional<std::vector<std::filesystem::path>> gltfExternalFiles(const std::filesystem::path& path);

struct HdrImage {
    u32 width = 0;
    u32 height = 0;
    AssetVector<f32> pixels; // RGBA32F, linear
};

// Loads a Radiance .hdr file (e.g. an equirectangular environment from polyhaven.com).
std::optional<HdrImage> loadHdr(const std::filesystem::path& path);

// Writes tightly packed RGBA8 pixels as a PNG. Returns false (and logs) on failure.
bool writePng(const std::filesystem::path& path, u32 width, u32 height, const u8* rgba);

// Splits every primitive into meshlets (meshoptimizer) and fills Model::meshlets and friends,
// then builds the cluster LOD DAG on top of them: coarser and coarser meshlets made by grouping
// and simplifying the previous level's (see MeshletLod). The cooker does this offline; models made
// at runtime (procedural shapes) need it before upload.
void buildMeshlets(Model& model);

// --- Procedural shapes (test scenes) ---------------------------------------------------------
u32 addMaterial(Model& model, const Material& material);
u32 addSphereMesh(Model& model, u32 material, f32 radius = 1.0f, u32 segments = 48, u32 rings = 32);
u32 addPlaneMesh(Model& model, u32 material, f32 size = 1.0f, f32 uvScale = 1.0f); // XZ plane, facing +Y
u32 addCubeMesh(Model& model, u32 material, f32 halfExtent = 0.5f);

} // namespace ember::asset
