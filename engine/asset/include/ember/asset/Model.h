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

// Which joints move a vertex, and how much: parallel to Model::vertices when the model has skins.
// Weights are unorm16 and sum to 65535 (renormalized at load). Unused slots have weight 0.
struct SkinVertex {
    u16 joints[4]; // indices into the skin's joint list
    u16 weights[4];
};
static_assert(sizeof(SkinVertex) == 16);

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
    u32 vertexCount = 0;     // vertices [firstVertex, firstVertex + vertexCount) belong to it
    u32 firstGroup = 0;      // its DAG groups in Model::lodGroups (MeshletLod::group is relative to it)
    u32 groupCount = 0;      // the last one is the root group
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
    u32 group;       // the group it is a member of (its parent pair's; roots: the root group)
    u32 selfGroup;   // the group it was simplified from (its self pair's); kNoLodGroup at level 0
    u32 pad;
};
static_assert(sizeof(MeshletLod) == 56);

inline constexpr f32 kLodRootError = 3.402823466e38f; // FLT_MAX
inline constexpr u32 kNoLodGroup = ~0u;

// A group of the cluster LOD DAG: the meshlets simplified together into the next level. It is the
// unit of streaming (docs/design/cluster-streaming.md): its page holds what drawing its members
// needs, and it is only resident if its dependencies (the groups of the meshlets made from it) are.
struct LodGroup {
    u32 firstMember = 0; // its meshlets in Model::groupMembers
    u32 memberCount = 0;
    u32 firstDependency = 0; // in Model::groupDependencies (primitive-relative group ids)
    u32 dependencyCount = 0;
    u64 pageOffset = 0; // into the page data (Model::pageData, or the cooked file's page section)
    u32 pageSize = 0;   // bytes, a multiple of kPageAlignment
    u32 root = 0;       // 1: the primitive's root group (always resident)
};
static_assert(sizeof(LodGroup) == 32);

// A page: each member's vertices (Vertex copies, in member order), then each member's triangle
// bytes, padded to kPageAlignment. Pages are placed at multiples of it, so a page's offset in
// Vertex units is its first vertex's index.
inline constexpr u32 kPageAlignment = 32; // sizeof(Vertex)

struct Mesh {
    u32 firstPrimitive = 0;
    u32 primitiveCount = 0;
    std::string name;
};

inline constexpr i32 kNoSkin = -1;

// A placement of a mesh in the model's scene. `transform` is the node's rest-pose matrix (the glTF
// hierarchy, flattened); with animation the node's animated matrix replaces it (Rig::nodes).
// A skinned instance ignores its node: its joints place the vertices (glTF rules).
struct Instance {
    mat4 transform{1.0f};
    u32 mesh = 0;
    u32 node = 0;       // into Rig::nodes (when the model has a rig)
    i32 skin = kNoSkin; // into Rig::skins
    u32 pad = 0;
};
static_assert(sizeof(Instance) == 80);

// --- Skeletal animation ----------------------------------------------------------------------

// A node of the model's hierarchy, in its rest pose. Parents come before their children.
struct Node {
    vec3 translation{0.0f};
    f32 pad0 = 0.0f;
    quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    vec3 scale{1.0f};
    i32 parent = -1;
};
static_assert(sizeof(Node) == 48);

struct Skin {
    u32 firstJoint = 0; // into Rig::joints, inverseBindMatrices and jointBounds
    u32 jointCount = 0;
};

enum class AnimationPath : u8 { Translation, Rotation, Scale };
enum class Interpolation : u8 { Linear, Step, CubicSpline };

// One animated property of one node. Keyframe times are Rig::times[firstKey, firstKey + keyCount);
// values (xyz, or a quaternion xyzw) are Rig::values from firstValue: one per key, or three per key
// for cubic splines (in-tangent, value, out-tangent).
struct AnimationChannel {
    u32 node = 0;
    u32 firstKey = 0;
    u32 keyCount = 0;
    u32 firstValue = 0;
    AnimationPath path = AnimationPath::Translation;
    Interpolation interpolation = Interpolation::Linear;
    u16 pad = 0;
};
static_assert(sizeof(AnimationChannel) == 20);

struct Animation {
    std::string name;
    f32 duration = 0.0f; // seconds: the last keyframe of any channel
    u32 firstChannel = 0;
    u32 channelCount = 0;
};

// Everything animation needs, small enough to copy (no vertex data). Empty for static models.
struct Rig {
    std::vector<Node> nodes;
    std::vector<Skin> skins;
    std::vector<u32> joints;               // node index per joint
    std::vector<mat4> inverseBindMatrices; // per joint: mesh space -> the joint's space at bind time
    // Per joint: a sphere (xyz center, w radius; mesh space, bind pose) around every vertex the joint
    // influences. A skinned vertex is a weighted average of points inside its joints' moved spheres,
    // so the moved spheres bound the animated mesh. Radius < 0: the joint moves no vertex.
    std::vector<vec4> jointBounds;
    std::vector<Animation> animations;
    std::vector<AnimationChannel> channels;
    std::vector<f32> times;
    std::vector<vec4> values;

    bool empty() const { return nodes.empty(); }
    bool skinned() const { return !skins.empty(); }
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

    Rig rig;                            // node hierarchy, skins, animations (empty: static model)
    AssetVector<SkinVertex> skinVertices; // parallel to vertices when the rig has skins, else empty

    // Meshlets of every primitive (see Primitive::firstMeshlet). Empty until buildMeshlets runs.
    AssetVector<Meshlet> meshlets;
    AssetVector<u32> meshletVertices; // per meshlet: indices into `vertices` (firstVertex already added)
    AssetVector<u8> meshletTriangles; // per meshlet: 3 bytes per triangle, indices into its own vertex list
    AssetVector<MeshletLod> meshletLods; // per meshlet: its place in the cluster LOD DAG

    // The DAG's groups (see LodGroup), for streaming. pageData holds the pages; a model read from a
    // cooked file leaves it empty and reads pages from pageFile at pageFileOffset + LodGroup::pageOffset.
    std::vector<LodGroup> lodGroups;
    AssetVector<u32> groupMembers;      // model-global meshlet indices
    AssetVector<u32> groupDependencies; // primitive-relative group ids
    AssetVector<u8> pageData;
    std::filesystem::path pageFile;
    u64 pageFileOffset = 0;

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

// Meshlet headers for streaming: like Model::meshlets, but vertexOffset counts vertices from the
// start of the meshlet's group page and triangleOffset bytes from it (see LodGroup).
std::vector<Meshlet> pageMeshlets(const Model& model);

// A fixed-detail copy of a model's geometry for ray tracing: one cut of each primitive's cluster LOD
// DAG, the meshlets with error <= E < parentError, where E is errorFraction times the primitive's
// bounding radius. Rays (GI, shadows) don't need full detail, and a cut of the DAG is watertight.
// Cuts at the same E come out the same however the model is drawn, streamed or not.
struct RayTracingProxy {
    struct Range {
        u32 firstIndex = 0; // into indices
        u32 triangleCount = 0;
    };
    AssetVector<Vertex> vertices; // the vertices the cut uses, compacted
    AssetVector<u32> indices;     // into vertices
    std::vector<Range> primitives; // parallel to Model::primitives
};
// Needs the model's meshlets and DAG (buildMeshlets). errorFraction 0 keeps full detail.
RayTracingProxy buildRayTracingProxy(const Model& model, f32 errorFraction);

// --- Procedural shapes (test scenes) ---------------------------------------------------------
u32 addMaterial(Model& model, const Material& material);
u32 addSphereMesh(Model& model, u32 material, f32 radius = 1.0f, u32 segments = 48, u32 rings = 32);
u32 addPlaneMesh(Model& model, u32 material, f32 size = 1.0f, f32 uvScale = 1.0f); // XZ plane, facing +Y
u32 addCubeMesh(Model& model, u32 material, f32 halfExtent = 0.5f);

} // namespace ember::asset
