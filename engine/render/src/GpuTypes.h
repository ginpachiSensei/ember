#pragma once

// C++ twins of the structs in shaders/core/Common.slang (and the push constants of each shader).
// Same field order, scalar layout (no implicit padding on either side), so they can be memcpy'd
// straight into GPU buffers. Pointers on the shader side are u64 device addresses here.

#include "ember/core/Math.h"

namespace ember::render::gpu {

inline constexpr u32 kMaxCascades = 4;

struct Material {
    vec4 baseColorFactor;
    vec3 emissiveFactor;
    f32 metallicFactor;
    f32 roughnessFactor;
    f32 normalScale;
    f32 occlusionStrength;
    f32 alphaCutoff;
    u32 baseColorTexture;
    u32 metallicRoughnessTexture;
    u32 normalTexture;
    u32 occlusionTexture;
    u32 emissiveTexture;
    u32 flags;
    u32 pad0;
    u32 pad1;
};
static_assert(sizeof(Material) == 80);

inline constexpr u32 kMaterialAlphaMask = 1;
inline constexpr u32 kMaterialDoubleSided = 2;
inline constexpr u32 kMaterialBlend = 4; // drawn by the transparent pass, never binned

inline constexpr u32 kLightPoint = 0;
inline constexpr u32 kLightSpot = 1;

struct Light {
    vec3 position;
    f32 range;
    vec3 color;
    u32 type;
    vec3 direction;
    f32 spotScale;
    f32 spotOffset;
    vec3 pad;
};
static_assert(sizeof(Light) == 64);

inline constexpr u32 kNoTexture = ~0u; // a bindless index that means "none" (NO_TEXTURE)

// One DDGI cascade: a grid of probes around the camera, snapped to whole cells. Probe storage wraps
// around (a probe at world cell w lives in slot w mod counts), so when the grid moves only the
// probes that enter it start over.
inline constexpr u32 kDdgiMaxCascades = 4;
struct DdgiCascade {
    ivec3 originCell;     // the grid's lowest world cell (cells of `spacing` meters)
    f32 spacing;
    ivec3 prevOriginCell; // originCell when the cascade was last updated
    u32 history;          // 1: its probes have history (slots that kept their world cell keep it)
};
static_assert(sizeof(DdgiCascade) == 32);

struct FrameData {
    mat4 view;
    mat4 proj;
    mat4 viewProj;
    mat4 invViewProj;
    mat4 viewProjNoJitter;
    mat4 prevViewProjNoJitter;
    mat4 invViewProjNoJitter;
    mat4 cascadeViewProj[kMaxCascades];

    vec4 cascadeSplits;
    vec4 cascadeTexelWorld;

    vec3 cameraPosition;
    f32 time;

    vec3 sunDirection;
    f32 sunIntensity;
    vec3 sunColor;
    f32 iblIntensity;

    u32 irradianceMap;
    u32 prefilteredMap;
    u32 brdfLut;
    u32 prefilteredMipCount;

    u32 shadowMap;
    u32 linearSampler;
    u32 clampSampler;
    u32 shadowSampler;

    f32 shadowNormalBias;
    f32 shadowTexelSize;
    u32 debugView;
    u32 skyMap;

    vec2 viewportSize;
    u32 proceduralSky;
    f32 skyIntensity;

    vec2 jitter;
    u32 frameIndex;
    u32 cascadeCount;

    f32 nearPlane;
    f32 shadowDistance;
    u32 aoTexture;
    f32 pad0;

    u64 lights;
    u64 clusters;
    u32 lightCount;
    u32 clusterStride;
    f32 clusterScale;
    f32 clusterBias;
    uvec3 clusterGrid;
    f32 clusterFar;

    u64 streamRequests; // cluster streaming: this frame's request list (kStreamRequestHeader, then ids)
    u64 streamFrames;   // per global DAG group: the last streamFrame it was requested in
    u32 streamCapacity; // entries the request list holds
    u32 streamFrame;    // never 0, so cleared words never match
    u32 giTexture;      // sampled index: screen-space GI, half resolution; kNoTexture: off
    u32 pad2;

    u64 rtInstances; // ray tracing: RtInstance per TLAS instance (its customIndex)
    u32 scene;       // ray tracing: the TLAS's index in gScenes; kNoTexture: no ray tracing
    u32 pad3;

    // DDGI (ddgi.slang, core/Ddgi.slang): camera-following probe cascades
    u32 ddgiIrradiance;       // sampled index: the irradiance atlas; kNoTexture: no DDGI
    u32 ddgiDepth;            // sampled index: the depth moments atlas
    u32 ddgiTilesPerRow;      // atlas layout: probe i is tile (i % tilesPerRow, i / tilesPerRow)
    u32 ddgiCascadeCount;
    uvec3 ddgiCounts;         // probes per axis, the same in every cascade
    u32 ddgiProbesPerCascade; // cascade k's probes are [k * this, (k + 1) * this)
    u64 ddgiProbeOffsets;     // vec4 per probe: where relocation moved it from its grid position (xyz)
    u32 pad4;
    u32 pad5;
    DdgiCascade ddgiCascades[kDdgiMaxCascades];
};
static_assert(sizeof(FrameData) == 1152); // 11 matrices + 20 rows of 16 bytes + 4 cascades of 32

// --- GPU-driven rendering ------------------------------------------------------------------------

inline constexpr u32 kBinOpaque = 0;
inline constexpr u32 kBinDoubleSided = 1;
inline constexpr u32 kBinMasked = 2;
inline constexpr u32 kCameraBins = 3;
inline constexpr u32 kShadowBins = 2;
inline constexpr u32 kTaskGroupSize = 32; // meshlets per task workgroup

struct Draw {
    mat4 model;
    mat4 prevModel;
    u64 vertices;
    u64 indices;
    u64 materials;
    u64 meshlets; // this primitive's first meshlet
    u64 meshletVertices;
    u64 meshletTriangles;
    u64 meshletLods; // asset::MeshletLod per meshlet, from this primitive's first
    vec4 sphere;     // world space
    u32 materialIndex;
    u32 meshletCount; // level 0 of the LOD DAG: the full-detail mesh
    u32 firstIndex;
    u32 indexCount;
    u32 firstVertex;
    u32 bin;
    f32 maxScale;
    u32 lodMeshletCount; // every level of the LOD DAG, level 0 first
    u64 prevPositions;   // skinned: last frame's positions (vec4 each), indexed like `vertices`
    u64 groupResidency;  // streamed: this primitive's first entry in this frame's residency table
    u32 flags;           // kDrawFlag*
    u32 firstGroup;      // streamed: the global id of the primitive's first DAG group
};
static_assert(sizeof(Draw) == 256);

inline constexpr u32 kDrawFlagSkinned = 1;  // vertices are this frame's skinned copy (skinning.slang)
inline constexpr u32 kDrawFlagStreamed = 2; // geometry in the cluster page pool (see ClusterStreaming.h)

struct SkinPush {
    u64 source;     // the primitive's first bind-pose vertex
    u64 skin;       // its first asset::SkinVertex
    u64 joints;     // this frame's joint matrices of the instance's skin
    u64 prevJoints; // last frame's
    u64 target;     // skinned vertices out
    u64 prevTarget; // last frame's positions out (vec4)
    u32 vertexCount;
    u32 pad0;
    u32 pad1;
    u32 pad2;
};
static_assert(sizeof(SkinPush) == 64);

inline constexpr u32 kCullViewOcclusion = 1;
inline constexpr u32 kCullViewCone = 2;

struct CullView {
    vec4 planes[5];
    mat4 view;
    vec3 eye;
    u32 flags;
    f32 P00;
    f32 P11;
    f32 nearPlane;
    u32 hizTexture;
    vec2 hizSize;
    u32 hizSampler;
    u32 hizMips;
    f32 lodScale; // camera: pixels per unit of error at distance 1, over the error threshold
    f32 pixelScale;     // camera: pixels per unit at distance 1
    f32 swRasterPixels; // camera: software raster threshold (triangle edge, pixels)
    u32 pad0;
};
static_assert(sizeof(CullView) == 208);

struct TaskItem {
    u32 drawIndex;
    u32 firstMeshlet;
};

struct CullStats {
    u32 draws;
    u32 drawsEarly;
    u32 drawsLate;
    u32 drawsFrustumCulled;
    u32 drawsOccluded;
    u32 meshletsDrawn;
    u32 meshletsFrustumCulled;
    u32 meshletsBackfacing;
    u32 meshletsOccluded;
    u32 triangles;
    u32 swMeshlets;
    u32 swTriangles;
    u32 pad[4];
};
static_assert(sizeof(CullStats) == 64);

inline constexpr u32 kDrawOcclusion = 1;
inline constexpr u32 kDrawStats = 2;
inline constexpr u32 kDrawMeshletCulling = 4;
inline constexpr u32 kDrawVisibility = 8;
inline constexpr u32 kDrawLod = 16;
inline constexpr u32 kDrawSwRaster = 32;
inline constexpr u32 kDrawStreamRequests = 64;
inline constexpr u32 kSwListHeader = 16; // bytes before the slots: count, 3 unused
inline constexpr u32 kSwRasterMaxGroups = 1024; // SW_RASTER_MAX_GROUPS
inline constexpr u32 kNoCascade = 0xffffffffu;

struct DrawPush {
    u64 frame;
    u64 draws;
    u64 items;
    u64 views;
    u64 stats;
    u64 clusters;
    u64 swList;
    u64 swArgs;
    u32 view;
    u32 cascade;
    u32 flags;
    u32 pad;
};
static_assert(sizeof(DrawPush) == 80);

// --- Visibility buffer ---------------------------------------------------------------------------

struct VisibleCluster {
    u32 drawIndex;
    u32 meshletIndex;
};

inline constexpr u32 kClusterListHeader = 16; // bytes before the entries: count, capacity, 2 unused
inline constexpr u32 kStreamRequestHeader = 16; // bytes before the group ids: count, 3 unused
inline constexpr u32 kVisTriangleBits = 7;
// Slots that fit beside the triangle bits; pixel value 0 means "empty", hence the - 1.
inline constexpr u32 kMaxVisibleClusters = (1u << (32 - kVisTriangleBits)) - 1;

struct ResolvePush {
    u64 frame;
    u64 draws;
    u64 clusters;
    u32 visibility;
    u32 hdr;
    u32 velocity;
    u32 pad;
    uvec2 size;
};
static_assert(sizeof(ResolvePush) == 48);

// shaders/sw_raster.slang
struct SwRasterPush {
    u64 frame;
    u64 draws;
    u64 clusters;
    u64 list;
    u64 args;
    u64 pixels;
    u64 tiles;
    u64 tileList;
    u64 tileArgs;
    uvec2 size;
    u32 tilesX;
    u32 tileWords;
};
static_assert(sizeof(SwRasterPush) == 88);

inline constexpr u32 kCullModeAll = 0;
inline constexpr u32 kCullModeEarly = 1;
inline constexpr u32 kCullModeLate = 2;

inline constexpr u32 kCullMeshTasks = 1;
inline constexpr u32 kCullFrustum = 2;
inline constexpr u32 kCullStats = 4;
inline constexpr u32 kCullWriteVisibility = 8;
inline constexpr u32 kCullOcclusion = 16;
inline constexpr u32 kCullClearStats = 32;
inline constexpr u32 kCullClearClusters = 64;
inline constexpr u32 kCullLod = 128;

struct CullPush {
    u64 draws;
    u64 views;
    u64 visibility;
    u64 args;
    u64 items;
    u64 stats;
    u64 clusters;
    u32 drawCount; // csClearLists: number of lists
    u32 firstView;
    u32 mode;
    u32 flags;
    u32 capacity;
    u32 bins;
    u32 clusterCapacity;
    u32 pad;
};
static_assert(sizeof(CullPush) == 88);

struct HizPush {
    u32 source;
    u32 sampler;
    u32 target;
    f32 sourceLod;
    uvec2 size;
};
static_assert(sizeof(HizPush) == 24);

struct SkyPush {
    u64 frame;
};

struct TonemapPush {
    u32 hdrTexture;
    u32 sampler;
    u32 tonemapper;
    u32 outputSrgb;
    f32 exposure;
    u32 bloomTexture;
    f32 bloomStrength;
    u32 exposureTexture; // ~0u: manual exposure
};
static_assert(sizeof(TonemapPush) == 32);

struct IblPush {
    u32 source;
    u32 target;
    u32 sampler;
    u32 size;
    f32 roughness;
    f32 sourceSize;
    f32 pad0;
    f32 pad1;
    vec3 sunDirection;
    f32 pad2;
};
static_assert(sizeof(IblPush) == 48);

struct LightCullPush {
    u64 frame;
};

struct SsaoPush {
    u64 frame;
    u32 source;
    u32 source2;
    u32 target;
    f32 radius;
    f32 intensity;
    f32 pad0;
    uvec2 size;
};
static_assert(sizeof(SsaoPush) == 40);

// Screen-space GI (ssgi.slang).
inline constexpr u32 kSsgiHistory = 1;
struct SsgiPush {
    u64 frame;
    u32 viewDepth;
    u32 depth;
    u32 history;
    u32 source;
    u32 target;
    u32 sampler;
    f32 radius;
    f32 thickness;
    u32 flags;
    u32 pad;
    uvec2 size;     // half resolution
    uvec2 fullSize;
};
static_assert(sizeof(SsgiPush) == 64);

struct TaaPush {
    u64 frame;
    u32 current;
    u32 velocity;
    u32 viewDepth;
    u32 history;
    u32 target;
    u32 sampler;
    u32 reset;
    f32 pad;
    uvec2 size;
};
static_assert(sizeof(TaaPush) == 48);

struct BloomPush {
    u32 source;
    u32 sampler;
    u32 target;
    u32 karis;
    vec2 sourceTexel;
    f32 sourceLod;
    f32 radius;
    uvec2 size;
};
static_assert(sizeof(BloomPush) == 40);

// --- Ray tracing (RayTracing.h, core/RayTracing.slang) ------------------------------------------

// What a ray hit, by the TLAS instance's customIndex: its proxy geometry and materials.
struct RtInstance {
    u64 vertices;   // asset::Vertex, the model's proxy
    u64 indices;    // u32, into vertices
    u64 geometries; // RtGeometry by the hit's geometry index
    u64 materials;  // the model's gpu::Material array
};
static_assert(sizeof(RtInstance) == 32);

struct RtGeometry {
    u32 firstIndex; // the primitive's triangles in RtInstance::indices
    u32 material;
};
static_assert(sizeof(RtGeometry) == 8);

struct RayTracedPush {
    u64 frame;
    u32 target; // storage index: HDR color
    u32 pad;
    uvec2 size;
};
static_assert(sizeof(RayTracedPush) == 24);

inline constexpr u32 kDdgiIrradianceTexels = 8; // per probe, without the 1-texel border
inline constexpr u32 kDdgiDepthTexels = 16;
inline constexpr u32 kDdgiMaxRays = 256;
inline constexpr u32 kDdgiHistory = 1;  // the previous atlases hold valid data
struct DdgiPush {
    u64 frame;
    u32 rays;       // trace: storage; update: sampled. Radiance (rgb) and hit distance (a) per ray
    u32 irradiance; // sampled: last frame's irradiance atlas
    u32 depth;      // sampled: last frame's depth atlas
    u32 target;     // storage: the atlas being updated
    u32 rayCount;   // per probe
    u32 probeCount; // probes this frame: updateCount whole cascades
    f32 hysteresis; // how much of last frame's value a texel keeps
    u32 flags;      // kDdgi*
    u32 updateCascades; // the cascades updated this frame: 8 bits each, updateCount of them
    u32 updateCount;
    vec4 rotation[3]; // this frame's random rotation of the ray directions (rows)
};
static_assert(sizeof(DdgiPush) == 96);

struct ExposurePush {
    u32 source;
    u32 sampler;
    u32 target;
    u32 reset;
    f32 minEv;
    f32 maxEv;
    f32 speedUp;
    f32 speedDown;
    f32 deltaTime;
    f32 lowPercent;
    f32 highPercent;
    f32 pad;
};
static_assert(sizeof(ExposurePush) == 48);

} // namespace ember::render::gpu
