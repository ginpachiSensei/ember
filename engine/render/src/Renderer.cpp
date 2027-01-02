#include "ember/render/Renderer.h"
#include "ember/render/RenderGraph.h"

#include "ClusterStreaming.h"
#include "RayTracing.h"
#include "GpuTypes.h"
#include "ShaderLibrary.h"

#include "ember/asset/Cooked.h"
#include "ember/asset/Model.h"
#include "ember/core/Assert.h"
#include "ember/core/Log.h"
#include "ember/core/Profile.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

namespace ember::render {

using namespace rhi;

// ---------------------------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------------------------

vec3 Camera::forward() const
{
    return vec3(-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch));
}

vec3 Camera::right() const
{
    return glm::normalize(glm::cross(forward(), vec3(0, 1, 0)));
}

mat4 Camera::view() const
{
    return glm::lookAt(position, position + forward(), vec3(0, 1, 0));
}

// ---------------------------------------------------------------------------------------------
// Renderer internals
// ---------------------------------------------------------------------------------------------

namespace {

constexpr Format kHdrFormat = Format::RGBA16Float;
constexpr Format kDepthFormat = Format::D32Float;
constexpr Format kShadowFormat = Format::D32Float;
constexpr Format kVelocityFormat = Format::RG16Float;
constexpr Format kViewDepthFormat = Format::R32Float;
constexpr Format kAoFormat = Format::R16Float;
constexpr Format kVisibilityFormat = Format::R32Uint; // see packVisibility in shaders/core/Common.slang
constexpr u32 kEnvironmentSize = 512;
constexpr u32 kIrradianceSize = 32;
constexpr u32 kPrefilterSize = 256;
constexpr u32 kPrefilterMips = 6; // 256 .. 8; roughness 0 .. 1
constexpr u32 kBrdfLutSize = 256;

// Clustered lighting: 16x9 screen tiles x 24 depth slices, up to 63 lights per cluster.
constexpr uvec3 kClusterGrid{16, 9, 24};
constexpr u32 kClusterCount = kClusterGrid.x * kClusterGrid.y * kClusterGrid.z;
constexpr u32 kClusterStride = 64; // a count, then up to 63 light indices
constexpr f32 kClusterFar = 100.0f; // the last slice reaches to infinity
constexpr u32 kMaxLights = 1024;
constexpr u32 kBloomMips = 6;

constexpr u32 kMaxTaskGroups = 65535; // the guaranteed minimum of maxTaskWorkGroupCount[0]

struct GpuPrimitive {
    u32 firstIndex;
    u32 indexCount;
    u32 firstVertex;
    u32 material;
    vec3 boundsMin; // object space, for culling
    vec3 boundsMax;
    u32 firstMeshlet;
    u32 meshletCount;    // level 0 (full detail)
    u32 lodMeshletCount; // every LOD level
    u32 vertexCount;
    u32 firstGroup;      // its DAG groups, relative to the model's (streaming)
};

struct GpuModel {
    BufferHandle vertices;
    BufferHandle indices;
    BufferHandle materials;
    BufferHandle meshlets;
    BufferHandle meshletVertices;
    BufferHandle meshletTriangles;
    BufferHandle meshletLods;
    std::vector<TextureHandle> textures;
    std::vector<GpuPrimitive> primitives;
    std::vector<asset::Mesh> meshes;
    std::vector<asset::Instance> instances;
    std::vector<u32> materialFlags;
    // Skinned models: joint weights per vertex, and what the draw list needs from the rig.
    BufferHandle skinVertices;
    std::vector<asset::Skin> skins;
    std::vector<vec4> jointBounds; // per joint, mesh space (see asset::Rig::jointBounds)
    u32 rigNodes = 0;              // a pose starts with this many node matrices
    vec3 boundsMin{0.0f};
    vec3 boundsMax{0.0f};
    // Streamed (ClusterStreamer): no vertex, index or meshlet data buffers; `meshlets` hold
    // page-relative offsets, and the geometry comes from the page pool.
    bool streamed = false;
    u32 firstGroup = 0; // global id of its first DAG group
    SyncPoint upload;      // the transfer-queue copy of its data
    bool resident = false; // upload finished: safe to draw
    RtModel rt;            // ray tracing proxy and BLASes (devices with ray queries)
};

void destroyModelResources(Device& device, GpuModel& model)
{
    for (BufferHandle buffer : {model.vertices, model.indices, model.materials, model.meshlets, model.meshletVertices,
                                model.meshletTriangles, model.meshletLods, model.skinVertices}) {
        device.destroyBuffer(buffer);
    }
    for (TextureHandle texture : model.textures) {
        device.destroyTexture(texture);
    }
    destroyRtModel(device, model.rt);
}

// One skinning dispatch: one primitive of one skinned instance (see skinning.slang).
struct SkinJob {
    u64 source;         // bind-pose vertices
    u64 skin;           // joint weights
    u32 jointOffset;    // matrices into this frame's joint buffer
    u32 prevJointOffset;
    u32 targetOffset;   // vertices into this frame's skinned vertex buffers
    u32 vertexCount;
};

// This frame's Draw array (see gpu::Draw), written by buildDrawList.
// Binned draws come first (the GPU culls them): [0, count). Blended ones follow them:
// [count, count + transparent), drawn sorted by the transparent pass and never GPU culled.
struct DrawListInfo {
    u32 count = 0;       // binned (opaque and alpha-masked) draws
    u32 transparent = 0; // alpha-blended draws, after them
    u32 taskItems = 0; // task workgroups if every draw were visible: sum of ceil(meshlets / 32)
    u64 meshlets = 0;  // meshlets if every draw were visible
    u32 lodTaskItems = 0; // the same over every LOD level (the task shaders pick the cut)
    u64 lodMeshlets = 0;
};

// An alpha-blended draw, for the transparent pass's back-to-front sort.
struct TransparentDraw {
    u32 drawIndex;
    u32 vertexCount; // the primitive's index count: vsMain pulls its own indices
    vec4 sphere;     // world space
    bool doubleSided;
    f32 distance = 0.0f; // from the camera, this frame
};

// Pipelines per draw bin (gpu::kBin*), for one way of drawing (vertex or mesh shaders).
struct DrawPipelines {
    std::array<PipelineHandle, gpu::kCameraBins> depth; // camera depth prepass
    std::array<PipelineHandle, gpu::kCameraBins> main;
    std::array<PipelineHandle, gpu::kShadowBins> shadow;
    std::array<PipelineHandle, gpu::kCameraBins> visibility; // mesh shaders only: the visibility pass
};

struct Pipelines {
    DrawPipelines vertex; // indirect draws
    DrawPipelines mesh;   // task + mesh shaders (only if the GPU has them)
    PipelineHandle cullClear;
    PipelineHandle cull;
    PipelineHandle hiz;
    PipelineHandle sky;
    PipelineHandle tonemap;
    PipelineHandle iblProceduralSky;
    PipelineHandle iblEquirect;
    PipelineHandle iblIrradiance;
    PipelineHandle iblPrefilter;
    PipelineHandle iblBrdfLut;
    PipelineHandle iblDownsample;
    PipelineHandle cullLights;
    PipelineHandle viewDepth;
    PipelineHandle ssao;
    PipelineHandle ssaoBlur;
    PipelineHandle ssgiTrace; // screen-space GI (ssgi.slang)
    PipelineHandle ssgiTemporal;
    PipelineHandle ssgiBlur;
    PipelineHandle taa;
    PipelineHandle bloomDown;
    PipelineHandle bloomUp;
    PipelineHandle exposure;
    PipelineHandle resolve; // material resolve (visibility buffer)
    PipelineHandle skinning;
    // Transparent pass (vertex shaders on every GPU): [0] front faces, [1] back faces (drawn first for
    // double-sided materials, so a glass sphere's far side shows through its near side).
    std::array<PipelineHandle, 2> transparent;
    PipelineHandle shadowTransparent; // blended draws in the shadow cascades (dithered)
    // Software rasterizer (sw_raster.slang): only with mesh shaders and 64-bit buffer atomics.
    PipelineHandle swRaster;
    PipelineHandle swReset;
    PipelineHandle swClearTiles;
    PipelineHandle swMerge;
    PipelineHandle rayTraced; // the ray traced debug view (devices with ray queries)
    PipelineHandle ddgiTrace; // DDGI probe update (ddgi.slang)
    PipelineHandle ddgiIrradiance;
    PipelineHandle ddgiDepth;
    PipelineHandle ddgiRelocate;

    // Every pipeline that must exist; the mesh shader ones are listed separately (they're optional).
    auto required()
    {
        return std::array{&vertex.depth[0], &vertex.depth[1], &vertex.depth[2], &vertex.main[0], &vertex.main[1],
                          &vertex.main[2],  &vertex.shadow[0], &vertex.shadow[1], &cullClear,    &cull,
                          &hiz,             &sky,             &tonemap,          &iblProceduralSky, &iblEquirect,
                          &iblIrradiance,   &iblPrefilter,    &iblBrdfLut,       &iblDownsample,    &cullLights,
                          &viewDepth,       &ssao,            &ssaoBlur,         &taa,              &bloomDown,
                          &bloomUp,         &exposure,        &resolve,          &transparent[0],   &transparent[1],
                          &shadowTransparent, &skinning,  &ssgiTrace,       &ssgiTemporal,     &ssgiBlur};
    }
    auto meshShading()
    {
        return std::array{&mesh.depth[0],      &mesh.depth[1],      &mesh.depth[2],     &mesh.main[0],
                          &mesh.main[1],       &mesh.main[2],       &mesh.shadow[0],    &mesh.shadow[1],
                          &mesh.visibility[0], &mesh.visibility[1], &mesh.visibility[2]};
    }
    auto softwareRaster() { return std::array{&swRaster, &swReset, &swClearTiles, &swMerge}; }
    auto rayTracing() { return std::array{&rayTraced, &ddgiTrace, &ddgiIrradiance, &ddgiDepth, &ddgiRelocate}; }
};

// GPU-written draw lists for one pass: per list a 16-byte header in `args` (the indirect arguments
// or the draw count) and `capacity` items in `items` (task items or draw commands). See cull.slang.
struct DrawLists {
    RGBuffer args;
    RGBuffer items;
    u32 count = 0; // lists
};

// Records the draws of one GPU-written list.
void drawList(RGContext& ctx, const DrawLists& lists, u32 list, u32 capacity, bool meshShaders, PipelineHandle pipeline,
              gpu::DrawPush push)
{
    ctx.cmd.bindPipeline(pipeline);
    const BufferHandle args = ctx.buffer(lists.args);
    if (meshShaders) {
        push.items = ctx.address(lists.items) + u64(list) * capacity * sizeof(gpu::TaskItem);
        ctx.cmd.pushConstants(push);
        ctx.cmd.drawMeshTasksIndirect(args, u64(list) * 16);
    } else {
        ctx.cmd.pushConstants(push);
        ctx.cmd.drawIndirectCount(ctx.buffer(lists.items), u64(list) * capacity * sizeof(DrawIndirectCommand), args,
                                  u64(list) * 16, capacity);
    }
}

u32 groups(u32 size)
{
    return (size + 7) / 8;
}

// Low-discrepancy sequence for the TAA jitter: well spread sub-pixel offsets.
f32 halton(u32 index, u32 base)
{
    f32 f = 1.0f;
    f32 result = 0.0f;
    while (index > 0) {
        f /= static_cast<f32>(base);
        result += f * static_cast<f32>(index % base);
        index /= base;
    }
    return result;
}

// The side and near planes of a view frustum (a point p is inside when dot(plane.xyz, p) + plane.w >= 0).
// Gribb & Hartmann's method: each plane is a sum/difference of rows of the view-projection matrix.
// Reverse-Z: the near plane is z <= w; the far plane is at infinity, so there is none.
std::array<vec4, 5> frustumPlanes(const mat4& m)
{
    auto row = [&](int i) { return vec4(m[0][i], m[1][i], m[2][i], m[3][i]); };
    std::array<vec4, 5> planes = {row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1), row(3) - row(2)};
    for (vec4& p : planes) {
        p /= glm::length(vec3(p));
    }
    return planes;
}

} // namespace

struct Renderer::Impl {
    Device& device;
    ShaderLibrary shaders;
    RenderSettings settings;
    RenderStats stats;
    Pipelines pipelines;

    SlotMap<GpuModel, ModelTag> models;
    std::unique_ptr<ClusterStreamer> streamer; // created with the first streamed model
    // Ray tracing (RayTracing.h): this frame's TLAS, when something traces it. Null without ray queries.
    std::unique_ptr<RtScene> rtScene;
    bool rtThisFrame = false; // the TLAS is built this frame
    // DDGI (ddgi.slang): the probe grid and its atlases, last frame's and this frame's, swapped each frame.
    struct Ddgi {
        std::array<TextureHandle, 2> irradiance;
        std::array<TextureHandle, 2> depth;
        BufferHandle offsets; // vec4 per probe: relocation's offset from the grid position
        u32 index = 0;      // this frame writes [index] and reads [1 - index]
        bool valid = false; // [1 - index] holds a converged-ish grid for this volume
        vec3 origin{0.0f};
        vec3 spacing{1.0f};
        uvec3 counts{0};
        u32 tilesPerRow = 0;
        vec3 boundsMin{0.0f}; // the scene bounds the grid was fitted to
        vec3 boundsMax{0.0f};
    } ddgi;
    void fitDdgiVolume(vec3 lo, vec3 hi);
    f32 builtShadowBiasConstant = 0.0f; // shadow pipelines bake the depth bias in
    f32 builtShadowBiasSlope = 0.0f;

    SamplerHandle linearSampler;
    SamplerHandle clampSampler;
    SamplerHandle pointClampSampler;
    SamplerHandle shadowSampler;
    SamplerHandle minSampler; // min reduction: Hi-Z pyramid

    TextureHandle whiteTexture;
    TextureHandle flatNormalTexture;
    TextureHandle blackTexture;

    // Screen-sized targets and the shadow atlas are transient: the render graph creates them each frame.
    RenderGraph graph;

    // Image-based lighting.
    TextureHandle environment; // radiance cube the sky and the filters read
    TextureHandle irradiance;
    TextureHandle prefiltered;
    TextureHandle brdfLut;
    TextureHandle equirect; // source HDR image, if any
    bool environmentDirty = true;
    bool brdfLutDirty = true;
    vec3 bakedSunDirection{0.0f};

    // State carried from frame to frame.
    std::array<TextureHandle, 2> history; // TAA: last frame's output and this frame's, swapped each frame
    u32 historyIndex = 0;
    // Screen-space GI's temporal accumulation (half resolution), swapped each frame like TAA's.
    std::array<TextureHandle, 2> giHistory;
    bool giHistoryValid = false;
    u32 historyWidth = 0;
    u32 historyHeight = 0;
    bool historyValid = false;
    TextureHandle exposure; // 1x1: the adapted auto exposure
    bool exposureReset = true;
    mat4 prevViewProj{1.0f};
    bool hasPrevViewProj = false;
    u64 frameCounter = 0;
    std::unordered_map<u64, mat4> prevTransforms; // RenderInstance::id -> last frame's transform
    std::unordered_map<u64, mat4> currentTransforms;
    std::vector<TransparentDraw> transparentDraws;   // every blended draw (buildDrawList)
    std::vector<TransparentDraw> transparentVisible; // in the camera frustum, back to front
    std::array<std::vector<TransparentDraw>, gpu::kMaxCascades> transparentShadows; // per cascade

    // Per frame-in-flight CPU-written buffers.
    std::array<BufferHandle, kFramesInFlight> frameBuffers;
    std::array<BufferHandle, kFramesInFlight> lightBuffers;
    std::array<BufferHandle, kFramesInFlight> drawBuffers; // gpu::Draw array
    std::array<u32, kFramesInFlight> drawCapacity{};
    // Skinning, per frame slot: joint matrices (CPU written), skinned vertices and last frame's
    // positions (GPU written by the skinning pass, read by every geometry pass).
    std::array<BufferHandle, kFramesInFlight> jointBuffers;
    std::array<u64, kFramesInFlight> jointCapacity{};
    std::array<BufferHandle, kFramesInFlight> skinnedVertexBuffers;
    std::array<BufferHandle, kFramesInFlight> skinnedPrevBuffers;
    std::array<u64, kFramesInFlight> skinnedCapacity{}; // vertices
    std::vector<SkinJob> skinJobs;  // this frame's
    std::vector<mat4> jointPalette; // this frame's joint matrices, current and previous, per job group
    u32 skinnedVertexCount = 0;
    // Last frame's poses (RenderScene::poses) by instance id, for skinned motion vectors.
    std::vector<mat4> prevPoses;
    std::unordered_map<u64, u32> prevPoseOffsets;
    std::unordered_map<u64, u32> currentPoseOffsets;
    std::array<BufferHandle, kFramesInFlight> viewBuffers; // gpu::CullView: camera, then each cascade
    // Culling stats copied back to the CPU; read when the frame slot comes around again.
    std::array<BufferHandle, kFramesInFlight> statsReadback;
    std::array<bool, kFramesInFlight> statsWritten{};
    // Per draw: visible at the end of last frame (two-pass occlusion culling). Draw indices aren't
    // stable when the scene changes; that only costs a frame of extra late-pass draws.
    BufferHandle visibility;
    u32 visibilityCapacity = 0;
    // Software rasterizer: its list (persistent, emptied after each use) and one u64 per pixel
    // (persistent, all zero between passes: the merge pass clears what it reads).
    BufferHandle swList;
    u32 swListCapacity = 0;
    BufferHandle swArgs; // the raster's dispatch, written by the task shaders, reset after use
    BufferHandle swPixels;
    u32 swPixelsWidth = 0;
    u32 swPixelsHeight = 0;

    std::filesystem::path capturePath;
    BufferHandle captureBuffer;
    bool capturePending = false; // a copy was recorded and the file not yet written
    u32 captureWidth = 0;
    u32 captureHeight = 0;

    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point lastShaderPoll = startTime;
    std::chrono::steady_clock::time_point lastRender = startTime;

    Impl(Device& d, std::filesystem::path binaryDir, std::filesystem::path sourceDir)
        : device(d)
        , shaders(std::move(binaryDir), std::move(sourceDir))
        , graph(&d)
    {
    }

    void init();
    void shutdown();
    bool createPipelines();
    void destroyPipelines(Pipelines& p);
    void addEnvironmentPasses(const vec3& sunDirection, RGTexture env, RGTexture irr, RGTexture pre, RGTexture lut);
    void promoteUploads();
    void ensureHistory(u32 width, u32 height);
    BufferHandle drawBuffer(u32 count);
    BufferHandle visibilityBuffer(u32 count);
    bool softwareRasterSupported() const;
    BufferHandle softwareRasterList(u32 capacity);
    BufferHandle softwareRasterPixels(u32 width, u32 height);
    TextureHandle createSolidTexture(u32 rgba, const char* name);
    void writeCapture();

    // Per-frame scratch memory, thrown away next frame.
    FrameAllocator frameMemory{4 * 1024 * 1024};
    DrawListInfo buildDrawList(const RenderScene& scene);
};

TextureHandle Renderer::Impl::createSolidTexture(u32 rgba, const char* name)
{
    const TextureHandle texture = device.createTexture({.width = 1,
                                                        .height = 1,
                                                        .format = Format::RGBA8Unorm,
                                                        .usage = TextureUsage::Sampled | TextureUsage::TransferDst,
                                                        .debugName = name});
    device.uploadTexture(texture, &rgba, sizeof(rgba));
    return texture;
}

void Renderer::Impl::init()
{
    linearSampler = device.createSampler({.filter = Filter::Linear, .address = AddressMode::Repeat, .maxAnisotropy = 16.0f});
    clampSampler = device.createSampler({.filter = Filter::Linear, .address = AddressMode::ClampToEdge});
    pointClampSampler = device.createSampler({.filter = Filter::Nearest, .address = AddressMode::ClampToEdge});
    shadowSampler = device.createSampler(
        {.filter = Filter::Linear, .address = AddressMode::ClampToEdge, .compare = true, .compareOp = CompareOp::LessEqual});
    minSampler = device.createSampler(
        {.filter = Filter::Linear, .address = AddressMode::ClampToEdge, .reduction = SamplerReduction::Min});

    whiteTexture = createSolidTexture(0xffffffffu, "White");
    blackTexture = createSolidTexture(0xff000000u, "Black");
    flatNormalTexture = createSolidTexture(0xffff8080u, "Flat normal"); // (0.5, 0.5, 1.0)

    const TextureUsage cubeUsage = TextureUsage::Sampled | TextureUsage::Storage;
    environment = device.createTexture({.width = kEnvironmentSize,
                                        .height = kEnvironmentSize,
                                        .mipLevels = mipCount(kEnvironmentSize, kEnvironmentSize),
                                        .type = TextureType::TextureCube,
                                        .format = Format::RGBA16Float,
                                        .usage = cubeUsage,
                                        .debugName = "Environment"});
    irradiance = device.createTexture({.width = kIrradianceSize,
                                       .height = kIrradianceSize,
                                       .type = TextureType::TextureCube,
                                       .format = Format::RGBA16Float,
                                       .usage = cubeUsage,
                                       .debugName = "Irradiance"});
    prefiltered = device.createTexture({.width = kPrefilterSize,
                                        .height = kPrefilterSize,
                                        .mipLevels = kPrefilterMips,
                                        .type = TextureType::TextureCube,
                                        .format = Format::RGBA16Float,
                                        .usage = cubeUsage,
                                        .debugName = "Prefiltered specular"});
    brdfLut = device.createTexture({.width = kBrdfLutSize,
                                    .height = kBrdfLutSize,
                                    .format = Format::RGBA16Float,
                                    .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                    .debugName = "BRDF LUT"});
    exposure = device.createTexture({.format = Format::R32Float,
                                     .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                     .debugName = "Exposure"});

    for (BufferHandle& buffer : frameBuffers) {
        buffer = device.createBuffer(
            {.size = sizeof(gpu::FrameData), .usage = BufferUsage::Storage, .memory = MemoryType::Upload, .debugName = "Frame data"});
    }
    for (BufferHandle& buffer : lightBuffers) {
        buffer = device.createBuffer({.size = kMaxLights * sizeof(gpu::Light),
                                      .usage = BufferUsage::Storage,
                                      .memory = MemoryType::Upload,
                                      .debugName = "Lights"});
    }
    for (BufferHandle& buffer : viewBuffers) {
        buffer = device.createBuffer({.size = (1 + gpu::kMaxCascades) * sizeof(gpu::CullView),
                                      .usage = BufferUsage::Storage,
                                      .memory = MemoryType::Upload,
                                      .debugName = "Cull views"});
    }
    for (BufferHandle& buffer : statsReadback) {
        buffer = device.createBuffer({.size = sizeof(gpu::CullStats),
                                      .usage = BufferUsage::TransferDst,
                                      .memory = MemoryType::Readback,
                                      .debugName = "Cull stats readback"});
    }

    createPipelines();
}

void Renderer::Impl::shutdown()
{
    device.waitIdle();
    if (capturePending) {
        writeCapture();
    }
    models.forEach([&](GpuModel& model) { destroyModelResources(device, model); });
    streamer.reset();
    rtScene.reset();
    for (TextureHandle texture : {ddgi.irradiance[0], ddgi.irradiance[1], ddgi.depth[0], ddgi.depth[1]}) {
        device.destroyTexture(texture);
    }
    device.destroyBuffer(ddgi.offsets);
    destroyPipelines(pipelines);
    for (auto* buffers : {&frameBuffers, &lightBuffers, &drawBuffers, &viewBuffers, &statsReadback, &jointBuffers,
                          &skinnedVertexBuffers, &skinnedPrevBuffers}) {
        for (BufferHandle buffer : *buffers) {
            device.destroyBuffer(buffer);
        }
    }
    device.destroyBuffer(visibility);
    device.destroyBuffer(swList);
    device.destroyBuffer(swArgs);
    device.destroyBuffer(swPixels);
    for (TextureHandle texture : {whiteTexture, blackTexture, flatNormalTexture, environment, irradiance, prefiltered,
                                  brdfLut, equirect, exposure, history[0], history[1], giHistory[0], giHistory[1]}) {
        device.destroyTexture(texture);
    }
    device.destroyBuffer(captureBuffer);
}

void Renderer::Impl::ensureHistory(u32 width, u32 height)
{
    if (width == historyWidth && height == historyHeight && history[0].isValid()) {
        return;
    }
    for (TextureHandle& texture : history) {
        device.destroyTexture(texture);
        texture = device.createTexture({.width = width,
                                        .height = height,
                                        .format = kHdrFormat,
                                        .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                        .debugName = "TAA history"});
    }
    for (TextureHandle& texture : giHistory) {
        device.destroyTexture(texture);
        texture = device.createTexture({.width = (width + 1) / 2,
                                        .height = (height + 1) / 2,
                                        .format = kHdrFormat,
                                        .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                        .debugName = "SSGI history"});
    }
    giHistoryValid = false;
    historyWidth = width;
    historyHeight = height;
    historyValid = false;
}

// Fits the DDGI grid around the scene bounds [lo, hi]: cubic cells, at most ddgiMaxProbes probes, a
// margin around the bounds. It's only refitted when the scene leaves the grid or shrinks well
// inside it, so a moving object doesn't throw the probes away every frame. A refit starts over.
void Renderer::Impl::fitDdgiVolume(vec3 lo, vec3 hi)
{
    const u32 maxProbes = std::max(settings.ddgiMaxProbes, 8u);
    auto largest = [](vec3 v) { return std::max({v.x, v.y, v.z}); };
    const bool inside = glm::all(glm::greaterThanEqual(lo, ddgi.boundsMin)) && glm::all(glm::lessThanEqual(hi, ddgi.boundsMax));
    const bool shrunk = largest(hi - lo) * 1.5f < largest(ddgi.boundsMax - ddgi.boundsMin);
    const bool fits = ddgi.counts.x * ddgi.counts.y * ddgi.counts.z <= maxProbes;
    if (ddgi.counts.x > 0 && inside && !shrunk && fits) {
        return;
    }
    const vec3 margin(0.05f * largest(hi - lo) + 0.25f);
    lo -= margin;
    hi += margin;
    const vec3 extent = glm::max(hi - lo, vec3(0.01f));
    f32 spacing = std::max(std::cbrt(extent.x * extent.y * extent.z / static_cast<f32>(maxProbes)), 0.05f);
    uvec3 counts;
    for (;;) {
        counts = glm::max(uvec3(glm::ceil(extent / spacing)) + 1u, uvec3(2));
        if (counts.x * counts.y * counts.z <= maxProbes) {
            break;
        }
        spacing *= 1.05f;
    }
    if (counts != ddgi.counts) {
        const u32 probes = counts.x * counts.y * counts.z;
        device.destroyBuffer(ddgi.offsets);
        ddgi.offsets = device.createBuffer({.size = u64(probes) * sizeof(vec4),
                                            .usage = BufferUsage::Storage | BufferUsage::TransferDst,
                                            .debugName = "DDGI probe offsets"});
        ddgi.tilesPerRow = static_cast<u32>(std::ceil(std::sqrt(static_cast<f32>(probes))));
        const u32 rows = (probes + ddgi.tilesPerRow - 1) / ddgi.tilesPerRow;
        for (u32 i = 0; i < 2; ++i) {
            device.destroyTexture(ddgi.irradiance[i]);
            device.destroyTexture(ddgi.depth[i]);
            ddgi.irradiance[i] = device.createTexture({.width = ddgi.tilesPerRow * (gpu::kDdgiIrradianceTexels + 2),
                                                       .height = rows * (gpu::kDdgiIrradianceTexels + 2),
                                                       .format = Format::RGBA16Float,
                                                       .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                                       .debugName = "DDGI irradiance"});
            ddgi.depth[i] = device.createTexture({.width = ddgi.tilesPerRow * (gpu::kDdgiDepthTexels + 2),
                                                  .height = rows * (gpu::kDdgiDepthTexels + 2),
                                                  .format = Format::RG16Float,
                                                  .usage = TextureUsage::Sampled | TextureUsage::Storage,
                                                  .debugName = "DDGI depth moments"});
        }
    }
    ddgi.counts = counts;
    ddgi.spacing = vec3(spacing);
    ddgi.origin = (lo + hi) * 0.5f - vec3(counts - 1u) * spacing * 0.5f; // centered on the bounds
    ddgi.boundsMin = lo;
    ddgi.boundsMax = hi;
    ddgi.valid = false;
}

// This frame slot's Draw buffer, grown (by half again) when there are more draws than fit.
BufferHandle Renderer::Impl::drawBuffer(u32 count)
{
    const u32 slot = device.frameIndex();
    if (count > drawCapacity[slot] || !drawBuffers[slot].isValid()) {
        device.destroyBuffer(drawBuffers[slot]);
        drawCapacity[slot] = std::max(count + count / 2, 256u);
        drawBuffers[slot] = device.createBuffer({.size = drawCapacity[slot] * sizeof(gpu::Draw),
                                                 .usage = BufferUsage::Storage,
                                                 .memory = MemoryType::Upload,
                                                 .debugName = "Draws"});
    }
    return drawBuffers[slot];
}

// The visibility history, at least `count` entries. A new one starts all zero ("nothing was
// visible"): the early pass draws nothing and the late pass catches everything, for one frame.
BufferHandle Renderer::Impl::visibilityBuffer(u32 count)
{
    if (count > visibilityCapacity || !visibility.isValid()) {
        device.destroyBuffer(visibility);
        visibilityCapacity = std::max(count + count / 2, 256u);
        const std::vector<u32> zeros(visibilityCapacity, 0u);
        visibility = device.createBuffer(
            {.size = visibilityCapacity * sizeof(u32), .usage = BufferUsage::Storage, .debugName = "Draw visibility"},
            zeros.data());
    }
    return visibility;
}

bool Renderer::Impl::softwareRasterSupported() const
{
    const Device::Features& f = device.features();
    return f.meshShaders && f.bufferInt64Atomics && f.fragmentStores;
}

// Room for `capacity` cluster slots; a new list starts empty (all zero).
BufferHandle Renderer::Impl::softwareRasterList(u32 capacity)
{
    if (capacity > swListCapacity || !swList.isValid()) {
        device.destroyBuffer(swList);
        swListCapacity = std::max(capacity + capacity / 2, 256u);
        const std::vector<u8> zeros(gpu::kSwListHeader + u64(swListCapacity) * sizeof(u32), 0);
        swList = device.createBuffer({.size = zeros.size(), .usage = BufferUsage::Storage, .debugName = "Software raster list"},
                                     zeros.data());
    }
    if (!swArgs.isValid()) {
        const std::array<u32, 4> args = {0, 1, 1, 0}; // no workgroups
        swArgs = device.createBuffer({.size = sizeof(args),
                                      .usage = BufferUsage::Storage | BufferUsage::Indirect,
                                      .debugName = "Software raster dispatch"},
                                     args.data());
    }
    return swList;
}

BufferHandle Renderer::Impl::softwareRasterPixels(u32 width, u32 height)
{
    if (width != swPixelsWidth || height != swPixelsHeight || !swPixels.isValid()) {
        device.destroyBuffer(swPixels);
        const std::vector<u8> zeros(u64(width) * height * sizeof(u64), 0);
        swPixels = device.createBuffer({.size = zeros.size(), .usage = BufferUsage::Storage, .debugName = "Software raster pixels"},
                                       zeros.data());
        swPixelsWidth = width;
        swPixelsHeight = height;
    }
    return swPixels;
}

bool Renderer::Impl::createPipelines()
{
    EMBER_PROFILE_FUNCTION();
    const std::vector<u32>& mesh = shaders.get("mesh");
    const std::vector<u32>& sky = shaders.get("sky");
    const std::vector<u32>& tonemap = shaders.get("tonemap");
    const std::vector<u32>& ibl = shaders.get("ibl");
    const std::vector<u32>& lighting = shaders.get("lighting");
    const std::vector<u32>& ssao = shaders.get("ssao");
    const std::vector<u32>& taa = shaders.get("taa");
    const std::vector<u32>& bloom = shaders.get("bloom");
    const std::vector<u32>& exposureShader = shaders.get("exposure");
    const std::vector<u32>& cull = shaders.get("cull");
    const std::vector<u32>& hiz = shaders.get("hiz");
    const std::vector<u32>& resolve = shaders.get("material_resolve");
    const std::vector<u32>& skinning = shaders.get("skinning");
    const std::vector<u32>& ssgi = shaders.get("ssgi");
    for (const std::vector<u32>* code : {&mesh, &sky, &tonemap, &ibl, &lighting, &ssao, &taa, &bloom, &exposureShader,
                                         &cull, &hiz, &resolve, &skinning, &ssgi}) {
        if (code->empty()) {
            return false;
        }
    }
    const bool meshShading = device.features().meshShaders;
    const std::vector<u32> noCode;
    // Each task/mesh entry point has a module of its own (see shaders/core/Meshlet.slang for why).
    const std::vector<u32>& meshletTask = meshShading ? shaders.get("meshlet_task") : noCode;
    const std::vector<u32>& meshletMain = meshShading ? shaders.get("meshlet") : noCode;
    const std::vector<u32>& meshletDepth = meshShading ? shaders.get("meshlet_depth") : noCode;
    const std::vector<u32>& meshletVis = meshShading ? shaders.get("meshlet_vis") : noCode;
    if (meshShading && (meshletTask.empty() || meshletMain.empty() || meshletDepth.empty() || meshletVis.empty())) {
        return false;
    }
    const bool softwareRaster = softwareRasterSupported();
    const std::vector<u32>& swRaster = softwareRaster ? shaders.get("sw_raster") : noCode;
    if (softwareRaster && swRaster.empty()) {
        return false;
    }
    const bool rayQuery = device.features().rayQuery;
    const std::vector<u32>& rayTraced = rayQuery ? shaders.get("raytraced") : noCode;
    const std::vector<u32>& ddgiShader = rayQuery ? shaders.get("ddgi") : noCode;
    if (rayQuery && (rayTraced.empty() || ddgiShader.empty())) {
        return false;
    }

    // The same draw pipelines twice: vertex shaders (fed by indirect draws) and task + mesh shaders.
    // Fragment shaders are shared.
    Pipelines p;
    auto buildDrawPipelines = [&](DrawPipelines& out, bool meshShaders, const char* suffix) {
        auto geometry = [&](GraphicsPipelineDesc& desc, const char* vertexEntry, const char* meshEntry) {
            if (meshShaders) {
                desc.task = {meshletTask, "tsMain"};
                desc.mesh = {meshEntry == std::string_view("msMain") ? meshletMain : meshletDepth, meshEntry};
            } else {
                desc.vertex = {mesh, vertexEntry};
            }
        };
        std::string name;
        auto named = [&](GraphicsPipelineDesc& desc, const char* base) {
            name = std::string(base) + suffix;
            desc.debugName = name.c_str();
        };
        {
            // Main pass: depth is already in the buffer (prepass), so test GreaterEqual and don't write.
            // Each pixel is shaded once, by the surface that won the prepass.
            GraphicsPipelineDesc desc;
            geometry(desc, "vsMain", "msMain");
            desc.fragment = {mesh, "psMain"};
            desc.colorFormats[0] = kHdrFormat;
            desc.colorFormats[1] = kVelocityFormat;
            desc.colorCount = 2;
            desc.depthFormat = kDepthFormat;
            desc.depthTest = true;
            desc.depthWrite = false;
            desc.depthCompare = CompareOp::GreaterEqual;
            desc.cull = CullMode::Back;
            named(desc, "Mesh");
            out.main[gpu::kBinOpaque] = device.createGraphicsPipeline(desc);
            desc.cull = CullMode::None;
            named(desc, "Mesh (double-sided)");
            out.main[gpu::kBinDoubleSided] = device.createGraphicsPipeline(desc);
            named(desc, "Mesh (alpha mask)");
            out.main[gpu::kBinMasked] = device.createGraphicsPipeline(desc); // psMain discards by itself
        }
        {
            GraphicsPipelineDesc desc;
            geometry(desc, "vsDepth", "msDepth");
            desc.depthFormat = kDepthFormat;
            desc.depthTest = true;
            desc.depthWrite = true;
            desc.depthCompare = CompareOp::Greater; // reverse-Z
            desc.cull = CullMode::Back;
            named(desc, "Depth prepass");
            out.depth[gpu::kBinOpaque] = device.createGraphicsPipeline(desc);
            desc.cull = CullMode::None;
            named(desc, "Depth prepass (double-sided)");
            out.depth[gpu::kBinDoubleSided] = device.createGraphicsPipeline(desc);
            desc.fragment = {mesh, "psDepthMasked"};
            named(desc, "Depth prepass (alpha mask)");
            out.depth[gpu::kBinMasked] = device.createGraphicsPipeline(desc);
        }
        {
            GraphicsPipelineDesc desc;
            geometry(desc, "vsDepth", "msDepth");
            desc.depthFormat = kShadowFormat;
            desc.depthTest = true;
            desc.depthWrite = true;
            desc.depthCompare = CompareOp::LessEqual; // shadow maps use standard depth: 0 near, 1 far
            desc.depthClamp = true;                   // casters behind the near plane still cast
            desc.cull = CullMode::None;               // thin and open meshes cast from both sides
            desc.depthBiasConstant = settings.shadowBiasConstant;
            desc.depthBiasSlope = settings.shadowBiasSlope;
            named(desc, "Shadow");
            out.shadow[0] = device.createGraphicsPipeline(desc);
            desc.fragment = {mesh, "psDepthMasked"};
            named(desc, "Shadow (alpha mask)");
            out.shadow[1] = device.createGraphicsPipeline(desc);
            if (!meshShaders) {
                desc.fragment = {mesh, "psShadowBlend"};
                named(desc, "Shadow (alpha blend)");
                p.shadowTransparent = device.createGraphicsPipeline(desc);
            }
        }
        if (meshShaders) {
            // Visibility pass: depth + the triangle id. Replaces the depth prepass and the main pass.
            GraphicsPipelineDesc desc;
            desc.task = {meshletTask, "tsMain"};
            desc.mesh = {meshletVis, "msVisibility"};
            desc.fragment = {meshletVis, "psVisibility"};
            desc.colorFormats[0] = kVisibilityFormat;
            desc.colorCount = 1;
            desc.depthFormat = kDepthFormat;
            desc.depthTest = true;
            desc.depthWrite = true;
            desc.depthCompare = CompareOp::Greater; // reverse-Z
            desc.cull = CullMode::Back;
            named(desc, "Visibility");
            out.visibility[gpu::kBinOpaque] = device.createGraphicsPipeline(desc);
            desc.cull = CullMode::None;
            named(desc, "Visibility (double-sided)");
            out.visibility[gpu::kBinDoubleSided] = device.createGraphicsPipeline(desc);
            desc.fragment = {meshletVis, "psVisibilityMasked"};
            named(desc, "Visibility (alpha mask)");
            out.visibility[gpu::kBinMasked] = device.createGraphicsPipeline(desc);
        }
    };
    buildDrawPipelines(p.vertex, false, "");
    if (meshShading) {
        buildDrawPipelines(p.mesh, true, " [mesh shaders]");
    }
    {
        // Transparent pass: over the shaded image, tested against the opaque depth but not writing it.
        GraphicsPipelineDesc desc;
        desc.vertex = {mesh, "vsMain"};
        desc.fragment = {mesh, "psTransparent"};
        desc.colorFormats[0] = kHdrFormat;
        desc.colorFormats[1] = kVelocityFormat;
        desc.colorCount = 2;
        desc.depthFormat = kDepthFormat;
        desc.depthTest = true;
        desc.depthWrite = false;
        desc.depthCompare = CompareOp::GreaterEqual; // reverse-Z
        desc.blend = BlendMode::Alpha;
        desc.cull = CullMode::Back;
        desc.debugName = "Transparent";
        p.transparent[0] = device.createGraphicsPipeline(desc);
        desc.cull = CullMode::Front;
        desc.debugName = "Transparent (back faces)";
        p.transparent[1] = device.createGraphicsPipeline(desc);
    }
    p.cullClear = device.createComputePipeline({{cull, "csClearLists"}, "Cull: clear lists"});
    p.cull = device.createComputePipeline({{cull, "csCull"}, "Cull"});
    p.hiz = device.createComputePipeline({{hiz, "csReduce"}, "Hi-Z reduce"});
    {
        GraphicsPipelineDesc desc;
        desc.vertex = {sky, "vsMain"};
        desc.fragment = {sky, "psMain"};
        desc.colorFormats[0] = kHdrFormat;
        desc.colorFormats[1] = kVelocityFormat;
        desc.colorCount = 2;
        desc.depthFormat = kDepthFormat;
        desc.depthTest = true;
        desc.depthWrite = false;
        desc.depthCompare = CompareOp::GreaterEqual; // the triangle sits at depth 0: only empty pixels pass
        desc.cull = CullMode::None;
        desc.debugName = "Sky";
        p.sky = device.createGraphicsPipeline(desc);
    }
    {
        GraphicsPipelineDesc desc;
        desc.vertex = {tonemap, "vsMain"};
        desc.fragment = {tonemap, "psMain"};
        desc.colorFormats[0] = device.backbufferFormat();
        desc.colorCount = 1;
        desc.cull = CullMode::None;
        desc.debugName = "Tonemap";
        p.tonemap = device.createGraphicsPipeline(desc);
    }
    p.iblProceduralSky = device.createComputePipeline({{ibl, "csProceduralSky"}, "IBL procedural sky"});
    p.iblEquirect = device.createComputePipeline({{ibl, "csEquirectToCube"}, "IBL equirect to cube"});
    p.iblIrradiance = device.createComputePipeline({{ibl, "csIrradiance"}, "IBL irradiance"});
    p.iblPrefilter = device.createComputePipeline({{ibl, "csPrefilter"}, "IBL prefilter"});
    p.iblBrdfLut = device.createComputePipeline({{ibl, "csBrdfLut"}, "IBL BRDF LUT"});
    p.iblDownsample = device.createComputePipeline({{ibl, "csDownsampleCube"}, "IBL downsample cube"});
    p.cullLights = device.createComputePipeline({{lighting, "csCullLights"}, "Light culling"});
    p.viewDepth = device.createComputePipeline({{ssao, "csViewDepth"}, "View depth"});
    p.ssao = device.createComputePipeline({{ssao, "csSsao"}, "SSAO"});
    p.ssaoBlur = device.createComputePipeline({{ssao, "csSsaoBlur"}, "SSAO blur"});
    p.ssgiTrace = device.createComputePipeline({{ssgi, "csTrace"}, "SSGI trace"});
    p.ssgiTemporal = device.createComputePipeline({{ssgi, "csTemporal"}, "SSGI temporal"});
    p.ssgiBlur = device.createComputePipeline({{ssgi, "csBlur"}, "SSGI blur"});
    p.taa = device.createComputePipeline({{taa, "csTaa"}, "TAA"});
    p.bloomDown = device.createComputePipeline({{bloom, "csDownsample"}, "Bloom downsample"});
    p.bloomUp = device.createComputePipeline({{bloom, "csUpsample"}, "Bloom upsample"});
    p.exposure = device.createComputePipeline({{exposureShader, "csExposure"}, "Auto exposure"});
    p.resolve = device.createComputePipeline({{resolve, "csResolve"}, "Material resolve"});
    p.skinning = device.createComputePipeline({{skinning, "csSkin"}, "Skinning"});
    if (softwareRaster) {
        p.swRaster = device.createComputePipeline({{swRaster, "csRaster"}, "Software raster"});
        p.swReset = device.createComputePipeline({{swRaster, "csReset"}, "Software raster: reset"});
        p.swClearTiles = device.createComputePipeline({{swRaster, "csClearTiles"}, "Software raster: clear tiles"});
        // Merge: software pixels into the visibility + depth buffers, depth tested against the hardware's.
        GraphicsPipelineDesc desc;
        desc.vertex = {swRaster, "vsMerge"};
        desc.fragment = {swRaster, "psMerge"};
        desc.colorFormats[0] = kVisibilityFormat;
        desc.colorCount = 1;
        desc.depthFormat = kDepthFormat;
        desc.depthTest = true;
        desc.depthWrite = true;
        desc.depthCompare = CompareOp::Greater; // reverse-Z
        desc.cull = CullMode::None;
        desc.debugName = "Software raster: merge";
        p.swMerge = device.createGraphicsPipeline(desc);
    }
    if (rayQuery) {
        p.rayTraced = device.createComputePipeline({{rayTraced, "csRayTraced"}, "Ray traced view"});
        p.ddgiTrace = device.createComputePipeline({{ddgiShader, "csTrace"}, "DDGI trace"});
        p.ddgiIrradiance = device.createComputePipeline({{ddgiShader, "csUpdateIrradiance"}, "DDGI irradiance"});
        p.ddgiDepth = device.createComputePipeline({{ddgiShader, "csUpdateDepth"}, "DDGI depth"});
        p.ddgiRelocate = device.createComputePipeline({{ddgiShader, "csRelocate"}, "DDGI relocation"});
    }

    const auto required = p.required();
    const auto meshPipelines = p.meshShading();
    const auto swPipelines = p.softwareRaster();
    const auto rtPipelines = p.rayTracing();
    auto valid = [](PipelineHandle* h) { return h->isValid(); };
    const bool ok = std::all_of(required.begin(), required.end(), valid) &&
                    (!meshShading || std::all_of(meshPipelines.begin(), meshPipelines.end(), valid)) &&
                    (!softwareRaster || std::all_of(swPipelines.begin(), swPipelines.end(), valid)) &&
                    (!rayQuery || std::all_of(rtPipelines.begin(), rtPipelines.end(), valid));
    if (!ok) {
        EMBER_LOG_ERROR("Some pipelines failed to build; keeping the previous ones");
        destroyPipelines(p);
        return false;
    }
    destroyPipelines(pipelines);
    pipelines = p;
    builtShadowBiasConstant = settings.shadowBiasConstant;
    builtShadowBiasSlope = settings.shadowBiasSlope;
    return true;
}

void Renderer::Impl::destroyPipelines(Pipelines& p)
{
    for (PipelineHandle* h : p.required()) {
        device.destroyPipeline(*h);
        *h = {};
    }
    for (PipelineHandle* h : p.meshShading()) {
        device.destroyPipeline(*h);
        *h = {};
    }
    for (PipelineHandle* h : p.softwareRaster()) {
        device.destroyPipeline(*h);
        *h = {};
    }
    for (PipelineHandle* h : p.rayTracing()) {
        device.destroyPipeline(*h);
        *h = {};
    }
}

// The image-based lighting bake, as render graph passes on the async compute queue. They overlap the
// shadow pass; the main pass (which reads the results) waits for them with a semaphore.
void Renderer::Impl::addEnvironmentPasses(const vec3& sunDirection, RGTexture env, RGTexture irr, RGTexture pre,
                                          RGTexture lut)
{
    Impl* r = this;
    const u32 clamp = device.bindlessIndex(clampSampler);

    if (brdfLutDirty) {
        graph.addPass("IBL: BRDF LUT", RGQueue::AsyncCompute, [&](RGBuilder& b) { b.write(lut); },
                      [r, lut](RGContext& ctx) {
                          ctx.cmd.bindPipeline(r->pipelines.iblBrdfLut);
                          gpu::IblPush push{};
                          push.target = ctx.storageIndex(lut);
                          push.size = kBrdfLutSize;
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(kBrdfLutSize), groups(kBrdfLutSize));
                      });
        brdfLutDirty = false;
    }

    // 1. Environment radiance, mip 0: either the procedural sky or the HDR image.
    const RGTexture source = equirect.isValid() ? graph.importTexture("Equirect HDR", equirect) : RGTexture{};
    const vec3 sun = glm::normalize(sunDirection);
    graph.addPass("IBL: environment", RGQueue::AsyncCompute,
                  [&](RGBuilder& b) {
                      if (source.isValid()) {
                          b.read(source);
                      }
                      b.write(env);
                  },
                  [r, env, source, clamp, sun](RGContext& ctx) {
                      gpu::IblPush push{};
                      push.target = ctx.storageIndex(env, 0);
                      push.sampler = clamp;
                      push.size = kEnvironmentSize;
                      push.sunDirection = sun;
                      if (source.isValid()) {
                          ctx.cmd.bindPipeline(r->pipelines.iblEquirect);
                          push.source = ctx.sampledIndex(source);
                      } else {
                          ctx.cmd.bindPipeline(r->pipelines.iblProceduralSky);
                      }
                      ctx.cmd.pushConstants(push);
                      ctx.cmd.dispatch(groups(kEnvironmentSize), groups(kEnvironmentSize), 6);
                  });

    // 2. Blurred mips, so the filters below can read pre-averaged light (fewer samples, no fireflies).
    graph.addPass("IBL: environment mips", RGQueue::AsyncCompute, [&](RGBuilder& b) { b.write(env); },
                  [r, env](RGContext& ctx) {
                      ctx.cmd.bindPipeline(r->pipelines.iblDownsample);
                      const u32 mips = mipCount(kEnvironmentSize, kEnvironmentSize);
                      for (u32 mip = 1; mip < mips; ++mip) {
                          ctx.cmd.barrier(ctx.texture(env), ResourceState::ShaderReadWrite); // mip-1 written
                          gpu::IblPush push{};
                          push.source = ctx.storageIndex(env, mip - 1);
                          push.target = ctx.storageIndex(env, mip);
                          push.size = std::max(1u, kEnvironmentSize >> mip);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(push.size), groups(push.size), 6);
                      }
                  });

    // 3. Diffuse irradiance and specular prefilter.
    graph.addPass("IBL: irradiance", RGQueue::AsyncCompute,
                  [&](RGBuilder& b) {
                      b.read(env);
                      b.write(irr);
                  },
                  [r, env, irr, clamp](RGContext& ctx) {
                      ctx.cmd.bindPipeline(r->pipelines.iblIrradiance);
                      gpu::IblPush push{};
                      push.source = ctx.sampledIndex(env);
                      push.sampler = clamp;
                      push.sourceSize = static_cast<f32>(kEnvironmentSize);
                      push.target = ctx.storageIndex(irr, 0);
                      push.size = kIrradianceSize;
                      ctx.cmd.pushConstants(push);
                      ctx.cmd.dispatch(groups(kIrradianceSize), groups(kIrradianceSize), 6);
                  });
    graph.addPass("IBL: prefilter", RGQueue::AsyncCompute,
                  [&](RGBuilder& b) {
                      b.read(env);
                      b.write(pre);
                  },
                  [r, env, pre, clamp](RGContext& ctx) {
                      ctx.cmd.bindPipeline(r->pipelines.iblPrefilter);
                      gpu::IblPush push{};
                      push.source = ctx.sampledIndex(env);
                      push.sampler = clamp;
                      push.sourceSize = static_cast<f32>(kEnvironmentSize);
                      for (u32 mip = 0; mip < kPrefilterMips; ++mip) {
                          push.target = ctx.storageIndex(pre, mip);
                          push.size = std::max(1u, kPrefilterSize >> mip);
                          push.roughness = static_cast<f32>(mip) / static_cast<f32>(kPrefilterMips - 1);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(push.size), groups(push.size), 6);
                      }
                  });

    bakedSunDirection = sunDirection;
    environmentDirty = false;
    ++stats.environmentBakes;
}

// Models whose transfer-queue upload finished become drawable. The frame's graphics work waits on
// the upload's semaphore (already signaled, so it costs nothing) so its writes are visible.
void Renderer::Impl::promoteUploads()
{
    models.forEach([&](GpuModel& model) {
        if (!model.resident && device.isComplete(model.upload)) {
            device.addFrameWait(model.upload);
            model.resident = true;
        }
    });
}

// Every primitive of every instance becomes one gpu::Draw. No culling here: the GPU does it.
DrawListInfo Renderer::Impl::buildDrawList(const RenderScene& scene)
{
    EMBER_PROFILE_FUNCTION();
    auto blended = [](const GpuModel& model, const GpuPrimitive& prim) {
        return !model.materialFlags.empty() && (model.materialFlags[prim.material] & gpu::kMaterialBlend) != 0;
    };
    // A model instance is skinned when its node has a skin and the scene instance brought a pose.
    auto skinnedNode = [](const GpuModel& model, const RenderInstance& instance, const asset::Instance& node) {
        return instance.pose != kNoPose && model.skinVertices.isValid() && node.skin >= 0 &&
               static_cast<usize>(node.skin) < model.skins.size();
    };
    u32 count = 0;
    u32 transparent = 0;
    u64 skinnedVertices = 0;
    // Streamed models only draw with task + mesh shaders (see GpuModel::streamed).
    const bool meshPath = settings.meshShaders && device.features().meshShaders;
    auto drawable = [&](const GpuModel* model) { return model && model->resident && (!model->streamed || meshPath); };
    for (const RenderInstance& instance : scene.instances) {
        if (const GpuModel* model = models.get(instance.model); drawable(model)) {
            for (const asset::Instance& node : model->instances) {
                const asset::Mesh& mesh = model->meshes[node.mesh];
                const bool skinned = skinnedNode(*model, instance, node);
                for (u32 p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p) {
                    (blended(*model, model->primitives[p]) ? transparent : count) += 1;
                    skinnedVertices += skinned ? model->primitives[p].vertexCount : 0;
                }
            }
        }
    }
    const BufferHandle buffer = drawBuffer(count + transparent);
    auto* draws = static_cast<gpu::Draw*>(device.mappedData(buffer));

    // Skinned vertex buffers for this frame slot, sized before any draw points into them.
    const u32 slot = device.frameIndex();
    skinJobs.clear();
    jointPalette.clear();
    skinnedVertexCount = static_cast<u32>(skinnedVertices);
    u64 skinnedBase = 0;
    u64 skinnedPrevBase = 0;
    if (skinnedVertices > 0) {
        if (skinnedVertices > skinnedCapacity[slot] || !skinnedVertexBuffers[slot].isValid()) {
            device.destroyBuffer(skinnedVertexBuffers[slot]);
            device.destroyBuffer(skinnedPrevBuffers[slot]);
            skinnedCapacity[slot] = std::max<u64>(skinnedVertices + skinnedVertices / 2, 4096);
            skinnedVertexBuffers[slot] = device.createBuffer(
                {.size = skinnedCapacity[slot] * sizeof(asset::Vertex), .usage = BufferUsage::Storage, .debugName = "Skinned vertices"});
            skinnedPrevBuffers[slot] = device.createBuffer(
                {.size = skinnedCapacity[slot] * sizeof(vec4), .usage = BufferUsage::Storage, .debugName = "Skinned previous positions"});
        }
        skinnedBase = device.deviceAddress(skinnedVertexBuffers[slot]);
        skinnedPrevBase = device.deviceAddress(skinnedPrevBuffers[slot]);
    }

    DrawListInfo info;
    currentTransforms.clear();
    currentPoseOffsets.clear();
    transparentDraws.clear();
    u32 i = 0;             // next binned draw
    u32 t = count;         // next blended draw
    u32 skinnedCursor = 0; // next skinned vertex
    const u64 pool = streamer ? streamer->poolAddress() : 0;
    const u64 residency = streamer ? streamer->residencyAddress() : 0;
    for (const RenderInstance& instance : scene.instances) {
        const GpuModel* model = models.get(instance.model);
        if (!drawable(model)) {
            continue;
        }
        // Last frame's transform of the same object (by id) gives the motion vectors.
        mat4 previous = instance.transform;
        if (instance.id != 0) {
            currentTransforms[instance.id] = instance.transform;
            if (const auto it = prevTransforms.find(instance.id); it != prevTransforms.end()) {
                previous = it->second;
            }
        }
        auto address = [&](BufferHandle b) { return b.isValid() ? device.deviceAddress(b) : 0; };
        // Streamed: vertices and triangle bytes come from the page pool (loadMeshlet in Common.slang).
        const u64 vertices = model->streamed ? pool : address(model->vertices);
        const u64 indices = address(model->indices);
        const u64 materials = device.deviceAddress(model->materials);
        const u64 meshlets = device.deviceAddress(model->meshlets);
        const u64 meshletVertices = address(model->meshletVertices);
        const u64 meshletTriangles = model->streamed ? pool : address(model->meshletTriangles);
        const u64 meshletLods = device.deviceAddress(model->meshletLods);
        const u64 skinWeights = model->skinVertices.isValid() ? device.deviceAddress(model->skinVertices) : 0;

        // Animated: node matrices (and joint matrices) from this frame's pose, and last frame's
        // pose of the same instance for the motion vectors.
        const u32 poseSize = model->rigNodes + static_cast<u32>(model->jointBounds.size());
        const bool posed = instance.pose != kNoPose && model->rigNodes > 0 &&
                           u64(instance.pose) + poseSize <= scene.poses.size();
        const mat4* pose = posed ? scene.poses.data() + instance.pose : nullptr;
        const mat4* prevPose = pose;
        if (posed && instance.id != 0) {
            currentPoseOffsets[instance.id] = instance.pose;
            if (const auto it = prevPoseOffsets.find(instance.id);
                it != prevPoseOffsets.end() && u64(it->second) + poseSize <= prevPoses.size()) {
                prevPose = prevPoses.data() + it->second;
            }
        }

        for (const asset::Instance& node : model->instances) {
            const bool skinned = posed && skinnedNode(*model, instance, node);
            // glTF: a skinned mesh ignores its node; the joints place its vertices in model space.
            mat4 nodeMatrix = skinned ? mat4(1.0f) : node.transform;
            mat4 prevNodeMatrix = nodeMatrix;
            if (posed && !skinned && node.node < model->rigNodes) {
                nodeMatrix = pose[node.node];
                prevNodeMatrix = prevPose[node.node];
            }
            const mat4 world = instance.transform * nodeMatrix;
            const mat4 prevWorld = previous * prevNodeMatrix;
            if (rtThisFrame && !skinned) {
                rtScene->add(model->rt, node.mesh, world, materials);
            }
            const f32 maxScale = std::sqrt(std::max({glm::dot(vec3(world[0]), vec3(world[0])),
                                                     glm::dot(vec3(world[1]), vec3(world[1])),
                                                     glm::dot(vec3(world[2]), vec3(world[2]))}));

            // Skinned: copy this frame's and last frame's joint matrices for the skinning pass, and
            // bound the posed mesh by its joints' spheres (asset::skinnedBounds, inlined).
            u32 jointOffset = 0;
            u32 prevJointOffset = 0;
            vec3 skinMin(std::numeric_limits<f32>::max());
            vec3 skinMax(std::numeric_limits<f32>::lowest());
            if (skinned) {
                const asset::Skin& skin = model->skins[static_cast<usize>(node.skin)];
                const mat4* joints = pose + model->rigNodes + skin.firstJoint;
                const mat4* prevJoints = prevPose + model->rigNodes + skin.firstJoint;
                jointOffset = static_cast<u32>(jointPalette.size());
                jointPalette.insert(jointPalette.end(), joints, joints + skin.jointCount);
                prevJointOffset = static_cast<u32>(jointPalette.size());
                jointPalette.insert(jointPalette.end(), prevJoints, prevJoints + skin.jointCount);
                for (u32 j = 0; j < skin.jointCount; ++j) {
                    const vec4 sphere = model->jointBounds[skin.firstJoint + j];
                    if (sphere.w < 0.0f) {
                        continue;
                    }
                    const mat4& m = joints[j];
                    const vec3 c = vec3(m * vec4(vec3(sphere), 1.0f));
                    const f32 s = std::sqrt(std::max({glm::dot(vec3(m[0]), vec3(m[0])), glm::dot(vec3(m[1]), vec3(m[1])),
                                                      glm::dot(vec3(m[2]), vec3(m[2]))}));
                    skinMin = glm::min(skinMin, c - vec3(sphere.w * s));
                    skinMax = glm::max(skinMax, c + vec3(sphere.w * s));
                }
            }
            const bool skinBoundsValid = skinned && skinMin.x <= skinMax.x;

            const asset::Mesh& mesh = model->meshes[node.mesh];
            for (u32 p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p) {
                const GpuPrimitive& prim = model->primitives[p];
                const vec3 boundsMin = skinBoundsValid ? skinMin : prim.boundsMin;
                const vec3 boundsMax = skinBoundsValid ? skinMax : prim.boundsMax;
                const vec3 center = (boundsMin + boundsMax) * 0.5f;
                const f32 radius = glm::length(boundsMax - boundsMin) * 0.5f * maxScale;
                const u32 flags = model->materialFlags.empty() ? 0u : model->materialFlags[prim.material];
                const bool isBlended = (flags & gpu::kMaterialBlend) != 0;

                const u32 drawIndex = isBlended ? t++ : i++;
                gpu::Draw& d = draws[drawIndex];
                d.model = world;
                d.prevModel = prevWorld;
                d.vertices = vertices;
                d.indices = indices;
                d.materials = materials;
                d.meshlets = meshlets + u64(prim.firstMeshlet) * sizeof(asset::Meshlet);
                d.meshletVertices = meshletVertices;
                d.meshletTriangles = meshletTriangles;
                d.meshletLods = meshletLods + u64(prim.firstMeshlet) * sizeof(asset::MeshletLod);
                d.sphere = vec4(vec3(world * vec4(center, 1.0f)), radius);
                d.materialIndex = prim.material;
                d.meshletCount = prim.meshletCount;
                d.firstIndex = prim.firstIndex;
                d.indexCount = prim.indexCount;
                d.firstVertex = prim.firstVertex;
                d.bin = (flags & gpu::kMaterialAlphaMask)     ? gpu::kBinMasked
                        : (flags & gpu::kMaterialDoubleSided) ? gpu::kBinDoubleSided
                                                              : gpu::kBinOpaque;
                d.maxScale = maxScale;
                d.lodMeshletCount = prim.lodMeshletCount;
                d.prevPositions = 0;
                d.groupResidency = 0;
                d.flags = 0;
                d.firstGroup = 0;
                if (model->streamed) {
                    d.firstGroup = model->firstGroup + prim.firstGroup;
                    d.groupResidency = residency + u64(d.firstGroup) * sizeof(u32);
                    d.flags = gpu::kDrawFlagStreamed;
                    d.meshletCount = prim.lodMeshletCount; // every level is a candidate, even without LOD
                }
                if (skinned) {
                    // Point the draw at this primitive's range of the skinned buffers, offset so that
                    // the absolute vertex indices (index + firstVertex, meshlet vertices) still work.
                    const u32 target = skinnedCursor;
                    skinnedCursor += prim.vertexCount;
                    skinJobs.push_back({vertices + u64(prim.firstVertex) * sizeof(asset::Vertex),
                                        skinWeights + u64(prim.firstVertex) * sizeof(asset::SkinVertex), jointOffset,
                                        prevJointOffset, target, prim.vertexCount});
                    d.vertices = skinnedBase + u64(target) * sizeof(asset::Vertex) - u64(prim.firstVertex) * sizeof(asset::Vertex);
                    d.prevPositions = skinnedPrevBase + u64(target) * sizeof(vec4) - u64(prim.firstVertex) * sizeof(vec4);
                    d.flags = gpu::kDrawFlagSkinned;
                    d.lodMeshletCount = prim.meshletCount; // level 0 only: the DAG is bind pose
                }
                if (isBlended) {
                    transparentDraws.push_back(
                        {drawIndex, prim.indexCount, d.sphere, (flags & gpu::kMaterialDoubleSided) != 0});
                    continue; // not binned: none of the GPU culling sizes count it
                }
                info.taskItems += (d.meshletCount + gpu::kTaskGroupSize - 1) / gpu::kTaskGroupSize;
                info.meshlets += d.meshletCount;
                info.lodTaskItems += (d.lodMeshletCount + gpu::kTaskGroupSize - 1) / gpu::kTaskGroupSize;
                info.lodMeshlets += d.lodMeshletCount;
            }
        }
    }
    std::swap(prevTransforms, currentTransforms);
    std::swap(prevPoseOffsets, currentPoseOffsets);
    prevPoses.assign(scene.poses.begin(), scene.poses.end());

    // This frame's joint matrices, where the skinning pass reads them.
    if (!jointPalette.empty()) {
        const u64 bytes = jointPalette.size() * sizeof(mat4);
        if (bytes > jointCapacity[slot] || !jointBuffers[slot].isValid()) {
            device.destroyBuffer(jointBuffers[slot]);
            jointCapacity[slot] = std::max<u64>(bytes + bytes / 2, 64 * sizeof(mat4));
            jointBuffers[slot] = device.createBuffer(
                {.size = jointCapacity[slot], .usage = BufferUsage::Storage, .memory = MemoryType::Upload, .debugName = "Joint matrices"});
        }
        std::memcpy(device.mappedData(jointBuffers[slot]), jointPalette.data(), bytes);
    }
    info.count = count;
    info.transparent = transparent;
    return info;
}

void Renderer::Impl::writeCapture()
{
    if (!capturePending) {
        return;
    }
    const auto* src = static_cast<const u8*>(device.mappedData(captureBuffer));
    std::vector<u8> rgba(static_cast<usize>(captureWidth) * captureHeight * 4);
    const Format format = device.backbufferFormat();
    const bool bgra = format == Format::BGRA8Srgb || format == Format::BGRA8Unorm;
    for (usize i = 0; i < rgba.size(); i += 4) {
        rgba[i + 0] = src[i + (bgra ? 2 : 0)];
        rgba[i + 1] = src[i + 1];
        rgba[i + 2] = src[i + (bgra ? 0 : 2)];
        rgba[i + 3] = 255;
    }
    if (asset::writePng(capturePath, captureWidth, captureHeight, rgba.data())) {
        EMBER_LOG_INFO("Saved screenshot {}", capturePath.string());
        // What the camera drew (read back from the GPU a frame slot ago), so captures can be compared.
        const RenderStats& s = stats;
        EMBER_LOG_INFO("Camera: {} draws ({} early, {} late), {} meshlets, {} triangles{}{}", s.draws, s.drawsEarly,
                       s.drawsLate, s.meshletsDrawn, s.triangles, s.clusterLod ? " (cluster LOD)" : "",
                       s.transparentDraws > 0 ? std::format(", {} of {} transparent drawn", s.transparentDrawn,
                                                            s.transparentDraws)
                                              : std::string());
        if (s.skinnedDraws > 0) {
            EMBER_LOG_INFO("Skinned: {} draws, {} vertices", s.skinnedDraws, s.skinnedVertices);
        }
        if (s.softwareRaster) {
            EMBER_LOG_INFO("Software raster: {} meshlets, {} triangles", s.swMeshlets, s.swTriangles);
        }
        if (s.rtInstances > 0) {
            EMBER_LOG_INFO("Ray tracing: {} instances, {} proxy triangles in the scene's models", s.rtInstances, s.rtTriangles);
        }
        if (s.ddgiProbes.x > 0) {
            EMBER_LOG_INFO("DDGI: {}x{}x{} probes, {:.2f} m apart", s.ddgiProbes.x, s.ddgiProbes.y, s.ddgiProbes.z, s.ddgiSpacing);
        }
        if (s.streamedModels > 0) {
            constexpr f64 kMiB = 1024.0 * 1024.0;
            EMBER_LOG_INFO("Streaming: {} models, {} of {} groups resident ({} loading), pool {:.1f} of {:.1f} MiB "
                           "(pages {:.1f} MiB), {:.1f} MiB loaded, {} evictions, {} requests",
                           s.streamedModels, s.residentGroups, s.streamedGroups, s.loadingGroups,
                           static_cast<f64>(s.streamingPoolUsed) / kMiB, static_cast<f64>(s.streamingPoolBytes) / kMiB,
                           static_cast<f64>(s.streamingPageBytes) / kMiB, static_cast<f64>(s.streamingLoadedBytes) / kMiB,
                           s.streamingEvictions, s.streamingRequests);
        }
    }
    capturePending = false;
    capturePath.clear();
}

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

std::unique_ptr<Renderer> Renderer::create(Device& device, const RendererDesc& desc)
{
    std::filesystem::path binaryDir = desc.shaderBinaryDir;
    std::filesystem::path sourceDir = desc.shaderSourceDir;
#if defined(EMBER_SHADER_BINARY_DIR)
    if (binaryDir.empty()) {
        binaryDir = EMBER_SHADER_BINARY_DIR;
    }
#endif
#if defined(EMBER_SHADER_SOURCE_DIR)
    if (sourceDir.empty()) {
        sourceDir = EMBER_SHADER_SOURCE_DIR;
    }
#endif
    auto impl = std::make_unique<Impl>(device, binaryDir, sourceDir);
    impl->init();
    if (!impl->pipelines.vertex.main[0].isValid()) {
        EMBER_LOG_ERROR("Renderer: failed to create pipelines");
        impl->shutdown();
        return nullptr;
    }
    return std::unique_ptr<Renderer>(new Renderer(std::move(impl)));
}

Renderer::Renderer(std::unique_ptr<Impl> impl)
    : m_impl(std::move(impl))
{
}

Renderer::~Renderer()
{
    m_impl->shutdown();
}

ModelHandle Renderer::uploadModel(const asset::Model& model)
{
    EMBER_PROFILE_FUNCTION();
    Impl& r = *m_impl;
    Device& device = r.device;
    if (model.vertices.empty() || model.indices.empty()) {
        EMBER_LOG_WARN("Model '{}' has no geometry", model.name);
        return {};
    }

    // Everything is copied on the transfer queue in one batch; this call doesn't wait for the GPU.
    std::vector<BufferUpload> bufferUploads;
    std::vector<TextureUpload> textureUploads;

    GpuModel gpuModel;

    // Meshlets and their LOD DAG: cooked models carry them; models built at runtime get them here.
    const asset::Model* meshletSource = &model;
    asset::Model built;
    if (model.meshlets.empty() || model.meshletLods.size() != model.meshlets.size()) {
        built.vertices = model.vertices;
        built.indices = model.indices;
        built.primitives = model.primitives;
        built.meshes = model.meshes;
        asset::buildMeshlets(built);
        meshletSource = &built;
    }

    // Cluster streaming: only the task + mesh shader path draws from the page pool. Skinned models
    // need their vertex buffer (the skinning pass reads it), and blended primitives are drawn by
    // vertex shaders, so those models keep the full upload. Turning mesh shaders off later hides
    // streamed models (the indirect path has no vertex buffer for them) until they are reloaded.
    const bool blendedMaterials = std::any_of(model.materials.begin(), model.materials.end(),
                                              [](const asset::Material& m) { return m.alphaMode == asset::AlphaMode::Blend; });
    const bool hasPages = !meshletSource->lodGroups.empty() &&
                          (!meshletSource->pageData.empty() || !meshletSource->pageFile.empty());
    gpuModel.streamed = r.settings.clusterStreaming && r.settings.meshShaders && device.features().meshShaders &&
                        !model.rig.skinned() && !blendedMaterials && hasPages;
    if (gpuModel.streamed) {
        if (!r.streamer) {
            const u64 poolBytes = static_cast<u64>(std::max(r.settings.streamingPoolMb, 0.0625f) * 1048576.0);
            r.streamer = std::make_unique<ClusterStreamer>(device, poolBytes);
        }
        gpuModel.firstGroup = r.streamer->addModel(*meshletSource);
        gpuModel.streamed = gpuModel.firstGroup != ClusterStreamer::kNotResident;
    }

    if (!gpuModel.streamed) {
        const u64 vertexBytes = model.vertices.size() * sizeof(asset::Vertex);
        const u64 indexBytes = model.indices.size() * sizeof(u32);
        gpuModel.vertices = device.createBuffer(
            {.size = vertexBytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = "Model vertices"});
        // Read by shaders (indirect draws pull vertices through them), not bound as an index buffer.
        gpuModel.indices = device.createBuffer(
            {.size = indexBytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = "Model indices"});
        bufferUploads.push_back({gpuModel.vertices, model.vertices.data(), vertexBytes});
        bufferUploads.push_back({gpuModel.indices, model.indices.data(), indexBytes});
    }
    auto uploadArray = [&](const auto& items, const char* name) {
        const u64 bytes = std::max<u64>(items.size() * sizeof(items[0]), 16); // never empty
        const BufferHandle buffer =
            device.createBuffer({.size = bytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = name});
        if (!items.empty()) {
            bufferUploads.push_back({buffer, items.data(), items.size() * sizeof(items[0])});
        }
        return buffer;
    };
    const std::vector<asset::Meshlet> pageMeshlets =
        gpuModel.streamed ? asset::pageMeshlets(*meshletSource) : std::vector<asset::Meshlet>{};
    if (gpuModel.streamed) {
        gpuModel.meshlets = uploadArray(pageMeshlets, "Model meshlets (streamed)");
    } else {
        gpuModel.meshlets = uploadArray(meshletSource->meshlets, "Model meshlets");
        gpuModel.meshletVertices = uploadArray(meshletSource->meshletVertices, "Model meshlet vertices");
        gpuModel.meshletTriangles = uploadArray(meshletSource->meshletTriangles, "Model meshlet triangles");
    }
    gpuModel.meshletLods = uploadArray(meshletSource->meshletLods, "Model meshlet LODs");
    if (model.rig.skinned() && model.skinVertices.size() == model.vertices.size()) {
        gpuModel.skinVertices = uploadArray(model.skinVertices, "Model skin weights");
        gpuModel.skins = model.rig.skins;
        gpuModel.jointBounds = model.rig.jointBounds;
    }
    gpuModel.rigNodes = static_cast<u32>(model.rig.nodes.size());

    // Textures: full mip chains so distant surfaces don't shimmer. Cooked images already carry them
    // (sRGB-correct); others get them built on the CPU here, since the transfer queue can't blit.
    asset::Model mipped; // holds images that needed a mip chain built, alive until uploadAsync returns
    for (const asset::Image& image : model.images) {
        if (image.pixels.empty() || image.mipLevels > 1) {
            mipped.images.push_back({});
        } else {
            mipped.images.push_back(image);
        }
    }
    asset::generateMipChains(mipped);

    for (usize i = 0; i < model.images.size(); ++i) {
        const asset::Image& image = model.images[i].mipLevels > 1 ? model.images[i] : mipped.images[i];
        if (image.pixels.empty()) {
            gpuModel.textures.push_back({}); // failed to decode; materials fall back to defaults
            continue;
        }
        const TextureHandle texture = device.createTexture(
            {.width = image.width,
             .height = image.height,
             .mipLevels = image.mipLevels,
             .format = image.srgb ? Format::RGBA8Srgb : Format::RGBA8Unorm,
             .usage = TextureUsage::Sampled | TextureUsage::TransferDst,
             .debugName = model.images[i].name.c_str()});
        usize offset = 0;
        for (u32 mip = 0; mip < image.mipLevels; ++mip) {
            const usize size =
                static_cast<usize>(std::max(1u, image.width >> mip)) * std::max(1u, image.height >> mip) * 4;
            EMBER_VERIFY(offset + size <= image.pixels.size());
            textureUploads.push_back({texture, image.pixels.data() + offset, size, mip});
            offset += size;
        }
        gpuModel.textures.push_back(texture);
    }

    auto textureIndex = [&](i32 image, TextureHandle fallback) {
        if (image >= 0 && static_cast<usize>(image) < gpuModel.textures.size() &&
            gpuModel.textures[static_cast<usize>(image)].isValid()) {
            return device.bindlessIndex(gpuModel.textures[static_cast<usize>(image)]);
        }
        return device.bindlessIndex(fallback);
    };

    std::vector<gpu::Material> materials;
    for (const asset::Material& m : model.materials) {
        gpu::Material g{};
        g.baseColorFactor = m.baseColorFactor;
        g.emissiveFactor = m.emissiveFactor;
        g.metallicFactor = m.metallicFactor;
        g.roughnessFactor = m.roughnessFactor;
        g.normalScale = m.normalScale;
        g.occlusionStrength = m.occlusionImage >= 0 ? m.occlusionStrength : 0.0f;
        g.alphaCutoff = m.alphaCutoff;
        g.baseColorTexture = textureIndex(m.baseColorImage, r.whiteTexture);
        g.metallicRoughnessTexture = textureIndex(m.metallicRoughnessImage, r.whiteTexture);
        g.normalTexture = textureIndex(m.normalImage, r.flatNormalTexture);
        g.occlusionTexture = textureIndex(m.occlusionImage, r.whiteTexture);
        g.emissiveTexture = textureIndex(m.emissiveImage, r.whiteTexture);
        g.flags = (m.alphaMode == asset::AlphaMode::Mask ? gpu::kMaterialAlphaMask : 0u) |
                  (m.alphaMode == asset::AlphaMode::Blend ? gpu::kMaterialBlend : 0u) |
                  (m.doubleSided ? gpu::kMaterialDoubleSided : 0u);
        materials.push_back(g);
        gpuModel.materialFlags.push_back(g.flags);
    }
    if (materials.empty()) {
        materials.push_back({}); // keep the buffer non-empty
    }
    const u64 materialBytes = materials.size() * sizeof(gpu::Material);
    gpuModel.materials = device.createBuffer(
        {.size = materialBytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = "Model materials"});
    bufferUploads.push_back({gpuModel.materials, materials.data(), materialBytes});

    // Ray tracing: a fixed-detail proxy of the geometry; its BLASes are built once it has landed.
    RtModelData rtData; // alive until uploadAsync
    if (device.features().rayQuery) {
        gpuModel.rt = createRtModel(device, *meshletSource, gpuModel.materialFlags, rtData, bufferUploads);
    }

    gpuModel.upload = device.uploadAsync(bufferUploads, textureUploads);

    for (const asset::Primitive& p : meshletSource->primitives) {
        gpuModel.primitives.push_back({p.firstIndex, p.indexCount, p.firstVertex, p.material, p.boundsMin, p.boundsMax,
                                       p.firstMeshlet, p.meshletCount, p.lodMeshletCount, p.vertexCount, p.firstGroup});
    }
    gpuModel.meshes = model.meshes;
    gpuModel.instances = model.instances;
    if (gpuModel.instances.empty()) {
        for (u32 m = 0; m < model.meshes.size(); ++m) {
            gpuModel.instances.push_back({mat4(1.0f), m}); // procedural models: every mesh once, at the origin
        }
    }
    gpuModel.boundsMin = model.boundsMin();
    gpuModel.boundsMax = model.boundsMax();
    if (model.instances.empty()) {
        gpuModel.boundsMin = vec3(std::numeric_limits<f32>::max());
        gpuModel.boundsMax = vec3(std::numeric_limits<f32>::lowest());
        for (const asset::Primitive& p : model.primitives) {
            gpuModel.boundsMin = glm::min(gpuModel.boundsMin, p.boundsMin);
            gpuModel.boundsMax = glm::max(gpuModel.boundsMax, p.boundsMax);
        }
    }
    return r.models.emplace(std::move(gpuModel));
}

bool Renderer::isModelReady(ModelHandle handle) const
{
    const GpuModel* model = m_impl->models.get(handle);
    return model && (model->resident || m_impl->device.isComplete(model->upload));
}

u32 Renderer::pendingUploads() const
{
    u32 count = 0;
    m_impl->models.forEach([&](const GpuModel& model) { count += model.resident ? 0 : 1; });
    return count;
}

const RenderGraph& Renderer::graph() const
{
    return m_impl->graph;
}

void Renderer::destroyModel(ModelHandle handle)
{
    Impl& r = *m_impl;
    GpuModel* model = r.models.get(handle);
    if (!model) {
        return;
    }
    if (model->streamed && r.streamer) {
        r.streamer->removeModel(model->firstGroup);
    }
    destroyModelResources(r.device, *model);
    r.models.remove(handle);
}

void Renderer::modelBounds(ModelHandle handle, vec3& outMin, vec3& outMax) const
{
    const GpuModel* model = m_impl->models.get(handle);
    outMin = model ? model->boundsMin : vec3(0.0f);
    outMax = model ? model->boundsMax : vec3(0.0f);
}

void Renderer::setEnvironment(const asset::HdrImage* hdr)
{
    Impl& r = *m_impl;
    r.device.destroyTexture(r.equirect);
    r.equirect = {};
    if (hdr && hdr->width > 0) {
        r.equirect = r.device.createTexture({.width = hdr->width,
                                             .height = hdr->height,
                                             .format = Format::RGBA32Float,
                                             .usage = TextureUsage::Sampled | TextureUsage::TransferDst,
                                             .debugName = "Environment (equirect)"});
        r.device.uploadTexture(r.equirect, hdr->pixels.data(), hdr->pixels.size() * sizeof(f32));
    }
    r.environmentDirty = true;
}

void Renderer::render(CommandList& cmd, const RenderScene& scene)
{
    EMBER_PROFILE_FUNCTION();
    Impl& r = *m_impl;
    Impl* rp = &r;
    Device& device = r.device;
    const RenderSettings& settings = r.settings;
    const u32 environmentBakes = r.stats.environmentBakes;
    r.stats = {};
    r.stats.environmentBakes = environmentBakes;
    r.frameMemory.beginFrame();
    r.graph.reset();

    if (r.capturePending) {
        // The copy recorded kFramesInFlight frames ago is complete once we're recording again; to keep
        // this simple, wait for the GPU here (screenshots are rare).
        device.waitIdle();
        r.writeCapture();
    }
    if (settings.shadowBiasConstant != r.builtShadowBiasConstant || settings.shadowBiasSlope != r.builtShadowBiasSlope) {
        r.createPipelines(); // depth bias is fixed pipeline state
    }
    r.promoteUploads();

    const auto now = std::chrono::steady_clock::now();
    const f32 deltaTime = std::clamp(std::chrono::duration<f32>(now - r.lastRender).count(), 0.0f, 0.25f);
    r.lastRender = now;
    ++r.frameCounter;

    const u32 width = device.backbufferWidth();
    const u32 height = device.backbufferHeight();
    const uvec2 size(width, height);
    r.ensureHistory(width, height);
    const u32 slot = device.frameIndex();

    // --- Camera, with the TAA jitter -------------------------------------------------------------
    // Each frame the projection moves by a different sub-pixel offset (Halton 2,3), so TAA can
    // accumulate several samples per pixel over time.
    const Camera& camera = scene.camera;
    const f32 aspect = static_cast<f32>(width) / static_cast<f32>(std::max(height, 1u));
    const mat4 view = camera.view();
    const mat4 projNoJitter = perspectiveReverseZ(camera.verticalFov, aspect, camera.nearPlane);
    vec2 jitter(0.0f);
    if (settings.taa) {
        const u32 index = static_cast<u32>(r.frameCounter % 8) + 1;
        jitter = vec2(halton(index, 2) - 0.5f, halton(index, 3) - 0.5f) * vec2(2.0f / width, 2.0f / height);
    }
    mat4 proj = projNoJitter;
    proj[2][0] += jitter.x;
    proj[2][1] += jitter.y;
    const mat4 viewProjNoJitter = projNoJitter * view;
    const mat4 prevViewProj = r.hasPrevViewProj ? r.prevViewProj : viewProjNoJitter;
    r.prevViewProj = viewProjNoJitter;
    r.hasPrevViewProj = true;

    // --- Culling stats from the last time this frame slot ran (its GPU work is finished) ---------
    if (r.statsWritten[slot]) {
        gpu::CullStats s{};
        std::memcpy(&s, device.mappedData(r.statsReadback[slot]), sizeof(s));
        r.stats.drawsEarly = s.drawsEarly;
        r.stats.drawsLate = s.drawsLate;
        r.stats.drawsFrustumCulled = s.drawsFrustumCulled;
        r.stats.drawsOccluded = s.drawsOccluded;
        r.stats.meshletsDrawn = s.meshletsDrawn;
        r.stats.meshletsFrustumCulled = s.meshletsFrustumCulled;
        r.stats.meshletsBackfacing = s.meshletsBackfacing;
        r.stats.meshletsOccluded = s.meshletsOccluded;
        r.stats.triangles = s.triangles;
        r.stats.swMeshlets = s.swMeshlets;
        r.stats.swTriangles = s.swTriangles;
    }

    // --- Draws: everything that might be visible. The GPU culls them. ----------------------------
    if (r.streamer) {
        r.streamer->beginFrame(); // before the draws: they point into this frame's residency table
        const ClusterStreamer::Stats s = r.streamer->stats();
        r.stats.streamedModels = s.models;
        r.stats.streamedGroups = s.groups;
        r.stats.residentGroups = s.residentGroups;
        r.stats.loadingGroups = s.loading;
        r.stats.streamingPoolBytes = s.poolBytes;
        r.stats.streamingPoolUsed = s.poolUsed;
        r.stats.streamingPageBytes = s.pageBytes;
        r.stats.streamingRequests = s.requests;
        r.stats.streamingLoadedBytes = s.loadedBytes;
        r.stats.streamingEvictions = s.evictions;
    }
    // Ray tracing: the TLAS is only built when something traces it (buildDrawList adds the instances).
    r.rtThisFrame = device.features().rayQuery && (settings.debugView == DebugView::RayTraced || settings.debugView == DebugView::DdgiProbes || settings.ddgi);
    if (r.rtThisFrame) {
        if (!r.rtScene) {
            r.rtScene = std::make_unique<RtScene>(device);
        }
        r.rtScene->clear();
    }
    const DrawListInfo drawInfo = r.buildDrawList(scene);
    RGBuffer rtStructure; // read by every pass that traces rays (the graph orders them after the build)
    if (r.rtThisFrame) {
        r.rtScene->prepare();
        rtStructure = r.graph.importBuffer("TLAS", r.rtScene->structureBuffer());
        u32 pendingBlas = 0;
        r.models.forEach([&](const GpuModel& m) {
            pendingBlas += m.resident && m.rt.scratch.isValid() ? 1 : 0;
            r.stats.rtTriangles += m.rt.built ? m.rt.triangles : 0;
        });
        r.graph.addPass("Ray tracing scene", RGQueue::Graphics, [&](RGBuilder& b) { b.write(rtStructure); },
                      [rp](RGContext& ctx) {
                          // New models' BLASes first (their uploads landed: promoteUploads), then the TLAS.
                          bool built = false;
                          rp->models.forEach([&](GpuModel& m) {
                              if (m.resident && m.rt.scratch.isValid()) {
                                  recordBlasBuilds(rp->device, ctx.cmd, m.rt);
                                  built = true;
                              }
                          });
                          if (built) {
                              ctx.cmd.accelerationStructureBarrier();
                          }
                          rp->rtScene->record(ctx.cmd);
                      });
        r.stats.rtInstances = r.rtScene->instanceCount();
        r.stats.rtBlasBuilds = pendingBlas;
    }
    const u32 drawCount = drawInfo.count;
    const bool meshShaders = settings.meshShaders && device.features().meshShaders;
    const bool occlusion = settings.occlusionCulling;
    const RGQueue asyncQueue = settings.asyncCompute ? RGQueue::AsyncCompute : RGQueue::Graphics;
    r.stats.draws = drawCount;
    r.stats.meshShaders = meshShaders;
    // The visibility buffer: the camera's geometry is drawn once into depth + triangle ids, and a
    // compute pass shades every pixel from those. Needs mesh shaders (the task shaders build the
    // visible cluster list the ids point into).
    const bool visibilityBuffer = meshShaders && settings.visibilityBuffer;
    r.stats.visibilityBuffer = visibilityBuffer;
    // Cluster LOD (needs mesh shaders: the task shaders pick the cut through each draw's DAG). Every
    // level's meshlets are candidates, so lists and the cluster list are sized for all of them.
    const bool clusterLod = meshShaders && settings.clusterLod;
    r.stats.clusterLod = clusterLod;
    // The software rasterizer writes into the visibility buffer (and its cluster ids into the list).
    const bool softwareRaster = visibilityBuffer && settings.softwareRaster && r.softwareRasterSupported();
    r.stats.softwareRaster = softwareRaster;
    const u64 candidateMeshlets = clusterLod ? drawInfo.lodMeshlets : drawInfo.meshlets;
    const u32 candidateTaskItems = clusterLod ? drawInfo.lodTaskItems : drawInfo.taskItems;
    // Room for every candidate meshlet of every draw: each is drawn at most once (early or late pass).
    u32 clusterCapacity = 0;
    if (visibilityBuffer) {
        if (candidateMeshlets > gpu::kMaxVisibleClusters) {
            EMBER_LOG_WARN("{} meshlets exceed the visibility buffer's {} cluster ids; some may not draw",
                           candidateMeshlets, gpu::kMaxVisibleClusters);
        }
        clusterCapacity = static_cast<u32>(std::clamp<u64>(candidateMeshlets, 1, gpu::kMaxVisibleClusters));
        r.stats.clusterCapacity = clusterCapacity;
    }
    // Items per draw list: enough for every draw (or every task group) to land in the same list.
    u32 listCapacity = std::max(1u, meshShaders ? candidateTaskItems : drawCount);
    if (meshShaders && listCapacity > kMaxTaskGroups) {
        EMBER_LOG_WARN("{} task groups exceed the dispatch limit; some meshes won't draw", listCapacity);
        listCapacity = kMaxTaskGroups;
    }
    const u64 itemSize = meshShaders ? sizeof(gpu::TaskItem) : sizeof(DrawIndirectCommand);

    // --- Cascaded shadow maps ----------------------------------------------------------------------
    // The view frustum up to shadowDistance is cut into slices; each gets its own shadow map, sized to
    // the slice, so near shadows are sharp and far ones still exist. The splits mix even and
    // logarithmic spacing (Zhang et al., "Parallel-Split Shadow Maps", 2006).
    const vec3 sunDir = glm::normalize(scene.sun.direction);
    const u32 cascadeSize = std::clamp(settings.shadowMapSize, 256u, 4096u);
    const u32 cascadeCount = std::clamp(settings.cascadeCount, 1u, gpu::kMaxCascades);
    const u32 atlasSize = cascadeSize * 2;
    const f32 nearPlane = camera.nearPlane;
    const f32 shadowDistance = std::max(settings.shadowDistance, nearPlane * 4.0f);
    std::array<mat4, gpu::kMaxCascades> cascadeViewProj{};
    vec4 cascadeSplits(shadowDistance);
    vec4 cascadeTexelWorld(0.0f);
    {
        const f32 tanY = std::tan(camera.verticalFov * 0.5f);
        const f32 tanX = tanY * aspect;
        const vec3 forward = camera.forward();
        const vec3 right = camera.right();
        const vec3 up = glm::cross(right, forward);
        const vec3 lightUp = std::abs(sunDir.y) > 0.99f ? vec3(0, 0, 1) : vec3(0, 1, 0);
        f32 sliceStart = nearPlane;
        for (u32 c = 0; c < cascadeCount; ++c) {
            const f32 t = static_cast<f32>(c + 1) / static_cast<f32>(cascadeCount);
            const f32 logSplit = nearPlane * std::pow(shadowDistance / nearPlane, t);
            const f32 evenSplit = nearPlane + (shadowDistance - nearPlane) * t;
            const f32 sliceEnd = glm::mix(evenSplit, logSplit, settings.cascadeSplitLambda);

            // A bounding sphere of the slice: its size doesn't change when the camera turns, so the
            // shadow texels stay the same size and don't shimmer.
            vec3 corners[8];
            vec3 center(0.0f);
            for (u32 k = 0; k < 8; ++k) {
                const f32 d = (k & 4) ? sliceEnd : sliceStart;
                const f32 sx = (k & 1) ? 1.0f : -1.0f;
                const f32 sy = (k & 2) ? 1.0f : -1.0f;
                corners[k] = camera.position + forward * d + right * (sx * tanX * d) + up * (sy * tanY * d);
                center += corners[k] / 8.0f;
            }
            f32 radius = 0.0f;
            for (const vec3& corner : corners) {
                radius = std::max(radius, glm::length(corner - center));
            }
            radius = std::ceil(radius * 16.0f) / 16.0f;

            mat4 lightView = glm::lookAt(center + sunDir * radius * 2.0f, center, lightUp);
            // Snap the light's origin to whole shadow texels, so edges don't crawl when the camera moves.
            const f32 texelWorld = 2.0f * radius / static_cast<f32>(cascadeSize);
            const vec4 origin = lightView * vec4(center, 1.0f);
            const vec2 snapped = glm::floor(vec2(origin) / texelWorld) * texelWorld;
            lightView = glm::translate(mat4(1.0f), vec3(snapped - vec2(origin), 0.0f)) * lightView;
            const mat4 lightProj = glm::orthoRH_ZO(-radius, radius, -radius, radius, 0.0f, radius * 4.0f);
            cascadeViewProj[c] = lightProj * lightView;
            cascadeSplits[c] = sliceEnd;
            cascadeTexelWorld[c] = texelWorld;
            sliceStart = sliceEnd;
        }
    }

    // --- Cull views: the camera, then each cascade --------------------------------------------------
    // Cascades get no near plane: casters between the sun and the cascade still cast (depth clamp).
    // frustumPlanes gives 4 sides + "z <= w", which for an orthographic 0..1 depth range is the far plane.
    const u32 hizWidth = std::bit_floor(std::max(width, 2u));
    const u32 hizHeight = std::bit_floor(std::max(height, 2u));
    const u32 hizMips = mipCount(hizWidth, hizHeight);
    std::array<gpu::CullView, 1 + gpu::kMaxCascades> cullViews{};
    {
        gpu::CullView& v = cullViews[0];
        const auto planes = frustumPlanes(viewProjNoJitter);
        std::copy(planes.begin(), planes.end(), v.planes);
        v.view = view;
        v.eye = camera.position;
        v.flags = (occlusion ? gpu::kCullViewOcclusion : 0u) | (settings.meshletCulling ? gpu::kCullViewCone : 0u);
        v.P00 = projNoJitter[0][0];
        v.P11 = projNoJitter[1][1];
        v.nearPlane = camera.nearPlane;
        v.hizSize = vec2(static_cast<f32>(hizWidth), static_cast<f32>(hizHeight));
        v.hizSampler = device.bindlessIndex(r.minSampler);
        v.hizMips = hizMips;
        // Cluster LOD: error e at distance d covers e / d * P11 * height / 2 pixels.
        v.lodScale = projNoJitter[1][1] * static_cast<f32>(height) * 0.5f / std::max(settings.lodErrorPixels, 1e-3f);
        v.pixelScale = projNoJitter[1][1] * static_cast<f32>(height) * 0.5f;
        v.swRasterPixels = settings.swRasterPixels;
        // hizTexture: set after the graph is compiled
        for (u32 c = 0; c < cascadeCount; ++c) {
            gpu::CullView& cv = cullViews[1 + c];
            const auto cascadePlanes = frustumPlanes(cascadeViewProj[c]);
            std::copy(cascadePlanes.begin(), cascadePlanes.end(), cv.planes);
            cv.view = mat4(1.0f);
        }
    }
    r.stats.frameMemoryUsed = r.frameMemory.used();
    r.stats.frameMemoryCapacity = r.frameMemory.capacity();

    // --- Transparent draws: frustum culled and sorted back to front, here on the CPU ---------------
    // Blending isn't order independent, so the far ones must land first. Sorting whole draws by their
    // bounding sphere's center is the usual compromise: right for separate objects, wrong where two
    // overlap or one is very large. (Within a draw the triangles keep their authored order.)
    // They cast shadows too (dithered, see psShadowBlend), so each cascade gets its own list.
    auto inView = [&](const gpu::CullView& v, const TransparentDraw& d) {
        if (!settings.frustumCulling) {
            return true;
        }
        for (const vec4& plane : v.planes) {
            if (glm::dot(vec3(plane), vec3(d.sphere)) + plane.w < -d.sphere.w) {
                return false;
            }
        }
        return true;
    };
    r.transparentVisible.clear();
    for (std::vector<TransparentDraw>& list : r.transparentShadows) {
        list.clear();
    }
    for (const TransparentDraw& d : r.transparentDraws) {
        if (inView(cullViews[0], d)) {
            TransparentDraw& v = r.transparentVisible.emplace_back(d);
            v.distance = glm::length(vec3(d.sphere) - camera.position);
        }
        for (u32 c = 0; c < cascadeCount; ++c) {
            if (inView(cullViews[1 + c], d)) {
                r.transparentShadows[c].push_back(d);
            }
        }
    }
    std::stable_sort(r.transparentVisible.begin(), r.transparentVisible.end(),
                     [](const TransparentDraw& a, const TransparentDraw& b) { return a.distance > b.distance; });
    r.stats.transparentDraws = drawInfo.transparent;
    r.stats.transparentDrawn = static_cast<u32>(r.transparentVisible.size());

    // --- Local lights --------------------------------------------------------------------------------
    auto* gpuLights = static_cast<gpu::Light*>(device.mappedData(r.lightBuffers[slot]));
    const u32 lightCount = static_cast<u32>(std::min<usize>(scene.lights.size(), kMaxLights));
    for (u32 i = 0; i < lightCount; ++i) {
        const LocalLight& light = scene.lights[i];
        gpu::Light g{};
        g.position = light.position;
        g.range = std::max(light.range, 0.01f);
        g.color = light.color * light.intensity;
        g.type = light.type == LightType::Spot ? gpu::kLightSpot : gpu::kLightPoint;
        g.direction = glm::normalize(light.direction);
        // Spot cone, as a linear function of cos(angle) (Filament's formulation).
        const f32 cosOuter = std::cos(light.outerAngle);
        const f32 cosInner = std::cos(std::min(light.innerAngle, light.outerAngle - 0.001f));
        g.spotScale = 1.0f / std::max(cosInner - cosOuter, 1e-4f);
        g.spotOffset = -cosOuter * g.spotScale;
        gpuLights[i] = g;
    }
    r.stats.lights = lightCount;

    const BufferHandle frameBuffer = r.frameBuffers[slot];
    const u64 frameAddress = device.deviceAddress(frameBuffer);
    const u64 drawsAddress = device.deviceAddress(r.drawBuffers[slot]);
    const u64 viewsAddress = device.deviceAddress(r.viewBuffers[slot]);
    const u32 clampSampler = device.bindlessIndex(r.clampSampler);

    // --- The frame's render graph ------------------------------------------------------------------
    RenderGraph& graph = r.graph;
    const RGTexture backbuffer = graph.importTexture("Backbuffer", device.backbuffer());
    const RGTexture irradiance = graph.importTexture("Irradiance", r.irradiance);
    const RGTexture prefiltered = graph.importTexture("Prefiltered specular", r.prefiltered);
    const RGTexture brdfLut = graph.importTexture("BRDF LUT", r.brdfLut);
    const RGTexture environment = graph.importTexture("Environment", r.environment);
    const RGBuffer lightBuffer = graph.importBuffer("Lights", r.lightBuffers[slot]);

    // Skinning: first, so every geometry pass below reads this frame's skinned vertices (they say so
    // with readSkinned, and the graph places the barrier).
    RGBuffer skinnedVertices;
    RGBuffer skinnedPrev;
    if (!r.skinJobs.empty()) {
        skinnedVertices = graph.importBuffer("Skinned vertices", r.skinnedVertexBuffers[slot]);
        skinnedPrev = graph.importBuffer("Skinned previous positions", r.skinnedPrevBuffers[slot]);
        const u64 joints = device.deviceAddress(r.jointBuffers[slot]);
        graph.addPass("Skinning", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.write(skinnedVertices);
                          b.write(skinnedPrev);
                      },
                      [rp, skinnedVertices, skinnedPrev, joints](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.skinning);
                          const u64 target = ctx.address(skinnedVertices);
                          const u64 prevTarget = ctx.address(skinnedPrev);
                          for (const SkinJob& job : rp->skinJobs) {
                              gpu::SkinPush push{};
                              push.source = job.source;
                              push.skin = job.skin;
                              push.joints = joints + u64(job.jointOffset) * sizeof(mat4);
                              push.prevJoints = joints + u64(job.prevJointOffset) * sizeof(mat4);
                              push.target = target + u64(job.targetOffset) * sizeof(asset::Vertex);
                              push.prevTarget = prevTarget + u64(job.targetOffset) * sizeof(vec4);
                              push.vertexCount = job.vertexCount;
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch((job.vertexCount + 63) / 64);
                          }
                      });
    }
    r.stats.skinnedDraws = static_cast<u32>(r.skinJobs.size());
    r.stats.skinnedVertices = r.skinnedVertexCount;
    auto readSkinned = [&](RGBuilder& b) {
        if (skinnedVertices.isValid()) {
            b.read(skinnedVertices);
            b.read(skinnedPrev);
        }
    };
    // The procedural sky follows the sun, so re-bake when it moves (HDR environments don't care).
    if (!r.equirect.isValid() && glm::length(sunDir - r.bakedSunDirection) > 1e-4f) {
        r.environmentDirty = true;
    }
    if (r.environmentDirty || r.brdfLutDirty) {
        r.addEnvironmentPasses(sunDir, environment, irradiance, prefiltered, brdfLut);
    }

    // --- DDGI (ddgi.slang): trace the probes' rays, then fold them into the probe atlases -----------
    RGTexture ddgiIrradiance; // this frame's atlases, which the shading samples
    RGTexture ddgiDepth;
    RGBuffer ddgiOffsets;
    const bool ddgiOn = r.rtThisFrame && settings.ddgi && r.rtScene->instanceCount() > 0;
    if (ddgiOn) {
        vec3 lo(std::numeric_limits<f32>::max());
        vec3 hi(std::numeric_limits<f32>::lowest());
        for (const RenderInstance& instance : scene.instances) {
            const GpuModel* model = r.models.get(instance.model);
            if (!model || !model->resident || !(model->boundsMin.x <= model->boundsMax.x)) {
                continue;
            }
            for (u32 corner = 0; corner < 8; ++corner) {
                const vec3 p((corner & 1) ? model->boundsMax.x : model->boundsMin.x,
                             (corner & 2) ? model->boundsMax.y : model->boundsMin.y,
                             (corner & 4) ? model->boundsMax.z : model->boundsMin.z);
                const vec3 world = vec3(instance.transform * vec4(p, 1.0f));
                lo = glm::min(lo, world);
                hi = glm::max(hi, world);
            }
        }
        r.fitDdgiVolume(lo, hi);
        Impl::Ddgi& d = r.ddgi;
        const u32 probes = d.counts.x * d.counts.y * d.counts.z;
        const u32 rays = std::clamp(settings.ddgiRaysPerProbe, 32u, gpu::kDdgiMaxRays);
        const RGTexture irradiancePrev = graph.importTexture("DDGI irradiance (last frame)", d.irradiance[1 - d.index]);
        const RGTexture depthPrev = graph.importTexture("DDGI depth (last frame)", d.depth[1 - d.index]);
        ddgiIrradiance = graph.importTexture("DDGI irradiance", d.irradiance[d.index]);
        ddgiDepth = graph.importTexture("DDGI depth", d.depth[d.index]);
        const RGTexture rayResults = graph.createTexture("DDGI rays", {.width = rays, .height = probes, .format = Format::RGBA32Float});
        ddgiOffsets = graph.importBuffer("DDGI probe offsets", d.offsets);
        // Offsets start at the grid (a refit, or relocation switched off).
        if (!d.valid || !settings.ddgiRelocation) {
            graph.addPass("DDGI offsets reset", RGQueue::Graphics,
                          [&](RGBuilder& b) { b.write(ddgiOffsets, ResourceState::TransferDst); },
                          [offsets = ddgiOffsets, bytes = u64(probes) * sizeof(vec4)](RGContext& ctx) {
                              ctx.cmd.fillBuffer(ctx.buffer(offsets), 0, bytes, 0);
                          });
        }

        gpu::DdgiPush base{};
        base.frame = frameAddress;
        base.rayCount = rays;
        base.probeCount = probes;
        base.hysteresis = std::clamp(settings.ddgiHysteresis, 0.0f, 0.999f);
        base.flags = d.valid ? gpu::kDdgiHistory : 0u;
        // A new random rotation of the ray spiral each frame (uniform, Shoemake), so over time the
        // probes see every direction.
        auto hash = [](u32 x) {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return static_cast<f32>(x) / 4294967296.0f;
        };
        const u32 seed = static_cast<u32>(r.frameCounter) * 3u;
        const f32 u1 = hash(seed);
        const f32 u2 = hash(seed + 1) * 6.28318531f;
        const f32 u3 = hash(seed + 2) * 6.28318531f;
        const mat3 rotation = glm::mat3_cast(glm::quat(std::sqrt(u1) * std::cos(u3), std::sqrt(1.0f - u1) * std::sin(u2),
                                                       std::sqrt(1.0f - u1) * std::cos(u2), std::sqrt(u1) * std::sin(u3)));
        for (int row = 0; row < 3; ++row) {
            base.rotation[row] = vec4(rotation[0][row], rotation[1][row], rotation[2][row], 0.0f);
        }

        graph.addPass("DDGI trace", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(rtStructure);
                          b.read(ddgiOffsets);
                          b.read(irradiancePrev);
                          b.read(depthPrev);
                          b.read(environment);
                          b.read(irradiance);
                          b.write(rayResults);
                      },
                      [rp, base, rayResults, irradiancePrev, depthPrev, rays, probes](RGContext& ctx) {
                          gpu::DdgiPush push = base;
                          push.rays = ctx.storageIndex(rayResults);
                          push.irradiance = ctx.sampledIndex(irradiancePrev);
                          push.depth = ctx.sampledIndex(depthPrev);
                          ctx.cmd.bindPipeline(rp->pipelines.ddgiTrace);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch((rays + 31) / 32, probes);
                      });
        if (settings.ddgiRelocation) {
            graph.addPass("DDGI relocation", RGQueue::Graphics,
                          [&](RGBuilder& b) {
                              b.read(rayResults);
                              b.write(ddgiOffsets);
                          },
                          [rp, base, rayResults, probes](RGContext& ctx) {
                              gpu::DdgiPush push = base;
                              push.rays = ctx.sampledIndex(rayResults);
                              ctx.cmd.bindPipeline(rp->pipelines.ddgiRelocate);
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch((probes + 63) / 64);
                          });
        }
        graph.addPass("DDGI irradiance", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(rayResults);
                          b.read(irradiancePrev);
                          b.write(ddgiIrradiance);
                      },
                      [rp, base, rayResults, irradiancePrev, target = ddgiIrradiance, probes](RGContext& ctx) {
                          gpu::DdgiPush push = base;
                          push.rays = ctx.sampledIndex(rayResults);
                          push.irradiance = ctx.sampledIndex(irradiancePrev);
                          push.target = ctx.storageIndex(target);
                          ctx.cmd.bindPipeline(rp->pipelines.ddgiIrradiance);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(probes);
                      });
        graph.addPass("DDGI depth", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(rayResults);
                          b.read(depthPrev);
                          b.write(ddgiDepth);
                      },
                      [rp, base, rayResults, depthPrev, target = ddgiDepth, probes](RGContext& ctx) {
                          gpu::DdgiPush push = base;
                          push.rays = ctx.sampledIndex(rayResults);
                          push.depth = ctx.sampledIndex(depthPrev);
                          push.target = ctx.storageIndex(target);
                          ctx.cmd.bindPipeline(rp->pipelines.ddgiDepth);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(probes);
                      });
        r.stats.ddgiProbes = d.counts;
        r.stats.ddgiSpacing = d.spacing.x;
    }
    auto readDdgi = [&](RGBuilder& b) {
        if (ddgiIrradiance.isValid()) {
            b.read(ddgiIrradiance);
            b.read(ddgiDepth);
            b.read(ddgiOffsets);
        }
    };

    // Light culling (async compute): which lights touch each cluster.
    RGBuffer clusters;
    graph.addPass("Light culling", asyncQueue,
                  [&](RGBuilder& b) {
                      b.read(lightBuffer);
                      clusters = b.createBuffer("Light clusters", u64(kClusterCount) * kClusterStride * sizeof(u32));
                      b.write(clusters);
                  },
                  [rp, frameAddress](RGContext& ctx) {
                      ctx.cmd.bindPipeline(rp->pipelines.cullLights);
                      ctx.cmd.pushConstants(gpu::LightCullPush{frameAddress});
                      ctx.cmd.dispatch((kClusterCount + 63) / 64);
                  });

    // --- GPU culling and the depth prepass (or the visibility pass) -------------------------------
    // With occlusion culling (two passes, see cull.slang):
    //   Cull (early) -> Depth (early) -> Hi-Z pyramid -> Cull (late) -> Depth (late)
    // Without: Cull -> Depth. Each cull pass writes one draw list per bin; the draw passes consume
    // them with indirect draws (vertex shaders) or indirect task dispatches (mesh shaders).
    // With the visibility buffer the depth passes become visibility passes: the same culling and
    // the same depth, plus a triangle id per pixel. Nothing else rasterizes the camera view.
    const RGBuffer visibility = graph.importBuffer("Draw visibility", r.visibilityBuffer(drawCount));
    const RGBuffer cullStats = graph.createBuffer("Cull stats", sizeof(gpu::CullStats));
    // Cluster streaming: the camera passes' task shaders list the groups their cut draws or wants
    // (ClusterStreaming.h). Emptied here, read back at the end of the frame.
    const bool streamRequests = meshShaders && r.streamer != nullptr;
    const RGBuffer streamList =
        streamRequests ? graph.importBuffer("Cluster stream requests", r.streamer->requestBuffer()) : RGBuffer{};
    const RGBuffer streamFrames =
        streamRequests ? graph.importBuffer("Cluster stream request frames", r.streamer->frameWordBuffer()) : RGBuffer{};
    if (streamRequests) {
        const u64 frameWordBytes = u64(r.streamer->requestCapacity()) * sizeof(u32);
        const bool clearFrameWords = r.streamer->clearFrameWords(); // new buffer: no frame matches 0
        graph.addPass("Cluster stream requests reset", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.write(streamList, ResourceState::TransferDst);
                          if (clearFrameWords) {
                              b.write(streamFrames, ResourceState::TransferDst);
                          }
                      },
                      [streamList, streamFrames, clearFrameWords, frameWordBytes](RGContext& ctx) {
                          ctx.cmd.fillBuffer(ctx.buffer(streamList), 0, gpu::kStreamRequestHeader, 0);
                          if (clearFrameWords) {
                              ctx.cmd.fillBuffer(ctx.buffer(streamFrames), 0, frameWordBytes, 0);
                          }
                      });
    }
    auto createLists = [&](const char* argsName, const char* itemsName, u32 count) {
        return DrawLists{graph.createBuffer(argsName, 16ull * count),
                         graph.createBuffer(itemsName, itemSize * listCapacity * count), count};
    };
    const DrawLists earlyLists = createLists("Draw args (early)", "Draw items (early)", gpu::kCameraBins);
    const DrawLists lateLists = occlusion ? createLists("Draw args (late)", "Draw items (late)", gpu::kCameraBins) : DrawLists{};
    const DrawLists shadowLists =
        createLists("Shadow draw args", "Shadow draw items", cascadeCount * gpu::kShadowBins);
    const RGTexture depth = graph.createTexture("Depth", {.width = width, .height = height, .format = kDepthFormat});
    const RGTexture visBuffer =
        visibilityBuffer
            ? graph.createTexture("Visibility buffer", {.width = width, .height = height, .format = kVisibilityFormat})
            : RGTexture{};
    const RGBuffer clusterList =
        visibilityBuffer ? graph.createBuffer("Visible clusters", gpu::kClusterListHeader +
                                                                      u64(clusterCapacity) * sizeof(gpu::VisibleCluster))
                         : RGBuffer{};
    // Software rasterizer: the task shaders append small-triangle meshlets to the list, a compute pass
    // after each visibility pass rasterizes them into the pixel buffer, and one merge pass at the end
    // folds that into the visibility and depth buffers (the nearest pixel wins, in any order).
    const RGBuffer swList =
        softwareRaster ? graph.importBuffer("Software raster list", r.softwareRasterList(clusterCapacity)) : RGBuffer{};
    const RGBuffer swArgs = softwareRaster ? graph.importBuffer("Software raster dispatch", r.swArgs) : RGBuffer{};
    const RGBuffer swPixels =
        softwareRaster ? graph.importBuffer("Software raster pixels", r.softwareRasterPixels(width, height)) : RGBuffer{};
    // The tiles (8x8 pixels) it touched: a bit mask, a list, and the merge's indirect draw over them.
    const u32 swTilesX = (width + 7) / 8;
    const u32 swTileCount = swTilesX * ((height + 7) / 8);
    const u32 swTileWords = (swTileCount + 31) / 32;
    const RGBuffer swTiles =
        softwareRaster ? graph.createBuffer("Software raster tile mask", u64(swTileWords) * sizeof(u32)) : RGBuffer{};
    const RGBuffer swTileList =
        softwareRaster ? graph.createBuffer("Software raster tiles", u64(swTileCount) * sizeof(u32)) : RGBuffer{};
    const RGBuffer swTileArgs = softwareRaster ? graph.createBuffer("Software raster merge args", 32) : RGBuffer{};
    const RGTexture hiz =
        occlusion ? graph.createTexture("Hi-Z pyramid",
                                        {.width = hizWidth, .height = hizHeight, .mipLevels = hizMips, .format = Format::R32Float})
                  : RGTexture{};

    struct CullPass {
        gpu::CullPush push; // addresses of graph buffers are filled in at execute time
        DrawLists lists;
        RGBuffer visibility; // invalid: not used
        RGBuffer stats;
        RGTexture hiz;       // read by the occlusion test
        u32 views;
        RGBuffer clusters;   // the visible cluster list, emptied here (first pass of the frame)
    };
    // Resets the lists' headers, then tests every draw (x) against every view (y).
    auto addCullPass = [&](const char* name, RGQueue queue, const CullPass& pass) {
        graph.addPass(name, queue,
                      [&](RGBuilder& b) {
                          b.write(pass.lists.args);
                          b.write(pass.lists.items);
                          if (pass.visibility.isValid()) {
                              if (pass.push.mode == gpu::kCullModeEarly) {
                                  b.read(pass.visibility);
                              } else {
                                  b.write(pass.visibility);
                              }
                          }
                          if (pass.stats.isValid()) {
                              b.write(pass.stats);
                          }
                          if (pass.hiz.isValid()) {
                              b.read(pass.hiz);
                          }
                          if (pass.clusters.isValid()) {
                              b.write(pass.clusters);
                          }
                      },
                      [rp, pass](RGContext& ctx) {
                          gpu::CullPush push = pass.push;
                          push.args = ctx.address(pass.lists.args);
                          push.items = ctx.address(pass.lists.items);
                          push.visibility = pass.visibility.isValid() ? ctx.address(pass.visibility) : 0;
                          push.stats = pass.stats.isValid() ? ctx.address(pass.stats) : 0;
                          push.clusters = pass.clusters.isValid() ? ctx.address(pass.clusters) : 0;
                          gpu::CullPush clear = push;
                          clear.drawCount = pass.lists.count; // csClearLists: one thread per list
                          ctx.cmd.bindPipeline(rp->pipelines.cullClear);
                          ctx.cmd.pushConstants(clear);
                          ctx.cmd.dispatch((pass.lists.count + 63) / 64);
                          ctx.cmd.barrier(ctx.buffer(pass.lists.args), ResourceState::ShaderReadWrite);
                          if (pass.stats.isValid()) {
                              ctx.cmd.barrier(ctx.buffer(pass.stats), ResourceState::ShaderReadWrite);
                          }
                          ctx.cmd.bindPipeline(rp->pipelines.cull);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch((push.drawCount + 63) / 64, pass.views);
                      });
    };

    gpu::CullPush cullBase{};
    cullBase.draws = drawsAddress;
    cullBase.views = viewsAddress;
    cullBase.drawCount = drawCount;
    cullBase.capacity = listCapacity;
    cullBase.clusterCapacity = clusterCapacity;
    cullBase.flags = (meshShaders ? gpu::kCullMeshTasks : 0u) | (settings.frustumCulling ? gpu::kCullFrustum : 0u) |
                     (clusterLod ? gpu::kCullLod : 0u);

    gpu::DrawPush drawBase{};
    drawBase.frame = frameAddress;
    drawBase.draws = drawsAddress;
    drawBase.views = viewsAddress;
    drawBase.view = 0;
    drawBase.cascade = gpu::kNoCascade;
    // Every task shader pass: camera (visibility, or depth prepass + main), and the shadow cascades.
    const u32 meshletFlags = (settings.meshletCulling ? gpu::kDrawMeshletCulling : 0u) | (clusterLod ? gpu::kDrawLod : 0u);
    const ResourceState itemState = meshShaders ? ResourceState::ShaderRead : ResourceState::IndirectArgument;

    // Camera depth from one set of lists, or depth + triangle ids (visibility buffer).
    // Task shaders count meshlets/triangles into the stats here.
    auto addDepthPass = [&](const char* name, const DrawLists& lists, LoadOp load, u32 flags, RGTexture hizRead) {
        graph.addPass(name, RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(lists.args, ResourceState::IndirectArgument);
                          b.read(lists.items, itemState);
                          readSkinned(b);
                          if (meshShaders) {
                              b.write(cullStats);
                          }
                          if (hizRead.isValid()) {
                              b.read(hizRead);
                          }
                          if (visibilityBuffer) {
                              b.write(clusterList); // the task shaders append to it
                              b.colorAttachment(visBuffer, load, vec4(0.0f)); // 0 = no geometry
                          }
                          if (softwareRaster) {
                              b.write(swList); // and to this
                              b.write(swArgs);
                          }
                          if (streamRequests) {
                              b.write(streamList); // and to these
                              b.write(streamFrames);
                          }
                          b.depthAttachment(depth, load, 0.0f);
                      },
                      [rp, lists, meshShaders, visibilityBuffer, softwareRaster, streamRequests, listCapacity, drawBase,
                       flags, cullStats, clusterList, swList, swArgs](RGContext& ctx) {
                          gpu::DrawPush push = drawBase;
                          push.flags = flags | (meshShaders ? gpu::kDrawStats : 0u) |
                                       (visibilityBuffer ? gpu::kDrawVisibility : 0u) |
                                       (softwareRaster ? gpu::kDrawSwRaster : 0u) |
                                       (streamRequests ? gpu::kDrawStreamRequests : 0u);
                          push.stats = meshShaders ? ctx.address(cullStats) : 0;
                          push.clusters = visibilityBuffer ? ctx.address(clusterList) : 0;
                          push.swList = softwareRaster ? ctx.address(swList) : 0;
                          push.swArgs = softwareRaster ? ctx.address(swArgs) : 0;
                          const DrawPipelines& pipelines = meshShaders ? rp->pipelines.mesh : rp->pipelines.vertex;
                          for (u32 bin = 0; bin < gpu::kCameraBins; ++bin) {
                              drawList(ctx, lists, bin, listCapacity, meshShaders,
                                       visibilityBuffer ? pipelines.visibility[bin] : pipelines.depth[bin], push);
                          }
                          rp->stats.indirectCalls += gpu::kCameraBins;
                      });
    };

    // The software rasterizer's share of a visibility pass (see sw_raster.slang): rasterize the list
    // (the task shaders sized the dispatch), then empty it. The first one of the frame empties the
    // tile mask and list first.
    gpu::SwRasterPush swBase{};
    swBase.frame = frameAddress;
    swBase.draws = drawsAddress;
    swBase.size = size;
    swBase.tilesX = swTilesX;
    swBase.tileWords = swTileWords;
    auto swPush = [=](RGContext& ctx) {
        gpu::SwRasterPush push = swBase;
        push.clusters = ctx.address(clusterList);
        push.list = ctx.address(swList);
        push.args = ctx.address(swArgs);
        push.pixels = ctx.address(swPixels);
        push.tiles = ctx.address(swTiles);
        push.tileList = ctx.address(swTileList);
        push.tileArgs = ctx.address(swTileArgs);
        return push;
    };
    auto addSoftwareRaster = [&](const char* name, const char* resetName, bool first) {
        graph.addPass(name, RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(swArgs, ResourceState::IndirectArgument);
                          b.read(swList);
                          b.read(clusterList);
                          b.write(swPixels);
                          b.write(swTiles);
                          b.write(swTileList);
                          b.write(swTileArgs);
                      },
                      [rp, swPush, swArgs, swTiles, swTileArgs, first](RGContext& ctx) {
                          const gpu::SwRasterPush push = swPush(ctx);
                          if (first) {
                              ctx.cmd.bindPipeline(rp->pipelines.swClearTiles);
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch((push.tileWords + 63) / 64);
                              ctx.cmd.barrier(ctx.buffer(swTiles), ResourceState::ShaderReadWrite);
                              ctx.cmd.barrier(ctx.buffer(swTileArgs), ResourceState::ShaderReadWrite);
                          }
                          ctx.cmd.bindPipeline(rp->pipelines.swRaster);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatchIndirect(ctx.buffer(swArgs));
                      });
        graph.addPass(resetName, RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.write(swList);
                          b.write(swArgs);
                      },
                      [rp, swPush](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.swReset);
                          ctx.cmd.pushConstants(swPush(ctx));
                          ctx.cmd.dispatch(1);
                      });
    };
    // Once, after the last one: a quad per touched tile.
    auto addSoftwareMerge = [&]() {
        graph.addPass("Software raster merge", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(swTileArgs, ResourceState::IndirectArgument);
                          b.read(swTileList);
                          b.write(swPixels);
                          b.colorAttachment(visBuffer, LoadOp::Load, vec4(0.0f));
                          b.depthAttachment(depth, LoadOp::Load, 0.0f);
                      },
                      [rp, swPush, swTileArgs](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.swMerge);
                          ctx.cmd.pushConstants(swPush(ctx));
                          const BufferHandle args = ctx.buffer(swTileArgs);
                          ctx.cmd.drawIndirectCount(args, 0, args, 16, 1);
                      });
    };

    {
        CullPass early{cullBase, earlyLists, visibility, cullStats, {}, 1, clusterList};
        early.push.mode = occlusion ? gpu::kCullModeEarly : gpu::kCullModeAll;
        early.push.flags |= gpu::kCullStats | gpu::kCullClearStats | (occlusion ? 0u : gpu::kCullWriteVisibility) |
                            (visibilityBuffer ? gpu::kCullClearClusters : 0u);
        early.push.bins = gpu::kCameraBins;
        addCullPass(occlusion ? "Cull (early)" : "Cull", RGQueue::Graphics, early);
    }
    const char* earlyName = visibilityBuffer ? (occlusion ? "Visibility (early)" : "Visibility")
                                             : (occlusion ? "Depth prepass (early)" : "Depth prepass");
    addDepthPass(earlyName, earlyLists, LoadOp::Clear, meshletFlags, {});
    if (softwareRaster) {
        addSoftwareRaster(occlusion ? "Software raster (early)" : "Software raster",
                          occlusion ? "Software raster reset (early)" : "Software raster reset", true);
    }

    if (occlusion) {
        // Hi-Z pyramid: mip 0 from the depth buffer, then each mip from the previous one.
        const u32 minSampler = device.bindlessIndex(r.minSampler);
        graph.addPass("Hi-Z pyramid", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(depth);
                          b.read(hiz); // smaller mips are sampled while the next is written
                          b.write(hiz);
                      },
                      [rp, depth, hiz, hizWidth, hizHeight, hizMips, minSampler](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.hiz);
                          const TextureHandle pyramid = ctx.texture(hiz);
                          for (u32 mip = 0; mip < hizMips; ++mip) {
                              if (mip > 0) {
                                  ctx.cmd.barrier(pyramid, ResourceState::ShaderReadWrite); // previous mip written
                              }
                              gpu::HizPush push{};
                              push.source = mip == 0 ? ctx.sampledIndex(depth) : ctx.sampledIndex(hiz);
                              push.sampler = minSampler;
                              push.target = ctx.storageIndex(hiz, mip);
                              push.sourceLod = mip == 0 ? 0.0f : static_cast<f32>(mip - 1);
                              push.size = uvec2(std::max(1u, hizWidth >> mip), std::max(1u, hizHeight >> mip));
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch(groups(push.size.x), groups(push.size.y));
                          }
                      });

        CullPass late{cullBase, lateLists, visibility, cullStats, hiz, 1};
        late.push.mode = gpu::kCullModeLate;
        late.push.flags |= gpu::kCullStats | gpu::kCullOcclusion;
        late.push.bins = gpu::kCameraBins;
        addCullPass("Cull (late)", RGQueue::Graphics, late);
        addDepthPass(visibilityBuffer ? "Visibility (late)" : "Depth prepass (late)", lateLists, LoadOp::Load,
                     meshletFlags | gpu::kDrawOcclusion, hiz);
        if (softwareRaster) {
            addSoftwareRaster("Software raster (late)", "Software raster reset (late)", false);
        }
    }
    if (softwareRaster) {
        addSoftwareMerge();
    }

    // Shadow casters (async compute, overlapping the depth prepass): frustum culling per cascade.
    {
        CullPass shadow{cullBase, shadowLists, {}, {}, {}, cascadeCount};
        shadow.push.mode = gpu::kCullModeAll;
        shadow.push.firstView = 1;
        shadow.push.bins = gpu::kShadowBins;
        addCullPass("Cull (shadows)", asyncQueue, shadow);
    }

    // Linear view depth: read by SSAO (on the compute queue) and TAA.
    const RGTexture viewDepth =
        graph.createTexture("View depth", {.width = width, .height = height, .format = kViewDepthFormat});
    graph.addPass("View depth", RGQueue::Graphics,
                  [&](RGBuilder& b) {
                      b.read(depth);
                      b.write(viewDepth);
                  },
                  [rp, depth, viewDepth, frameAddress, size](RGContext& ctx) {
                      ctx.cmd.bindPipeline(rp->pipelines.viewDepth);
                      gpu::SsaoPush push{};
                      push.frame = frameAddress;
                      push.source = ctx.sampledIndex(depth);
                      push.target = ctx.storageIndex(viewDepth);
                      push.size = size;
                      ctx.cmd.pushConstants(push);
                      ctx.cmd.dispatch(groups(size.x), groups(size.y));
                  });

    // SSAO (async compute): runs alongside the shadow cascades.
    RGTexture ao;
    if (settings.ssao) {
        const RGTexture aoRaw = graph.createTexture("SSAO (noisy)", {.width = width, .height = height, .format = kAoFormat});
        ao = graph.createTexture("SSAO", {.width = width, .height = height, .format = kAoFormat});
        const f32 radius = settings.ssaoRadius;
        const f32 intensity = settings.ssaoIntensity;
        graph.addPass("SSAO", asyncQueue,
                      [&](RGBuilder& b) {
                          b.read(viewDepth);
                          b.write(aoRaw);
                      },
                      [rp, viewDepth, aoRaw, frameAddress, size, radius, intensity](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.ssao);
                          gpu::SsaoPush push{};
                          push.frame = frameAddress;
                          push.source = ctx.sampledIndex(viewDepth);
                          push.target = ctx.storageIndex(aoRaw);
                          push.radius = radius;
                          push.intensity = intensity;
                          push.size = size;
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(size.x), groups(size.y));
                      });
        graph.addPass("SSAO blur", asyncQueue,
                      [&](RGBuilder& b) {
                          b.read(aoRaw);
                          b.read(viewDepth);
                          b.write(ao);
                      },
                      [rp, viewDepth, aoRaw, ao, frameAddress, size](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.ssaoBlur);
                          gpu::SsaoPush push{};
                          push.frame = frameAddress;
                          push.source = ctx.sampledIndex(aoRaw);
                          push.source2 = ctx.sampledIndex(viewDepth);
                          push.target = ctx.storageIndex(ao);
                          push.size = size;
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(size.x), groups(size.y));
                      });
    }

    // Screen-space GI (ssgi.slang): rays through the view depth pick up last frame's lit color (the
    // TAA history), so it needs TAA and a history. Half resolution; the shading upsamples it.
    const RGTexture taaHistoryPrev =
        settings.taa ? graph.importTexture("TAA history (last frame)", r.history[1 - r.historyIndex]) : RGTexture{};
    RGTexture gi;
    if (settings.ssgi && settings.taa && r.historyValid) {
        const uvec2 giSize((width + 1) / 2, (height + 1) / 2);
        const RGTexture giRaw = graph.createTexture("SSGI (noisy)", {.width = giSize.x, .height = giSize.y, .format = kHdrFormat});
        const RGTexture giPrev = graph.importTexture("SSGI history (last frame)", r.giHistory[1 - r.historyIndex]);
        const RGTexture giNext = graph.importTexture("SSGI history", r.giHistory[r.historyIndex]);
        gi = graph.createTexture("SSGI", {.width = giSize.x, .height = giSize.y, .format = kHdrFormat});
        gpu::SsgiPush base{};
        base.frame = frameAddress;
        base.sampler = clampSampler;
        base.radius = settings.ssgiRadius;
        base.thickness = settings.ssgiThickness;
        base.size = giSize;
        base.fullSize = size;
        const u32 giHistoryFlag = r.giHistoryValid ? gpu::kSsgiHistory : 0u;
        graph.addPass("SSGI trace", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(viewDepth);
                          b.read(depth);
                          b.read(taaHistoryPrev);
                          b.read(prefiltered);
                          b.read(irradiance); // DDGI fades to it outside the grid
                          readDdgi(b);
                          b.write(giRaw);
                      },
                      [rp, base, viewDepth, depth, taaHistoryPrev, giRaw, giSize](RGContext& ctx) {
                          gpu::SsgiPush push = base;
                          push.viewDepth = ctx.sampledIndex(viewDepth);
                          push.depth = ctx.sampledIndex(depth);
                          push.history = ctx.sampledIndex(taaHistoryPrev);
                          push.target = ctx.storageIndex(giRaw);
                          push.flags = gpu::kSsgiHistory; // the TAA history is valid (checked above)
                          ctx.cmd.bindPipeline(rp->pipelines.ssgiTrace);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(giSize.x), groups(giSize.y));
                      });
        graph.addPass("SSGI temporal", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(giRaw);
                          b.read(depth);
                          b.read(giPrev);
                          b.write(giNext);
                      },
                      [rp, base, giRaw, depth, giPrev, giNext, giSize, giHistoryFlag](RGContext& ctx) {
                          gpu::SsgiPush push = base;
                          push.source = ctx.sampledIndex(giRaw);
                          push.depth = ctx.sampledIndex(depth);
                          push.history = ctx.sampledIndex(giPrev);
                          push.target = ctx.storageIndex(giNext);
                          push.flags = giHistoryFlag;
                          ctx.cmd.bindPipeline(rp->pipelines.ssgiTemporal);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(giSize.x), groups(giSize.y));
                      });
        graph.addPass("SSGI blur", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(giNext);
                          b.write(gi);
                      },
                      [rp, base, giNext, gi, giSize](RGContext& ctx) {
                          gpu::SsgiPush push = base;
                          push.source = ctx.sampledIndex(giNext);
                          push.target = ctx.storageIndex(gi);
                          ctx.cmd.bindPipeline(rp->pipelines.ssgiBlur);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(giSize.x), groups(giSize.y));
                      });
        r.giHistoryValid = true;
    } else {
        r.giHistoryValid = false;
    }

    // Shadow cascades, all in one atlas (2x2 tiles).
    RGTexture shadowAtlas;
    graph.addPass("Shadow cascades", RGQueue::Graphics,
                  [&](RGBuilder& b) {
                      shadowAtlas = b.createTexture("Shadow atlas", {.width = atlasSize, .height = atlasSize, .format = kShadowFormat});
                      readSkinned(b);
                      b.read(shadowLists.args, ResourceState::IndirectArgument);
                      b.read(shadowLists.items, itemState);
                      b.depthAttachment(shadowAtlas, LoadOp::Clear, 1.0f);
                  },
                  [rp, shadowLists, cascadeCount, cascadeSize, meshShaders, listCapacity, drawBase,
                   meshletFlags](RGContext& ctx) {
                      const DrawPipelines& pipelines = meshShaders ? rp->pipelines.mesh : rp->pipelines.vertex;
                      for (u32 c = 0; c < cascadeCount; ++c) {
                          const f32 x = static_cast<f32>((c & 1) * cascadeSize);
                          const f32 y = static_cast<f32>((c >> 1) * cascadeSize);
                          ctx.cmd.setViewport(x, y, static_cast<f32>(cascadeSize), static_cast<f32>(cascadeSize));
                          ctx.cmd.setScissor(static_cast<i32>(x), static_cast<i32>(y), cascadeSize, cascadeSize);
                          gpu::DrawPush push = drawBase;
                          push.view = 1 + c; // task shaders cull meshlets against the cascade
                          push.cascade = c;
                          push.flags = meshletFlags;
                          for (u32 bin = 0; bin < gpu::kShadowBins; ++bin) {
                              drawList(ctx, shadowLists, c * gpu::kShadowBins + bin, listCapacity, meshShaders,
                                       pipelines.shadow[bin], push);
                          }
                          rp->stats.indirectCalls += gpu::kShadowBins;
                          // Blended casters: CPU culled, direct draws with the vertex shader.
                          if (!rp->transparentShadows[c].empty()) {
                              ctx.cmd.bindPipeline(rp->pipelines.shadowTransparent);
                              ctx.cmd.pushConstants(push);
                              for (const TransparentDraw& d : rp->transparentShadows[c]) {
                                  ctx.cmd.draw(d.vertexCount, 1, 0, d.drawIndex);
                              }
                          }
                      }
                  });

    // Shading (sun + cascaded shadows, clustered lights, IBL + SSAO), motion vectors and the sky:
    // a compute pass over the visibility buffer, or a forward main pass that draws everything again.
    RGTexture hdr;
    RGTexture velocity;
    if (visibilityBuffer) {
        hdr = graph.createTexture("HDR color", {.width = width, .height = height, .format = kHdrFormat});
        velocity = graph.createTexture("Motion vectors", {.width = width, .height = height, .format = kVelocityFormat});
        graph.addPass("Material resolve", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(visBuffer);
                          b.read(clusterList);
                          readSkinned(b);
                          b.read(shadowAtlas);
                          if (ao.isValid()) {
                              b.read(ao);
                          }
                          if (gi.isValid()) {
                              b.read(gi);
                          }
                          readDdgi(b);
                          b.read(clusters);
                          b.read(lightBuffer);
                          b.read(irradiance);
                          b.read(prefiltered);
                          b.read(brdfLut);
                          b.read(environment);
                          b.write(hdr);
                          b.write(velocity);
                      },
                      [rp, visBuffer, clusterList, hdr, velocity, frameAddress, drawsAddress, size](RGContext& ctx) {
                          gpu::ResolvePush push{};
                          push.frame = frameAddress;
                          push.draws = drawsAddress;
                          push.clusters = ctx.address(clusterList);
                          push.visibility = ctx.sampledIndex(visBuffer);
                          push.hdr = ctx.storageIndex(hdr);
                          push.velocity = ctx.storageIndex(velocity);
                          push.size = size;
                          ctx.cmd.bindPipeline(rp->pipelines.resolve);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(size.x), groups(size.y));
                      });
    } else {
        graph.addPass("Main pass", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          hdr = b.createTexture("HDR color", {.width = width, .height = height, .format = kHdrFormat});
                          velocity = b.createTexture("Motion vectors", {.width = width, .height = height, .format = kVelocityFormat});
                          readSkinned(b);
                          b.read(shadowAtlas);
                          if (ao.isValid()) {
                              b.read(ao);
                          }
                          if (gi.isValid()) {
                              b.read(gi);
                          }
                          readDdgi(b);
                          b.read(clusters);
                          b.read(lightBuffer);
                          b.read(irradiance);
                          b.read(prefiltered);
                          b.read(brdfLut);
                          b.read(environment);
                          // The same lists as the depth prepass (the task shaders repeat the same meshlet
                          // tests on the same data, so exactly the same triangles are drawn).
                          b.read(earlyLists.args, ResourceState::IndirectArgument);
                          b.read(earlyLists.items, itemState);
                          if (occlusion) {
                              b.read(lateLists.args, ResourceState::IndirectArgument);
                              b.read(lateLists.items, itemState);
                              b.read(hiz);
                          }
                          b.colorAttachment(hdr, LoadOp::Clear, vec4(0.0f, 0.0f, 0.0f, 1.0f));
                          b.colorAttachment(velocity, LoadOp::Clear, vec4(0.0f));
                          b.depthAttachment(depth, LoadOp::Load); // from the prepass
                      },
                      [rp, earlyLists, lateLists, occlusion, meshShaders, listCapacity, drawBase, meshletFlags,
                       frameAddress](RGContext& ctx) {
                          const DrawPipelines& pipelines = meshShaders ? rp->pipelines.mesh : rp->pipelines.vertex;
                          gpu::DrawPush push = drawBase;
                          for (u32 bin = 0; bin < gpu::kCameraBins; ++bin) {
                              push.flags = meshletFlags;
                              drawList(ctx, earlyLists, bin, listCapacity, meshShaders, pipelines.main[bin], push);
                              if (occlusion) {
                                  push.flags = meshletFlags | gpu::kDrawOcclusion;
                                  drawList(ctx, lateLists, bin, listCapacity, meshShaders, pipelines.main[bin], push);
                              }
                          }
                          rp->stats.indirectCalls += gpu::kCameraBins * (occlusion ? 2 : 1);
                          ctx.cmd.bindPipeline(rp->pipelines.sky);
                          ctx.cmd.pushConstants(gpu::SkyPush{frameAddress});
                          ctx.cmd.draw(3);
                      });
    }

    // Transparent pass: blended surfaces over the shaded opaque image (either path above), lit the
    // same way (sun + cascades, clustered lights, IBL; no SSAO). Depth is tested, not written, so
    // they hide behind opaque surfaces but never behind each other: the sort decides that.
    if (!r.transparentVisible.empty()) {
        graph.addPass("Transparent", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          readSkinned(b);
                          b.read(shadowAtlas);
                          if (ao.isValid()) {
                              b.read(ao); // not sampled, but the frame data points at it
                          }
                          if (gi.isValid()) {
                              b.read(gi); // likewise
                          }
                          readDdgi(b);
                          b.read(clusters);
                          b.read(lightBuffer);
                          b.read(irradiance);
                          b.read(prefiltered);
                          b.read(brdfLut);
                          b.read(environment);
                          b.colorAttachment(hdr, LoadOp::Load);
                          b.colorAttachment(velocity, LoadOp::Load);
                          b.depthAttachment(depth, LoadOp::Load);
                      },
                      [rp, drawBase](RGContext& ctx) {
                          gpu::DrawPush push = drawBase;
                          push.flags = 0;
                          PipelineHandle bound;
                          auto bind = [&](PipelineHandle pipeline) {
                              if (pipeline != bound) {
                                  ctx.cmd.bindPipeline(pipeline);
                                  ctx.cmd.pushConstants(push);
                                  bound = pipeline;
                              }
                          };
                          for (const TransparentDraw& d : rp->transparentVisible) {
                              // vsMain: one vertex per index, firstInstance = the draw's index.
                              if (d.doubleSided) {
                                  bind(rp->pipelines.transparent[1]);
                                  ctx.cmd.draw(d.vertexCount, 1, 0, d.drawIndex);
                              }
                              bind(rp->pipelines.transparent[0]);
                              ctx.cmd.draw(d.vertexCount, 1, 0, d.drawIndex);
                          }
                      });
    }

    // Ray traced debug view: primary rays against the TLAS, shaded simply, over the shaded image.
    if (rtStructure.isValid() && (settings.debugView == DebugView::RayTraced || settings.debugView == DebugView::DdgiProbes)) {
        graph.addPass("Ray traced view", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(rtStructure);
                          b.read(environment);
                          b.read(irradiance);
                          readDdgi(b);
                          b.write(hdr);
                      },
                      [rp, hdr, frameAddress, size](RGContext& ctx) {
                          gpu::RayTracedPush push{};
                          push.frame = frameAddress;
                          push.target = ctx.storageIndex(hdr);
                          push.size = size;
                          ctx.cmd.bindPipeline(rp->pipelines.rayTraced);
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(size.x), groups(size.y));
                      });
    }

    // TAA: blend this frame into the history.
    RGTexture color = hdr;
    if (settings.taa) {
        const RGTexture historyPrev = taaHistoryPrev; // imported above (SSGI reads it too)
        const RGTexture historyNext = graph.importTexture("TAA history", r.history[r.historyIndex]);
        const u32 reset = r.historyValid ? 0u : 1u;
        graph.addPass("TAA", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(hdr);
                          b.read(velocity);
                          b.read(viewDepth);
                          b.read(historyPrev);
                          b.write(historyNext);
                      },
                      [rp, hdr, velocity, viewDepth, historyPrev, historyNext, frameAddress, clampSampler, reset,
                       size](RGContext& ctx) {
                          ctx.cmd.bindPipeline(rp->pipelines.taa);
                          gpu::TaaPush push{};
                          push.frame = frameAddress;
                          push.current = ctx.sampledIndex(hdr);
                          push.velocity = ctx.sampledIndex(velocity);
                          push.viewDepth = ctx.sampledIndex(viewDepth);
                          push.history = ctx.sampledIndex(historyPrev);
                          push.target = ctx.storageIndex(historyNext);
                          push.sampler = clampSampler;
                          push.reset = reset;
                          push.size = size;
                          ctx.cmd.pushConstants(push);
                          ctx.cmd.dispatch(groups(size.x), groups(size.y));
                      });
        color = historyNext;
        r.historyValid = true;
        r.historyIndex = 1 - r.historyIndex;
    } else {
        r.historyValid = false;
    }

    // Bloom: half-resolution mip chain, down then up.
    RGTexture bloom;
    if (settings.bloom) {
        const u32 bloomWidth = std::max(1u, width / 2);
        const u32 bloomHeight = std::max(1u, height / 2);
        const u32 mips = std::min(kBloomMips, mipCount(bloomWidth, bloomHeight));
        bloom = graph.createTexture("Bloom", {.width = bloomWidth, .height = bloomHeight, .mipLevels = mips, .format = kHdrFormat});
        graph.addPass("Bloom", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(color);
                          b.read(bloom); // its own smaller mips are sampled while the bigger ones are written
                          b.write(bloom);
                      },
                      [rp, color, bloom, size, mips, clampSampler, bloomWidth, bloomHeight](RGContext& ctx) {
                          auto mipSize = [&](u32 mip) {
                              return uvec2(std::max(1u, bloomWidth >> mip), std::max(1u, bloomHeight >> mip));
                          };
                          const TextureHandle bloomTexture = ctx.texture(bloom);
                          ctx.cmd.bindPipeline(rp->pipelines.bloomDown);
                          for (u32 mip = 0; mip < mips; ++mip) {
                              if (mip > 0) {
                                  ctx.cmd.barrier(bloomTexture, ResourceState::ShaderReadWrite); // previous mip written
                              }
                              const uvec2 source = mip == 0 ? size : mipSize(mip - 1);
                              gpu::BloomPush push{};
                              push.source = mip == 0 ? ctx.sampledIndex(color) : ctx.sampledIndex(bloom);
                              push.sampler = clampSampler;
                              push.target = ctx.storageIndex(bloom, mip);
                              push.karis = mip == 0 ? 1u : 0u;
                              push.sourceTexel = vec2(1.0f) / vec2(source);
                              push.sourceLod = mip == 0 ? 0.0f : static_cast<f32>(mip - 1);
                              push.size = mipSize(mip);
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch(groups(push.size.x), groups(push.size.y));
                          }
                          ctx.cmd.bindPipeline(rp->pipelines.bloomUp);
                          for (u32 mip = mips - 1; mip-- > 0;) {
                              ctx.cmd.barrier(bloomTexture, ResourceState::ShaderReadWrite);
                              gpu::BloomPush push{};
                              push.source = ctx.sampledIndex(bloom);
                              push.sampler = clampSampler;
                              push.target = ctx.storageIndex(bloom, mip);
                              push.sourceTexel = vec2(1.0f) / vec2(mipSize(mip + 1));
                              push.sourceLod = static_cast<f32>(mip + 1);
                              push.radius = 1.0f;
                              push.size = mipSize(mip);
                              ctx.cmd.pushConstants(push);
                              ctx.cmd.dispatch(groups(push.size.x), groups(push.size.y));
                          }
                      });
    }

    // Auto exposure: meter the scene, adapt over time.
    RGTexture exposure;
    if (settings.autoExposure) {
        exposure = graph.importTexture("Exposure", r.exposure);
        gpu::ExposurePush push{};
        push.sampler = clampSampler;
        push.reset = r.exposureReset ? 1u : 0u;
        push.minEv = settings.autoExposureMinEv;
        push.maxEv = settings.autoExposureMaxEv;
        push.speedUp = settings.autoExposureSpeed * 1.5f; // eyes adjust to brightness faster than to dark
        push.speedDown = settings.autoExposureSpeed;
        push.deltaTime = deltaTime;
        push.lowPercent = 0.1f;
        push.highPercent = 0.9f;
        r.exposureReset = false;
        graph.addPass("Auto exposure", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(color);
                          b.write(exposure);
                      },
                      [rp, color, exposure, push](RGContext& ctx) {
                          gpu::ExposurePush p = push;
                          p.source = ctx.sampledIndex(color);
                          p.target = ctx.storageIndex(exposure);
                          ctx.cmd.bindPipeline(rp->pipelines.exposure);
                          ctx.cmd.pushConstants(p);
                          ctx.cmd.dispatch(1);
                      });
    } else {
        r.exposureReset = true;
    }

    // Tonemap to the backbuffer.
    const gpu::TonemapPush tonemapSettings{0,
                                           clampSampler,
                                           static_cast<u32>(settings.tonemapper),
                                           device.isBackbufferSrgb() ? 0u : 1u,
                                           std::exp2(settings.exposureEv),
                                           0,
                                           settings.bloom ? settings.bloomStrength : 0.0f,
                                           ~0u};
    graph.addPass("Tonemap", RGQueue::Graphics,
                  [&](RGBuilder& b) {
                      b.read(color);
                      if (bloom.isValid()) {
                          b.read(bloom);
                      }
                      if (exposure.isValid()) {
                          b.read(exposure);
                      }
                      b.colorAttachment(backbuffer, LoadOp::DontCare);
                  },
                  [rp, color, bloom, exposure, tonemapSettings](RGContext& ctx) {
                      gpu::TonemapPush push = tonemapSettings;
                      push.hdrTexture = ctx.sampledIndex(color);
                      push.bloomTexture = bloom.isValid() ? ctx.sampledIndex(bloom) : push.hdrTexture;
                      push.exposureTexture = exposure.isValid() ? ctx.sampledIndex(exposure) : ~0u;
                      ctx.cmd.bindPipeline(rp->pipelines.tonemap);
                      ctx.cmd.pushConstants(push);
                      ctx.cmd.draw(3);
                  });

    // Culling stats back to the CPU; read when this frame slot comes around again.
    const RGBuffer statsReadback = graph.importBuffer("Cull stats (readback)", r.statsReadback[slot]);
    graph.addPass("Cull stats readback", RGQueue::Graphics,
                  [&](RGBuilder& b) {
                      b.read(cullStats, ResourceState::TransferSrc);
                      b.write(statsReadback, ResourceState::TransferDst);
                  },
                  [cullStats, statsReadback](RGContext& ctx) {
                      ctx.cmd.copyBuffer(ctx.buffer(cullStats), 0, ctx.buffer(statsReadback), 0, sizeof(gpu::CullStats));
                  });
    r.statsWritten[slot] = true;
    if (streamRequests) {
        const RGBuffer streamReadback =
            graph.importBuffer("Cluster stream requests (readback)", r.streamer->readbackBuffer());
        const u64 listBytes = gpu::kStreamRequestHeader + u64(r.streamer->requestCapacity()) * sizeof(u32);
        graph.addPass("Cluster stream requests readback", RGQueue::Graphics,
                      [&](RGBuilder& b) {
                          b.read(streamList, ResourceState::TransferSrc);
                          b.write(streamReadback, ResourceState::TransferDst);
                      },
                      [streamList, streamReadback, listBytes](RGContext& ctx) {
                          ctx.cmd.copyBuffer(ctx.buffer(streamList), 0, ctx.buffer(streamReadback), 0, listBytes);
                      });
        r.streamer->requestsRecorded();
    }

    graph.compile();

    // --- Cull views (the camera's needs the Hi-Z pyramid's bindless index) ------------------------
    cullViews[0].hizTexture = hiz.isValid() ? device.bindlessIndex(graph.texture(hiz)) : 0u;
    std::memcpy(device.mappedData(r.viewBuffers[slot]), cullViews.data(), sizeof(cullViews));

    // --- Frame constants (they need the graph's physical resources) -------------------------------
    gpu::FrameData frame{};
    frame.view = view;
    frame.proj = proj;
    frame.viewProj = proj * view;
    frame.invViewProj = glm::inverse(frame.viewProj);
    frame.viewProjNoJitter = viewProjNoJitter;
    frame.prevViewProjNoJitter = prevViewProj;
    frame.invViewProjNoJitter = glm::inverse(viewProjNoJitter);
    for (u32 c = 0; c < gpu::kMaxCascades; ++c) {
        frame.cascadeViewProj[c] = cascadeViewProj[c];
    }
    frame.cascadeSplits = cascadeSplits;
    frame.cascadeTexelWorld = cascadeTexelWorld;
    frame.cameraPosition = camera.position;
    frame.time = std::chrono::duration<f32>(now - r.startTime).count();
    frame.sunDirection = sunDir;
    frame.sunIntensity = scene.sun.intensity;
    frame.sunColor = scene.sun.color;
    frame.iblIntensity = settings.iblIntensity;
    frame.irradianceMap = device.bindlessIndex(r.irradiance);
    frame.prefilteredMap = device.bindlessIndex(r.prefiltered);
    frame.brdfLut = device.bindlessIndex(r.brdfLut);
    frame.prefilteredMipCount = kPrefilterMips;
    frame.shadowMap = device.bindlessIndex(graph.texture(shadowAtlas));
    frame.linearSampler = device.bindlessIndex(r.linearSampler);
    frame.clampSampler = clampSampler;
    frame.shadowSampler = device.bindlessIndex(r.shadowSampler);
    frame.shadowNormalBias = settings.shadowNormalBias;
    frame.shadowTexelSize = 1.0f / static_cast<f32>(atlasSize);
    frame.debugView = static_cast<u32>(settings.debugView);
    frame.skyMap = device.bindlessIndex(r.environment);
    frame.viewportSize = vec2(size);
    frame.proceduralSky = r.equirect.isValid() ? 0u : 1u;
    frame.skyIntensity = settings.skyIntensity;
    frame.jitter = jitter;
    frame.frameIndex = static_cast<u32>(r.frameCounter);
    frame.cascadeCount = cascadeCount;
    frame.nearPlane = nearPlane;
    frame.shadowDistance = shadowDistance;
    frame.aoTexture = ao.isValid() ? device.bindlessIndex(graph.texture(ao)) : device.bindlessIndex(r.whiteTexture);
    frame.giTexture = gi.isValid() ? device.bindlessIndex(graph.texture(gi)) : gpu::kNoTexture;
    frame.rtInstances = r.rtThisFrame ? r.rtScene->instancesAddress() : 0;
    frame.scene = r.rtThisFrame ? r.rtScene->sceneIndex() : gpu::kNoTexture;
    frame.ddgiIrradiance = ddgiOn ? device.bindlessIndex(r.ddgi.irradiance[r.ddgi.index]) : gpu::kNoTexture;
    frame.ddgiDepth = ddgiOn ? device.bindlessIndex(r.ddgi.depth[r.ddgi.index]) : gpu::kNoTexture;
    frame.ddgiOrigin = r.ddgi.origin;
    frame.ddgiSpacing = r.ddgi.spacing;
    frame.ddgiCounts = r.ddgi.counts;
    frame.ddgiTilesPerRow = r.ddgi.tilesPerRow;
    frame.ddgiNormalBias = 0.05f * r.ddgi.spacing.x;
    frame.ddgiViewBias = 0.2f * r.ddgi.spacing.x;
    frame.ddgiMaxDistance = 1.5f * glm::length(r.ddgi.spacing);
    frame.ddgiProbeOffsets = ddgiOn ? device.deviceAddress(r.ddgi.offsets) : 0;
    frame.ddgiMinFrontDistance = 0.3f * r.ddgi.spacing.x;
    // The atlases just written become next frame's history.
    if (ddgiOn) {
        r.ddgi.index = 1 - r.ddgi.index;
    }
    r.ddgi.valid = ddgiOn;
    frame.lights = device.deviceAddress(r.lightBuffers[slot]);
    frame.clusters = device.deviceAddress(graph.buffer(clusters));
    frame.lightCount = lightCount;
    frame.clusterStride = kClusterStride;
    const f32 logDepthRange = std::log(kClusterFar / nearPlane);
    frame.clusterScale = static_cast<f32>(kClusterGrid.z) / logDepthRange;
    frame.clusterBias = -static_cast<f32>(kClusterGrid.z) * std::log(nearPlane) / logDepthRange;
    frame.clusterGrid = kClusterGrid;
    frame.clusterFar = kClusterFar;
    if (streamRequests) {
        frame.streamRequests = device.deviceAddress(r.streamer->requestBuffer());
        frame.streamFrames = device.deviceAddress(r.streamer->frameWordBuffer());
        frame.streamCapacity = r.streamer->requestCapacity();
        frame.streamFrame = r.streamer->streamFrame();
    }
    std::memcpy(device.mappedData(frameBuffer), &frame, sizeof(frame));

    graph.execute(cmd);
}

void Renderer::recordCapture(CommandList& cmd)
{
    Impl& r = *m_impl;
    Device& device = r.device;
    if (!r.capturePath.empty() && !r.capturePending) {
        const u32 width = device.backbufferWidth();
        const u32 height = device.backbufferHeight();
        const u64 size = static_cast<u64>(width) * height * 4;
        if (!r.captureBuffer.isValid() || device.bufferSize(r.captureBuffer) < size) {
            device.destroyBuffer(r.captureBuffer);
            r.captureBuffer = device.createBuffer(
                {.size = size, .usage = BufferUsage::TransferDst, .memory = MemoryType::Readback, .debugName = "Capture"});
        }
        cmd.barrier(device.backbuffer(), ResourceState::TransferSrc);
        cmd.copyTextureToBuffer(device.backbuffer(), r.captureBuffer);
        r.captureWidth = width;
        r.captureHeight = height;
        r.capturePending = true;
    }
}

bool Renderer::reloadChangedShaders()
{
    Impl& r = *m_impl;
    const auto now = std::chrono::steady_clock::now();
    if (now - r.lastShaderPoll < std::chrono::milliseconds(500)) {
        return false;
    }
    r.lastShaderPoll = now;
    if (r.shaders.poll().empty()) {
        return false;
    }
    if (!r.createPipelines()) {
        return false;
    }
    r.environmentDirty = true; // the IBL shaders may have changed
    r.brdfLutDirty = true;
    return true;
}

const std::string& Renderer::shaderError() const
{
    return m_impl->shaders.lastError();
}

void Renderer::requestCapture(const std::filesystem::path& path)
{
    m_impl->capturePath = path;
}

void Renderer::finishCapture()
{
    m_impl->writeCapture();
}

RenderSettings& Renderer::settings()
{
    return m_impl->settings;
}

const RenderStats& Renderer::stats() const
{
    return m_impl->stats;
}

} // namespace ember::render
