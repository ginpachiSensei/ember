#pragma once

#include "ember/core/Math.h"
#include "ember/core/Memory.h"
#include "ember/core/SlotMap.h"
#include "ember/rhi/Device.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ember::asset {
struct Model;
struct HdrImage;
} // namespace ember::asset

namespace ember::render {

struct Camera {
    vec3 position{0.0f, 1.0f, 3.0f};
    f32 yaw = 0.0f;   // radians; 0 looks down -Z
    f32 pitch = 0.0f; // radians; positive looks up
    f32 verticalFov = glm::radians(60.0f);
    f32 nearPlane = 0.05f;

    vec3 forward() const;
    vec3 right() const;
    mat4 view() const;
};

struct DirectionalLight {
    vec3 direction = glm::normalize(vec3(0.4f, 0.8f, 0.3f)); // points towards the light
    vec3 color{1.0f, 0.96f, 0.9f};
    f32 intensity = 6.0f;
};

struct ModelTag;
using ModelHandle = Handle<ModelTag>;

inline constexpr u32 kNoPose = 0xffffffffu;

struct RenderInstance {
    ModelHandle model;
    mat4 transform{1.0f};
    u64 id = 0; // stable across frames (e.g. the entity), for motion vectors; 0 = no motion
    // Animated models: where this instance's pose starts in RenderScene::poses. The pose is the
    // model-space matrix of every node of the model's rig, then the joint matrices of every skin
    // (skin s at nodeCount + skins[s].firstJoint). kNoPose: the cooked rest pose.
    u32 pose = kNoPose;
};

enum class LightType : u32 { Point, Spot };

// A point or spot light. Shaded with clustered forward lighting, so there can be many of them.
struct LocalLight {
    LightType type = LightType::Point;
    vec3 position{0.0f};
    vec3 direction{0.0f, 0.0f, -1.0f}; // spot lights shine this way
    vec3 color{1.0f};
    f32 intensity = 10.0f; // candela-like: radiance at 1 m
    f32 range = 8.0f;      // no light beyond this distance
    f32 innerAngle = glm::radians(20.0f); // spot cone: full intensity inside...
    f32 outerAngle = glm::radians(30.0f); // ...fading to zero here
};

// Everything the renderer needs for one frame: a flat snapshot, filled in by the game side.
// The renderer never looks at game objects directly.
struct RenderScene {
    Camera camera;
    DirectionalLight sun;
    std::vector<RenderInstance, memory::TrackedAllocator<RenderInstance, memory::Tag::Render>> instances;
    std::vector<LocalLight, memory::TrackedAllocator<LocalLight, memory::Tag::Render>> lights;
    std::vector<mat4, memory::TrackedAllocator<mat4, memory::Tag::Render>> poses; // see RenderInstance::pose
};

enum class Tonemapper : u32 { None, Reinhard, Aces, AgX, PbrNeutral };
enum class DebugView : u32 {
    Lit,
    BaseColor,
    Normals,
    Roughness,
    Metallic,
    Occlusion,
    Shadow,
    Cascades,
    AmbientOcclusion,
    LightComplexity, // lights per cluster
    Meshlets,        // a color per meshlet (mesh shaders) or per draw (indirect draws)
    Triangles,       // a color per triangle (visibility buffer; forward shows meshlets)
    LodLevels,       // a color per cluster LOD level (grey = full detail)
    MotionVectors,   // screen motion since last frame: grey = still, red/green = x/y (use with --no-taa)
    Rasterizer,      // visibility buffer: which rasterizer drew the pixel (blue = hardware, orange = software)
    GlobalIllumination, // diffuse irradiance: screen-space GI, or the irradiance map x SSAO without it
    RayTraced,          // primary rays against the ray tracing scene (devices with ray queries)
    DdgiProbes,         // the ray traced view plus the DDGI probes (red: inactive, inside geometry)
};

struct RenderSettings {
    // Exposure in stops (EV). Auto exposure on: added on top of the metered exposure (compensation).
    f32 exposureEv = 0.0f;
    bool autoExposure = true;
    f32 autoExposureMinEv = -8.0f;
    f32 autoExposureMaxEv = 6.0f;
    f32 autoExposureSpeed = 2.0f;
    Tonemapper tonemapper = Tonemapper::AgX;
    DebugView debugView = DebugView::Lit;
    f32 iblIntensity = 1.0f;
    f32 skyIntensity = 1.0f;

    // Cascaded shadow maps.
    u32 shadowMapSize = 2048;      // per cascade; the atlas is 2x2 cascades
    u32 cascadeCount = 4;
    f32 shadowDistance = 40.0f;    // meters; no sun shadows beyond
    f32 cascadeSplitLambda = 0.75f; // 0 = even splits, 1 = logarithmic
    f32 shadowBiasConstant = 1.5f; // depth bias in depth-buffer units
    f32 shadowBiasSlope = 2.0f;
    f32 shadowNormalBias = 1.5f;   // in shadow-map texels

    bool ssao = true;
    f32 ssaoRadius = 0.6f;   // meters
    f32 ssaoIntensity = 1.0f;
    // Screen-space GI: diffuse bounce light from what is on screen, in place of the irradiance map
    // and SSAO. Needs TAA (it reads last frame's image).
    bool ssgi = true;
    f32 ssgiRadius = 3.0f;    // longest ray, meters
    f32 ssgiThickness = 0.3f; // how deep a surface is assumed to be behind the depth buffer, meters
    // DDGI: ray traced irradiance probes in cascades around the camera (devices with ray queries).
    // Lights what SSGI can't see (its misses, transparent surfaces) and replaces the irradiance map.
    bool ddgi = true;
    u32 ddgiRaysPerProbe = 128;        // per probe update, up to 256
    u32 ddgiCascades = 4;              // up to 4, each twice as coarse as the one before
    f32 ddgiSpacing = 0.35f;           // the finest cascade's, meters
    uvec3 ddgiProbeCounts{16, 8, 16};  // per cascade
    f32 ddgiHysteresis = 0.97f; // how much of last frame's irradiance a probe keeps
    bool ddgiRelocation = true; // move probes out of geometry and away from surfaces
    bool taa = true;
    bool bloom = true;
    f32 bloomStrength = 0.04f;

    // GPU-driven rendering: culling runs on the GPU and writes the draw commands.
    bool meshShaders = true;      // task + mesh shaders if the GPU has them; otherwise indirect draws
    bool frustumCulling = true;   // skip draws (and meshlets) outside the view
    bool occlusionCulling = true; // two-pass Hi-Z: skip what's hidden behind last frame's visible set
    bool meshletCulling = true;   // mesh shaders: also cull each meshlet (frustum, back-facing, occluded)
    // Visibility buffer (needs mesh shaders): one geometry pass writes depth + a triangle id per
    // pixel, then a compute pass shades each pixel once. Off: depth prepass + forward main pass.
    bool visibilityBuffer = true;
    // Cluster LOD (needs mesh shaders): each meshlet is drawn at the coarsest level of its model's
    // LOD DAG whose error stays under lodErrorPixels on screen. Off: always full detail.
    bool clusterLod = true;
    f32 lodErrorPixels = 1.0f;
    // Software rasterizer (visibility buffer; needs 64-bit buffer atomics): meshlets whose triangles
    // are smaller than swRasterPixels on screen (estimated edge length) are rasterized by a compute
    // shader, which beats the hardware rasterizer on pixel-sized triangles. Larger thresholds send
    // more work its way; past a couple of pixels the hardware is faster (docs/design/software-raster.md).
    bool softwareRaster = true;
    f32 swRasterPixels = 1.0f;
    // Cluster streaming (mesh shaders): models keep only the DAG groups their cuts use in a page pool
    // of streamingPoolMb, loading finer ones on demand. Decided when a model is uploaded.
    bool clusterStreaming = true;
    f32 streamingPoolMb = 64.0f;

    // Light culling, shadow culling and SSAO run on the compute queue, overlapping graphics work.
    // Off: they run on the graphics queue, which makes per-pass GPU times add up (no overlap).
    bool asyncCompute = true;
};

struct RenderStats {
    usize frameMemoryUsed = 0; // the renderer's per-frame scratch
    usize frameMemoryCapacity = 0;
    u32 draws = 0;            // mesh primitives handed to GPU culling (camera)
    u32 indirectCalls = 0;    // indirect draw calls recorded, all passes
    u32 lights = 0;
    u32 environmentBakes = 0; // image-based lighting bakes since start (async compute)
    bool meshShaders = false; // which path drew the frame
    bool visibilityBuffer = false;
    bool clusterLod = false;
    u32 clusterCapacity = 0;  // visibility buffer: room in the visible cluster list (every meshlet of every draw)
    bool softwareRaster = false;

    // GPU culling results, read back from the GPU (so a couple of frames old). Camera only.
    u32 drawsEarly = 0;          // drawn in the first pass (visible last frame)
    u32 drawsLate = 0;           // drawn in the second pass (just became visible)
    u32 drawsFrustumCulled = 0;
    u32 drawsOccluded = 0;
    u32 meshletsDrawn = 0;       // (mesh shaders) depth prepass, both passes
    u32 meshletsFrustumCulled = 0;
    u32 meshletsBackfacing = 0;
    u32 meshletsOccluded = 0;
    u32 triangles = 0;
    u32 swMeshlets = 0;          // of meshletsDrawn: rasterized in software
    u32 swTriangles = 0;         // of triangles

    // Cluster streaming (this frame).
    u32 rtInstances = 0;  // in this frame's TLAS
    u32 rtBlasBuilds = 0; // models whose BLASes were built this frame
    u64 rtTriangles = 0;  // proxy triangles of the models with built BLASes
    uvec3 ddgiProbes{0};        // DDGI probes per cascade (0: off)
    f32 ddgiSpacing = 0.0f;     // the finest cascade's, meters
    u32 ddgiCascades = 0;
    u32 ddgiUpdatedProbes = 0;  // probes updated this frame
    u32 streamedModels = 0;
    u32 streamedGroups = 0;   // DAG groups of the streamed models
    u32 residentGroups = 0;
    u32 loadingGroups = 0;    // pages being read or copied in
    u64 streamingPoolBytes = 0;
    u64 streamingPoolUsed = 0;
    u64 streamingPageBytes = 0; // every page of the streamed models
    u32 streamingRequests = 0;  // groups the cuts drew or wanted (a few frames ago)
    u64 streamingLoadedBytes = 0; // since startup
    u64 streamingEvictions = 0;   // since startup

    // Alpha-blended draws: culled and sorted on the CPU, this frame.
    u32 transparentDraws = 0; // in the scene
    u32 transparentDrawn = 0; // in the camera frustum

    // GPU skinning, this frame.
    u32 skinnedDraws = 0;    // skinning dispatches (one per primitive of a skinned instance)
    u32 skinnedVertices = 0;
};

struct RendererDesc {
    // Where compiled .spv files live, and where their .slang sources are (for hot reload).
    // Empty = the paths baked in at build time.
    std::filesystem::path shaderBinaryDir;
    std::filesystem::path shaderSourceDir;
};

class RenderGraph;

class Renderer {
public:
    static std::unique_ptr<Renderer> create(rhi::Device& device, const RendererDesc& desc = {});
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Starts copying a model's geometry, materials and textures to the GPU on the transfer queue
    // and returns at once. The model isn't drawn until the copy finishes (see isModelReady).
    ModelHandle uploadModel(const asset::Model& model);
    bool isModelReady(ModelHandle model) const;
    u32 pendingUploads() const; // models still being copied
    void destroyModel(ModelHandle model);
    // Bounds of the model's own scene (before the instance transform).
    void modelBounds(ModelHandle model, vec3& outMin, vec3& outMax) const;

    // nullptr = the procedural sky (follows the sun); otherwise an equirectangular HDR image.
    void setEnvironment(const asset::HdrImage* hdr);

    // Records the whole frame into `cmd`, ending with the image in the backbuffer.
    // ImGui (if any) can be drawn on top afterwards.
    void render(rhi::CommandList& cmd, const RenderScene& scene);

    // Recompiles shaders whose source changed since the last call and rebuilds their pipelines.
    // Cheap when nothing changed. Returns true if anything was reloaded.
    bool reloadChangedShaders();
    const std::string& shaderError() const; // last compile error, empty if none

    // Saves a frame as a PNG: requestCapture(), then recordCapture(cmd) as the last thing in a frame
    // (after any UI). The file is written by the next render() call or finishCapture().
    void requestCapture(const std::filesystem::path& path);
    void recordCapture(rhi::CommandList& cmd); // no-op unless a capture was requested
    void finishCapture(); // call after Device::waitIdle() to write a pending capture immediately

    RenderSettings& settings();
    const RenderStats& stats() const;
    const RenderGraph& graph() const; // the last frame's compiled render graph (for the editor)

    struct Impl;

private:
    explicit Renderer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace ember::render
