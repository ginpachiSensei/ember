#pragma once

#include "ember/asset/AssetManager.h"
#include "ember/core/Jobs.h"
#include "ember/core/Memory.h"
#include "ember/platform/Window.h"
#include "ember/render/Renderer.h"
#include "ember/rhi/Device.h"
#include "ember/scene/Scene.h"

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace sandbox {

using namespace ember;

// Built-in procedural models aren't file assets; they're registered under fixed Guids.
inline constexpr Guid kTestSceneModel{0x00000000000e3be4ull, 0x0000000000000001ull};
inline constexpr Guid kStressSphereModel{0x00000000000e3be4ull, 0x0000000000000002ull}; // for the stress scene
inline constexpr Guid kStressBoxModel{0x00000000000e3be4ull, 0x0000000000000003ull};
inline bool isBuiltInModel(const Guid& guid)
{
    return guid.high == kTestSceneModel.high;
}

struct Options {
    std::filesystem::path scenePath;
    std::filesystem::path capture;
    u32 captureFrames = 5;
    bool captureUi = false;
    bool validation = true;
    bool useHdr = false;
    std::optional<std::array<f32, 5>> camera;
    std::optional<std::array<f32, 2>> sun;
    u32 debugView = 0;
    bool meshShaders = true;
    bool frustumCulling = true;
    bool occlusionCulling = true;
    bool meshletCulling = true;
    bool visibilityBuffer = true;
    bool asyncCompute = true;
    bool vsync = true;
    u32 stressGrid = 0;    // > 0: build the stress scene (n x n city blocks) instead of the default one
    bool logGpuTimes = false; // log each pass's average GPU time at exit
};

struct FlyCamera {
    f32 speed = 3.0f; // meters per second
    void update(render::Camera& camera, platform::Window& window, f32 dt);
};

// GPU time of one render graph pass: smoothed for display, every sample kept for the --gpu-times
// log, which reports the median (a mean is skewed by the odd frame where Windows time-slices the GPU).
struct PassTime {
    std::string name;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    u32 depth = 0;
    f32 smoothedMs = 0.0f;
    std::vector<f32> samples; // only with --gpu-times, after loading
    bool seen = false;        // in the latest timings
};

// GPU copy of a model asset, re-uploaded when the asset manager reports a new version (hot reload).
// A new version is uploaded into `pending` while `handle` keeps drawing; they swap once it's on the GPU.
struct LoadedModel {
    render::ModelHandle handle;
    u32 version = 0;
    render::ModelHandle pending;
    u32 pendingVersion = 0;
    bool usedThisFrame = false;
};

struct App {
    Options options;
    std::unique_ptr<platform::Window> window;
    std::unique_ptr<rhi::Device> device;
    std::unique_ptr<render::Renderer> renderer;
    std::unique_ptr<JobSystem> jobs;
    std::unique_ptr<asset::AssetManager> assets;

    scene::Scene scene;
    scene::Entity selected = scene::kNullEntity;
    std::unordered_map<Guid, LoadedModel> models;
    render::RenderScene renderScene;
    FlyCamera fly;

    Guid environmentAsset;
    u32 environmentVersion = 0;
    bool useHdr = false;
    bool environmentApplied = false;

    bool requestScreenshot = false;
    std::array<f32, 120> frameTimesMs{};
    usize frameTimeIndex = 0;
    std::vector<PassTime> passTimes;
};

void buildDefaultScene(App& app);
void buildStressScene(App& app, u32 grid);
void setSunAngles(App& app, f32 azimuthDegrees, f32 elevationDegrees);
void drawEditor(App& app);

} // namespace sandbox
