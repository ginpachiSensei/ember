#pragma once

// The engine: owns every service (window, GPU device, renderer, jobs, assets) and the world, and
// runs the frame loop. Programs don't create one; they implement Application and call run(), which
// passes the Engine to each hook. There is no global instance.

#include "ember/asset/AssetManager.h"
#include "ember/core/Jobs.h"
#include "ember/platform/Window.h"
#include "ember/render/Renderer.h"
#include "ember/rhi/Device.h"
#include "ember/runtime/Application.h"
#include "ember/runtime/EngineDesc.h"
#include "ember/runtime/World.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace ember::runtime {

// GPU time of one render graph pass: smoothed for display, every sample kept for the logGpuTimes
// report, which uses the median (a mean is skewed by the odd frame where Windows time-slices the GPU).
struct PassTime {
    std::string name;
    rhi::QueueType queue = rhi::QueueType::Graphics;
    u32 depth = 0;
    f32 smoothedMs = 0.0f;
    std::vector<f32> samples; // only with EngineDesc::logGpuTimes, after loading
    bool seen = false;        // in the latest timings
};

class RemoteControl;

struct EngineStats {
    std::array<f32, 120> frameTimesMs{}; // ring buffer; frameTimeIndex = the oldest
    usize frameTimeIndex = 0;
    std::vector<PassTime> passTimes;
    u32 settledFrames = 0; // frames rendered while no asset was loading
};

class Engine {
public:
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    platform::Window& window() { return *m_window; }
    rhi::Device& device() { return *m_device; }
    render::Renderer& renderer() { return *m_renderer; }
    JobSystem& jobs() { return *m_jobs; }
    asset::AssetManager& assets() { return *m_assets; }
    World& world() { return m_world; }

    const EngineDesc& desc() const { return m_desc; }
    const EngineStats& stats() const { return m_stats; }

    void requestScreenshot() { m_screenshotRequested = true; } // of this frame, into desc().screenshotDir
    void requestQuit() { m_quitRequested = true; }              // the loop ends after this frame
    bool assetsSettled() const; // nothing is loading or being copied to the GPU

private:
    friend int run(Application& app, const EngineDesc& desc);

    Engine(); // out of line, like the destructor: RemoteControl is incomplete here
    bool init(const EngineDesc& desc);
    void loop(Application& app);
    void renderFrame();
    void updateStats(f32 dt);
    void logPassTimes();
    void shutdown(); // safe after a failed init

    EngineDesc m_desc;
    std::unique_ptr<platform::Window> m_window;
    std::unique_ptr<rhi::Device> m_device;
    std::unique_ptr<render::Renderer> m_renderer;
    std::unique_ptr<JobSystem> m_jobs;
    std::unique_ptr<asset::AssetManager> m_assets;
    World m_world;
    std::unique_ptr<RemoteControl> m_remote; // with EngineDesc::remotePort
    EngineStats m_stats;
    bool m_imguiReady = false;
    bool m_screenshotRequested = false;
    bool m_quitRequested = false;
};

} // namespace ember::runtime
