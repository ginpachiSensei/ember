#include "ember/runtime/Engine.h"

#include "RemoteControl.h"

#include "ember/core/Log.h"
#include "ember/core/Profile.h"
#include "ember/debugui/Theme.h"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <thread>

namespace ember::runtime {

namespace {

std::filesystem::path screenshotName()
{
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    char name[64];
    std::strftime(name, sizeof(name), "ember-%Y%m%d-%H%M%S.png", &local);
    return name;
}

} // namespace

Engine::Engine() = default;

Engine::~Engine()
{
    shutdown();
}

bool Engine::init(const EngineDesc& desc)
{
    m_desc = desc;
    m_window = platform::Window::create(
        {.title = desc.title, .width = desc.width, .height = desc.height, .display = desc.display});
    if (!m_window) {
        return false;
    }
    rhi::DeviceDesc deviceDesc;
    deviceDesc.window = m_window->nativeHandle();
    deviceDesc.width = m_window->width();
    deviceDesc.height = m_window->height();
    deviceDesc.vsync = desc.vsync;
#if defined(EMBER_DEBUG)
    deviceDesc.enableValidation = desc.validation;
#endif
    m_device = rhi::Device::create(deviceDesc);
    if (!m_device) {
        return false;
    }
    m_renderer = render::Renderer::create(*m_device);
    if (!m_renderer) {
        return false;
    }
    m_renderer->settings() = desc.render;

    m_jobs = std::make_unique<JobSystem>();
    m_assets = std::make_unique<asset::AssetManager>(
        asset::AssetManagerDesc{.contentDir = desc.contentDir, .cookedDir = desc.cookedDir, .cookerExe = desc.cookerExe},
        *m_jobs);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    debugui::applyTheme({
        .fontDirectory = (desc.contentDir / "fonts").string(),
        .fontSize = 16.0f,
        .dpiScale = m_window->displayScale(),
        .linearOutput = m_device->isBackbufferSrgb(),
    });
    m_window->initImGui();
    m_device->initImGui();
    m_imguiReady = true;
    return true;
}

// Services go in the reverse of their dependencies, whatever the order of the members.
void Engine::shutdown()
{
    m_remote.reset();
    if (m_device) {
        m_device->waitIdle();
    }
    if (m_renderer) {
        m_renderer->finishCapture();
        m_world.destroyModels(*m_renderer);
    }
    m_assets.reset(); // waits for loads in flight
    m_renderer.reset();
    if (m_imguiReady) {
        m_device->shutdownImGui();
        m_window->shutdownImGui();
        ImGui::DestroyContext();
        m_imguiReady = false;
    }
    m_jobs.reset();
    m_device.reset();
    m_window.reset();
}

bool Engine::assetsSettled() const
{
    return m_assets->loadsInFlight() == 0 && m_renderer->pendingUploads() == 0;
}

void Engine::loop(Application& app)
{
    auto lastTime = std::chrono::steady_clock::now();
    while (!m_quitRequested) {
        // 1. Platform: input and window events.
        m_window->pollEvents();
        if (m_window->shouldClose()) {
            break;
        }
        if (m_remote) {
            m_remote->update(*this);
        }
        if (m_window->isMinimized()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }
        if (m_window->consumeResized()) {
            m_device->resize(m_window->width(), m_window->height());
        }
        const auto now = std::chrono::steady_clock::now();
        const f32 dt = std::min(std::chrono::duration<f32>(now - lastTime).count(), 0.1f);
        lastTime = now;

        // 2. Finished asset loads and hot reload.
        m_assets->update();
        m_renderer->reloadChangedShaders();

        // 3. The game.
        app.onUpdate(*this, dt);
        if (m_remote) {
            m_remote->overrideCamera(*this);
        }
        // Automated captures step animations by a fixed 60 Hz, so the same frame count gives the same pose.
        m_world.updateAnimations(m_desc.capture.enabled() ? 1.0f / 60.0f : dt);

        // 4. Scene -> render snapshot.
        m_world.scene().updateTransforms(m_jobs.get());
        m_world.syncModels(*m_assets, *m_renderer);
        m_world.syncEnvironment(*m_assets, *m_renderer);
        m_world.extract();
        updateStats(dt);

        // 5. UI.
        m_device->beginImGuiFrame();
        m_window->beginImGuiFrame();
        ImGui::NewFrame();
        app.onImGui(*this);
        ImGui::Render();

        // 6. Render.
        renderFrame();
        EMBER_PROFILE_FRAME();
    }
}

void Engine::renderFrame()
{
    // Automated captures wait until every asset has finished loading.
    const bool settled = assetsSettled();
    const CaptureDesc& capture = m_desc.capture;
    if (m_window->wasKeyPressed(platform::Key::F12) || m_screenshotRequested) {
        m_renderer->requestCapture(m_desc.screenshotDir / screenshotName());
        m_screenshotRequested = false;
    }
    if (capture.enabled() && settled && m_stats.settledFrames + 1 >= capture.frames) {
        m_renderer->requestCapture(capture.path);
        requestQuit(); // this is the last frame
    }

    const bool hideUi = (capture.enabled() && !capture.includeUi) || (m_remote && m_remote->prepareFrame(*this, settled));

    if (rhi::CommandList* cmd = m_device->beginFrame()) {
        m_renderer->render(*cmd, m_world.renderScene());
        if (!hideUi) {
            m_device->renderImGui(*cmd);
        }
        m_renderer->recordCapture(*cmd);
        m_device->endFrame();
        m_stats.settledFrames += settled ? 1 : 0;
    }
}

// Folds in this frame's time and the newest per-pass GPU timings: a smoothed value for display, and
// (with logGpuTimes, once assets are loaded) the raw samples for the report.
void Engine::updateStats(f32 dt)
{
    m_stats.frameTimesMs[m_stats.frameTimeIndex] = dt * 1000.0f;
    m_stats.frameTimeIndex = (m_stats.frameTimeIndex + 1) % m_stats.frameTimesMs.size();

    const bool accumulate = m_desc.logGpuTimes && m_stats.settledFrames > 0;
    std::vector<PassTime>& passTimes = m_stats.passTimes;
    if (m_device->gpuTimings().empty()) {
        return;
    }
    for (PassTime& p : passTimes) {
        p.seen = false;
    }
    for (const rhi::Device::GpuTiming& t : m_device->gpuTimings()) {
        auto it = std::find_if(passTimes.begin(), passTimes.end(),
                               [&](const PassTime& p) { return p.name == t.name && p.queue == t.queue; });
        if (it == passTimes.end()) {
            it = passTimes.insert(passTimes.end(), PassTime{t.name, t.queue, t.depth, t.ms, {}});
        }
        it->smoothedMs += (t.ms - it->smoothedMs) * 0.05f;
        it->depth = t.depth;
        it->seen = true;
        if (accumulate) {
            it->samples.push_back(t.ms);
        }
    }
    std::erase_if(passTimes, [](const PassTime& p) { return !p.seen; }); // passes that went away
}

void Engine::logPassTimes()
{
    f64 graphics = 0.0;
    f64 compute = 0.0;
    EMBER_LOG_INFO("GPU time per pass (median over loaded frames):");
    for (PassTime& p : m_stats.passTimes) {
        if (p.samples.empty()) {
            continue;
        }
        const auto middle = p.samples.begin() + static_cast<std::ptrdiff_t>(p.samples.size() / 2);
        std::nth_element(p.samples.begin(), middle, p.samples.end());
        const f64 ms = *middle;
        (p.queue == rhi::QueueType::Graphics ? graphics : compute) += p.depth == 0 ? ms : 0.0;
        EMBER_LOG_INFO("  {:<28} {:>8.3f} ms{}", p.name, ms, p.queue == rhi::QueueType::Graphics ? "" : "  (async compute)");
    }
    EMBER_LOG_INFO("  sum of medians: graphics {:.3f} ms, async compute {:.3f} ms", graphics, compute);
}

int run(Application& app, const EngineDesc& desc)
{
    Engine engine; // its destructor shuts everything down
    if (!engine.init(desc)) {
        EMBER_LOG_ERROR("Engine startup failed");
        return 1;
    }
    if (!app.onInit(engine)) {
        EMBER_LOG_ERROR("Application startup failed");
        return 1;
    }
    if (desc.remotePort) { // the scene exists now, so the first request can use it
        engine.m_remote = RemoteControl::start(engine);
    }
    engine.loop(app);
    engine.device().waitIdle();
    app.onShutdown(engine);
    if (desc.logGpuTimes) {
        engine.logPassTimes();
    }
    EMBER_LOG_INFO("Shutting down");
    return 0;
}

} // namespace ember::runtime
