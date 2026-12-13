# Design: the `runtime` module (engine loop)

Status: **implemented** 2026-12-13 in `engine/runtime`. Written 2026-12-02, against
`phase-5-gpu-driven`; the text below is the original proposal. Where the code differs:

- `World::registerBuiltInModel` also takes the `Renderer`, since it uploads right away. Built-ins are
  a flag on the loaded model instead of a separate set.
- `World` exposes `camera()` and a read-only `renderScene()`: nothing else in the snapshot is the app's to write.
- `EngineDesc`, `CaptureDesc` and `parseEngineArgs` (which returns the leftover arguments) have their
  own header, `EngineDesc.h`.
- The loop is `Engine::loop`; `run()` creates the engine and calls the app's `onInit` and `onShutdown` around it.
- Steps 3 and 4 of the migration were one commit, because `Engine` takes its flags through `EngineDesc`.

## Problem

`apps/sandbox/src/main.cpp` is the only thing that knows how to start Ember. It creates the window,
device, renderer, job system, asset manager and ImGui, runs the frame loop, decides what order the
systems run in, and tears everything down. `sandbox::App` (in `Sandbox.h`) holds engine services,
game state and editor state side by side.

This works with one app. It breaks down when a second one appears (a game, a standalone editor, a
headless capture runner):

1. **Duplicated startup.** Each app copies ~150 lines of init, loop and shutdown, and the copies drift.
2. **Fragile lifetime.** Correct teardown depends on the explicit `reset()` calls at the end of
   `main()` and on the field order in `App` (members are destroyed bottom-to-top). Reordering the
   fields can make the renderer outlive the device.
3. **Frame order is app policy.** Assets → shader reload → game → transforms → model residency →
   extract → UI → render. Physics, audio, scripting and a fixed timestep (Phase 9) would make every
   app get this right on its own.
4. **No game/editor split.** You can't build a game without the editor's state and panels.
5. **Engine-wide features have no place to go.** GPU pass timings, frame stats, screenshots and
   automated captures are all done in the sandbox today.

ARCHITECTURE.md already lists a `runtime` layer ("engine loop, world, system scheduling (planned)")
and says the renderer consumes a render scene "that the runtime fills in". This doc designs that module.

## Goals and non-goals

Goals:
- The engine owns its services, their init/shutdown order and the frame loop.
- An app supplies only its own logic: game systems, its UI, its scene setup.
- The sandbox behaves exactly as it does now: same flags, and pixel-identical `--capture` output.

Non-goals (later, but the design must leave room for them):
- Fixed-timestep simulation, and pipelining game update N+1 with render N (the "target frame
  model" in ARCHITECTURE.md).
- Several worlds, world streaming, a module or plugin system, scripting.
- Splitting the editor into its own executable (this refactor makes it possible; it doesn't do it).

## Where it sits

```
apps/        sandbox (later: editor, game)
runtime      Engine, World, Application, run()          <- new, depends on everything below
debugui      ...
render       ...
asset / scene / rhi / platform / core
```

`runtime` links `core platform rhi scene asset render debugui`. Tools still never link it. Add it in
the root `CMakeLists.txt` after `engine/debugui`.

## What moves where

| Today (sandbox) | Goes to | Notes |
|---|---|---|
| Window / Device / Renderer / JobSystem / AssetManager creation, ImGui context + theme | `runtime::Engine` | Shut down in one place, in a guaranteed order |
| The `while (true)` loop, minimize/resize handling, `dt` | `runtime::run()` | |
| `syncModels`, `LoadedModel`, built-in model Guids | `runtime::World` (model residency) | The engine's job: scene references → GPU models, with hot-reload swaps |
| `syncEnvironment`, environment asset state | `runtime::World` | |
| `extractRenderScene` | `runtime::World` | ARCHITECTURE: "the runtime fills in" the render scene |
| `trackPassTimes`, `logPassTimes`, `PassTime`, frame-time history | `runtime::EngineStats` | The editor reads them |
| Screenshot (F12, `requestScreenshot`), `--capture` / `--frames` / `--capture-ui` | `runtime` (capture controller) | Needs "assets settled", which only the engine knows |
| `--no-validation`, `--no-vsync`, renderer toggles, `--gpu-times` | `runtime::EngineDesc` + `parseEngineArgs` | |
| `--scene`, `--stress`, `--camera`, `--sun`, `--hdr` | stay in the sandbox | App options |
| `FlyCamera`, `spinSystem`, `buildDefaultScene`, `buildStressScene`, `makeTest*` | stay in the sandbox | Game code (a generic `Spin` system could move later) |
| `drawEditor`, `selected` | stay in the sandbox, behind `onImGui` | Later becomes the editor layer/app |

## API sketch

Not final code, but close enough to build from. It follows the engine conventions: no exceptions,
no singletons (the `Engine&` is passed in, never global), no `shared_ptr`, and the only virtual
interface is the one-level `Application`.

### `ember/runtime/Engine.h`

```cpp
#pragma once
#include "ember/asset/AssetManager.h"
#include "ember/core/Jobs.h"
#include "ember/platform/Window.h"
#include "ember/render/Renderer.h"
#include "ember/rhi/Device.h"
#include "ember/runtime/World.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace ember::runtime {

struct CaptureDesc {
    std::filesystem::path path;  // empty: no automated capture
    u32 frames = 5;              // frames to render after assets settle
    bool includeUi = false;
};

struct EngineDesc {
    std::string title = "Ember";
    u32 width = 1600;
    u32 height = 900;
    // Paths come from the app (today they're the sandbox's compile definitions); the engine hardcodes none.
    std::filesystem::path contentDir;
    std::filesystem::path cookedDir;
    std::filesystem::path cookerExe;
    std::filesystem::path screenshotDir;
    bool validation = true;       // only used in EMBER_DEBUG builds
    bool vsync = true;
    render::RenderSettings render; // applied after the renderer is created
    CaptureDesc capture;
    bool logGpuTimes = false;
};

// Parses the engine's flags (--no-validation, --no-vsync, --view, --no-mesh-shaders, --no-occlusion,
// --no-frustum, --no-meshlet-culling, --no-async-compute, --capture, --frames, --capture-ui,
// --gpu-times). Arguments it doesn't recognize go into `rest` for the app to parse.
void parseEngineArgs(int argc, char** argv, EngineDesc& desc, std::vector<std::string>& rest);

struct PassTime { /* moved from Sandbox.h unchanged */ };

struct EngineStats {
    std::array<f32, 120> frameTimesMs{};
    usize frameTimeIndex = 0;
    std::vector<PassTime> passTimes;
    u32 settledFrames = 0;      // frames rendered since every asset finished loading
};

class Engine {
public:
    // Services, in creation order. Engine::shutdown() tears them down in reverse; don't rely on
    // member order for that.
    platform::Window& window() { return *m_window; }
    rhi::Device& device() { return *m_device; }
    render::Renderer& renderer() { return *m_renderer; }
    JobSystem& jobs() { return *m_jobs; }
    asset::AssetManager& assets() { return *m_assets; }

    World& world() { return m_world; }
    const EngineDesc& desc() const { return m_desc; }
    const EngineStats& stats() const { return m_stats; }

    void requestScreenshot();     // saved to desc().screenshotDir after this frame
    void requestQuit();
    bool assetsSettled() const;   // no loads in flight and no pending GPU uploads

private:
    friend int run(class Application&, const EngineDesc&);
    bool init(const EngineDesc& desc);
    void shutdown();

    EngineDesc m_desc;
    std::unique_ptr<platform::Window> m_window;
    std::unique_ptr<rhi::Device> m_device;
    std::unique_ptr<render::Renderer> m_renderer;
    std::unique_ptr<JobSystem> m_jobs;
    std::unique_ptr<asset::AssetManager> m_assets;
    World m_world;
    EngineStats m_stats;
    bool m_screenshotRequested = false;
    bool m_quitRequested = false;
};

} // namespace ember::runtime
```

### `ember/runtime/World.h`

The ECS scene, its render snapshot, and the residency that connects the two.

```cpp
namespace ember::runtime {

class World {
public:
    scene::Scene& scene() { return m_scene; }
    render::RenderScene& renderScene() { return m_renderScene; } // camera lives here (renderScene().camera)

    // Procedural models that aren't file assets. Uploaded once and never released.
    // Replaces kTestSceneModel / isBuiltInModel's "high bits" trick with a real set.
    void registerBuiltInModel(const Guid& guid, const asset::Model& model);

    // Invalid Guid: procedural sky. Otherwise an HDR environment asset (acquired here).
    void setEnvironment(const Guid& environment);

private:
    friend class Engine;
    friend int run(class Application&, const EngineDesc&);
    void syncModels(asset::AssetManager&, render::Renderer&);       // today's syncModels
    void syncEnvironment(asset::AssetManager&, render::Renderer&);  // today's syncEnvironment
    void extract();                                                  // today's extractRenderScene
    void releaseAll(asset::AssetManager&, render::Renderer&);        // at shutdown

    struct LoadedModel { /* moved from Sandbox.h unchanged */ };

    scene::Scene m_scene;
    render::RenderScene m_renderScene;
    std::unordered_map<Guid, LoadedModel> m_models;
    std::unordered_set<Guid> m_builtIns;
    Guid m_environment;
    u32 m_environmentVersion = 0;
    bool m_environmentApplied = false;
};

} // namespace ember::runtime
```

### `ember/runtime/Application.h`

```cpp
namespace ember::runtime {

class Application {
public:
    virtual ~Application() = default;

    // After every engine service exists. Build or load the scene, set the camera. false = exit with 1.
    virtual bool onInit(Engine& engine) = 0;

    // Once per frame, before transforms are updated: game systems (camera control, spin, gameplay).
    virtual void onUpdate(Engine& engine, f32 dt) = 0;

    // Between ImGui::NewFrame and ImGui::Render. Skipped during automated captures without --capture-ui.
    virtual void onImGui(Engine& /*engine*/) {}

    // Before engine services shut down, with the GPU idle.
    virtual void onShutdown(Engine& /*engine*/) {}
};

// Creates the engine, runs the loop until the window closes, quit is requested or a capture finishes,
// then shuts down. Returns the process exit code.
int run(Application& app, const EngineDesc& desc);

} // namespace ember::runtime
```

Why a virtual interface and not a struct of `std::function`s: it's one indirect call per hook per
frame, the app's state lives naturally in the subclass, and it's the shape most references use.
It's one level deep, so it doesn't conflict with "no deep inheritance".

### `run()`: the frame

```cpp
int run(Application& app, const EngineDesc& desc)
{
    Engine engine;
    if (!engine.init(desc) || !app.onInit(engine)) {
        engine.shutdown();
        return 1;
    }
    World& world = engine.m_world;
    auto lastTime = std::chrono::steady_clock::now();

    while (!engine.m_quitRequested) {
        // 1. Platform
        engine.window().pollEvents();
        if (engine.window().shouldClose()) break;
        if (engine.window().isMinimized()) { sleep 16 ms; continue; }
        if (engine.window().consumeResized()) engine.device().resize(...);
        const f32 dt = clamped frame delta (max 0.1 s);

        // 2. Engine pre-update: hot reload
        engine.assets().update();
        engine.renderer().reloadChangedShaders();

        // 3. Game
        app.onUpdate(engine, dt);
        // (Phase 9: a fixed-timestep accumulator goes here: while (acc >= step) app.onFixedUpdate(...))

        // 4. Engine post-update: scene -> render snapshot
        world.m_scene.updateTransforms(&engine.jobs());
        world.syncModels(engine.assets(), engine.renderer());
        world.syncEnvironment(engine.assets(), engine.renderer());
        world.extract();
        engine.updateStats(dt);                  // today's trackPassTimes + frame-time ring

        // 5. UI
        engine.device().beginImGuiFrame();
        engine.window().beginImGuiFrame();
        ImGui::NewFrame();
        app.onImGui(engine);
        ImGui::Render();

        // 6. Render (+ screenshot / capture bookkeeping, unchanged from main.cpp)
        if (rhi::CommandList* cmd = engine.device().beginFrame()) { ... }
        EMBER_PROFILE_FRAME();
        if (capture finished) break;
    }

    engine.device().waitIdle();
    app.onShutdown(engine);
    engine.shutdown();
    return 0;
}
```

`Engine::shutdown()` does exactly what the end of `main()` does today, in this order: finish the
capture, log GPU times if asked, `world.releaseAll`, reset assets, reset the renderer, shut down
device and window ImGui, `ImGui::DestroyContext`, reset jobs, device, window.

### The sandbox afterwards

```cpp
// apps/sandbox/src/main.cpp
int main(int argc, char** argv)
{
    runtime::EngineDesc desc{
        .title = "Ember Sandbox",
        .contentDir = EMBER_CONTENT_DIR,
        .cookedDir = EMBER_COOKED_DIR,
        .cookerExe = EMBER_COOKER_EXE,
        .screenshotDir = fs::path(EMBER_CONTENT_DIR).parent_path() / "screenshots",
    };
    std::vector<std::string> rest;
    runtime::parseEngineArgs(argc, argv, desc, rest);

    sandbox::Sandbox app(parseSandboxOptions(rest)); // --scene, --stress, --camera, --sun, --hdr
    return runtime::run(app, desc);
}
```

`sandbox::Sandbox : runtime::Application` keeps `FlyCamera`, `selected` and the sandbox options.
`onInit` registers the three built-in models and builds or loads the scene. `onUpdate` runs the fly
camera and `spinSystem`. `onImGui` calls `drawEditor`. `Editor.cpp` switches from `app.device->...`
to `engine.device()....`.

## Migration plan

Do these as separate commits. Each one builds, and each one passes the check at the end.

0. **Commit the in-progress Phase 5 work first.** Don't mix this refactor into it.
1. **Create the module.** `engine/runtime/` with `CMakeLists.txt` (`ember_runtime`, alias
   `ember::runtime`, `ember_configure_target(... "engine")`) and empty `Engine`/`World`/`Application`.
   Add it to the root CMake and link it from the sandbox. Nothing uses it yet.
2. **Move `World`.** Move `LoadedModel`, `syncModels`, `syncEnvironment` and `extractRenderScene` in,
   and replace `isBuiltInModel` with `registerBuiltInModel`. The sandbox still owns everything else
   and calls `world.syncModels(...)` itself.
3. **Move `Engine` + `run()`.** Move service creation, the loop, shutdown, stats and capture in. The
   sandbox becomes an `Application`. This is the big step.
4. **Split the flags.** `parseEngineArgs` + `parseSandboxOptions`. Update the flag list in the
   header comment of `main.cpp`.
5. **Docs.** Remove "(planned)" from the runtime line in ARCHITECTURE.md, and add a short "Engine
   loop" section that lists the frame phases above.

**Check after every step:** with validation on, take a capture before the refactor and after each
step, and compare them (they should be pixel-identical: spin is disabled during captures):

```
ember_sandbox.exe --capture before.png --frames 300
ember_sandbox.exe --capture before-stress.png --frames 300 --stress 32
```

Also: F12 screenshot, editor panels (Engine, GPU culling, asset reload), window resize/minimize,
closing the window, and `--gpu-times` output at exit.

## Open questions (decide when starting)

- **Does `World` belong in `runtime` or in `scene`?** `runtime` for now, because residency needs
  `render` and `asset`, and `scene` sits below both.
- **Does the engine own a `World`, or does the app create worlds?** Start with exactly one, owned by
  the engine. Revisit with world streaming (Phase 10).
- **Should `Spin` and its system move into the engine?** Only once there's a general "built-in
  systems" list. Until then, it's game code.
- **Headless mode** (no window, for CI captures): needs a `platform` window-less path and an offscreen
  swapchain in `rhi`. Out of scope, but `EngineDesc` is where the switch would go.
- **Editor split:** once `run()` exists, `apps/editor` is a second `Application` that owns
  `drawEditor`. The sandbox would then keep only a minimal stats overlay.
