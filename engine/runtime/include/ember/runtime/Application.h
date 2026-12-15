#pragma once

#include "ember/core/Types.h"

namespace ember::runtime {

class Engine;
struct EngineDesc;

// What a program built on Ember supplies: its own logic, called by run() at fixed points of the
// frame. Everything else (services, frame order, shutdown) is the engine's job.
class Application {
public:
    virtual ~Application() = default;

    // After every engine service exists: register models, build or load the scene, place the camera.
    // Return false to exit with an error (onShutdown is not called then).
    virtual bool onInit(Engine& engine) = 0;

    // Once per frame, before transforms are updated: camera control and game systems.
    // dt: seconds since the last frame, at most 0.1.
    virtual void onUpdate(Engine& engine, f32 dt) = 0;

    // Between ImGui::NewFrame and ImGui::Render: draw UI here.
    virtual void onImGui(Engine& /*engine*/) {}

    // Before the engine services shut down, with the GPU idle.
    virtual void onShutdown(Engine& /*engine*/) {}
};

// Starts the engine and runs the app until the window closes, requestQuit() is called or an
// automated capture finishes, then shuts everything down. Returns the process exit code.
int run(Application& app, const EngineDesc& desc);

} // namespace ember::runtime
