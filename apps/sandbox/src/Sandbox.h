#pragma once

#include "ember/runtime/Engine.h"

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sandbox {

using namespace ember;

// Built-in procedural models aren't file assets; they're registered under fixed Guids.
inline constexpr Guid kTestSceneModel{0x00000000000e3be4ull, 0x0000000000000001ull};
inline constexpr Guid kStressSphereModel{0x00000000000e3be4ull, 0x0000000000000002ull}; // for the stress scene
inline constexpr Guid kStressBoxModel{0x00000000000e3be4ull, 0x0000000000000003ull};

// The sandbox's own flags; the engine's are in runtime::EngineDesc.
struct Options {
    std::filesystem::path scenePath;
    bool sceneGiven = false; // --scene: load it even for captures (they use the default scene otherwise)
    bool useHdr = false;
    std::optional<std::array<f32, 5>> camera;
    std::optional<std::array<f32, 2>> sun;
    u32 stressGrid = 0; // > 0: build the stress scene (n x n city blocks) instead of the default one
};

struct FlyCamera {
    f32 speed = 3.0f; // meters per second
    void update(render::Camera& camera, platform::Window& window, f32 dt);
};

class Sandbox final : public runtime::Application {
public:
    explicit Sandbox(Options o) : options(std::move(o)) {}

    bool onInit(runtime::Engine& engine) override;
    void onUpdate(runtime::Engine& engine, f32 dt) override;
    void onImGui(runtime::Engine& engine) override;
    void onShutdown(runtime::Engine& engine) override;

    void buildDefaultScene(runtime::Engine& engine);
    void buildStressScene(runtime::Engine& engine, u32 grid);

    Options options;
    scene::Entity selected = scene::kNullEntity;
    FlyCamera fly;
    Guid hdrSky; // content/hdri/sky.hdr, if it was cooked
};

// The debug/editor panels (Editor.cpp).
void drawEditor(Sandbox& app, runtime::Engine& engine);

} // namespace sandbox
