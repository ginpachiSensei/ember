#pragma once

#include "ember/runtime/Engine.h"

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sandbox {

using namespace ember;
namespace fs = std::filesystem;

// Built-in procedural models aren't file assets; they're registered under fixed Guids.
inline constexpr Guid kTestSceneModel{0x00000000000e3be4ull, 0x0000000000000001ull};
inline constexpr Guid kStressSphereModel{0x00000000000e3be4ull, 0x0000000000000002ull}; // for the stress scene
inline constexpr Guid kStressBoxModel{0x00000000000e3be4ull, 0x0000000000000003ull};
inline constexpr Guid kRoomModel{0x00000000000e3be4ull, 0x0000000000000004ull}; // for the room scene

// The sandbox's own flags; the engine's are in runtime::EngineDesc.
struct Options {
    std::filesystem::path scenePath;
    bool sceneGiven = false; // --scene: load it even for captures (they use the default scene otherwise)
    bool useHdr = false;
    std::optional<std::array<f32, 5>> camera;
    std::optional<std::array<f32, 2>> sun;
    u32 stressGrid = 0; // > 0: build the stress scene (n x n city blocks) instead of the default one
    bool room = false;  // build the room scene (a closed room lit through a window: GI tests)
    std::vector<fs::path> imports; // --import: models to import at startup, as if dropped on the window
    f32 orbitSeconds = 0.0f; // > 0: the camera circles the origin, a turn per this many seconds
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
    void buildRoomScene(runtime::Engine& engine);

    // Model import (Import.cpp): dropped files, the Assets panel's button and --import all end up
    // in importFile; updateImports (every frame) turns finished imports into placed entities.
    void importFile(runtime::Engine& engine, const fs::path& file);
    void openImportDialog(runtime::Engine& engine); // picked files arrive like dropped ones
    void updateImports(runtime::Engine& engine);
    void addImportMessage(std::string message);

    // An imported model's entity, waiting for the model to reach the GPU to be put on the ground.
    struct Placement {
        scene::Entity entity;
        Guid model;
    };
    std::vector<Placement> placements;
    // Placed imports, so the next one goes beside them, not into them.
    struct PlacedImport {
        scene::Entity entity;
        vec3 footprint; // middle of its footprint on the ground, relative to the entity's position
        f32 radius;     // of that footprint, meters
    };
    std::vector<PlacedImport> placed;
    std::vector<std::string> importMessages; // the last few, oldest first (Assets panel)

    Options options;
    scene::Entity selected = scene::kNullEntity;
    FlyCamera fly;
    f32 orbitTime = 0.0f;
    Guid hdrSky; // content/hdri/sky.hdr, if it was cooked
};

// The debug/editor panels (Editor.cpp).
void drawEditor(Sandbox& app, runtime::Engine& engine);

} // namespace sandbox
