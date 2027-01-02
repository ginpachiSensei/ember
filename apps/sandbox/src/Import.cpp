// Model import: files dropped on the window, picked with the Assets panel's "Import model..." button
// or given with --import go to the asset manager, which copies them into content/models/ and cooks
// them on a worker thread. Each model that comes back becomes an entity in front of the camera,
// standing on the ground, selected so it can be moved right away.

#include "Sandbox.h"

#include "ember/core/Log.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace sandbox {

namespace {

constexpr usize kMaxImportMessages = 6;

// Models far from a size you can look at are scaled to kFitSize: exports in centimeters (a 1.8 m
// character comes in 180 units tall) and small props (a 6 cm avocado). The entity's scale shows
// it, and the inspector can set it back.
constexpr f32 kFitSize = 1.5f;          // meters
constexpr f32 kMaxNaturalSize = 100.0f; // larger than this: scaled down
constexpr f32 kMinNaturalSize = 0.2f;   // smaller than this: scaled up
constexpr f32 kMaxPlacementDistance = 15.0f; // meters

// A UTF-8 path from the OS (dialog or drop) -> std::filesystem::path, without the local code page.
fs::path pathFromUtf8(const std::string& utf8)
{
    return fs::path(std::u8string(utf8.begin(), utf8.end()));
}

} // namespace

void Sandbox::addImportMessage(std::string message)
{
    importMessages.push_back(std::move(message));
    if (importMessages.size() > kMaxImportMessages) {
        importMessages.erase(importMessages.begin());
    }
}

void Sandbox::importFile(runtime::Engine& engine, const fs::path& file)
{
    const std::string name = file.filename().string();
    if (engine.assets().importFile(file)) {
        addImportMessage(std::format("Importing {}...", name));
    } else {
        addImportMessage(std::format("Can't import {}: only glTF models (.glb, .gltf)", name));
    }
}

void Sandbox::openImportDialog(runtime::Engine& engine)
{
    const platform::FileFilter filters[] = {{"glTF models (.glb, .gltf)", "glb;gltf"}};
    engine.window().showOpenFileDialog(filters);
}

void Sandbox::updateImports(runtime::Engine& engine)
{
    for (const std::string& file : engine.window().takeOpenedFiles()) {
        importFile(engine, pathFromUtf8(file));
    }

    // Cooked: put each model in the scene. Where exactly waits until it is on the GPU (its bounds).
    scene::Scene& scene = engine.world().scene();
    for (const asset::ImportResult& result : engine.assets().takeImports()) {
        const std::string name = result.file.filename().string();
        if (!result.guid.isValid()) {
            addImportMessage(std::format("{} failed: {}", name, result.error));
            continue;
        }
        const scene::Entity e = scene.create(result.file.stem().string());
        scene.registry().emplace<scene::MeshRenderer>(e, result.guid);
        const render::Camera& camera = engine.world().camera();
        scene.registry().get<scene::Transform>(e).position = camera.position + camera.forward() * 3.0f;
        placements.push_back({e, result.guid});
        selected = e;
        addImportMessage(std::format("Imported {} -> content/{}", name, result.source));
    }

    std::erase_if(placements, [&](const Placement& p) {
        if (!scene.registry().valid(p.entity)) {
            return true; // deleted before it finished loading
        }
        vec3 boundsMin, boundsMax;
        if (!engine.world().modelBounds(engine.renderer(), p.model, boundsMin, boundsMax)) {
            return false; // still loading
        }
        // Animated models start playing their first clip.
        if (const asset::Rig* rig = engine.world().rig(p.model); rig && !rig->animations.empty()) {
            scene.registry().emplace_or_replace<scene::Animator>(p.entity);
            const std::string message = std::format("{}: playing '{}' ({} clip{})", scene.name(p.entity),
                                                    rig->animations[0].name, rig->animations.size(),
                                                    rig->animations.size() == 1 ? "" : "s");
            EMBER_LOG_INFO("{}", message);
            addImportMessage(message);
        }
        const vec3 size = boundsMax - boundsMin;
        const f32 extent = std::max({size.x, size.y, size.z});
        const f32 scale = extent > 0.0f && (extent > kMaxNaturalSize || extent < kMinNaturalSize) ? kFitSize / extent : 1.0f;

        // In front of the camera, far enough to be seen whole, resting on the ground (y = 0).
        const render::Camera& camera = engine.world().camera();
        vec3 forward = camera.forward();
        forward.y = 0.0f;
        forward = glm::dot(forward, forward) > 1e-6f ? glm::normalize(forward) : vec3(0.0f, 0.0f, -1.0f);
        const vec3 right = glm::normalize(glm::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
        const f32 radius = glm::length(size) * 0.5f * scale;
        // Far enough to fit in view, and for its base on the ground to be well inside the view:
        // looking down by `pitch`, the view reaches (fov / 2 - pitch) below the horizon.
        const f32 fitDistance = radius / std::tan(camera.verticalFov * 0.5f) * 1.3f;
        const f32 maxDepression = std::max(0.05f, (camera.verticalFov * 0.5f - camera.pitch) * 0.7f);
        const f32 groundDistance = std::max(camera.position.y, 0.0f) / std::tan(maxDepression);
        const f32 distance = std::max({1.0f, fitDistance, std::min(groundDistance, kMaxPlacementDistance)});
        // The footprint on the ground: its middle (relative to the entity's origin) and radius.
        const vec3 footprint = vec3(boundsMin.x + boundsMax.x, 0.0f, boundsMin.z + boundsMax.z) * 0.5f * scale;
        const f32 footprintRadius = glm::length(vec2(size.x, size.z)) * 0.5f * scale;

        // Straight ahead, or the nearest spot to the left or right clear of earlier imports.
        std::erase_if(placed, [&](const PlacedImport& other) { return !scene.registry().valid(other.entity); });
        auto isClear = [&](vec3 spot) {
            return std::none_of(placed.begin(), placed.end(), [&](const PlacedImport& other) {
                const vec3 middle = scene.registry().get<scene::Transform>(other.entity).position + other.footprint;
                return glm::length(vec2(middle.x - spot.x, middle.z - spot.z)) < (footprintRadius + other.radius) * 1.05f;
            });
        };
        const vec3 ahead = camera.position + forward * distance;
        vec3 spot = ahead;
        const f32 step = std::max(0.25f, footprintRadius * 0.25f);
        for (int i = 0; i < 400 && !isClear(spot); ++i) {
            const f32 side = static_cast<f32>(i / 2 + 1) * (i % 2 == 0 ? 1.0f : -1.0f);
            spot = ahead + right * side * step;
        }

        scene::Transform& t = scene.registry().get<scene::Transform>(p.entity);
        t.position = spot - footprint;
        t.position.y = -boundsMin.y * scale;
        t.scale = vec3(scale);
        placed.push_back({p.entity, footprint, footprintRadius});
        EMBER_LOG_INFO("Placed {}: {:.3g} m across, scale {:.3g}, at ({:.2f}, {:.2f}, {:.2f})", scene.name(p.entity), extent,
                       scale, t.position.x, t.position.y, t.position.z);
        if (scale != 1.0f) {
            addImportMessage(std::format("{}: {:.3g} m across, scaled x{:.3g} to fit", scene.name(p.entity), extent, scale));
        }
        return true;
    });
}

} // namespace sandbox
