#pragma once

// The game world: the ECS scene, the GPU copies of the models it references, and the flat snapshot
// of it that the renderer draws. Scenes name models and environments by Guid; the world loads them,
// uploads them, swaps in new versions on hot reload and drops what is no longer used.

#include "ember/asset/AssetManager.h"
#include "ember/core/Guid.h"
#include "ember/render/Renderer.h"
#include "ember/scene/Scene.h"

#include <memory>
#include <unordered_map>
#include <vector>

namespace ember::runtime {

class World {
public:
    World() = default;
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    scene::Scene& scene() { return m_scene; }
    const scene::Scene& scene() const { return m_scene; }

    // The app moves the camera; everything else in the render scene is rebuilt from the ECS each frame.
    render::Camera& camera() { return m_renderScene.camera; }
    const render::RenderScene& renderScene() const { return m_renderScene; }

    // Makes a model that isn't a file asset (e.g. a procedural one) available to the scene under
    // `guid`. It stays on the GPU until shutdown. Each guid can be registered once.
    void registerBuiltInModel(render::Renderer& renderer, const Guid& guid, const asset::Model& model);

    // An HDR environment asset for the sky and image-based lighting, or an invalid Guid for the
    // procedural sky. Takes effect once the asset is loaded; until then the previous sky stays.
    void setEnvironment(const Guid& environment);
    const Guid& environment() const { return m_environment; }

    // Bounds of a model the scene uses, in its own space (before any entity transform), once it is
    // on the GPU. False while it is still loading or uploading, or if no entity uses it.
    bool modelBounds(const render::Renderer& renderer, const Guid& model, vec3& outMin, vec3& outMax) const;

    // Whether the world knows this model: a built-in one, or one the scene already uses.
    bool hasModel(const Guid& model) const { return m_models.contains(model); }

    // The node hierarchy, skins and animations of a model the scene uses, once it is on the GPU (an
    // empty rig for static models). Null while it is still loading.
    const asset::Rig* rig(const Guid& model) const;

private:
    friend class Engine; // drives the world: one sync + extract per frame

    // Scene -> render scene, in three steps, once per frame after the transforms are updated.
    void syncModels(asset::AssetManager& assets, render::Renderer& renderer);
    void syncEnvironment(asset::AssetManager& assets, render::Renderer& renderer);
    // Advances every Animator by dt (seconds): game time, so before extract.
    void updateAnimations(f32 dt);
    void extract();
    // Appends an instance's pose (node matrices, then joint matrices) to the render scene.
    u32 extractPose(const asset::Rig& rig, const scene::Animator* animator);
    // Frees the GPU models. Call with the GPU idle.
    void destroyModels(render::Renderer& renderer);

    // GPU copy of a model, re-uploaded when the asset manager reports a new version (hot reload).
    // A new version is uploaded into `pending` while `handle` keeps drawing; they swap once it's on the GPU.
    struct LoadedModel {
        render::ModelHandle handle;
        u32 version = 0;
        render::ModelHandle pending;
        u32 pendingVersion = 0;
        std::shared_ptr<const asset::Rig> rig; // of `handle`'s data (and `pending`'s, once swapped)
        std::shared_ptr<const asset::Rig> pendingRig;
        bool builtIn = false; // registered by the app, not backed by an asset
        bool usedThisFrame = false;
    };

    scene::Scene m_scene;
    render::RenderScene m_renderScene;
    std::unordered_map<Guid, LoadedModel> m_models;

    std::vector<asset::Node> m_poseScratch;

    Guid m_environment;         // wanted
    Guid m_acquiredEnvironment; // the asset we hold a reference to
    u32 m_environmentVersion = 0;
    bool m_environmentApplied = false;
};

} // namespace ember::runtime
