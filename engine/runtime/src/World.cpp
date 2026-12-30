#include "ember/runtime/World.h"

#include "ember/core/Assert.h"
#include "ember/core/Profile.h"

namespace ember::runtime {

void World::registerBuiltInModel(render::Renderer& renderer, const Guid& guid, const asset::Model& model)
{
    EMBER_ASSERT(guid.isValid() && !m_models.contains(guid));
    LoadedModel loaded;
    loaded.handle = renderer.uploadModel(model);
    loaded.builtIn = true;
    m_models[guid] = loaded;
}

bool World::modelBounds(const render::Renderer& renderer, const Guid& model, vec3& outMin, vec3& outMax) const
{
    const auto it = m_models.find(model);
    if (it == m_models.end() || !it->second.handle.isValid() || !renderer.isModelReady(it->second.handle)) {
        return false;
    }
    renderer.modelBounds(it->second.handle, outMin, outMax);
    return true;
}

void World::setEnvironment(const Guid& environment)
{
    if (environment != m_environment) {
        m_environment = environment;
        m_environmentApplied = false;
    }
}

// Makes sure every model the scene references is loaded and uploaded, and drops the ones no longer used.
void World::syncModels(asset::AssetManager& assets, render::Renderer& renderer)
{
    EMBER_PROFILE_FUNCTION();
    for (auto& [guid, loaded] : m_models) {
        loaded.usedThisFrame = loaded.builtIn; // built-ins stay uploaded
    }
    for (auto [entity, mesh] : m_scene.registry().view<scene::MeshRenderer>().each()) {
        if (!mesh.model.isValid()) {
            continue;
        }
        auto [it, inserted] = m_models.try_emplace(mesh.model);
        if (inserted) {
            assets.acquire(mesh.model);
        }
        LoadedModel& loaded = it->second;
        loaded.usedThisFrame = true;
        if (loaded.builtIn) {
            continue;
        }
        // New data (first load or hot reload): upload it on the transfer queue. The old copy keeps
        // drawing until the new one is on the GPU; destroying it is deferred past in-flight frames.
        const u32 version = assets.version(mesh.model);
        const u32 wanted = loaded.pending.isValid() ? loaded.pendingVersion : loaded.version;
        if (version != wanted && assets.state(mesh.model) == asset::AssetState::Ready) {
            renderer.destroyModel(loaded.pending);
            loaded.pending = renderer.uploadModel(*assets.model(mesh.model));
            loaded.pendingVersion = version;
        }
        if (loaded.pending.isValid() && renderer.isModelReady(loaded.pending)) {
            renderer.destroyModel(loaded.handle);
            loaded.handle = loaded.pending;
            loaded.version = loaded.pendingVersion;
            loaded.pending = {};
        }
    }
    for (auto it = m_models.begin(); it != m_models.end();) {
        if (!it->second.usedThisFrame) {
            renderer.destroyModel(it->second.handle);
            renderer.destroyModel(it->second.pending);
            assets.release(it->first);
            it = m_models.erase(it);
        } else {
            ++it;
        }
    }
}

void World::syncEnvironment(asset::AssetManager& assets, render::Renderer& renderer)
{
    if (m_acquiredEnvironment != m_environment) {
        if (m_environment.isValid()) {
            assets.acquire(m_environment);
        }
        if (m_acquiredEnvironment.isValid()) {
            assets.release(m_acquiredEnvironment); // the renderer has its own copy
        }
        m_acquiredEnvironment = m_environment;
    }
    if (!m_environment.isValid()) {
        if (!m_environmentApplied) {
            renderer.setEnvironment(nullptr);
            m_environmentApplied = true;
        }
        return;
    }
    const u32 version = assets.version(m_environment);
    if (assets.state(m_environment) == asset::AssetState::Ready &&
        (!m_environmentApplied || version != m_environmentVersion)) {
        renderer.setEnvironment(assets.environment(m_environment));
        m_environmentVersion = version;
        m_environmentApplied = true;
    }
}

// Builds the renderer's flat snapshot from the ECS. The renderer never sees entities.
void World::extract()
{
    EMBER_PROFILE_FUNCTION();
    render::RenderScene& out = m_renderScene;
    out.instances.clear(); // keeps its capacity: no allocation in the steady state
    entt::registry& registry = m_scene.registry();
    for (auto [entity, mesh, world] : registry.view<scene::MeshRenderer, scene::WorldTransform>().each()) {
        const auto it = m_models.find(mesh.model);
        if (it != m_models.end() && it->second.handle.isValid()) {
            // The entity id lets the renderer find last frame's transform (motion vectors for TAA).
            out.instances.push_back({it->second.handle, world.matrix, static_cast<u64>(entt::to_integral(entity)) + 1});
        }
    }
    out.lights.clear();
    for (auto [entity, light, world] : registry.view<scene::PointLight, scene::WorldTransform>().each()) {
        render::LocalLight l;
        l.type = render::LightType::Point;
        l.position = vec3(world.matrix[3]);
        l.color = light.color;
        l.intensity = light.intensity;
        l.range = light.range;
        out.lights.push_back(l);
    }
    for (auto [entity, light, world] : registry.view<scene::SpotLight, scene::WorldTransform>().each()) {
        render::LocalLight l;
        l.type = render::LightType::Spot;
        l.position = vec3(world.matrix[3]);
        l.direction = -glm::normalize(vec3(world.matrix[2])); // shines along -Z
        l.color = light.color;
        l.intensity = light.intensity;
        l.range = light.range;
        l.innerAngle = glm::radians(light.innerAngle);
        l.outerAngle = glm::radians(light.outerAngle);
        out.lights.push_back(l);
    }
    const auto lights = registry.view<scene::DirectionalLight, scene::WorldTransform>();
    if (lights.begin() != lights.end()) { // one sun: the first light found
        const auto [light, world] = lights.get(*lights.begin());
        out.sun.direction = glm::normalize(vec3(world.matrix[2])); // the light shines along -Z
        out.sun.color = light.color;
        out.sun.intensity = light.intensity;
    }
}

void World::destroyModels(render::Renderer& renderer)
{
    for (auto& [guid, loaded] : m_models) {
        renderer.destroyModel(loaded.handle);
        renderer.destroyModel(loaded.pending);
    }
    m_models.clear();
}

} // namespace ember::runtime
