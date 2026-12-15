// Sandbox: the test bed where new engine features are tried out.
// Phase 2: an ECS scene (EnTT) with a hierarchy, cooked assets loaded on worker threads, a
// reflection-driven inspector and scene files, on top of the phase 1 PBR renderer.
//
// Controls: hold right mouse + WASD/QE to fly (Shift = fast, scroll = speed), F12 = screenshot, Esc = quit.
// Command line:
//   --scene <file.json>  scene file to load/save (default: content/scenes/sandbox.scene.json)
//   --hdr                start with the HDR sky (content/hdri/sky.hdr) instead of the procedural one
//   --capture <file.png> render until assets are loaded, save a screenshot and exit
//   --frames <n>         frames to render before --capture (default 5)
//   --capture-ui         include the editor UI in the --capture screenshot
//   --no-validation      run Debug builds without the Vulkan validation layer
//   --camera x,y,z,yaw,pitch   start camera (degrees)       --sun azimuth,elevation (degrees)
//   --view <n>           debug view (0 lit, 1 base color, 2 normals, 3 roughness, 4 metallic, 5 AO, 6 shadow,
//                        7 cascades, 8 SSAO, 9 lights per cluster, 10 meshlets, 11 triangles)
//   --no-mesh-shaders    draw with vertex shaders + indirect draws even if mesh shaders are available
//   --no-visibility-buffer   forward shading (depth prepass + main pass) instead of visibility buffer + resolve
//   --no-occlusion       GPU frustum culling only (no two-pass Hi-Z occlusion culling)
//   --no-frustum         no frustum culling        --no-meshlet-culling   no per-meshlet culling (task shader)
//   --stress <n>         stress scene: n x n city blocks (~2.4 draws each) instead of the default scene
//   --gpu-times          log each render pass's average GPU time at exit (frames after loading only)
//   --no-async-compute   run light culling, shadow culling and SSAO on the graphics queue
//   --no-vsync           present immediately; for benchmarks (with vsync an idle GPU clocks down)

#include "Sandbox.h"

#include "ember/core/Log.h"
#include "ember/core/Profile.h"
#include "ember/debugui/Theme.h"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <string>
#include <thread>

namespace fs = std::filesystem;

namespace sandbox {

namespace {

template <usize N>
std::array<f32, N> parseFloats(const std::string& text)
{
    std::array<f32, N> values{};
    usize start = 0;
    for (usize i = 0; i < N && start <= text.size(); ++i) {
        const usize comma = text.find(',', start);
        values[i] = std::stof(text.substr(start, comma - start));
        start = comma == std::string::npos ? text.size() + 1 : comma + 1;
    }
    return values;
}

Options parseOptions(int argc, char** argv)
{
    Options options;
    options.scenePath = fs::path(EMBER_CONTENT_DIR) / "scenes/sandbox.scene.json";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--scene" && hasValue) {
            options.scenePath = argv[++i];
        } else if (arg == "--hdr") {
            options.useHdr = true;
        } else if (arg == "--capture" && hasValue) {
            options.capture = argv[++i];
        } else if (arg == "--capture-ui") {
            options.captureUi = true;
        } else if (arg == "--frames" && hasValue) {
            options.captureFrames = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--camera" && hasValue) {
            options.camera = parseFloats<5>(argv[++i]);
        } else if (arg == "--sun" && hasValue) {
            options.sun = parseFloats<2>(argv[++i]);
        } else if (arg == "--view" && hasValue) {
            options.debugView = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--no-validation") {
            options.validation = false;
        } else if (arg == "--no-mesh-shaders") {
            options.meshShaders = false;
        } else if (arg == "--no-occlusion") {
            options.occlusionCulling = false;
        } else if (arg == "--no-frustum") {
            options.frustumCulling = false;
        } else if (arg == "--no-meshlet-culling") {
            options.meshletCulling = false;
        } else if (arg == "--no-visibility-buffer") {
            options.visibilityBuffer = false;
        } else if (arg == "--stress" && hasValue) {
            options.stressGrid = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--no-vsync") {
            options.vsync = false;
        } else if (arg == "--no-async-compute") {
            options.asyncCompute = false;
        } else if (arg == "--gpu-times") {
            options.logGpuTimes = true;
        } else {
            EMBER_LOG_WARN("Unknown argument '{}'", arg);
        }
    }
    return options;
}

// Spheres in a grid (metallic rows x roughness columns), a ground plane and a couple of cubes.
asset::Model makeTestShapes()
{
    asset::Model model;
    model.name = "Test shapes";

    const u32 ground = asset::addMaterial(model, {.baseColorFactor = vec4(0.45f, 0.45f, 0.45f, 1.0f),
                                                  .metallicFactor = 0.0f,
                                                  .roughnessFactor = 0.8f,
                                                  .name = "Ground"});
    model.instances.push_back({mat4(1.0f), asset::addPlaneMesh(model, ground, 40.0f)});

    constexpr int kSteps = 6;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < kSteps; ++col) {
            const f32 roughness = static_cast<f32>(col) / static_cast<f32>(kSteps - 1);
            const vec4 color = row == 0 ? vec4(0.9f, 0.1f, 0.1f, 1.0f) : vec4(1.0f, 0.78f, 0.34f, 1.0f); // plastic, gold
            const u32 material = asset::addMaterial(model, {.baseColorFactor = color,
                                                            .metallicFactor = row == 0 ? 0.0f : 1.0f,
                                                            .roughnessFactor = roughness});
            const u32 mesh = asset::addSphereMesh(model, material, 0.4f);
            const vec3 position(-2.5f + static_cast<f32>(col), 0.45f + static_cast<f32>(row), -2.5f);
            model.instances.push_back({glm::translate(mat4(1.0f), position), mesh});
        }
    }

    const u32 white = asset::addMaterial(model, {.baseColorFactor = vec4(0.8f, 0.8f, 0.8f, 1.0f),
                                                 .metallicFactor = 0.0f,
                                                 .roughnessFactor = 0.5f});
    const u32 cube = asset::addCubeMesh(model, white, 0.5f);
    model.instances.push_back({glm::translate(mat4(1.0f), vec3(3.0f, 0.5f, 0.5f)), cube});
    model.instances.push_back({glm::rotate(glm::translate(mat4(1.0f), vec3(-3.0f, 0.75f, 0.8f)), 0.6f, vec3(0, 1, 0)) *
                                   glm::scale(mat4(1.0f), vec3(0.6f, 1.5f, 0.6f)),
                               cube});
    // Pillars receding into the distance: something for the far shadow cascades to show.
    for (int i = 0; i < 8; ++i) {
        const vec3 position(i % 2 == 0 ? -6.0f : 6.0f, 1.5f, -4.0f - static_cast<f32>(i / 2) * 7.0f);
        model.instances.push_back(
            {glm::translate(mat4(1.0f), position) * glm::scale(mat4(1.0f), vec3(0.6f, 3.0f, 0.6f)), cube});
    }
    return model;
}

// The stress scene's two models: a sphere (~3k triangles, 26 meshlets) and a unit cube.
asset::Model makeStressSphere()
{
    asset::Model model;
    model.name = "Stress sphere";
    const u32 material = asset::addMaterial(model, {.baseColorFactor = vec4(0.25f, 0.55f, 0.85f, 1.0f),
                                                    .metallicFactor = 0.0f,
                                                    .roughnessFactor = 0.35f});
    model.instances.push_back({mat4(1.0f), asset::addSphereMesh(model, material, 0.5f)});
    return model;
}

asset::Model makeStressBox()
{
    asset::Model model;
    model.name = "Stress box";
    const u32 material = asset::addMaterial(model, {.baseColorFactor = vec4(0.6f, 0.58f, 0.55f, 1.0f),
                                                    .metallicFactor = 0.0f,
                                                    .roughnessFactor = 0.7f});
    model.instances.push_back({mat4(1.0f), asset::addCubeMesh(model, material, 0.5f)});
    return model;
}

// Deterministic pseudo-random in [0, 1) per (cell, salt): the stress scene is the same every run.
f32 cellRandom(u32 x, u32 z, u32 salt)
{
    u32 h = x * 0x8da6b343u ^ z * 0xd8163841u ^ salt * 0xcb1ab31fu;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return static_cast<f32>(h >> 8) / 16777216.0f;
}

fs::path screenshotPath()
{
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    char name[64];
    std::strftime(name, sizeof(name), "ember-%Y%m%d-%H%M%S.png", &local);
    return fs::path(EMBER_CONTENT_DIR).parent_path() / "screenshots" / name;
}

// --- Systems: plain functions that loop over components ------------------------------------

void spinSystem(scene::Scene& scene, f32 dt)
{
    for (auto [entity, spin, transform] : scene.registry().view<scene::Spin, scene::Transform>().each()) {
        if (glm::length(spin.axis) > 0.0f) {
            transform.rotation = glm::normalize(glm::angleAxis(spin.speed * dt, glm::normalize(spin.axis)) * transform.rotation);
        }
    }
}

// Makes sure every model the scene references is loaded and uploaded, and drops the ones no longer used.
void syncModels(App& app)
{
    EMBER_PROFILE_FUNCTION();
    for (auto& [guid, loaded] : app.models) {
        loaded.usedThisFrame = isBuiltInModel(guid); // built-ins stay uploaded
    }
    for (auto [entity, mesh] : app.scene.registry().view<scene::MeshRenderer>().each()) {
        if (!mesh.model.isValid()) {
            continue;
        }
        auto [it, inserted] = app.models.try_emplace(mesh.model);
        if (inserted) {
            app.assets->acquire(mesh.model);
        }
        LoadedModel& loaded = it->second;
        loaded.usedThisFrame = true;
        if (isBuiltInModel(mesh.model)) {
            continue;
        }
        // New data (first load or hot reload): upload it on the transfer queue. The old copy keeps
        // drawing until the new one is on the GPU; destroying it is deferred past in-flight frames.
        const u32 version = app.assets->version(mesh.model);
        const u32 wanted = loaded.pending.isValid() ? loaded.pendingVersion : loaded.version;
        if (version != wanted && app.assets->state(mesh.model) == asset::AssetState::Ready) {
            app.renderer->destroyModel(loaded.pending);
            loaded.pending = app.renderer->uploadModel(*app.assets->model(mesh.model));
            loaded.pendingVersion = version;
        }
        if (loaded.pending.isValid() && app.renderer->isModelReady(loaded.pending)) {
            app.renderer->destroyModel(loaded.handle);
            loaded.handle = loaded.pending;
            loaded.version = loaded.pendingVersion;
            loaded.pending = {};
        }
    }
    for (auto it = app.models.begin(); it != app.models.end();) {
        if (!it->second.usedThisFrame) {
            app.renderer->destroyModel(it->second.handle);
            app.renderer->destroyModel(it->second.pending);
            app.assets->release(it->first);
            it = app.models.erase(it);
        } else {
            ++it;
        }
    }
}

// Folds the newest per-pass GPU timings in: a smoothed value for the editor, and (with --gpu-times,
// once assets are loaded) the raw samples for the log.
void trackPassTimes(App& app, bool accumulate)
{
    if (app.device->gpuTimings().empty()) {
        return;
    }
    for (PassTime& p : app.passTimes) {
        p.seen = false;
    }
    for (const rhi::Device::GpuTiming& t : app.device->gpuTimings()) {
        auto it = std::find_if(app.passTimes.begin(), app.passTimes.end(),
                               [&](const PassTime& p) { return p.name == t.name && p.queue == t.queue; });
        if (it == app.passTimes.end()) {
            it = app.passTimes.insert(app.passTimes.end(), PassTime{t.name, t.queue, t.depth, t.ms, {}});
        }
        it->smoothedMs += (t.ms - it->smoothedMs) * 0.05f;
        it->depth = t.depth;
        it->seen = true;
        if (accumulate) {
            it->samples.push_back(t.ms);
        }
    }
    std::erase_if(app.passTimes, [](const PassTime& p) { return !p.seen; }); // passes that went away
}

void logPassTimes(App& app)
{
    f64 graphics = 0.0;
    f64 compute = 0.0;
    EMBER_LOG_INFO("GPU time per pass (median over loaded frames):");
    for (PassTime& p : app.passTimes) {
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

void syncEnvironment(App& app)
{
    if (!app.environmentAsset.isValid()) {
        return;
    }
    const u32 version = app.assets->version(app.environmentAsset);
    if (app.useHdr && app.assets->state(app.environmentAsset) == asset::AssetState::Ready &&
        (!app.environmentApplied || version != app.environmentVersion)) {
        app.renderer->setEnvironment(app.assets->environment(app.environmentAsset));
        app.environmentVersion = version;
        app.environmentApplied = true;
    } else if (!app.useHdr && !app.environmentApplied) {
        app.renderer->setEnvironment(nullptr);
        app.environmentApplied = true;
    }
}

// Builds the renderer's flat snapshot from the ECS. The renderer never sees entities.
void extractRenderScene(App& app)
{
    EMBER_PROFILE_FUNCTION();
    render::RenderScene& out = app.renderScene;
    out.instances.clear(); // keeps its capacity: no allocation in the steady state
    entt::registry& registry = app.scene.registry();
    for (auto [entity, mesh, world] : registry.view<scene::MeshRenderer, scene::WorldTransform>().each()) {
        const auto it = app.models.find(mesh.model);
        if (it != app.models.end() && it->second.handle.isValid()) {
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

} // namespace

void FlyCamera::update(render::Camera& camera, platform::Window& window, f32 dt)
{
    const bool looking = window.isMouseDown(platform::MouseButton::Right);
    window.setRelativeMouseMode(looking);
    if (looking) {
        constexpr f32 sensitivity = 0.0025f;
        camera.yaw -= window.mouseDeltaX() * sensitivity;
        camera.pitch = glm::clamp(camera.pitch - window.mouseDeltaY() * sensitivity, -1.55f, 1.55f);
        speed = glm::clamp(speed * std::pow(1.2f, window.scrollDelta()), 0.1f, 200.0f);
    }
    using platform::Key;
    vec3 move(0.0f);
    move += camera.forward() * (static_cast<f32>(window.isKeyDown(Key::W)) - static_cast<f32>(window.isKeyDown(Key::S)));
    move += camera.right() * (static_cast<f32>(window.isKeyDown(Key::D)) - static_cast<f32>(window.isKeyDown(Key::A)));
    move.y += static_cast<f32>(window.isKeyDown(Key::E)) - static_cast<f32>(window.isKeyDown(Key::Q));
    if (glm::length(move) > 0.0f) {
        const f32 boost = window.isKeyDown(Key::LeftShift) ? 4.0f : 1.0f;
        camera.position += glm::normalize(move) * speed * boost * dt;
    }
}

void setSunAngles(App& app, f32 azimuthDegrees, f32 elevationDegrees)
{
    for (auto [entity, light, transform] : app.scene.registry().view<scene::DirectionalLight, scene::Transform>().each()) {
        const f32 az = glm::radians(azimuthDegrees);
        const f32 el = glm::radians(elevationDegrees);
        const vec3 towardSun(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        transform.rotation = glm::quatLookAt(-towardSun, vec3(0, 1, 0)); // -Z points where the light travels
    }
}

void buildDefaultScene(App& app)
{
    scene::Scene& scene = app.scene;
    scene.clear();
    app.selected = scene::kNullEntity;

    const scene::Entity sun = scene.create("Sun");
    scene.registry().emplace<scene::DirectionalLight>(sun);
    setSunAngles(app, 35.0f, 40.0f);

    const scene::Entity shapes = scene.create("Test shapes");
    scene.registry().emplace<scene::MeshRenderer>(shapes, kTestSceneModel);

    // A spinning pivot with the helmet as its child: shows the hierarchy at work.
    const scene::Entity pivot = scene.create("Turntable");
    scene.registry().get<scene::Transform>(pivot).position = vec3(0.0f, 1.1f, 0.0f);
    scene.registry().emplace<scene::Spin>(pivot, scene::Spin{vec3(0, 1, 0), 0.4f});

    const Guid helmet = app.assets->findBySource("models/DamagedHelmet/DamagedHelmet.glb");
    if (helmet.isValid()) {
        const scene::Entity e = scene.create("Damaged Helmet", pivot);
        scene.registry().get<scene::Transform>(e).scale = vec3(0.8f);
        scene.registry().emplace<scene::MeshRenderer>(e, helmet);
    } else {
        EMBER_LOG_WARN("Helmet not cooked. Run tools/fetch-sample-content.ps1, then rebuild.");
    }

    // A slowly orbiting ring of colored point lights (clustered lighting), and a spotlight.
    const scene::Entity ring = scene.create("Light ring");
    scene.registry().get<scene::Transform>(ring).position = vec3(0.0f, 0.4f, 0.0f);
    scene.registry().emplace<scene::Spin>(ring, scene::Spin{vec3(0, 1, 0), -0.3f});
    const vec3 colors[] = {{1.0f, 0.35f, 0.2f}, {0.2f, 0.6f, 1.0f}, {0.3f, 1.0f, 0.4f}, {1.0f, 0.8f, 0.3f},
                           {0.8f, 0.3f, 1.0f}, {0.2f, 1.0f, 0.9f}};
    constexpr int kRingLights = 12;
    for (int i = 0; i < kRingLights; ++i) {
        const f32 angle = static_cast<f32>(i) / kRingLights * glm::two_pi<f32>();
        const scene::Entity light = scene.create("Point light", ring);
        scene.registry().get<scene::Transform>(light).position = vec3(std::cos(angle), 0.0f, std::sin(angle)) * 4.5f;
        scene.registry().emplace<scene::PointLight>(light, scene::PointLight{colors[i % 6], 6.0f, 4.0f});
    }
    const scene::Entity spot = scene.create("Spotlight");
    scene::Transform& spotTransform = scene.registry().get<scene::Transform>(spot);
    spotTransform.position = vec3(-3.0f, 4.0f, 3.0f);
    spotTransform.rotation = glm::quatLookAtRH(glm::normalize(vec3(3.0f, -4.0f, -3.0f)), vec3(0, 1, 0));
    scene.registry().emplace<scene::SpotLight>(spot);

    scene.updateTransforms();
}

// A city grid for measuring GPU culling at scale: 4 m blocks, each either a building (a box of
// random height, which hides what is behind it from street level) or three spheres. With the camera
// in a street, frustum culling removes most draws and occlusion culling most of the rest.
void buildStressScene(App& app, u32 grid)
{
    scene::Scene& scene = app.scene;
    scene.clear();
    app.selected = scene::kNullEntity;

    const scene::Entity sun = scene.create("Sun");
    scene.registry().emplace<scene::DirectionalLight>(sun);
    setSunAngles(app, 35.0f, 40.0f);

    constexpr f32 kBlock = 4.0f;
    const f32 half = static_cast<f32>(grid) * kBlock * 0.5f;
    const scene::Entity ground = scene.create("Ground");
    scene::Transform& groundTransform = scene.registry().get<scene::Transform>(ground);
    groundTransform.position = vec3(0.0f, -0.1f, 0.0f);
    groundTransform.scale = vec3(2.0f * half + 8.0f, 0.2f, 2.0f * half + 8.0f);
    scene.registry().emplace<scene::MeshRenderer>(ground, kStressBoxModel);

    const scene::Entity city = scene.create("City");
    const vec2 sphereOffsets[] = {{-0.9f, -0.9f}, {0.9f, -0.6f}, {0.0f, 0.9f}};
    for (u32 x = 0; x < grid; ++x) {
        for (u32 z = 0; z < grid; ++z) {
            const vec3 center((static_cast<f32>(x) + 0.5f) * kBlock - half, 0.0f, (static_cast<f32>(z) + 0.5f) * kBlock - half);
            if (cellRandom(x, z, 0) < 0.3f) {
                const f32 height = 3.0f + 11.0f * cellRandom(x, z, 1);
                const scene::Entity e = scene.create("Building", city);
                scene::Transform& t = scene.registry().get<scene::Transform>(e);
                t.position = center + vec3(0.0f, height * 0.5f, 0.0f);
                t.scale = vec3(2.6f, height, 2.6f);
                scene.registry().emplace<scene::MeshRenderer>(e, kStressBoxModel);
                continue;
            }
            for (u32 s = 0; s < 3; ++s) {
                const scene::Entity e = scene.create("Sphere", city);
                const f32 scale = 0.6f + 0.6f * cellRandom(x, z, 2 + s);
                scene::Transform& t = scene.registry().get<scene::Transform>(e);
                t.position = center + vec3(sphereOffsets[s].x, 0.5f * scale, sphereOffsets[s].y);
                t.scale = vec3(scale);
                scene.registry().emplace<scene::MeshRenderer>(e, kStressSphereModel);
            }
        }
    }
    scene.updateTransforms();
}

} // namespace sandbox

using namespace sandbox;

int main(int argc, char** argv)
{
    EMBER_LOG_INFO("Ember sandbox starting");
    App app;
    app.options = parseOptions(argc, argv);
    const Options& options = app.options;

    app.window = platform::Window::create({.title = "Ember Sandbox", .width = 1600, .height = 900});
    if (!app.window) {
        return 1;
    }
    rhi::DeviceDesc deviceDesc;
    deviceDesc.window = app.window->nativeHandle();
    deviceDesc.width = app.window->width();
    deviceDesc.height = app.window->height();
    deviceDesc.vsync = options.vsync;
#if defined(EMBER_DEBUG)
    deviceDesc.enableValidation = options.validation;
#endif
    app.device = rhi::Device::create(deviceDesc);
    if (!app.device) {
        return 1;
    }
    app.renderer = render::Renderer::create(*app.device);
    if (!app.renderer) {
        return 1;
    }
    app.renderer->settings().debugView = static_cast<render::DebugView>(options.debugView);
    app.renderer->settings().meshShaders = options.meshShaders;
    app.renderer->settings().occlusionCulling = options.occlusionCulling;
    app.renderer->settings().frustumCulling = options.frustumCulling;
    app.renderer->settings().meshletCulling = options.meshletCulling;
    app.renderer->settings().visibilityBuffer = options.visibilityBuffer;
    app.renderer->settings().asyncCompute = options.asyncCompute;

    app.jobs = std::make_unique<JobSystem>();
    app.assets = std::make_unique<asset::AssetManager>(
        asset::AssetManagerDesc{.contentDir = EMBER_CONTENT_DIR, .cookedDir = EMBER_COOKED_DIR, .cookerExe = EMBER_COOKER_EXE},
        *app.jobs);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    debugui::applyTheme({
        .fontDirectory = EMBER_CONTENT_DIR "/fonts",
        .fontSize = 16.0f,
        .dpiScale = app.window->displayScale(),
        .linearOutput = app.device->isBackbufferSrgb(),
    });
    app.window->initImGui();
    app.device->initImGui();

    // --- Scene ---------------------------------------------------------------------------------
    {
        const render::ModelHandle shapes = app.renderer->uploadModel(makeTestShapes());
        app.models[kTestSceneModel] = LoadedModel{shapes, 1, true};
        app.models[kStressSphereModel] = LoadedModel{app.renderer->uploadModel(makeStressSphere()), 1, true};
        app.models[kStressBoxModel] = LoadedModel{app.renderer->uploadModel(makeStressBox()), 1, true};
    }
    if (options.stressGrid > 0) {
        buildStressScene(app, options.stressGrid);
    } else if (!(fs::exists(options.scenePath) && options.capture.empty() && app.scene.loadFile(options.scenePath))) {
        buildDefaultScene(app); // automated captures always use the default scene
    }
    if (options.sun) {
        setSunAngles(app, (*options.sun)[0], (*options.sun)[1]);
    }
    app.environmentAsset = app.assets->findBySource("hdri/sky.hdr");
    app.useHdr = options.useHdr && app.environmentAsset.isValid();
    if (app.environmentAsset.isValid()) {
        app.assets->acquire(app.environmentAsset);
    }

    render::Camera& camera = app.renderScene.camera;
    camera.position = vec3(0.0f, 1.6f, 4.5f);
    camera.pitch = glm::radians(-10.0f);
    if (options.stressGrid > 0) {
        // At street level at the edge of the city, looking down a street.
        camera.position = vec3(options.stressGrid % 2 == 0 ? 0.0f : 2.0f, 1.7f, static_cast<f32>(options.stressGrid) * 2.0f + 4.0f);
        camera.pitch = 0.0f;
        app.fly.speed = 15.0f;
    }
    if (options.camera) {
        const auto& c = *options.camera;
        camera.position = vec3(c[0], c[1], c[2]);
        camera.yaw = glm::radians(c[3]);
        camera.pitch = glm::radians(c[4]);
    }
    if (!options.capture.empty()) {
        app.scene.registry().clear<scene::Spin>(); // deterministic screenshots
    }

    // --- Main loop -----------------------------------------------------------------------------
    u32 readyFrames = 0;
    auto lastTime = std::chrono::steady_clock::now();
    while (true) {
        app.window->pollEvents();
        if (app.window->shouldClose()) {
            break;
        }
        if (app.window->isMinimized()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }
        if (app.window->consumeResized()) {
            app.device->resize(app.window->width(), app.window->height());
        }
        const auto now = std::chrono::steady_clock::now();
        const f32 dt = std::min(std::chrono::duration<f32>(now - lastTime).count(), 0.1f);
        lastTime = now;

        // Systems, in order.
        app.assets->update();
        app.renderer->reloadChangedShaders();
        app.fly.update(camera, *app.window, dt);
        spinSystem(app.scene, dt);
        app.scene.updateTransforms(app.jobs.get());
        syncModels(app);
        syncEnvironment(app);
        extractRenderScene(app);
        trackPassTimes(app, options.logGpuTimes && readyFrames > 0);

        app.device->beginImGuiFrame();
        app.window->beginImGuiFrame();
        ImGui::NewFrame();
        drawEditor(app);
        ImGui::Render();

        // Automated captures wait until every asset has finished loading.
        const bool assetsSettled = app.assets->loadsInFlight() == 0 && app.renderer->pendingUploads() == 0;
        const bool lastCaptureFrame = !options.capture.empty() && assetsSettled && readyFrames + 1 >= options.captureFrames;
        if (app.window->wasKeyPressed(platform::Key::F12) || app.requestScreenshot) {
            app.renderer->requestCapture(screenshotPath());
            app.requestScreenshot = false;
        }
        if (lastCaptureFrame) {
            app.renderer->requestCapture(options.capture);
        }

        if (rhi::CommandList* cmd = app.device->beginFrame()) {
            app.renderer->render(*cmd, app.renderScene);
            if (options.capture.empty() || options.captureUi) {
                app.device->renderImGui(*cmd);
            }
            app.renderer->recordCapture(*cmd);
            app.device->endFrame();
            readyFrames += assetsSettled ? 1 : 0;
        }
        EMBER_PROFILE_FRAME();
        if (lastCaptureFrame) {
            break;
        }
    }

    app.device->waitIdle();
    app.renderer->finishCapture();
    if (options.logGpuTimes) {
        logPassTimes(app);
    }
    for (auto& [guid, loaded] : app.models) {
        app.renderer->destroyModel(loaded.handle);
        app.renderer->destroyModel(loaded.pending);
    }
    app.assets.reset();
    app.renderer.reset();
    app.device->shutdownImGui();
    app.window->shutdownImGui();
    ImGui::DestroyContext();
    EMBER_LOG_INFO("Shutting down");
    return 0;
}
