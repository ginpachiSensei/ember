// Sandbox: the test bed where new engine features are tried out: an ECS scene with a hierarchy,
// cooked assets, a reflection-driven inspector and scene files. The engine itself (startup, frame
// loop, rendering, shutdown) is in engine/runtime; this is only the application on top of it.
//
// Controls: hold right mouse + WASD/QE to fly (Shift = fast, scroll = speed), F12 = screenshot, Esc = quit.
// Command line, besides the engine's flags (see ember/runtime/EngineDesc.h):
//   --scene <file.json>  scene file to load/save (default: content/scenes/sandbox.scene.json)
//   --hdr                start with the HDR sky (content/hdri/sky.hdr) instead of the procedural one
//   --camera x,y,z,yaw,pitch   start camera (degrees)       --sun azimuth,elevation (degrees)
//   --stress <n>         stress scene: n x n city blocks (~2.4 draws each) instead of the default scene
//   --room               room scene: a closed room with red and green walls, sunlit through a window
//                        (global illumination tests: all its indirect light is bounced sunlight)
//   --import <file>      import a .glb/.gltf at startup and place it in front of the camera (repeatable),
//                        like dropping it on the window or the Assets panel's "Import model..." button
//   --orbit <seconds>    circle the camera around the origin, a turn per <seconds>, moving in to a
//                        third of the start distance and back each turn (streaming / LOD tests)

#include "Sandbox.h"

#include "ember/core/Log.h"

#include <cmath>
#include <string>
#include <utility>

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

Options parseOptions(const std::vector<std::string>& args)
{
    Options options;
    options.scenePath = fs::path(EMBER_CONTENT_DIR) / "scenes/sandbox.scene.json";
    for (usize i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        const bool hasValue = i + 1 < args.size();
        if (arg == "--scene" && hasValue) {
            options.scenePath = args[++i];
            options.sceneGiven = true;
        } else if (arg == "--hdr") {
            options.useHdr = true;
        } else if (arg == "--camera" && hasValue) {
            options.camera = parseFloats<5>(args[++i]);
        } else if (arg == "--sun" && hasValue) {
            options.sun = parseFloats<2>(args[++i]);
        } else if (arg == "--stress" && hasValue) {
            options.stressGrid = static_cast<u32>(std::stoul(args[++i]));
        } else if (arg == "--room") {
            options.room = true;
        } else if (arg == "--orbit" && hasValue) {
            options.orbitSeconds = std::stof(args[++i]);
        } else if (arg == "--import" && hasValue) {
            const std::string& file = args[++i];
            options.imports.emplace_back(std::u8string(file.begin(), file.end()));
        } else {
            EMBER_LOG_WARN("Unknown argument '{}'", arg);
        }
    }
    return options;
}

// Spheres in a grid (metallic rows x roughness columns), a ground plane, a couple of cubes, and
// some glass (alpha-blended) in front: tinted spheres and a pane.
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
    // Glass: double-sided, so the far side of each sphere shows through the near side.
    const vec4 tints[4] = {vec4(0.2f, 0.6f, 1.0f, 0.35f), vec4(0.3f, 1.0f, 0.5f, 0.45f), vec4(1.0f, 0.85f, 0.2f, 0.55f),
                           vec4(1.0f, 0.3f, 0.4f, 0.7f)};
    for (int i = 0; i < 4; ++i) {
        const u32 glass = asset::addMaterial(model, {.baseColorFactor = tints[i],
                                                     .metallicFactor = 0.0f,
                                                     .roughnessFactor = 0.08f,
                                                     .alphaMode = asset::AlphaMode::Blend,
                                                     .doubleSided = true,
                                                     .name = "Glass"});
        const u32 mesh = asset::addSphereMesh(model, glass, 0.3f);
        model.instances.push_back({glm::translate(mat4(1.0f), vec3(-1.95f + 1.3f * static_cast<f32>(i), 0.3f, 1.4f)), mesh});
    }
    const u32 pane = asset::addMaterial(model, {.baseColorFactor = vec4(0.75f, 0.9f, 1.0f, 0.2f),
                                                .metallicFactor = 0.0f,
                                                .roughnessFactor = 0.05f,
                                                .alphaMode = asset::AlphaMode::Blend,
                                                .doubleSided = true,
                                                .name = "Glass pane"});
    const u32 paneMesh = asset::addPlaneMesh(model, pane, 1.6f);
    model.instances.push_back({glm::translate(mat4(1.0f), vec3(2.3f, 0.8f, 2.4f)) *
                                   glm::rotate(mat4(1.0f), -0.45f, vec3(0, 1, 0)) *
                                   glm::rotate(mat4(1.0f), glm::half_pi<f32>(), vec3(1, 0, 0)),
                               paneMesh});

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

// A closed room, 8 x 4 x 8 m inside, with a window in the red (-X) wall; the opposite wall is green,
// the rest white, with two boxes on the floor. Lit only by the sun through the window (and the bit of
// sky it shows), so everything else in it is bounced light.
asset::Model makeRoom()
{
    asset::Model model;
    model.name = "Room";
    auto material = [&](vec3 color) {
        return asset::addMaterial(model, {.baseColorFactor = vec4(color, 1.0f), .metallicFactor = 0.0f, .roughnessFactor = 0.8f});
    };
    const u32 white = asset::addCubeMesh(model, material(vec3(0.75f)), 0.5f);
    const u32 red = asset::addCubeMesh(model, material(vec3(0.75f, 0.08f, 0.06f)), 0.5f);
    const u32 green = asset::addCubeMesh(model, material(vec3(0.1f, 0.65f, 0.12f)), 0.5f);
    auto box = [&](u32 mesh, vec3 center, vec3 size, f32 yawDegrees = 0.0f) {
        const mat4 m = glm::translate(mat4(1.0f), center) * glm::rotate(mat4(1.0f), glm::radians(yawDegrees), vec3(0, 1, 0)) *
                       glm::scale(mat4(1.0f), size);
        model.instances.push_back({m, mesh});
    };
    box(white, {0.0f, -0.1f, 0.0f}, {8.4f, 0.2f, 8.4f});  // floor
    box(white, {0.0f, 4.1f, 0.0f}, {8.4f, 0.2f, 8.4f});   // ceiling
    box(white, {0.0f, 2.0f, -4.1f}, {8.4f, 4.4f, 0.2f});  // back
    box(white, {0.0f, 2.0f, 4.1f}, {8.4f, 4.4f, 0.2f});   // front (behind the camera)
    box(green, {4.1f, 2.0f, 0.0f}, {0.2f, 4.4f, 8.4f});   // right
    // Left, red, around a 3 x 1.6 m window (z -1.5..1.5, y 1.2..2.8).
    box(red, {-4.1f, 0.5f, 0.0f}, {0.2f, 1.4f, 8.4f});
    box(red, {-4.1f, 3.5f, 0.0f}, {0.2f, 1.4f, 8.4f});
    box(red, {-4.1f, 2.0f, -2.85f}, {0.2f, 1.6f, 2.7f});
    box(red, {-4.1f, 2.0f, 2.85f}, {0.2f, 1.6f, 2.7f});
    box(white, {1.5f, 0.75f, -1.2f}, vec3(1.5f), 15.0f);
    box(white, {-1.2f, 1.25f, -2.3f}, {1.2f, 2.5f, 1.2f}, -20.0f);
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

// --- Systems: plain functions that loop over components ------------------------------------

void spinSystem(scene::Scene& scene, f32 dt)
{
    for (auto [entity, spin, transform] : scene.registry().view<scene::Spin, scene::Transform>().each()) {
        if (glm::length(spin.axis) > 0.0f) {
            transform.rotation = glm::normalize(glm::angleAxis(spin.speed * dt, glm::normalize(spin.axis)) * transform.rotation);
        }
    }
}

void setSunAngles(scene::Scene& scene, f32 azimuthDegrees, f32 elevationDegrees)
{
    for (auto [entity, light, transform] : scene.registry().view<scene::DirectionalLight, scene::Transform>().each()) {
        const f32 az = glm::radians(azimuthDegrees);
        const f32 el = glm::radians(elevationDegrees);
        const vec3 towardSun(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        transform.rotation = glm::quatLookAt(-towardSun, vec3(0, 1, 0)); // -Z points where the light travels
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

void Sandbox::buildDefaultScene(runtime::Engine& engine)
{
    scene::Scene& scene = engine.world().scene();
    scene.clear();
    selected = scene::kNullEntity;

    const scene::Entity sun = scene.create("Sun");
    scene.registry().emplace<scene::DirectionalLight>(sun);
    setSunAngles(scene, 35.0f, 40.0f);

    const scene::Entity shapes = scene.create("Test shapes");
    scene.registry().emplace<scene::MeshRenderer>(shapes, kTestSceneModel);

    // A spinning pivot with the helmet as its child: shows the hierarchy at work.
    const scene::Entity pivot = scene.create("Turntable");
    scene.registry().get<scene::Transform>(pivot).position = vec3(0.0f, 1.1f, 0.0f);
    scene.registry().emplace<scene::Spin>(pivot, scene::Spin{vec3(0, 1, 0), 0.4f});

    const Guid helmet = engine.assets().findBySource("models/DamagedHelmet/DamagedHelmet.glb");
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

void Sandbox::buildRoomScene(runtime::Engine& engine)
{
    scene::Scene& scene = engine.world().scene();
    scene.clear();
    selected = scene::kNullEntity;
    const scene::Entity sun = scene.create("Sun");
    scene.registry().emplace<scene::DirectionalLight>(sun);
    setSunAngles(scene, -75.0f, 28.0f); // low, from -X: through the window onto the floor
    const scene::Entity room = scene.create("Room");
    scene.registry().emplace<scene::MeshRenderer>(room, kRoomModel);
    scene.updateTransforms();
}

// A city grid for measuring GPU culling at scale: 4 m blocks, each either a building (a box of
// random height, which hides what is behind it from street level) or three spheres. With the camera
// in a street, frustum culling removes most draws and occlusion culling most of the rest.
void Sandbox::buildStressScene(runtime::Engine& engine, u32 grid)
{
    scene::Scene& scene = engine.world().scene();
    scene.clear();
    selected = scene::kNullEntity;

    const scene::Entity sun = scene.create("Sun");
    scene.registry().emplace<scene::DirectionalLight>(sun);
    setSunAngles(scene, 35.0f, 40.0f);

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

bool Sandbox::onInit(runtime::Engine& engine)
{
    runtime::World& world = engine.world();
    world.registerBuiltInModel(engine.renderer(), kTestSceneModel, makeTestShapes());
    world.registerBuiltInModel(engine.renderer(), kStressSphereModel, makeStressSphere());
    world.registerBuiltInModel(engine.renderer(), kStressBoxModel, makeStressBox());
    world.registerBuiltInModel(engine.renderer(), kRoomModel, makeRoom());

    const bool capturing = engine.desc().capture.enabled();
    if (options.stressGrid > 0) {
        buildStressScene(engine, options.stressGrid);
    } else if (options.room) {
        buildRoomScene(engine);
    } else if (!(fs::exists(options.scenePath) && (!capturing || options.sceneGiven) &&
                 world.scene().loadFile(options.scenePath))) {
        buildDefaultScene(engine); // automated captures use the default scene unless --scene names one
    }
    if (options.sun) {
        setSunAngles(world.scene(), (*options.sun)[0], (*options.sun)[1]);
    }
    if (capturing) {
        world.scene().registry().clear<scene::Spin>(); // deterministic screenshots
    }

    hdrSky = engine.assets().findBySource("hdri/sky.hdr");
    if (hdrSky.isValid()) {
        engine.assets().acquire(hdrSky); // keep it loaded, so the editor can switch skies at once
        if (options.useHdr) {
            world.setEnvironment(hdrSky);
        }
    }

    render::Camera& camera = world.camera();
    camera.position = vec3(0.0f, 1.6f, 4.5f);
    camera.pitch = glm::radians(-10.0f);
    if (options.stressGrid > 0) {
        // At street level at the edge of the city, looking down a street.
        camera.position = vec3(options.stressGrid % 2 == 0 ? 0.0f : 2.0f, 1.7f, static_cast<f32>(options.stressGrid) * 2.0f + 4.0f);
        camera.pitch = 0.0f;
        fly.speed = 15.0f;
    }
    if (options.room) {
        camera.position = vec3(0.5f, 1.7f, 3.6f); // inside, by the front wall
        camera.yaw = glm::radians(-8.0f);
        camera.pitch = glm::radians(-12.0f);
    }
    if (options.camera) {
        const auto& c = *options.camera;
        camera.position = vec3(c[0], c[1], c[2]);
        camera.yaw = glm::radians(c[3]);
        camera.pitch = glm::radians(c[4]);
    }
    for (const fs::path& file : options.imports) {
        importFile(engine, file);
    }
    return true;
}

void Sandbox::onUpdate(runtime::Engine& engine, f32 dt)
{
    render::Camera& camera = engine.world().camera();
    if (options.orbitSeconds > 0.0f) {
        // Around the origin at the start height, looking at it; the distance swings in and out.
        static const vec3 start = camera.position;
        orbitTime += dt;
        const f32 angle = orbitTime / options.orbitSeconds * glm::two_pi<f32>();
        const f32 startDistance = glm::length(vec2(start.x, start.z));
        const f32 distance = startDistance * (2.0f + std::cos(angle)) / 3.0f;
        const f32 startAngle = std::atan2(start.x, start.z);
        camera.position = vec3(std::sin(startAngle + angle) * distance, start.y, std::cos(startAngle + angle) * distance);
        const vec3 toTarget = -camera.position;
        camera.yaw = std::atan2(-toTarget.x, -toTarget.z);
        camera.pitch = std::atan2(toTarget.y, glm::length(vec2(toTarget.x, toTarget.z)));
    } else {
        fly.update(camera, engine.window(), dt);
    }
    spinSystem(engine.world().scene(), dt);
    updateImports(engine);
}

void Sandbox::onImGui(runtime::Engine& engine)
{
    drawEditor(*this, engine);
}

void Sandbox::onShutdown(runtime::Engine& engine)
{
    if (hdrSky.isValid()) {
        engine.assets().release(hdrSky);
    }
}

} // namespace sandbox

int main(int argc, char** argv)
{
    using namespace ember;
    EMBER_LOG_INFO("Ember sandbox starting");

    runtime::EngineDesc desc;
    desc.title = "Ember Sandbox";
    desc.contentDir = EMBER_CONTENT_DIR;
    desc.cookedDir = EMBER_COOKED_DIR;
    desc.cookerExe = EMBER_COOKER_EXE;
    desc.screenshotDir = fs::path(EMBER_CONTENT_DIR).parent_path() / "screenshots";
    const std::vector<std::string> appArgs = runtime::parseEngineArgs(argc, argv, desc);

    sandbox::Sandbox app(sandbox::parseOptions(appArgs));
    return runtime::run(app, desc);
}
