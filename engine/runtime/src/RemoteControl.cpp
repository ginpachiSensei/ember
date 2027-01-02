#include "RemoteControl.h"

#include "ember/core/Log.h"
#include "ember/runtime/Engine.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace ember::runtime {

namespace {

constexpr u32 kDefaultFrames = 30; // enough for TAA to settle after the camera jumps
constexpr u32 kMaxFrames = 2000;
constexpr auto kLoadTimeout = std::chrono::seconds(180); // big scenes take over a minute to load
constexpr auto kWriteTimeout = std::chrono::seconds(10);
constexpr u32 kDebugViewCount = static_cast<u32>(render::DebugView::DdgiProbes) + 1;

Json cameraJson(const render::Camera& camera)
{
    return {{"position", {camera.position.x, camera.position.y, camera.position.z}},
            {"yaw", glm::degrees(camera.yaw)},
            {"pitch", glm::degrees(camera.pitch)}};
}

bool readVec3(const Json& json, vec3& out)
{
    if (!json.is_array() || json.size() != 3) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        const Json& value = json[static_cast<usize>(i)];
        if (!value.is_number() || std::abs(value.get<f64>()) > 1e6) {
            return false;
        }
        out[i] = value.get<f32>();
    }
    return true;
}

// {position, yaw, pitch} or {position, target}; what is missing stays as it is. Returns an error.
std::string readCamera(const Json& json, render::Camera& camera)
{
    if (!json.is_object()) {
        return "camera must be an object: {position, yaw, pitch} or {position, target}";
    }
    for (const auto& [key, value] : json.items()) {
        if (key != "position" && key != "target" && key != "yaw" && key != "pitch") {
            return std::format("camera has no '{}'", key);
        }
    }
    if (json.contains("position") && !readVec3(json["position"], camera.position)) {
        return "camera.position must be [x, y, z], in meters";
    }
    if (json.contains("target")) {
        vec3 target;
        if (!readVec3(json["target"], target)) {
            return "camera.target must be [x, y, z], in meters";
        }
        const vec3 to = target - camera.position;
        if (glm::length(to) < 1e-4f) {
            return "camera.target is where the camera is";
        }
        const f32 flat = glm::length(vec2(to.x, to.z));
        if (flat > 1e-4f) { // straight up or down: any yaw will do, so keep it
            camera.yaw = std::atan2(-to.x, -to.z);
        }
        camera.pitch = std::atan2(to.y, flat);
    }
    for (auto [key, angle] : {std::pair{"yaw", &camera.yaw}, std::pair{"pitch", &camera.pitch}}) {
        if (const auto it = json.find(key); it != json.end()) {
            if (!it->is_number() || std::abs(it->get<f64>()) > 1e6) {
                return std::format("camera.{} must be a number, in degrees", key);
            }
            *angle = glm::radians(it->get<f32>());
        }
    }
    camera.pitch = glm::clamp(camera.pitch, -1.55f, 1.55f); // like the fly camera: never straight up or down
    return {};
}

// A model the scene can't load would just never show up; say so instead. `values`: a MeshRenderer's.
std::string checkModel(const World& world, const asset::AssetManager& assets, const Json& values)
{
    const auto model = values.is_object() ? values.find("model") : values.end();
    if (!values.is_object() || model == values.end() || !model->is_string()) {
        return {}; // nothing to check, or the type check reports it
    }
    const std::string text = model->get<std::string>();
    const std::optional<Guid> guid = Guid::parse(text);
    if (!guid || !guid->isValid() || world.hasModel(*guid)) {
        return {};
    }
    const asset::ManifestEntry* entry = assets.manifest().find(*guid);
    if (!entry || entry->type != asset::AssetType::Model) {
        return std::format("No cooked model has the guid '{}'", text);
    }
    return {};
}

} // namespace

std::unique_ptr<RemoteControl> RemoteControl::start(const Engine& engine)
{
    auto control = std::make_unique<RemoteControl>();
    control->m_server = remote::Server::start(*engine.desc().remotePort);
    if (!control->m_server) {
        return nullptr;
    }
    // tools/mcp reads the port from this line.
    EMBER_LOG_INFO("Remote control on 127.0.0.1:{}", control->m_server->port());
    return control;
}

void RemoteControl::update(Engine& engine)
{
    // With --remote-exit the app belongs to its client: it ends with it, even if that one crashed.
    if (m_server->clientCount() > 0) {
        m_hadClient = true;
    } else if (m_hadClient && engine.desc().remoteExit) {
        EMBER_LOG_INFO("Remote control: the client left, quitting");
        engine.requestQuit();
        return;
    }

    for (remote::Request& request : m_server->takeRequests()) {
        m_queue.push_back(std::move(request));
    }
    updateScreenshot(engine);
    while (!m_screenshot && !m_queue.empty()) {
        const remote::Request request = std::move(m_queue.front());
        m_queue.pop_front();
        if (request.method == "screenshot") {
            if (const std::string error = beginScreenshot(engine, request); !error.empty()) {
                m_server->fail(request, error);
            }
            continue;
        }
        RemoteReply reply = handle(engine, request);
        if (reply.error.empty()) {
            m_server->respond(request, std::move(reply.result));
        } else {
            m_server->fail(request, reply.error);
        }
    }
}

RemoteReply RemoteControl::handle(Engine& engine, const remote::Request& request)
{
    World& world = engine.world();
    const Json& params = request.params;

    if (request.method == "info") {
        const auto& ids = world.scene().registry().view<scene::IdComponent>();
        return {{{"title", engine.desc().title},
                 {"entities", ids.size()},
                 {"camera", cameraJson(world.camera())},
                 {"loading", !engine.assetsSettled()},
                 {"minimized", engine.window().isMinimized()},
                 {"debug_view", static_cast<u32>(engine.renderer().settings().debugView)}},
                {}};
    }
    if (request.method == "quit") {
        engine.requestQuit();
        return {Json::object(), {}};
    }
    if (request.method == "get_camera") {
        return {cameraJson(world.camera()), {}};
    }
    if (request.method == "set_camera") {
        render::Camera camera = world.camera();
        if (std::string error = readCamera(params.value("camera", Json()), camera); !error.empty()) {
            return RemoteReply::fail(std::move(error));
        }
        world.camera() = camera;
        return {cameraJson(camera), {}};
    }
    if (request.method == "save_scene") {
        // A name, not a path: the port must not be a way to write files just anywhere.
        const auto name = params.find("name");
        const std::string text = name != params.end() && name->is_string() ? name->get<std::string>() : std::string();
        const bool valid = !text.empty() && text.size() <= 64 && std::all_of(text.begin(), text.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        });
        if (!valid) {
            return RemoteReply::fail("name is required: letters, digits, '-' and '_' only, without the extension");
        }
        const auto overwrite = params.find("overwrite");
        const std::filesystem::path path = engine.desc().contentDir / "scenes" / (text + ".scene.json");
        std::error_code ec;
        if (std::filesystem::exists(path, ec) && !(overwrite != params.end() && *overwrite == true)) {
            return RemoteReply::fail(std::format("content/scenes/{}.scene.json already exists. Pass overwrite to replace it", text));
        }
        if (!world.scene().saveFile(path)) {
            return RemoteReply::fail(std::format("Can't write {}", path.string()));
        }
        EMBER_LOG_INFO("Remote control: saved {}", path.string());
        return {{{"path", path.string()}}, {}};
    }

    // Scene methods. Model guids are checked here, because only the engine knows the assets.
    Json mesh;
    if (request.method == "create_entity" && params.contains("components") && params["components"].is_object()) {
        mesh = params["components"].value("MeshRenderer", Json());
    } else if (request.method == "set_component" && params.contains("component") && params["component"] == "MeshRenderer") {
        mesh = params.value("values", Json());
    }
    if (std::string error = checkModel(world, engine.assets(), mesh); !error.empty()) {
        return RemoteReply::fail(std::move(error));
    }
    std::optional<RemoteReply> reply = handleSceneMethod(world.scene(), request.method, params);
    if (!reply) {
        return RemoteReply::fail(std::format("Unknown method '{}'", request.method));
    }
    if (request.method == "get_entity" && reply->error.empty()) {
        // Its size in the world, to place other things around it.
        std::string error;
        const scene::Entity e = entityParam(world.scene(), params, "id", error);
        const auto* renderer = world.scene().registry().try_get<scene::MeshRenderer>(e);
        vec3 low;
        vec3 high;
        if (renderer && world.modelBounds(engine.renderer(), renderer->model, low, high)) {
            world.scene().updateTransforms(); // edits made since the last frame count
            const mat4& matrix = world.scene().registry().get<scene::WorldTransform>(e).matrix;
            vec3 worldLow(std::numeric_limits<f32>::max());
            vec3 worldHigh(std::numeric_limits<f32>::lowest());
            for (int i = 0; i < 8; ++i) {
                const vec3 corner((i & 1) ? high.x : low.x, (i & 2) ? high.y : low.y, (i & 4) ? high.z : low.z);
                const vec3 point = vec3(matrix * vec4(corner, 1.0f));
                worldLow = glm::min(worldLow, point);
                worldHigh = glm::max(worldHigh, point);
            }
            reply->result["world_bounds"] = {{"min", {worldLow.x, worldLow.y, worldLow.z}},
                                             {"max", {worldHigh.x, worldHigh.y, worldHigh.z}}};
        }
    }
    return std::move(*reply);
}

std::string RemoteControl::beginScreenshot(Engine& engine, const remote::Request& request)
{
    const Json& params = request.params;
    Screenshot shot;
    shot.request = request;
    shot.savedCamera = engine.world().camera();
    shot.savedView = engine.renderer().settings().debugView;
    shot.framesLeft = kDefaultFrames;

    if (const auto camera = params.find("camera"); camera != params.end()) {
        render::Camera wanted = shot.savedCamera;
        if (std::string error = readCamera(*camera, wanted); !error.empty()) {
            return error;
        }
        shot.camera = wanted;
    }
    render::DebugView view = shot.savedView;
    if (const auto it = params.find("view"); it != params.end()) {
        if (!it->is_number_unsigned() || it->get<u64>() >= kDebugViewCount) {
            return std::format("view must be a debug view number, 0 to {}", kDebugViewCount - 1);
        }
        view = static_cast<render::DebugView>(it->get<u32>());
    }
    if (const auto it = params.find("frames"); it != params.end()) {
        if (!it->is_number_unsigned() || it->get<u64>() < 1 || it->get<u64>() > kMaxFrames) {
            return std::format("frames must be 1 to {}", kMaxFrames);
        }
        shot.framesLeft = it->get<u32>();
    }
    if (const auto it = params.find("ui"); it != params.end()) {
        if (!it->is_boolean()) {
            return "ui must be true or false";
        }
        shot.ui = it->get<bool>();
    }

    const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());
    shot.path = engine.desc().screenshotDir / "remote" / std::format("{}-{}.png", stamp.count(), ++m_screenshotCount);
    shot.deadline = Clock::now() + kLoadTimeout;
    engine.renderer().settings().debugView = view;
    m_screenshot = std::move(shot);
    return {};
}

void RemoteControl::updateScreenshot(Engine& engine)
{
    if (!m_screenshot) {
        return;
    }
    Screenshot& shot = *m_screenshot;
    std::error_code ec;
    if (shot.captured && std::filesystem::exists(shot.path, ec)) {
        m_server->respond(shot.request, {{"path", shot.path.string()}, {"camera", cameraJson(engine.world().camera())}});
    } else if (engine.window().isMinimized()) {
        m_server->fail(shot.request, "The window is minimized, so nothing is rendered");
    } else if (Clock::now() > shot.deadline) {
        m_server->fail(shot.request, shot.captured ? "The screenshot wasn't written; see the log" : "Assets are still loading; try again");
    } else {
        return;
    }
    if (shot.camera) {
        engine.world().camera() = shot.savedCamera;
    }
    engine.renderer().settings().debugView = shot.savedView;
    m_screenshot.reset();
}

void RemoteControl::overrideCamera(Engine& engine)
{
    if (m_screenshot && m_screenshot->camera) {
        engine.world().camera() = *m_screenshot->camera;
    }
}

bool RemoteControl::prepareFrame(Engine& engine, bool assetsSettled)
{
    if (!m_screenshot || m_screenshot->captured || !assetsSettled || --m_screenshot->framesLeft > 0) {
        return false;
    }
    engine.renderer().requestCapture(m_screenshot->path); // written at the start of the next frame
    m_screenshot->captured = true;
    m_screenshot->deadline = Clock::now() + kWriteTimeout;
    return !m_screenshot->ui;
}

} // namespace ember::runtime
