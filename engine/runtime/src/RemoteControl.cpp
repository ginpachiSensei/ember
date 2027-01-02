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
constexpr u32 kDefaultSamples = 120;
constexpr u32 kWarmupFrames = 20; // GPU timings arrive a few frames late, and culling and streaming adapt
constexpr u32 kMaxFrames = 2000;
constexpr auto kLoadTimeout = std::chrono::seconds(180); // big scenes take over a minute to load
constexpr auto kWriteTimeout = std::chrono::seconds(10);
constexpr auto kImportTimeout = std::chrono::minutes(15);
constexpr usize kDefaultLogLines = 100;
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

f32 median(std::vector<f32> values)
{
    if (values.empty()) {
        return 0.0f;
    }
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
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
    updateTask(engine);
    while (!m_task && !m_queue.empty()) {
        const remote::Request request = std::move(m_queue.front());
        m_queue.pop_front();
        const bool screenshot = request.method == "screenshot";
        const bool import = request.method == "import_model";
        if (screenshot || import || request.method == "gpu_stats") {
            const std::string error = import ? beginImport(engine, request)
                                             : beginFrames(engine, request, screenshot ? TaskKind::Screenshot : TaskKind::Measure);
            if (!error.empty()) {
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
    if (request.method == "log") {
        u64 after = 0;
        u64 limit = kDefaultLogLines;
        for (auto [key, value] : {std::pair{"after", &after}, std::pair{"limit", &limit}}) {
            if (const auto it = params.find(key); it != params.end()) {
                if (!it->is_number_unsigned()) {
                    return RemoteReply::fail(std::format("{} must be a whole number, 0 or more", key));
                }
                *value = it->get<u64>();
            }
        }
        const auto warnings = params.find("warnings");
        std::vector<LogEntry> entries = logHistory(after);
        const u64 last = entries.empty() ? after : entries.back().number;
        if (warnings != params.end() && *warnings == true) {
            std::erase_if(entries, [](const LogEntry& e) { return e.level < LogLevel::Warn; });
        }
        Json lines = Json::array();
        for (usize i = entries.size() - static_cast<usize>(std::min<u64>(limit, entries.size())); i < entries.size(); ++i) {
            lines.push_back(entries[i].text);
        }
        return {{{"last", last}, {"lines", std::move(lines)}}, {}};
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

std::string RemoteControl::beginFrames(Engine& engine, const remote::Request& request, TaskKind kind)
{
    const Json& params = request.params;
    Task task;
    task.kind = kind;
    task.request = request;
    task.savedCamera = engine.world().camera();
    task.savedView = engine.renderer().settings().debugView;
    task.framesLeft = kind == TaskKind::Measure ? kDefaultSamples : kDefaultFrames;
    task.warmupFrames = kind == TaskKind::Measure ? kWarmupFrames : 0;

    if (const auto camera = params.find("camera"); camera != params.end()) {
        render::Camera wanted = task.savedCamera;
        if (std::string error = readCamera(*camera, wanted); !error.empty()) {
            return error;
        }
        task.camera = wanted;
    }
    if (const auto it = params.find("frames"); it != params.end()) {
        if (!it->is_number_unsigned() || it->get<u64>() < 1 || it->get<u64>() > kMaxFrames) {
            return std::format("frames must be 1 to {}", kMaxFrames);
        }
        task.framesLeft = it->get<u32>();
    }
    render::DebugView view = task.savedView;
    if (kind == TaskKind::Screenshot) {
        if (const auto it = params.find("view"); it != params.end()) {
            if (!it->is_number_unsigned() || it->get<u64>() >= kDebugViewCount) {
                return std::format("view must be a debug view number, 0 to {}", kDebugViewCount - 1);
            }
            view = static_cast<render::DebugView>(it->get<u32>());
        }
        if (const auto it = params.find("ui"); it != params.end()) {
            if (!it->is_boolean()) {
                return "ui must be true or false";
            }
            task.ui = it->get<bool>();
        }
        const auto stamp =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());
        task.path = engine.desc().screenshotDir / "remote" / std::format("{}-{}.png", stamp.count(), ++m_screenshotCount);
    }
    task.deadline = Clock::now() + kLoadTimeout;
    engine.renderer().settings().debugView = view;
    m_task = std::move(task);
    return {};
}

std::string RemoteControl::beginImport(Engine& engine, const remote::Request& request)
{
    const auto file = request.params.find("file");
    if (file == request.params.end() || !file->is_string()) {
        return "file is required: the path of a .glb or .gltf file";
    }
    const std::string utf8 = file->get<std::string>();
    Task task;
    task.kind = TaskKind::Import;
    task.request = request;
    task.path = std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
    task.deadline = Clock::now() + kImportTimeout;
    (void)engine.assets().takeImports(asset::AssetManager::kRemoteImports); // left over from one that timed out
    if (!engine.assets().importFile(task.path, asset::AssetManager::kRemoteImports)) {
        return "Can't import that: only .glb and .gltf models, in an app that has the cooker";
    }
    m_task = std::move(task);
    return {};
}

void RemoteControl::updateTask(Engine& engine)
{
    if (!m_task) {
        return;
    }
    Task& task = *m_task;
    if (task.kind == TaskKind::Import) {
        for (const asset::ImportResult& result : engine.assets().takeImports(asset::AssetManager::kRemoteImports)) {
            if (result.file != task.path) {
                continue;
            }
            if (result.guid.isValid()) {
                m_server->respond(task.request, {{"guid", result.guid.toString()}, {"source", "content/" + result.source}});
            } else {
                m_server->fail(task.request, std::format("Import failed: {}", result.error));
            }
            m_task.reset();
            return;
        }
        if (Clock::now() > task.deadline) {
            m_server->fail(task.request, "The import is taking too long; see the log");
            m_task.reset();
        }
        return;
    }

    std::error_code ec;
    if (task.rendered && task.kind == TaskKind::Measure) {
        m_server->respond(task.request, measurements(engine));
    } else if (task.rendered && std::filesystem::exists(task.path, ec)) {
        m_server->respond(task.request, {{"path", task.path.string()}, {"camera", cameraJson(engine.world().camera())}});
    } else if (engine.window().isMinimized()) {
        m_server->fail(task.request, "The window is minimized, so nothing is rendered");
    } else if (Clock::now() > task.deadline) {
        m_server->fail(task.request, task.rendered ? "The screenshot wasn't written; see the log" : "Assets are still loading; try again");
    } else {
        return;
    }
    if (task.camera) {
        engine.world().camera() = task.savedCamera;
    }
    engine.renderer().settings().debugView = task.savedView;
    m_task.reset();
}

void RemoteControl::overrideCamera(Engine& engine)
{
    if (m_task && m_task->camera) {
        engine.world().camera() = *m_task->camera;
    }
}

bool RemoteControl::prepareFrame(Engine& engine, bool assetsSettled)
{
    if (!m_task || m_task->kind == TaskKind::Import || m_task->rendered || !assetsSettled) {
        return false;
    }
    Task& task = *m_task;
    task.deadline = Clock::now() + kWriteTimeout; // loading is over; now it only has to keep rendering
    if (task.warmupFrames > 0) {
        --task.warmupFrames;
        return false;
    }
    if (task.kind == TaskKind::Measure) {
        sample(engine);
    }
    if (--task.framesLeft > 0) {
        return false;
    }
    task.rendered = true;
    if (task.kind == TaskKind::Measure) {
        return false;
    }
    engine.renderer().requestCapture(task.path); // written at the start of the next frame
    return !task.ui;
}

void RemoteControl::sample(Engine& engine)
{
    const EngineStats& stats = engine.stats();
    const usize newest = (stats.frameTimeIndex + stats.frameTimesMs.size() - 1) % stats.frameTimesMs.size();
    m_task->frameMs.push_back(stats.frameTimesMs[newest]);
    for (const rhi::Device::GpuTiming& timing : engine.device().gpuTimings()) {
        if (timing.depth == 0) { // nested timers are part of these
            m_task->passMs[{timing.name, timing.queue != rhi::QueueType::Graphics}].push_back(timing.ms);
        }
    }
}

// Medians: a mean is skewed by the odd frame where Windows gives the GPU to another program.
Json RemoteControl::measurements(Engine& engine)
{
    struct Pass {
        std::string name;
        bool async;
        f32 ms;
    };
    std::vector<Pass> passes;
    f32 graphics = 0.0f;
    f32 async = 0.0f;
    for (const auto& [key, samples] : m_task->passMs) {
        passes.push_back({key.first, key.second, median(samples)});
        (key.second ? async : graphics) += passes.back().ms;
    }
    std::stable_sort(passes.begin(), passes.end(), [](const Pass& a, const Pass& b) { return a.ms > b.ms; });
    Json passJson = Json::array();
    for (const Pass& pass : passes) {
        passJson.push_back({{"name", pass.name}, {"ms", pass.ms}});
        if (pass.async) {
            passJson.back()["async_compute"] = true;
        }
    }

    constexpr f64 kMiB = 1024.0 * 1024.0;
    const render::RenderStats& s = engine.renderer().stats();
    const rhi::Device::MemoryUsage memory = engine.device().gpuMemory();
    const f32 frameMs = median(m_task->frameMs);
#if defined(EMBER_DEBUG)
    const bool debugBuild = true;
#else
    const bool debugBuild = false;
#endif
    return {{"frames_measured", m_task->frameMs.size()},
            {"frame_ms", frameMs},
            {"fps", frameMs > 0.0f ? 1000.0f / frameMs : 0.0f},
            {"vsync", engine.desc().vsync},
            {"debug_build", debugBuild},
            {"gpu_ms", {{"graphics", graphics}, {"async_compute", async}}},
            {"passes", std::move(passJson)},
            {"draws", {{"total", s.draws}, {"drawn", s.drawsEarly + s.drawsLate}, {"outside_view", s.drawsFrustumCulled}, {"occluded", s.drawsOccluded}}},
            {"meshlets_drawn", s.meshletsDrawn},
            {"triangles_drawn", s.triangles},
            {"point_and_spot_lights", s.lights},
            {"streaming", {{"models", s.streamedModels},
                           {"pool_used_mib", static_cast<f64>(s.streamingPoolUsed) / kMiB},
                           {"pool_mib", static_cast<f64>(s.streamingPoolBytes) / kMiB},
                           {"evictions", s.streamingEvictions}}},
            {"gpu_memory_mib", {{"used", static_cast<f64>(memory.usedBytes) / kMiB}, {"budget", static_cast<f64>(memory.budgetBytes) / kMiB}}}};
}

} // namespace ember::runtime
