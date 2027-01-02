#pragma once

// Lets a program on the same machine look at and change the running world: `--remote <port>`
// (EngineDesc::remotePort). Used by the MCP server in tools/mcp; the protocol is in remote/Server.h.
//
// Methods, besides the scene ones in RemoteScene.cpp:
//   info                                        what is running: entities, camera, loading, limits
//   get_camera / set_camera {camera}            {position, yaw, pitch} in degrees, or {position, target}
//   screenshot {camera?, view?, frames?, ui?}   {path}, once the PNG is written
//   quit                                        ends the app after this frame
//   gpu_stats {camera?, frames?}                median GPU time per pass, what was drawn and culled, memory
//   import_model {file}                         {guid, source}, once the model is cooked
//   log {after?, warnings?, limit?}             the app's latest log lines
//   save_scene {name, overwrite?}               to <content>/scenes/<name>.scene.json
//
// Requests run one after the other, between frames. Screenshots, measurements and imports take
// several frames; whatever was sent after one waits, so it sees exactly the edits sent before it.

#include "RemoteScene.h"
#include "ember/remote/Server.h"
#include "ember/render/Renderer.h"

#include <chrono>
#include <deque>
#include <filesystem>
#include <memory>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ember::runtime {

class Engine;

class RemoteControl {
public:
    // Null (and a log) if the port can't be opened.
    static std::unique_ptr<RemoteControl> start(const Engine& engine);

    void update(Engine& engine);         // start of every frame, also while minimized
    void overrideCamera(Engine& engine); // after the game moved the camera
    // Before the frame is recorded: asks for the capture when it's time. True: leave the UI out of this frame.
    bool prepareFrame(Engine& engine, bool assetsSettled);

private:
    using Clock = std::chrono::steady_clock;

    enum class TaskKind : u8 { Screenshot, Measure, Import };

    // A request that takes more than one frame.
    struct Task {
        TaskKind kind = TaskKind::Screenshot;
        remote::Request request;
        std::filesystem::path path; // the PNG to write, or the model to import
        std::optional<render::Camera> camera;
        u32 framesLeft = 0;
        bool ui = false;
        bool rendered = false; // every frame it needs was rendered
        u32 warmupFrames = 0;
        std::vector<f32> frameMs;
        std::map<std::pair<std::string, bool>, std::vector<f32>> passMs; // (pass, async compute?) -> a sample per frame
        Clock::time_point deadline;
        render::Camera savedCamera;
        render::DebugView savedView{};
    };

    RemoteReply handle(Engine& engine, const remote::Request& request);
    // Starts the request's task. Returns an error, or an empty string.
    std::string beginFrames(Engine& engine, const remote::Request& request, TaskKind kind);
    std::string beginImport(Engine& engine, const remote::Request& request);
    void updateTask(Engine& engine); // answers and ends it when it's done
    void sample(Engine& engine);
    Json measurements(Engine& engine);

    std::unique_ptr<remote::Server> m_server;
    std::deque<remote::Request> m_queue;
    std::optional<Task> m_task;
    u32 m_screenshotCount = 0;
    bool m_hadClient = false;
};

} // namespace ember::runtime
