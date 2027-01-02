#pragma once

// Lets a program on the same machine look at and change the running world: `--remote <port>`
// (EngineDesc::remotePort). Used by the MCP server in tools/mcp; the protocol is in remote/Server.h.
//
// Methods, besides the scene ones in RemoteScene.cpp:
//   info                                        what is running: entities, camera, loading, limits
//   get_camera / set_camera {camera}            {position, yaw, pitch} in degrees, or {position, target}
//   screenshot {camera?, view?, frames?, ui?}   {path}, once the PNG is written
//   quit                                        ends the app after this frame
//   save_scene {name, overwrite?}               to <content>/scenes/<name>.scene.json
//
// Requests run one after the other, between frames. A screenshot takes several frames; whatever was
// sent after it waits, so it shows exactly the edits sent before it.

#include "RemoteScene.h"
#include "ember/remote/Server.h"
#include "ember/render/Renderer.h"

#include <chrono>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>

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

    struct Screenshot {
        remote::Request request;
        std::filesystem::path path;
        std::optional<render::Camera> camera;
        u32 framesLeft = 0;
        bool ui = false;
        bool captured = false;
        Clock::time_point deadline;
        render::Camera savedCamera;
        render::DebugView savedView{};
    };

    RemoteReply handle(Engine& engine, const remote::Request& request);
    std::string beginScreenshot(Engine& engine, const remote::Request& request); // returns an error
    void updateScreenshot(Engine& engine);

    std::unique_ptr<remote::Server> m_server;
    std::deque<remote::Request> m_queue;
    std::optional<Screenshot> m_screenshot;
    u32 m_screenshotCount = 0;
    bool m_hadClient = false;
};

} // namespace ember::runtime
