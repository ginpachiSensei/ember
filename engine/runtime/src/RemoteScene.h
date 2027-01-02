#pragma once

// The remote control methods that only need the scene (see RemoteControl.h), so they can be tested
// without a window or a GPU. They go through reflection: components a game registers work too.

#include "ember/core/Serialize.h"
#include "ember/scene/Scene.h"

#include <optional>
#include <string>
#include <utility>

namespace ember::runtime {

struct RemoteReply {
    Json result;
    std::string error; // empty: it worked

    static RemoteReply fail(std::string message) { return {nullptr, std::move(message)}; }
};

// Nothing changes when it fails. nullopt: not a scene method.
std::optional<RemoteReply> handleSceneMethod(scene::Scene& scene, const std::string& method, const Json& params);

// params[key] as an entity; on failure kNullEntity, and why in `error`.
scene::Entity entityParam(const scene::Scene& scene, const Json& params, const char* key, std::string& error);

} // namespace ember::runtime
