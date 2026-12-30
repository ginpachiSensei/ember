#pragma once

// Built-in components. Plain data only: behavior lives in systems that loop over components.

#include "ember/core/Guid.h"
#include "ember/core/Math.h"
#include "ember/core/Reflect.h"

#include <entt/entity/entity.hpp>

#include <string>

namespace ember::scene {

// Stable identity, saved in scene files. entt::entity values are just array slots and change on load.
struct IdComponent {
    Guid id;
};

struct NameComponent {
    std::string name;
};

// Local transform, relative to the parent (or the world, for root entities).
struct Transform {
    vec3 position{0.0f};
    quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    vec3 scale{1.0f};

    mat4 matrix() const
    {
        return glm::translate(mat4(1.0f), position) * glm::mat4_cast(rotation) * glm::scale(mat4(1.0f), scale);
    }
};

// Computed by Scene::updateTransforms(); don't write it yourself.
struct WorldTransform {
    mat4 matrix{1.0f};
};

// Parent/child links as an intrusive linked list (no per-entity child arrays to allocate).
struct Hierarchy {
    entt::entity parent = entt::null;
    entt::entity firstChild = entt::null;
    entt::entity nextSibling = entt::null;
    entt::entity prevSibling = entt::null;
};

// Draws a model asset (by Guid) at the entity's world transform.
struct MeshRenderer {
    Guid model;
};

// Sunlight. Shines along the entity's -Z axis (like a camera looking down -Z).
struct DirectionalLight {
    vec3 color{1.0f, 0.96f, 0.9f};
    f32 intensity = 6.0f;
};

// A light that shines in every direction from the entity's position. Clustered: there can be many.
struct PointLight {
    vec3 color{1.0f, 0.85f, 0.6f};
    f32 intensity = 8.0f; // brightness at 1 m
    f32 range = 6.0f;     // meters; no light beyond
};

// A cone of light along the entity's -Z axis.
struct SpotLight {
    vec3 color{1.0f};
    f32 intensity = 30.0f;
    f32 range = 12.0f;
    f32 innerAngle = 15.0f; // degrees: full brightness inside...
    f32 outerAngle = 25.0f; // ...fading to nothing here
};

// Plays one of the entity's model's animations (glTF clips, by index). Skinned models without one
// show their rest pose.
struct Animator {
    u32 clip = 0;
    f32 time = 0.0f;  // seconds into the clip
    f32 speed = 1.0f; // playback rate (negative plays backwards)
    bool playing = true;
    bool loop = true;
};

// Demo gameplay component: rotates the entity around an axis.
struct Spin {
    vec3 axis{0.0f, 1.0f, 0.0f};
    f32 speed = 0.5f; // radians per second
};

} // namespace ember::scene

EMBER_REFLECT_DECLARE(ember::scene::NameComponent)
EMBER_REFLECT_DECLARE(ember::scene::Transform)
EMBER_REFLECT_DECLARE(ember::scene::MeshRenderer)
EMBER_REFLECT_DECLARE(ember::scene::DirectionalLight)
EMBER_REFLECT_DECLARE(ember::scene::PointLight)
EMBER_REFLECT_DECLARE(ember::scene::SpotLight)
EMBER_REFLECT_DECLARE(ember::scene::Spin)
EMBER_REFLECT_DECLARE(ember::scene::Animator)
