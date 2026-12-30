#pragma once

// Skeletal animation on the CPU: sample a clip into a pose, turn the pose into node and joint
// matrices. The renderer skins with the joint matrices (see docs/design/skinning.md).

#include "ember/asset/Model.h"

#include <span>

namespace ember::asset {

// Samples animation `clip` of the rig at `time` seconds into `pose`, which must hold rig.nodes.size()
// nodes and start as the rest pose (rig.nodes): channels overwrite only what they animate. Times
// before the first key hold the first value, after the last key the last value (the caller loops).
void sampleAnimation(const Rig& rig, u32 clip, f32 time, std::span<Node> pose);

// The model-space matrix of every node of a pose (parents come first, so one pass does it).
void nodeMatrices(std::span<const Node> pose, std::span<mat4> out);

// The joint matrices of one skin: model-space node matrix of each joint times its inverse bind
// matrix. A mesh-space bind-pose vertex times this lands where the animated joint puts it.
void jointMatrices(const Rig& rig, u32 skin, std::span<const mat4> nodeMatrices, std::span<mat4> out);

// Model-space bounds of a skinned mesh posed by `joints` (from jointMatrices), from the rig's joint
// spheres. False when no joint moves any vertex.
bool skinnedBounds(const Rig& rig, u32 skin, std::span<const mat4> joints, vec3& outMin, vec3& outMax);

// Fills rig.jointBounds from the vertices of the model's skinned instances (load time).
void computeJointBounds(Model& model);

// A node's local matrix (translation * rotation * scale).
mat4 nodeMatrix(const Node& node);

} // namespace ember::asset
