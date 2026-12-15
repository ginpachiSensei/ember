#pragma once

// Shared by the mesh shading path: the task -> mesh payload and the meshlet size limits.
// (meshletTriangle and meshletVertex, which decode a meshlet, are in Common.slang: the material
// resolve uses them too.)
//
// Every task or mesh entry point lives in its own .slang file, so each SPIR-V module holds one
// TaskPayloadWorkgroupEXT variable. A module with several (one per entry point) is valid SPIR-V,
// but the NVIDIA driver (seen on an RTX 4060) then hands mesh shaders a payload that was never
// written: garbage draw and meshlet indices, then VK_ERROR_DEVICE_LOST, with validation silent.

#include "core/Geometry.slang"

// What a task workgroup hands to the mesh workgroups it launches.
struct Payload {
    uint drawIndex;
    uint clusterBase; // DRAW_VISIBILITY: where meshlets[0] landed in the visible cluster list
    uint meshlets[TASK_GROUP_SIZE]; // relative to the draw's first meshlet
};

static const uint MAX_VERTICES = 64;   // asset::kMeshletMaxVertices
static const uint MAX_TRIANGLES = 124; // asset::kMeshletMaxTriangles
