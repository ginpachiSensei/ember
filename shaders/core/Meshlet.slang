#pragma once

// Shared by the mesh shading path: the task -> mesh payload and the meshlet decoding helpers.
//
// Every task or mesh entry point lives in its own .slang file, so each SPIR-V module holds one
// TaskPayloadWorkgroupEXT variable. A module with several (one per entry point) is valid SPIR-V,
// but the NVIDIA driver (seen on an RTX 4060) then hands mesh shaders a payload that was never
// written: garbage draw and meshlet indices, then VK_ERROR_DEVICE_LOST, with validation silent.

#include "core/Geometry.slang"

// What a task workgroup hands to the mesh workgroups it launches.
struct Payload {
    uint drawIndex;
    uint meshlets[TASK_GROUP_SIZE]; // relative to the draw's first meshlet
};

static const uint MAX_VERTICES = 64;   // asset::kMeshletMaxVertices
static const uint MAX_TRIANGLES = 124; // asset::kMeshletMaxTriangles

// A triangle's three meshlet-local vertex indices, one byte each.
uint3 meshletTriangle(Draw draw, Meshlet m, uint triangle)
{
    uint3 result;
    [unroll]
    for (uint k = 0; k < 3; ++k) {
        uint byteIndex = m.triangleOffset + triangle * 3 + k;
        result[k] = (draw.meshletTriangles[byteIndex >> 2] >> ((byteIndex & 3) * 8)) & 0xff;
    }
    return result;
}
