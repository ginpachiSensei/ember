// The visibility pass: the camera's only geometry pass when the visibility buffer is on.
// It replaces both the depth prepass and the forward main pass: each pixel gets depth, plus one
// 32-bit id saying which triangle of which meshlet covers it (see packVisibility in Common.slang).
// Nothing else is computed here: no attributes, no textures (except the alpha test), no lighting.
// The material resolve (material_resolve.slang) does all of that afterwards, once per pixel.
//
// Fed by the task shader in meshlet_task.slang with DRAW_VISIBILITY set, which appended these
// meshlets to the visible cluster list. One mesh entry point per file: see core/Meshlet.slang.

#include "core/Meshlet.slang"

struct VisOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // only the alpha test reads it
};

// Written once per triangle. The fragment shader reads it back as SV_PrimitiveID, which carries
// no interpolation and is the same for every pixel of the triangle.
struct VisPrimitive {
    uint id : SV_PrimitiveID;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(TASK_GROUP_SIZE, 1, 1)]
void msVisibility(uint lane : SV_GroupIndex, uint3 groupId : SV_GroupID, in payload Payload payload,
                  out vertices VisOut verts[MAX_VERTICES], out indices uint3 tris[MAX_TRIANGLES],
                  out primitives VisPrimitive prims[MAX_TRIANGLES])
{
    Draw draw = pc.draws[payload.drawIndex];
    Meshlet m = loadMeshlet(draw, payload.meshlets[groupId.x]);
    uint slot = payload.clusterBase + groupId.x;
    SetMeshOutputCounts(m.vertexCount, m.triangleCount);

    for (uint i = lane; i < m.vertexCount; i += TASK_GROUP_SIZE) {
        // depthVertex: the same transform as every other camera pass, so the resolve, which
        // repeats it, rebuilds the triangle the rasterizer saw.
        DepthOut v = depthVertex(draw, meshletVertex(draw, m, i), payload.drawIndex);
        verts[i].position = v.position;
        verts[i].uv = v.uv;
    }
    for (uint t = lane; t < m.triangleCount; t += TASK_GROUP_SIZE) {
        tris[t] = meshletTriangle(draw, m, t);
        prims[t].id = packVisibility(slot, t);
    }
}

// Opaque and double-sided: no discard, so early depth testing rejects hidden pixels before this runs.
[shader("fragment")]
uint psVisibility(VisOut input, uint id : SV_PrimitiveID) : SV_Target0
{
    return id;
}

// Alpha-masked materials (leaves, fences): find the material through the id, keep the holes open.
[shader("fragment")]
uint psVisibilityMasked(VisOut input, uint id : SV_PrimitiveID) : SV_Target0
{
    VisibleCluster cluster = clusterEntries(pc.clusters)[visibilitySlot(id)];
    Draw draw = pc.draws[cluster.drawIndex];
    Material m = draw.materials[draw.materialIndex];
    float alpha = sampleTexture(m.baseColorTexture, pc.frame->linearSampler, input.uv).a * m.baseColorFactor.a;
    if (alpha < m.alphaCutoff) {
        discard;
    }
    return id;
}
