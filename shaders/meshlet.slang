// Mesh shader for the main pass: one workgroup per meshlet that survived the task shader
// (meshlet_task.slang), outputting its vertices and triangles straight to the rasterizer.
// No vertex or index buffers are bound; everything is read through the Draw's pointers.
// The fragment shader is psMain in mesh.slang (same VSOut interface).
// One entry point per file: see core/Meshlet.slang.

#include "core/Meshlet.slang"

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(TASK_GROUP_SIZE, 1, 1)]
void msMain(uint lane : SV_GroupIndex, uint3 groupId : SV_GroupID, in payload Payload payload,
            out vertices VSOut verts[MAX_VERTICES], out indices uint3 tris[MAX_TRIANGLES])
{
    Draw draw = pc.draws[payload.drawIndex];
    uint meshletIndex = payload.meshlets[groupId.x];
    Meshlet m = loadMeshlet(draw, meshletIndex);
    SetMeshOutputCounts(m.vertexCount, m.triangleCount);

    // The debug view colors meshlets: any id unique per meshlet will do.
    uint cluster = payload.drawIndex * 4096 + meshletIndex;
    for (uint i = lane; i < m.vertexCount; i += TASK_GROUP_SIZE) {
        uint index = meshletVertexIndex(draw, m, i);
        Vertex v = draw.vertices[index];
        verts[i] = mainVertex(draw, v, previousPosition(draw, index, v.position), payload.drawIndex, cluster);
        verts[i].lodLevel = draw.meshletLods[meshletIndex].level;
    }
    for (uint t = lane; t < m.triangleCount; t += TASK_GROUP_SIZE) {
        tris[t] = meshletTriangle(draw, m, t);
    }
}
