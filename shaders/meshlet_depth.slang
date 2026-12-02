// Mesh shader for depth-only passes: the camera depth prepass and the shadow cascades.
// Same as meshlet.slang, with the smaller DepthOut interface (fragment shader: psDepthMasked in
// mesh.slang, or none). One entry point per file: see core/Meshlet.slang.

#include "core/Meshlet.slang"

// Camera depth prepass, or a shadow cascade (pc.cascade picks the view-projection).
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(TASK_GROUP_SIZE, 1, 1)]
void msDepth(uint lane : SV_GroupIndex, uint3 groupId : SV_GroupID, in payload Payload payload,
             out vertices DepthOut verts[MAX_VERTICES], out indices uint3 tris[MAX_TRIANGLES])
{
    Draw draw = pc.draws[payload.drawIndex];
    Meshlet m = draw.meshlets[payload.meshlets[groupId.x]];
    SetMeshOutputCounts(m.vertexCount, m.triangleCount);

    for (uint i = lane; i < m.vertexCount; i += TASK_GROUP_SIZE) {
        Vertex v = draw.vertices[draw.meshletVertices[m.vertexOffset + i]];
        verts[i] = depthVertex(draw, v, payload.drawIndex);
    }
    for (uint t = lane; t < m.triangleCount; t += TASK_GROUP_SIZE) {
        tris[t] = meshletTriangle(draw, m, t);
    }
}
