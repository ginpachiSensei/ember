#include "ember/asset/Model.h"

#include "ember/core/Profile.h"

#include <meshoptimizer.h>

#include <algorithm>

namespace ember::asset {

// Each primitive is split on its own (a meshlet never mixes materials), with meshoptimizer:
// buildMeshlets groups nearby triangles that share vertices; cone_weight trades a little cluster
// compactness for tighter normal cones, so more meshlets can be rejected as back-facing.
void buildMeshlets(Model& model)
{
    EMBER_PROFILE_FUNCTION();
    constexpr f32 kConeWeight = 0.25f;

    model.meshlets.clear();
    model.meshletVertices.clear();
    model.meshletTriangles.clear();

    std::vector<meshopt_Meshlet> built;
    std::vector<u32> vertices;
    std::vector<u8> triangles;
    for (Primitive& prim : model.primitives) {
        prim.firstMeshlet = static_cast<u32>(model.meshlets.size());
        prim.meshletCount = 0;
        if (prim.indexCount < 3) {
            continue;
        }
        const u32* indices = model.indices.data() + prim.firstIndex;
        // Indices are relative to firstVertex; the vertex range ends after the largest one.
        const u32 vertexCount = *std::max_element(indices, indices + prim.indexCount) + 1;
        const f32* positions = &model.vertices[prim.firstVertex].position.x;

        const usize maxMeshlets = meshopt_buildMeshletsBound(prim.indexCount, kMeshletMaxVertices, kMeshletMaxTriangles);
        built.resize(maxMeshlets);
        vertices.resize(prim.indexCount);
        triangles.resize(prim.indexCount);
        const usize count = meshopt_buildMeshlets(built.data(), vertices.data(), triangles.data(), indices, prim.indexCount,
                                                  positions, vertexCount, sizeof(Vertex), kMeshletMaxVertices,
                                                  kMeshletMaxTriangles, kConeWeight);

        for (usize i = 0; i < count; ++i) {
            const meshopt_Meshlet& m = built[i];
            u32* meshletVertices = vertices.data() + m.vertex_offset;
            u8* meshletTriangles = triangles.data() + m.triangle_offset;
            // Reorder for locality inside the meshlet (better vertex reuse in the rasterizer).
            meshopt_optimizeMeshlet(meshletVertices, meshletTriangles, m.triangle_count, m.vertex_count);
            const meshopt_Bounds bounds = meshopt_computeMeshletBounds(meshletVertices, meshletTriangles, m.triangle_count,
                                                                       positions, vertexCount, sizeof(Vertex));

            Meshlet out{};
            out.center = vec3(bounds.center[0], bounds.center[1], bounds.center[2]);
            out.radius = bounds.radius;
            out.coneAxis = vec3(bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]);
            out.coneCutoff = bounds.cone_cutoff;
            out.vertexOffset = static_cast<u32>(model.meshletVertices.size());
            out.triangleOffset = static_cast<u32>(model.meshletTriangles.size());
            out.vertexCount = m.vertex_count;
            out.triangleCount = m.triangle_count;
            model.meshlets.push_back(out);

            for (u32 v = 0; v < m.vertex_count; ++v) {
                model.meshletVertices.push_back(meshletVertices[v] + prim.firstVertex);
            }
            model.meshletTriangles.insert(model.meshletTriangles.end(), meshletTriangles,
                                          meshletTriangles + m.triangle_count * 3);
        }
        prim.meshletCount = static_cast<u32>(count);
    }
    // Shaders read the triangle bytes as 32-bit words: pad to a whole word.
    model.meshletTriangles.resize((model.meshletTriangles.size() + 3) & ~usize(3), 0);
}

} // namespace ember::asset
