#include "ember/asset/Model.h"

#include "ember/core/Profile.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <limits>

namespace ember::asset {

namespace {

// buildMeshlets' cone_weight: trades a little cluster compactness for tighter normal cones, so more
// meshlets can be rejected as back-facing.
constexpr f32 kConeWeight = 0.25f;

// Cluster LOD DAG (see MeshletLod in Model.h and docs/design/cluster-lod.md).
constexpr usize kGroupSize = 16;        // meshlets per group (meshopt_partitionClusters target)
constexpr f32 kSimplifyRatio = 0.5f;    // each group is simplified to half its triangles...
constexpr f32 kMinReduction = 0.85f;    // ...and must lose at least 15%, or it is kept as it is
constexpr u32 kMaxLevels = 24;          // a safety net: levels halve, so real meshes stop far earlier
// Attribute weights for the simplifier, relative to the primitive's radius (errors are absolute,
// in model units). They count in the reported error too, so they decide how long shading detail
// lasts, not just which edges collapse first: an error under a pixel can still bend the normals
// (and UVs, which carry the normal map) across many pixels. At 0.02 the Damaged Helmet's visor
// reflection turned streaky 30 m away; 0.3 matches full detail there at ~10% of the triangles.
constexpr f32 kNormalWeight = 0.3f;
constexpr f32 kUvWeight = 0.3f;
// Collapses may cross UV seams (the attribute error above prices them). Without this every UV
// island border is frozen, and the Damaged Helmet stops at ~1.3k of its 15k triangles, not 29.
constexpr u32 kSimplifyOptions = meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPermissive;

constexpr u32 kNoGroup = ~0u;
constexpr u32 kManyGroups = ~0u - 1;

// A meshlet while the DAG is built: its vertices are indices relative to the primitive's firstVertex.
struct Cluster {
    std::vector<u32> vertices;
    std::vector<u8> triangles; // 3 per triangle, into `vertices`
    MeshletLod lod{};
};

// A radius around `center` that surely contains every sphere: meshoptimizer's is the tight one,
// which float rounding can leave a hair too small. A parent sphere that pokes out of a child's
// could make the parent's projected error smaller than the child's, and the cut test relies on it
// never shrinking towards the root.
f32 enclosingRadius(vec3 center, f32 radius, const std::vector<vec4>& spheres)
{
    for (const vec4& s : spheres) {
        radius = std::max(radius, glm::length(vec3(s) - center) + s.w);
    }
    return radius * 1.0001f;
}

// The primitive being processed: positions and attributes come straight from Model::vertices.
struct Source {
    const Vertex* vertices;
    u32 vertexCount;
};

// Splits a triangle list (indices into `vertices`, which are primitive-relative vertex ids) into
// meshlets and appends them. Works on a compact local copy of the vertices: meshoptimizer's
// per-call tables are sized by the vertex count, so the whole primitive's would make every group
// cost as much as the whole mesh.
void appendMeshlets(std::vector<Cluster>& out, const std::vector<u32>& localIndices, const std::vector<Vertex>& local,
                    const std::vector<u32>& localToSource, const MeshletLod& lod)
{
    const usize maxMeshlets = meshopt_buildMeshletsBound(localIndices.size(), kMeshletMaxVertices, kMeshletMaxTriangles);
    std::vector<meshopt_Meshlet> built(maxMeshlets);
    std::vector<u32> vertices(localIndices.size());
    std::vector<u8> triangles(localIndices.size());
    const usize count = meshopt_buildMeshlets(built.data(), vertices.data(), triangles.data(), localIndices.data(),
                                              localIndices.size(), &local[0].position.x, local.size(), sizeof(Vertex),
                                              kMeshletMaxVertices, kMeshletMaxTriangles, kConeWeight);
    for (usize i = 0; i < count; ++i) {
        const meshopt_Meshlet& m = built[i];
        Cluster c;
        c.vertices.resize(m.vertex_count);
        for (u32 v = 0; v < m.vertex_count; ++v) {
            c.vertices[v] = localToSource[vertices[m.vertex_offset + v]];
        }
        c.triangles.assign(triangles.begin() + m.triangle_offset, triangles.begin() + m.triangle_offset + m.triangle_count * 3);
        c.lod = lod;
        out.push_back(std::move(c));
    }
}

// A compact copy of the vertices that `indices` (primitive-relative) use. `toLocal` is a scratch
// table, one entry per source vertex, all kNoGroup on entry and on exit.
struct LocalMesh {
    std::vector<Vertex> vertices;
    std::vector<u32> toSource; // local -> primitive-relative
    std::vector<u32> indices;  // local
};

LocalMesh makeLocal(const Source& source, const std::vector<u32>& indices, std::vector<u32>& toLocal)
{
    LocalMesh mesh;
    mesh.indices.reserve(indices.size());
    for (u32 v : indices) {
        if (toLocal[v] == kNoGroup) {
            toLocal[v] = static_cast<u32>(mesh.vertices.size());
            mesh.vertices.push_back(source.vertices[v]);
            mesh.toSource.push_back(v);
        }
        mesh.indices.push_back(toLocal[v]);
    }
    for (u32 v : mesh.toSource) {
        toLocal[v] = kNoGroup;
    }
    return mesh;
}

// Builds the DAG for one primitive. `clusters` holds level 0 on entry; coarser levels are appended.
// Returns the number of levels. `groups` gets each group's members (indices into `clusters`), the
// root group last; every cluster's lod.group / lod.selfGroup index into it.
u32 buildLods(const Source& source, std::vector<Cluster>& clusters, f32 primitiveRadius, std::vector<std::vector<u32>>& groups)
{
    groups.clear();
    // Vertices that share a position share a remap id: UV seams and hard edges split vertices, but
    // for grouping and for locking group borders only positions matter.
    std::vector<u32> positionRemap(source.vertexCount);
    meshopt_generatePositionRemap(positionRemap.data(), &source.vertices[0].position.x, source.vertexCount, sizeof(Vertex));

    std::vector<u32> pending(clusters.size()); // the current level's clusters (indices into `clusters`)
    for (u32 i = 0; i < pending.size(); ++i) {
        pending[i] = i;
    }
    std::vector<u32> groupOf(source.vertexCount, kNoGroup); // per position id: the one group using it, or kManyGroups
    std::vector<u32> toLocal(source.vertexCount, kNoGroup);
    const f32 attributeWeights[5] = {kNormalWeight * primitiveRadius, kNormalWeight * primitiveRadius,
                                     kNormalWeight * primitiveRadius, kUvWeight * primitiveRadius,
                                     kUvWeight * primitiveRadius};

    u32 levels = 1;
    while (pending.size() > 1 && levels < kMaxLevels) {
        // 1. Group the level's clusters: ones that share vertices (or failing that, are close).
        std::vector<u32> clusterIndices;
        std::vector<u32> clusterIndexCounts;
        for (u32 c : pending) {
            const Cluster& cluster = clusters[c];
            for (u8 t : cluster.triangles) {
                clusterIndices.push_back(positionRemap[cluster.vertices[t]]);
            }
            clusterIndexCounts.push_back(static_cast<u32>(cluster.triangles.size()));
        }
        std::vector<u32> partition(pending.size());
        const usize groupCount = meshopt_partitionClusters(partition.data(), clusterIndices.data(), clusterIndices.size(),
                                                           clusterIndexCounts.data(), pending.size(),
                                                           &source.vertices[0].position.x, source.vertexCount,
                                                           sizeof(Vertex), kGroupSize);
        std::vector<std::vector<u32>> candidates(groupCount);
        for (usize i = 0; i < pending.size(); ++i) {
            candidates[partition[i]].push_back(pending[i]);
        }

        // 2. Group borders: positions used by more than one group. They must not move, so that
        //    whatever level each side of a border is drawn at, the two still meet edge to edge.
        for (usize g = 0; g < groupCount; ++g) {
            for (u32 c : candidates[g]) {
                for (u32 v : clusters[c].vertices) {
                    u32& owner = groupOf[positionRemap[v]];
                    owner = owner == kNoGroup || owner == g ? static_cast<u32>(g) : kManyGroups;
                }
            }
        }

        // 3. Simplify each group and split the result into the next level's clusters.
        std::vector<u32> next;
        bool progress = false;
        for (usize g = 0; g < groupCount; ++g) {
            const std::vector<u32>& group = candidates[g];
            std::vector<u32> indices;
            f32 childError = 0.0f;
            std::vector<vec4> childSpheres;
            for (u32 c : group) {
                const Cluster& cluster = clusters[c];
                for (u8 t : cluster.triangles) {
                    indices.push_back(cluster.vertices[t]);
                }
                childError = std::max(childError, cluster.lod.error);
                childSpheres.push_back(vec4(cluster.lod.center, cluster.lod.radius));
            }
            // A lone cluster can't be simplified without moving its borders: keep it for the next
            // level, where it may be grouped with others.
            f32 error = 0.0f;
            if (group.size() > 1) {
                LocalMesh local = makeLocal(source, indices, toLocal);
                std::vector<u8> lock(local.vertices.size());
                for (usize v = 0; v < lock.size(); ++v) {
                    lock[v] = groupOf[positionRemap[local.toSource[v]]] == kManyGroups ? meshopt_SimplifyVertex_Lock : 0;
                }
                const usize target = static_cast<usize>(static_cast<f32>(indices.size() / 3) * kSimplifyRatio) * 3;
                std::vector<u32> out(local.indices.size());
                const usize count = meshopt_simplifyWithAttributes(
                    out.data(), local.indices.data(), local.indices.size(), &local.vertices[0].position.x,
                    local.vertices.size(), sizeof(Vertex), &local.vertices[0].normal.x, sizeof(Vertex), attributeWeights, 5,
                    lock.data(), target, std::numeric_limits<f32>::max(), kSimplifyOptions, &error);
                if (static_cast<f32>(count) <= static_cast<f32>(indices.size()) * kMinReduction) {
                    out.resize(count);
                    local.indices = std::move(out);

                    // The group's bounds and error: they contain / are at least the children's, so
                    // the error projected on screen never shrinks going up the DAG.
                    const meshopt_Bounds bounds = meshopt_computeSphereBounds(
                        &childSpheres[0].x, childSpheres.size(), sizeof(vec4), &childSpheres[0].w, sizeof(vec4));
                    MeshletLod lod{};
                    lod.center = vec3(bounds.center[0], bounds.center[1], bounds.center[2]);
                    lod.radius = enclosingRadius(lod.center, bounds.radius, childSpheres);
                    lod.error = std::max(error, childError);
                    lod.parentError = kLodRootError; // until this level's clusters are grouped in turn
                    lod.level = levels;
                    lod.group = kNoLodGroup;
                    lod.selfGroup = static_cast<u32>(groups.size());
                    for (u32 c : group) {
                        clusters[c].lod.parentCenter = lod.center;
                        clusters[c].lod.parentRadius = lod.radius;
                        clusters[c].lod.parentError = lod.error;
                        clusters[c].lod.group = lod.selfGroup;
                    }
                    groups.push_back(group);
                    const usize first = clusters.size();
                    if (!local.indices.empty()) {
                        appendMeshlets(clusters, local.indices, local.vertices, local.toSource, lod);
                    }
                    for (usize c = first; c < clusters.size(); ++c) {
                        next.push_back(static_cast<u32>(c));
                    }
                    progress = true;
                    continue;
                }
            }
            next.insert(next.end(), group.begin(), group.end()); // not simplified: try again a level up
        }
        for (u32 c : pending) {
            for (u32 v : clusters[c].vertices) {
                groupOf[positionRemap[v]] = kNoGroup;
            }
        }
        if (!progress) {
            break;
        }
        pending = std::move(next);
        ++levels;
    }
    // Whatever is left is a root: parentError stays kLodRootError, so nothing replaces it. The
    // roots form the root group, which is always resident.
    std::vector<u32> roots;
    for (u32 c = 0; c < clusters.size(); ++c) {
        if (clusters[c].lod.group == kNoLodGroup) {
            clusters[c].lod.group = static_cast<u32>(groups.size());
            roots.push_back(c);
        }
    }
    groups.push_back(std::move(roots));
    return levels;
}

// Lays out the pages (see LodGroup) and fills Model::pageData. Every group's members must be
// final (buildMeshlets has optimized and placed them).
void buildPages(Model& model)
{
    model.pageData.clear();
    for (LodGroup& group : model.lodGroups) {
        group.pageOffset = model.pageData.size();
        for (u32 i = 0; i < group.memberCount; ++i) {
            const Meshlet& m = model.meshlets[model.groupMembers[group.firstMember + i]];
            for (u32 v = 0; v < m.vertexCount; ++v) {
                const Vertex& vertex = model.vertices[model.meshletVertices[m.vertexOffset + v]];
                const u8* bytes = reinterpret_cast<const u8*>(&vertex);
                model.pageData.insert(model.pageData.end(), bytes, bytes + sizeof(Vertex));
            }
        }
        for (u32 i = 0; i < group.memberCount; ++i) {
            const Meshlet& m = model.meshlets[model.groupMembers[group.firstMember + i]];
            const u8* triangles = model.meshletTriangles.data() + m.triangleOffset;
            model.pageData.insert(model.pageData.end(), triangles, triangles + m.triangleCount * 3);
        }
        model.pageData.resize((model.pageData.size() + kPageAlignment - 1) / kPageAlignment * kPageAlignment, 0);
        group.pageSize = static_cast<u32>(model.pageData.size() - group.pageOffset);
    }
}

} // namespace

// Each primitive is split on its own (a meshlet never mixes materials), with meshoptimizer:
// buildMeshlets groups nearby triangles that share vertices into level 0, then buildLods adds the
// coarser levels. Level 0 comes first in the primitive's range, so drawing only meshletCount
// meshlets draws the full-detail mesh.
void buildMeshlets(Model& model)
{
    EMBER_PROFILE_FUNCTION();

    model.meshlets.clear();
    model.meshletVertices.clear();
    model.meshletTriangles.clear();
    model.meshletLods.clear();
    model.lodGroups.clear();
    model.groupMembers.clear();
    model.groupDependencies.clear();

    for (Primitive& prim : model.primitives) {
        prim.firstGroup = static_cast<u32>(model.lodGroups.size());
        prim.groupCount = 0;
        prim.firstMeshlet = static_cast<u32>(model.meshlets.size());
        prim.meshletCount = 0;
        prim.lodMeshletCount = 0;
        prim.lodLevels = 0;
        if (prim.indexCount < 3) {
            continue;
        }
        const u32* indices = model.indices.data() + prim.firstIndex;
        // Indices are relative to firstVertex; the vertex range ends after the largest one.
        const u32 vertexCount = *std::max_element(indices, indices + prim.indexCount) + 1;
        const Source source{&model.vertices[prim.firstVertex], vertexCount};

        // Level 0: the primitive itself (its vertices are already compact, so no local copy).
        std::vector<Cluster> clusters;
        {
            std::vector<Vertex> vertices(source.vertices, source.vertices + vertexCount);
            std::vector<u32> identity(vertexCount);
            for (u32 v = 0; v < vertexCount; ++v) {
                identity[v] = v;
            }
            appendMeshlets(clusters, std::vector<u32>(indices, indices + prim.indexCount), vertices, identity, MeshletLod{});
        }
        for (Cluster& c : clusters) {
            // Level 0's self bounds are its own sphere (its error is 0, so it is never tested).
            const meshopt_Bounds b = meshopt_computeMeshletBounds(c.vertices.data(), c.triangles.data(),
                                                                  c.triangles.size() / 3, &source.vertices[0].position.x,
                                                                  vertexCount, sizeof(Vertex));
            c.lod.center = vec3(b.center[0], b.center[1], b.center[2]);
            c.lod.radius = b.radius;
            c.lod.parentError = kLodRootError;
            c.lod.group = kNoLodGroup;
            c.lod.selfGroup = kNoLodGroup;
        }
        prim.meshletCount = static_cast<u32>(clusters.size());
        const f32 radius = glm::length(prim.boundsMax - prim.boundsMin) * 0.5f;
        std::vector<std::vector<u32>> groups;
        prim.lodLevels = buildLods(source, clusters, radius, groups);
        prim.lodMeshletCount = static_cast<u32>(clusters.size());

        // Groups, and what each depends on: the groups of the meshlets made from it.
        std::vector<std::vector<u32>> dependencies(groups.size());
        for (const Cluster& c : clusters) {
            if (c.lod.selfGroup != kNoLodGroup) {
                std::vector<u32>& d = dependencies[c.lod.selfGroup];
                if (std::find(d.begin(), d.end(), c.lod.group) == d.end()) {
                    d.push_back(c.lod.group);
                }
            }
        }
        prim.groupCount = static_cast<u32>(groups.size());
        for (usize g = 0; g < groups.size(); ++g) {
            LodGroup group;
            group.firstMember = static_cast<u32>(model.groupMembers.size());
            group.memberCount = static_cast<u32>(groups[g].size());
            group.firstDependency = static_cast<u32>(model.groupDependencies.size());
            group.dependencyCount = static_cast<u32>(dependencies[g].size());
            group.root = g + 1 == groups.size() ? 1 : 0;
            for (u32 c : groups[g]) {
                model.groupMembers.push_back(prim.firstMeshlet + c); // clusters are emitted in order below
            }
            model.groupDependencies.insert(model.groupDependencies.end(), dependencies[g].begin(), dependencies[g].end());
            model.lodGroups.push_back(group);
        }

        for (Cluster& c : clusters) {
            const u32 triangleCount = static_cast<u32>(c.triangles.size() / 3);
            const u32 clusterVertexCount = static_cast<u32>(c.vertices.size());
            // Reorder for locality inside the meshlet (better vertex reuse in the rasterizer).
            meshopt_optimizeMeshlet(c.vertices.data(), c.triangles.data(), triangleCount, clusterVertexCount);
            const meshopt_Bounds bounds = meshopt_computeMeshletBounds(c.vertices.data(), c.triangles.data(), triangleCount,
                                                                       &source.vertices[0].position.x, vertexCount,
                                                                       sizeof(Vertex));
            Meshlet out{};
            out.center = vec3(bounds.center[0], bounds.center[1], bounds.center[2]);
            out.radius = bounds.radius;
            out.coneAxis = vec3(bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]);
            out.coneCutoff = bounds.cone_cutoff;
            out.vertexOffset = static_cast<u32>(model.meshletVertices.size());
            out.triangleOffset = static_cast<u32>(model.meshletTriangles.size());
            out.vertexCount = clusterVertexCount;
            out.triangleCount = triangleCount;
            model.meshlets.push_back(out);
            model.meshletLods.push_back(c.lod);

            for (u32 v : c.vertices) {
                model.meshletVertices.push_back(v + prim.firstVertex);
            }
            model.meshletTriangles.insert(model.meshletTriangles.end(), c.triangles.begin(), c.triangles.end());
        }
    }
    // Shaders read the triangle bytes as 32-bit words: pad to a whole word.
    model.meshletTriangles.resize((model.meshletTriangles.size() + 3) & ~usize(3), 0);
    buildPages(model);
}

std::vector<Meshlet> pageMeshlets(const Model& model)
{
    std::vector<Meshlet> out(model.meshlets.begin(), model.meshlets.end());
    for (const LodGroup& group : model.lodGroups) {
        u32 vertices = 0;
        for (u32 i = 0; i < group.memberCount; ++i) {
            vertices += model.meshlets[model.groupMembers[group.firstMember + i]].vertexCount;
        }
        u32 vertexCursor = 0;
        u32 triangleCursor = vertices * static_cast<u32>(sizeof(Vertex));
        for (u32 i = 0; i < group.memberCount; ++i) {
            Meshlet& m = out[model.groupMembers[group.firstMember + i]];
            m.vertexOffset = vertexCursor;
            m.triangleOffset = triangleCursor;
            vertexCursor += m.vertexCount;
            triangleCursor += m.triangleCount * 3;
        }
    }
    return out;
}

RayTracingProxy buildRayTracingProxy(const Model& model, f32 errorFraction)
{
    EMBER_PROFILE_FUNCTION();
    RayTracingProxy proxy;
    std::vector<u32> remap(model.vertices.size(), ~0u);
    for (const Primitive& p : model.primitives) {
        RayTracingProxy::Range range{static_cast<u32>(proxy.indices.size()), 0};
        const f32 threshold = errorFraction * glm::length(p.boundsMax - p.boundsMin) * 0.5f;
        for (u32 i = p.firstMeshlet; i < p.firstMeshlet + p.lodMeshletCount; ++i) {
            const MeshletLod& lod = model.meshletLods[i];
            if (lod.error > threshold || threshold >= lod.parentError) {
                continue;
            }
            const Meshlet& m = model.meshlets[i];
            for (u32 t = 0; t < m.triangleCount * 3; ++t) {
                const u32 vertex = model.meshletVertices[m.vertexOffset + model.meshletTriangles[m.triangleOffset + t]];
                if (remap[vertex] == ~0u) {
                    remap[vertex] = static_cast<u32>(proxy.vertices.size());
                    proxy.vertices.push_back(model.vertices[vertex]);
                }
                proxy.indices.push_back(remap[vertex]);
            }
            range.triangleCount += m.triangleCount;
        }
        proxy.primitives.push_back(range);
    }
    return proxy;
}

} // namespace ember::asset
