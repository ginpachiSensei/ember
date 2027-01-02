// The cluster LOD DAG (buildMeshlets, see MeshletLod): its shape, the invariants the GPU's cut test
// relies on, and the property that matters on screen: whatever cut the camera picks, the drawn
// meshlets form a surface without cracks or holes.

#include "ember/asset/Cooked.h"
#include "ember/asset/Model.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <vector>

using namespace ember;
using namespace ember::asset;

namespace {

constexpr f32 kNear = 0.01f;

Model makeSphere(u32 segments, u32 rings)
{
    Model model;
    addSphereMesh(model, addMaterial(model, {}), 1.0f, segments, rings);
    buildMeshlets(model);
    return model;
}

// An open mesh: an n x n grid over [0, 1]^2 in XZ with bumpy heights, so it has something to
// simplify and a border that must stay where it is.
Model makeTerrain(u32 n)
{
    Model model;
    const u32 material = addMaterial(model, {});
    const u32 firstVertex = static_cast<u32>(model.vertices.size());
    for (u32 z = 0; z <= n; ++z) {
        for (u32 x = 0; x <= n; ++x) {
            const f32 u = static_cast<f32>(x) / static_cast<f32>(n);
            const f32 v = static_cast<f32>(z) / static_cast<f32>(n);
            const f32 h = 0.05f * std::sin(u * 9.0f) * std::cos(v * 7.0f);
            model.vertices.push_back({vec3(u, h, v), vec3(0, 1, 0), vec2(u, v)});
        }
    }
    const u32 firstIndex = static_cast<u32>(model.indices.size());
    for (u32 z = 0; z < n; ++z) {
        for (u32 x = 0; x < n; ++x) {
            const u32 a = z * (n + 1) + x;
            const u32 b = a + n + 1;
            model.indices.insert(model.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    Primitive prim;
    prim.firstIndex = firstIndex;
    prim.indexCount = static_cast<u32>(model.indices.size()) - firstIndex;
    prim.firstVertex = firstVertex;
    prim.material = material;
    prim.boundsMin = vec3(0.0f, -0.05f, 0.0f);
    prim.boundsMax = vec3(1.0f, 0.05f, 1.0f);
    model.primitives.push_back(prim);
    model.meshes.push_back({0, 1, "Terrain"});
    buildMeshlets(model);
    return model;
}

// The GPU's test (Common.slang): a (sphere, error) pair is fine when its error, projected from the
// sphere's nearest point, stays under the threshold. `scale` = pixels per unit at distance 1 /
// threshold in pixels.
bool acceptable(vec3 center, f32 radius, f32 error, vec3 eye, f32 scale)
{
    const f32 distance = std::max(glm::length(center - eye) - radius, kNear);
    return error * scale <= distance;
}

bool inCut(const MeshletLod& lod, vec3 eye, f32 scale)
{
    return acceptable(lod.center, lod.radius, lod.error, eye, scale) &&
           !acceptable(lod.parentCenter, lod.parentRadius, lod.parentError, eye, scale);
}

using Triangle = std::array<vec3, 3>;

std::vector<Triangle> cutTriangles(const Model& model, const Primitive& prim, vec3 eye, f32 scale, std::set<u32>* levels = nullptr)
{
    std::vector<Triangle> triangles;
    for (u32 i = prim.firstMeshlet; i < prim.firstMeshlet + prim.lodMeshletCount; ++i) {
        if (!inCut(model.meshletLods[i], eye, scale)) {
            continue;
        }
        if (levels) {
            levels->insert(model.meshletLods[i].level);
        }
        const Meshlet& m = model.meshlets[i];
        for (u32 t = 0; t < m.triangleCount; ++t) {
            Triangle tri;
            for (u32 k = 0; k < 3; ++k) {
                const u8 local = model.meshletTriangles[m.triangleOffset + t * 3 + k];
                tri[k] = model.vertices[model.meshletVertices[m.vertexOffset + local]].position;
            }
            triangles.push_back(tri);
        }
    }
    return triangles;
}

std::vector<Triangle> levelTriangles(const Model& model, const Primitive& prim, u32 level)
{
    std::vector<Triangle> triangles;
    for (u32 i = prim.firstMeshlet; i < prim.firstMeshlet + prim.lodMeshletCount; ++i) {
        if (model.meshletLods[i].level != level) {
            continue;
        }
        const Meshlet& m = model.meshlets[i];
        for (u32 t = 0; t < m.triangleCount; ++t) {
            Triangle tri;
            for (u32 k = 0; k < 3; ++k) {
                tri[k] = model.vertices[model.meshletVertices[m.vertexOffset + model.meshletTriangles[m.triangleOffset + t * 3 + k]]].position;
            }
            triangles.push_back(tri);
        }
    }
    return triangles;
}

// How many triangles use each edge, compared by position (UV seams split vertices). On a closed
// surface every edge has exactly two: a crack between two levels leaves edges with one, and a
// region drawn twice (two levels overlapping) gives its edges three or four. Degenerate triangles
// (the UV sphere's poles) cover no surface and are skipped.
using Edge = std::pair<std::array<f32, 3>, std::array<f32, 3>>;

std::map<Edge, u32> edgeUse(const std::vector<Triangle>& triangles)
{
    std::map<Edge, u32> counts;
    for (const Triangle& t : triangles) {
        if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
            continue;
        }
        for (u32 k = 0; k < 3; ++k) {
            std::array<f32, 3> a{t[k].x, t[k].y, t[k].z};
            std::array<f32, 3> b{t[(k + 1) % 3].x, t[(k + 1) % 3].y, t[(k + 1) % 3].z};
            if (b < a) {
                std::swap(a, b);
            }
            ++counts[{a, b}];
        }
    }
    return counts;
}

// Edges not used by exactly two triangles.
std::vector<std::pair<Edge, u32>> badEdges(const std::vector<Triangle>& triangles)
{
    std::vector<std::pair<Edge, u32>> bad;
    for (const auto& [edge, count] : edgeUse(triangles)) {
        if (count != 2) {
            bad.push_back({edge, count});
        }
    }
    return bad;
}

f32 area(const std::vector<Triangle>& triangles)
{
    f32 sum = 0.0f;
    for (const Triangle& t : triangles) {
        sum += 0.5f * glm::length(glm::cross(t[1] - t[0], t[2] - t[0]));
    }
    return sum;
}

} // namespace

TEST_CASE("The LOD DAG: level 0 first, then coarser levels with fewer and fewer triangles")
{
    const Model model = makeSphere(128, 96); // 24.6k triangles
    REQUIRE(model.primitives.size() == 1);
    const Primitive& prim = model.primitives[0];
    REQUIRE(model.meshletLods.size() == model.meshlets.size());
    CHECK(prim.lodMeshletCount > prim.meshletCount);
    CHECK(prim.lodLevels >= 4);

    std::vector<u32> trianglesPerLevel(prim.lodLevels, 0);
    u32 previousLevel = 0;
    for (u32 i = 0; i < prim.lodMeshletCount; ++i) {
        const MeshletLod& lod = model.meshletLods[prim.firstMeshlet + i];
        CHECK((i < prim.meshletCount) == (lod.level == 0)); // level 0 is the first meshletCount meshlets
        CHECK(lod.level >= previousLevel);                  // then the levels in order
        REQUIRE(lod.level < prim.lodLevels);
        previousLevel = lod.level;
        trianglesPerLevel[lod.level] += model.meshlets[prim.firstMeshlet + i].triangleCount;
    }
    CHECK(trianglesPerLevel[0] == prim.indexCount / 3);
    for (u32 level = 1; level < prim.lodLevels; ++level) {
        CHECK(trianglesPerLevel[level] < trianglesPerLevel[level - 1]);
    }
    CHECK(trianglesPerLevel.back() * 10 < trianglesPerLevel[0]);
}

TEST_CASE("LOD errors and spheres never shrink toward the roots")
{
    const Model model = makeSphere(128, 96);
    u32 roots = 0;
    for (usize i = 0; i < model.meshlets.size(); ++i) {
        const MeshletLod& lod = model.meshletLods[i];
        const Meshlet& m = model.meshlets[i];
        if (lod.level == 0) {
            CHECK(lod.error == 0.0f);
        }
        CHECK(lod.error >= 0.0f);
        // The self sphere holds the meshlet (it holds every finer meshlet it was made from).
        for (u32 v = 0; v < m.vertexCount; ++v) {
            const vec3 p = model.vertices[model.meshletVertices[m.vertexOffset + v]].position;
            CHECK(glm::length(p - lod.center) <= lod.radius * 1.0001f + 1e-5f);
        }
        if (lod.parentError == kLodRootError) {
            ++roots;
            continue;
        }
        CHECK(lod.error <= lod.parentError);
        CHECK(glm::length(lod.center - lod.parentCenter) + lod.radius <= lod.parentRadius);
    }
    CHECK(roots >= 1);
}

TEST_CASE("Every cut through the DAG is watertight and covers the whole surface")
{
    const Model model = makeSphere(128, 96);
    const Primitive& prim = model.primitives[0];
    const std::vector<Triangle> full = levelTriangles(model, prim, 0);
    REQUIRE(badEdges(full).empty()); // the sphere is closed
    const f32 fullArea = area(full);

    // Eyes near and far, on and off axis; thresholds from very fine to very coarse. A close eye
    // with a mid threshold gives cuts that mix several levels, which is where cracks would be.
    const vec3 eyes[] = {vec3(0, 0, 1.3f), vec3(2, 1, 0), vec3(0.5f, -3, 0.5f), vec3(10, 10, 10), vec3(60, 0, 0)};
    const f32 scales[] = {1e6f, 3e4f, 3e3f, 300.0f, 30.0f, 1.0f};
    u32 mixedCuts = 0;
    usize previousCount = 0;
    for (const vec3& eye : eyes) {
        previousCount = full.size() + 1;
        for (f32 scale : scales) {
            std::set<u32> levels;
            const std::vector<Triangle> cut = cutTriangles(model, prim, eye, scale, &levels);
            CAPTURE(eye.x);
            CAPTURE(eye.y);
            CAPTURE(eye.z);
            CAPTURE(scale);
            CHECK(badEdges(cut).empty());
            // Coarse levels lose a little area (the 94-triangle root level of this sphere, 8%); a
            // missing piece would lose more, and overlapping levels would add some.
            CHECK(area(cut) > fullArea * 0.9f);
            CHECK(area(cut) <= fullArea * 1.0001f);
            CHECK(cut.size() <= previousCount); // a coarser threshold never draws more
            previousCount = cut.size();
            mixedCuts += levels.size() > 1 ? 1 : 0;
        }
    }
    CHECK(mixedCuts >= 5);
    // The finest threshold draws level 0 exactly, the coarsest the roots only.
    CHECK(cutTriangles(model, prim, eyes[0], 1e30f).size() == full.size());
    std::set<u32> coarsest;
    cutTriangles(model, prim, eyes[0], 1e-30f, &coarsest); // (not 0: FLT_MAX * 0 would accept the roots' parents)
    CHECK(coarsest.size() >= 1);
    CHECK(*coarsest.begin() > 0);
}

TEST_CASE("A cut through an open mesh's DAG only has open edges on the mesh's border")
{
    const Model model = makeTerrain(96); // 18.4k triangles
    const Primitive& prim = model.primitives[0];
    CHECK(prim.lodLevels >= 3);
    auto onBorder = [](const std::array<f32, 3>& p) { return p[0] == 0.0f || p[0] == 1.0f || p[2] == 0.0f || p[2] == 1.0f; };
    // Eyes just above the surface, so the distance (and the level) varies a lot across it.
    const vec3 eyes[] = {vec3(0.5f, 0.06f, 0.5f), vec3(0.02f, 0.06f, 0.02f), vec3(0.1f, 0.1f, 0.9f), vec3(-1, 1, -1)};
    const f32 scales[] = {3e4f, 3e3f, 300.0f, 30.0f};
    u32 mixedCuts = 0;
    for (const vec3& eye : eyes) {
        for (f32 scale : scales) {
            std::set<u32> levels;
            const std::vector<Triangle> cut = cutTriangles(model, prim, eye, scale, &levels);
            REQUIRE(!cut.empty());
            for (const auto& [edge, count] : badEdges(cut)) {
                CHECK(count == 1);
                CHECK((onBorder(edge.first) && onBorder(edge.second)));
            }
            CHECK(area(cut) > 0.99f); // a bumpy unit square: a little more than 1
            CHECK(area(cut) <= area(levelTriangles(model, prim, 0)) * 1.0001f);
            mixedCuts += levels.size() > 1 ? 1 : 0;
        }
    }
    CHECK(mixedCuts >= 4);
}

TEST_CASE("A primitive that fits in one meshlet has no coarser levels")
{
    Model model;
    addCubeMesh(model, addMaterial(model, {}), 0.5f);
    buildMeshlets(model);
    const Primitive& prim = model.primitives[0];
    CHECK(prim.meshletCount == 1);
    CHECK(prim.lodMeshletCount == 1);
    CHECK(prim.lodLevels == 1);
    CHECK(model.meshletLods[0].parentError == kLodRootError);
    CHECK(inCut(model.meshletLods[0], vec3(0, 0, 5), 1e6f));
}

TEST_CASE("The DAG survives a cooked model round trip")
{
    const Model model = makeSphere(64, 48);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ember_lod_test.emodel";
    REQUIRE(writeCookedModel(path, model));
    const std::optional<Model> loaded = readCookedModel(path);
    std::filesystem::remove(path);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->meshletLods.size() == model.meshletLods.size());
    for (usize i = 0; i < model.meshletLods.size(); ++i) {
        const MeshletLod& a = model.meshletLods[i];
        const MeshletLod& b = loaded->meshletLods[i];
        CHECK(a.center == b.center);
        CHECK(a.radius == b.radius);
        CHECK(a.parentCenter == b.parentCenter);
        CHECK(a.parentRadius == b.parentRadius);
        CHECK(a.error == b.error);
        CHECK(a.parentError == b.parentError);
        CHECK(a.level == b.level);
    }
    CHECK(loaded->primitives[0].lodMeshletCount == model.primitives[0].lodMeshletCount);
    CHECK(loaded->primitives[0].lodLevels == model.primitives[0].lodLevels);
}

// --- Streaming: groups, pages and cuts with missing groups (docs/design/cluster-streaming.md) --------

namespace {

// The GPU's cut with residency: m is drawn when its group is resident, its parent's error is too big,
// and either its own is small enough or the finer group that would replace it is missing.
bool inStreamedCut(const MeshletLod& lod, const std::vector<bool>& resident, vec3 eye, f32 scale)
{
    if (!resident[lod.group] || acceptable(lod.parentCenter, lod.parentRadius, lod.parentError, eye, scale)) {
        return false;
    }
    return lod.selfGroup == kNoLodGroup || acceptable(lod.center, lod.radius, lod.error, eye, scale) ||
           !resident[lod.selfGroup];
}

std::vector<Triangle> streamedCutTriangles(const Model& model, const Primitive& prim, const std::vector<bool>& resident,
                                           vec3 eye, f32 scale)
{
    std::vector<Triangle> triangles;
    for (u32 i = prim.firstMeshlet; i < prim.firstMeshlet + prim.lodMeshletCount; ++i) {
        if (!inStreamedCut(model.meshletLods[i], resident, eye, scale)) {
            continue;
        }
        const Meshlet& m = model.meshlets[i];
        for (u32 t = 0; t < m.triangleCount; ++t) {
            Triangle tri;
            for (u32 k = 0; k < 3; ++k) {
                tri[k] = model.vertices[model.meshletVertices[m.vertexOffset + model.meshletTriangles[m.triangleOffset + t * 3 + k]]].position;
            }
            triangles.push_back(tri);
        }
    }
    return triangles;
}

// A random resident set closed under dependencies: the root group, then groups whose dependencies
// are all resident, picked at random, until `fraction` of the groups are in.
std::vector<bool> randomResidentSet(const Model& model, const Primitive& prim, f32 fraction, u32 seed)
{
    std::vector<bool> resident(prim.groupCount, false);
    resident[prim.groupCount - 1] = true; // the root group
    u32 state = seed * 2654435761u + 1;
    auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    const u32 target = static_cast<u32>(fraction * static_cast<f32>(prim.groupCount));
    for (u32 count = 1; count < target;) {
        std::vector<u32> ready;
        for (u32 g = 0; g < prim.groupCount; ++g) {
            const LodGroup& group = model.lodGroups[prim.firstGroup + g];
            bool ok = !resident[g];
            for (u32 d = 0; d < group.dependencyCount && ok; ++d) {
                ok = resident[model.groupDependencies[group.firstDependency + d]];
            }
            if (ok) {
                ready.push_back(g);
            }
        }
        if (ready.empty()) {
            break;
        }
        resident[ready[next() % ready.size()]] = true;
        ++count;
    }
    return resident;
}

} // namespace

TEST_CASE("DAG groups partition the meshlets, and dependencies point to coarser groups")
{
    const Model model = makeSphere(128, 96);
    const Primitive& prim = model.primitives[0];
    REQUIRE(prim.groupCount >= 2);
    REQUIRE(prim.firstGroup + prim.groupCount == model.lodGroups.size());
    CHECK(model.lodGroups.back().root == 1);

    std::vector<u32> memberships(model.meshlets.size(), 0);
    for (u32 g = 0; g < prim.groupCount; ++g) {
        const LodGroup& group = model.lodGroups[prim.firstGroup + g];
        CHECK(group.root == (g + 1 == prim.groupCount ? 1u : 0u));
        CHECK(group.memberCount > 0);
        for (u32 i = 0; i < group.memberCount; ++i) {
            const u32 m = model.groupMembers[group.firstMember + i];
            ++memberships[m];
            const MeshletLod& lod = model.meshletLods[m];
            CHECK(lod.group == g);
            // Members share their parent pair (the group's), and only the root group's have none.
            CHECK((lod.parentError == kLodRootError) == (group.root == 1));
            const MeshletLod& first = model.meshletLods[model.groupMembers[group.firstMember]];
            CHECK(lod.parentError == first.parentError);
            CHECK(lod.parentRadius == first.parentRadius);
        }
    }
    for (u32 count : memberships) {
        CHECK(count == 1);
    }
    // Every meshlet made from a group lives in one of that group's dependencies, which are coarser.
    for (const MeshletLod& lod : model.meshletLods) {
        CHECK((lod.selfGroup == kNoLodGroup) == (lod.level == 0));
        if (lod.selfGroup == kNoLodGroup) {
            continue;
        }
        REQUIRE(lod.selfGroup < prim.groupCount);
        const LodGroup& self = model.lodGroups[prim.firstGroup + lod.selfGroup];
        const u32* deps = model.groupDependencies.data() + self.firstDependency;
        CHECK(std::find(deps, deps + self.dependencyCount, lod.group) != deps + self.dependencyCount);
        // The group a meshlet was made from is finer than the one it is a member of.
        const MeshletLod& selfMember = model.meshletLods[model.groupMembers[self.firstMember]];
        CHECK(selfMember.parentError <= lod.parentError);
    }
}

TEST_CASE("Group pages hold their members' geometry")
{
    const Model model = makeSphere(64, 48);
    const std::vector<Meshlet> local = pageMeshlets(model);
    REQUIRE(local.size() == model.meshlets.size());
    for (const LodGroup& group : model.lodGroups) {
        CHECK(group.pageOffset % kPageAlignment == 0);
        CHECK(group.pageSize % kPageAlignment == 0);
        REQUIRE(group.pageOffset + group.pageSize <= model.pageData.size());
        const u8* page = model.pageData.data() + group.pageOffset;
        for (u32 i = 0; i < group.memberCount; ++i) {
            const u32 index = model.groupMembers[group.firstMember + i];
            const Meshlet& m = model.meshlets[index];
            const Meshlet& p = local[index];
            CHECK(p.vertexCount == m.vertexCount);
            CHECK(p.triangleCount == m.triangleCount);
            REQUIRE((p.vertexOffset + p.vertexCount) * sizeof(Vertex) <= group.pageSize);
            REQUIRE(p.triangleOffset + p.triangleCount * 3 <= group.pageSize);
            for (u32 v = 0; v < m.vertexCount; ++v) {
                Vertex fromPage;
                std::memcpy(&fromPage, page + (p.vertexOffset + v) * sizeof(Vertex), sizeof(Vertex));
                const Vertex& original = model.vertices[model.meshletVertices[m.vertexOffset + v]];
                CHECK(std::memcmp(&fromPage, &original, sizeof(Vertex)) == 0);
            }
            CHECK(std::memcmp(page + p.triangleOffset, model.meshletTriangles.data() + m.triangleOffset, m.triangleCount * 3) == 0);
        }
    }
}

TEST_CASE("Cuts stay watertight with only some groups resident")
{
    const Model model = makeSphere(128, 96);
    const Primitive& prim = model.primitives[0];
    const f32 fullArea = area(levelTriangles(model, prim, 0));
    const vec3 eyes[] = {vec3(0, 0, 1.3f), vec3(2, 1, 0), vec3(10, 10, 10)};
    const f32 scales[] = {1e30f, 3e4f, 3e3f, 300.0f};

    // Everything resident: the plain cut.
    const std::vector<bool> all(prim.groupCount, true);
    for (const vec3& eye : eyes) {
        for (f32 scale : scales) {
            CHECK(streamedCutTriangles(model, prim, all, eye, scale).size() == cutTriangles(model, prim, eye, scale).size());
        }
    }
    // Only the roots: the coarsest surface, whatever the camera wants.
    std::vector<bool> roots(prim.groupCount, false);
    roots.back() = true;
    const usize rootTriangles = streamedCutTriangles(model, prim, roots, eyes[0], 1e30f).size();
    CHECK(rootTriangles > 0);
    CHECK(rootTriangles * 20 < prim.indexCount / 3);

    u32 partial = 0;
    for (u32 seed = 1; seed <= 12; ++seed) {
        const f32 fraction = 0.1f + 0.07f * static_cast<f32>(seed);
        const std::vector<bool> resident = randomResidentSet(model, prim, fraction, seed);
        for (const vec3& eye : eyes) {
            for (f32 scale : scales) {
                const std::vector<Triangle> cut = streamedCutTriangles(model, prim, resident, eye, scale);
                CAPTURE(seed);
                CAPTURE(scale);
                CHECK(badEdges(cut).empty());
                CHECK(area(cut) > fullArea * 0.9f);
                CHECK(area(cut) <= fullArea * 1.0001f);
                partial += cut.size() != cutTriangles(model, prim, eye, scale).size() ? 1 : 0;
            }
        }
    }
    CHECK(partial >= 10); // missing groups did change the cuts
}

TEST_CASE("Groups and pages survive a cooked model round trip; pages are read from the file")
{
    const Model model = makeSphere(64, 48);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ember_pages_test.emodel";
    REQUIRE(writeCookedModel(path, model));
    const std::optional<Model> loaded = readCookedModel(path);
    REQUIRE(loaded.has_value());
    CHECK(loaded->pageData.empty()); // left in the file
    REQUIRE(loaded->lodGroups.size() == model.lodGroups.size());
    CHECK(loaded->groupMembers.size() == model.groupMembers.size());
    CHECK(loaded->groupDependencies.size() == model.groupDependencies.size());
    CHECK(loaded->primitives[0].groupCount == model.primitives[0].groupCount);
    for (usize g = 0; g < model.lodGroups.size(); ++g) {
        const LodGroup& group = loaded->lodGroups[g];
        std::vector<u8> bytes(group.pageSize);
        REQUIRE(readCookedPages(loaded->pageFile, loaded->pageFileOffset + group.pageOffset, group.pageSize, bytes.data()));
        CHECK(std::memcmp(bytes.data(), model.pageData.data() + group.pageOffset, group.pageSize) == 0);
    }
    std::filesystem::remove(path);
}

TEST_CASE("Ray tracing proxies are DAG cuts: full detail at 0, the roots when coarse, always closed")
{
    const Model model = makeSphere(128, 96);
    const Primitive& prim = model.primitives[0];
    auto proxyTriangles = [&](const RayTracingProxy& proxy) {
        REQUIRE(proxy.primitives.size() == 1);
        std::vector<Triangle> triangles;
        const RayTracingProxy::Range& range = proxy.primitives[0];
        for (u32 t = 0; t < range.triangleCount; ++t) {
            Triangle tri;
            for (u32 k = 0; k < 3; ++k) {
                const u32 index = proxy.indices[range.firstIndex + t * 3 + k];
                REQUIRE(index < proxy.vertices.size());
                tri[k] = proxy.vertices[index].position;
            }
            triangles.push_back(tri);
        }
        return triangles;
    };

    const std::vector<Triangle> full = proxyTriangles(buildRayTracingProxy(model, 0.0f));
    CHECK(full.size() == prim.indexCount / 3);
    CHECK(badEdges(full).empty());

    u32 rootTriangles = 0;
    for (u32 i = 0; i < prim.lodMeshletCount; ++i) {
        if (model.meshletLods[prim.firstMeshlet + i].parentError == kLodRootError) {
            rootTriangles += model.meshlets[prim.firstMeshlet + i].triangleCount;
        }
    }
    CHECK(proxyTriangles(buildRayTracingProxy(model, 1e9f)).size() == rootTriangles);

    usize previous = full.size();
    for (f32 fraction : {0.001f, 0.005f, 0.02f, 0.1f}) {
        CAPTURE(fraction);
        const RayTracingProxy proxy = buildRayTracingProxy(model, fraction);
        const std::vector<Triangle> cut = proxyTriangles(proxy);
        CHECK(badEdges(cut).empty());
        CHECK(area(cut) > area(full) * 0.9f);
        CHECK(cut.size() <= previous);
        CHECK(proxy.vertices.size() <= model.vertices.size());
        previous = cut.size();
    }
}
