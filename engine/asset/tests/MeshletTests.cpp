// buildMeshlets: the meshlets must hold exactly the primitive's triangles, stay within the mesh
// shader limits, and their bounds must be conservative (a culled meshlet is never visible).

#include "ember/asset/Cooked.h"
#include "ember/asset/Model.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <random>
#include <vector>

using namespace ember;
using namespace ember::asset;

namespace {

using Triangle = std::array<u32, 3>;

// Rotates a triangle so its smallest index comes first; keeps the winding.
Triangle canonical(Triangle t)
{
    while (t[0] > t[1] || t[0] > t[2]) {
        t = {t[1], t[2], t[0]};
    }
    return t;
}

Triangle meshletTriangle(const Model& model, const Meshlet& m, u32 triangle)
{
    Triangle t{};
    for (u32 k = 0; k < 3; ++k) {
        const u8 local = model.meshletTriangles[m.triangleOffset + triangle * 3 + k];
        REQUIRE(local < m.vertexCount);
        t[k] = model.meshletVertices[m.vertexOffset + local];
    }
    return t;
}

// Two primitives, the second with a vertex offset, so firstVertex handling is exercised.
Model makeModel()
{
    Model model;
    const u32 material = addMaterial(model, {});
    addSphereMesh(model, material, 1.0f, 48, 32);
    addCubeMesh(model, material, 0.5f);
    addSphereMesh(model, material, 0.3f, 16, 8);
    buildMeshlets(model);
    return model;
}

} // namespace

TEST_CASE("Meshlets cover exactly the primitive's triangles, with the winding kept")
{
    const Model model = makeModel();
    REQUIRE(model.primitives.size() == 3);
    u32 expectedFirst = 0;
    for (const Primitive& prim : model.primitives) {
        CHECK(prim.firstMeshlet == expectedFirst);
        CHECK(prim.meshletCount > 0);
        CHECK(prim.lodMeshletCount >= prim.meshletCount);
        expectedFirst += prim.lodMeshletCount; // level 0, then the coarser LOD levels

        std::vector<Triangle> original;
        for (u32 i = 0; i < prim.indexCount; i += 3) {
            const u32* idx = &model.indices[prim.firstIndex + i];
            original.push_back(canonical({idx[0] + prim.firstVertex, idx[1] + prim.firstVertex, idx[2] + prim.firstVertex}));
        }
        std::vector<Triangle> fromMeshlets; // level 0 only: the full-detail mesh
        for (u32 mi = 0; mi < prim.meshletCount; ++mi) {
            const Meshlet& m = model.meshlets[prim.firstMeshlet + mi];
            for (u32 t = 0; t < m.triangleCount; ++t) {
                fromMeshlets.push_back(canonical(meshletTriangle(model, m, t)));
            }
        }
        std::sort(original.begin(), original.end());
        std::sort(fromMeshlets.begin(), fromMeshlets.end());
        CHECK(original == fromMeshlets);
    }
    CHECK(expectedFirst == model.meshlets.size());
}

TEST_CASE("Meshlets stay within the mesh shader limits and the buffers are word-aligned")
{
    const Model model = makeModel();
    for (const Meshlet& m : model.meshlets) {
        CHECK(m.vertexCount >= 3);
        CHECK(m.vertexCount <= kMeshletMaxVertices);
        CHECK(m.triangleCount >= 1);
        CHECK(m.triangleCount <= kMeshletMaxTriangles);
        CHECK(m.vertexOffset + m.vertexCount <= model.meshletVertices.size());
        CHECK(m.triangleOffset + m.triangleCount * 3 <= model.meshletTriangles.size());
    }
    CHECK(model.meshletTriangles.size() % 4 == 0); // shaders read the bytes as u32 words
}

TEST_CASE("A meshlet's bounding sphere contains all its vertices")
{
    const Model model = makeModel();
    for (const Meshlet& m : model.meshlets) {
        for (u32 v = 0; v < m.vertexCount; ++v) {
            const vec3 p = model.vertices[model.meshletVertices[m.vertexOffset + v]].position;
            CHECK(glm::length(p - m.center) <= m.radius * 1.0001f + 1e-5f);
        }
    }
}

TEST_CASE("The normal cone test never culls a meshlet with a front-facing triangle")
{
    // The shaders' test (see Meshlet in Model.h): all triangles face away from the eye `e` when
    //   dot(center - e, axis) >= cutoff * |center - e| + radius.
    // Check it from many eye positions against each triangle's actual facing (CCW = front).
    const Model model = makeModel();
    std::mt19937 rng(1234);
    std::uniform_real_distribution<f32> coord(-4.0f, 4.0f);
    u32 culled = 0;
    for (int sample = 0; sample < 200; ++sample) {
        const vec3 eye(coord(rng), coord(rng), coord(rng));
        for (const Meshlet& m : model.meshlets) {
            const vec3 toCenter = m.center - eye;
            if (dot(toCenter, m.coneAxis) < m.coneCutoff * glm::length(toCenter) + m.radius) {
                continue; // not culled
            }
            ++culled;
            for (u32 t = 0; t < m.triangleCount; ++t) {
                const Triangle tri = meshletTriangle(model, m, t);
                const vec3 a = model.vertices[tri[0]].position;
                const vec3 b = model.vertices[tri[1]].position;
                const vec3 c = model.vertices[tri[2]].position;
                const vec3 normal = glm::cross(b - a, c - a);
                // Back-facing: the eye is on the side the normal points away from.
                CHECK(dot(normal, a - eye) >= -1e-5f);
            }
        }
    }
    CHECK(culled > 0); // the test must actually reject something, or it checks nothing
}

TEST_CASE("Meshlets survive a cooked model round trip")
{
    const Model model = makeModel();
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ember_meshlet_test.emodel";
    REQUIRE(writeCookedModel(path, model));
    const std::optional<Model> loaded = readCookedModel(path);
    std::filesystem::remove(path);
    REQUIRE(loaded.has_value());

    REQUIRE(loaded->meshlets.size() == model.meshlets.size());
    CHECK(std::equal(loaded->meshletVertices.begin(), loaded->meshletVertices.end(), model.meshletVertices.begin(),
                     model.meshletVertices.end()));
    CHECK(std::equal(loaded->meshletTriangles.begin(), loaded->meshletTriangles.end(), model.meshletTriangles.begin(),
                     model.meshletTriangles.end()));
    for (usize i = 0; i < model.meshlets.size(); ++i) {
        const Meshlet& a = model.meshlets[i];
        const Meshlet& b = loaded->meshlets[i];
        CHECK(a.center == b.center);
        CHECK(a.radius == b.radius);
        CHECK(a.coneAxis == b.coneAxis);
        CHECK(a.coneCutoff == b.coneCutoff);
        CHECK(a.vertexOffset == b.vertexOffset);
        CHECK(a.triangleOffset == b.triangleOffset);
        CHECK(a.vertexCount == b.vertexCount);
        CHECK(a.triangleCount == b.triangleCount);
    }
    for (usize i = 0; i < model.primitives.size(); ++i) {
        CHECK(loaded->primitives[i].firstMeshlet == model.primitives[i].firstMeshlet);
        CHECK(loaded->primitives[i].meshletCount == model.primitives[i].meshletCount);
    }
}
