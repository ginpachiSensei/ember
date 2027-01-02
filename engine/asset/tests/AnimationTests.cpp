// Skeletal animation: keyframe sampling (step, linear, cubic spline), node and joint matrices, the
// joint-sphere bounds of a skinned mesh, and the rig surviving a cooked round trip.

#include "ember/asset/Animation.h"
#include "ember/asset/Cooked.h"
#include "ember/asset/Model.h"

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <random>

using namespace ember;
using namespace ember::asset;

namespace {

bool near(const vec3& a, const vec3& b, f32 eps = 1e-4f)
{
    return glm::length(a - b) <= eps;
}

// An "arm": node 0 at the origin, node 1 one unit up (its child). A strip of vertices from y = 0
// to y = 2: the lower half follows joint 0, the upper half joint 1, the middle blends. Clip 0
// rotates node 1 by 90 degrees around Z over one second (linear).
Model makeArm()
{
    Model model;
    Rig& rig = model.rig;
    rig.nodes.push_back(Node{});
    Node elbow;
    elbow.translation = vec3(0.0f, 1.0f, 0.0f);
    elbow.parent = 0;
    rig.nodes.push_back(elbow);

    rig.skins.push_back({0, 2});
    rig.joints = {0, 1};
    std::vector<mat4> bind(2);
    nodeMatrices(rig.nodes, bind);
    rig.inverseBindMatrices = {glm::inverse(bind[0]), glm::inverse(bind[1])};

    for (int i = 0; i <= 8; ++i) {
        const f32 y = static_cast<f32>(i) * 0.25f;
        model.vertices.push_back({vec3(0.1f, y, 0.0f), vec3(1, 0, 0), vec2(0.0f)});
        const f32 w1 = std::clamp((y - 0.75f) / 0.5f, 0.0f, 1.0f); // blends between y = 0.75 and 1.25
        const u16 upper = static_cast<u16>(std::lround(w1 * 65535.0f));
        model.skinVertices.push_back({{0, 1, 0, 0}, {static_cast<u16>(65535 - upper), upper, 0, 0}});
    }
    for (u32 i = 0; i + 1 < model.vertices.size(); ++i) {
        model.indices.insert(model.indices.end(), {i, i + 1, i});
    }
    Primitive prim;
    prim.indexCount = static_cast<u32>(model.indices.size());
    prim.vertexCount = static_cast<u32>(model.vertices.size());
    model.primitives.push_back(prim);
    model.meshes.push_back({0, 1, "arm"});
    model.instances.push_back({mat4(1.0f), 0, 1, 0});
    model.materials.push_back({});
    computeJointBounds(model);

    Animation clip;
    clip.name = "bend";
    clip.duration = 1.0f;
    clip.firstChannel = 0;
    clip.channelCount = 1;
    rig.animations.push_back(clip);
    AnimationChannel channel;
    channel.node = 1;
    channel.path = AnimationPath::Rotation;
    channel.keyCount = 2;
    rig.channels.push_back(channel);
    rig.times = {0.0f, 1.0f};
    const quat bent = glm::angleAxis(glm::half_pi<f32>(), vec3(0, 0, 1));
    rig.values = {vec4(0, 0, 0, 1), vec4(bent.x, bent.y, bent.z, bent.w)};
    return model;
}

// Skins one vertex the way the GPU does: weighted sum of joint matrices.
vec3 skin(const Model& model, u32 v, const std::vector<mat4>& joints)
{
    const SkinVertex& s = model.skinVertices[v];
    mat4 m(0.0f);
    for (u32 k = 0; k < 4; ++k) {
        m += joints[s.joints[k]] * (static_cast<f32>(s.weights[k]) / 65535.0f);
    }
    return vec3(m * vec4(model.vertices[v].position, 1.0f));
}

std::vector<mat4> posedJoints(const Model& model, u32 clip, f32 time)
{
    std::vector<Node> pose = model.rig.nodes;
    sampleAnimation(model.rig, clip, time, pose);
    std::vector<mat4> nodes(pose.size());
    nodeMatrices(pose, nodes);
    std::vector<mat4> joints(model.rig.skins[0].jointCount);
    jointMatrices(model.rig, 0, nodes, joints);
    return joints;
}

} // namespace

TEST_CASE("In the bind pose the joint matrices are identity, so skinning moves nothing")
{
    const Model model = makeArm();
    const std::vector<mat4> joints = posedJoints(model, 99, 0.0f); // no such clip: rest pose
    for (u32 v = 0; v < model.vertices.size(); ++v) {
        CHECK(near(skin(model, v, joints), model.vertices[v].position));
    }
}

TEST_CASE("A linear rotation channel bends the upper half around the elbow")
{
    const Model model = makeArm();
    // Fully bent: the tip (0.1, 2, 0) is one unit above the elbow, rotated 90 degrees to -X.
    const std::vector<mat4> bent = posedJoints(model, 0, 1.0f);
    CHECK(near(skin(model, 8, bent), vec3(-1.0f, 1.1f, 0.0f)));
    CHECK(near(skin(model, 0, bent), vec3(0.1f, 0.0f, 0.0f))); // the lower end doesn't move
    // Half way: 45 degrees (slerp, not a straight blend of the quaternions' components).
    const std::vector<mat4> half = posedJoints(model, 0, 0.5f);
    const f32 c = std::cos(glm::quarter_pi<f32>());
    CHECK(near(skin(model, 8, half), vec3(0.1f * c - c, 1.0f + 0.1f * c + c, 0.0f)));
    // Past the last key: holds the last value.
    CHECK(near(skin(model, 8, posedJoints(model, 0, 5.0f)), vec3(-1.0f, 1.1f, 0.0f)));
}

TEST_CASE("Step and cubic spline channels")
{
    Rig rig;
    rig.nodes.resize(1);
    rig.animations.push_back({"move", 2.0f, 0, 2});
    rig.times = {0.0f, 1.0f, 2.0f, 0.0f, 2.0f};
    AnimationChannel step;
    step.node = 0;
    step.path = AnimationPath::Translation;
    step.interpolation = Interpolation::Step;
    step.firstKey = 0;
    step.keyCount = 3;
    step.firstValue = 0;
    AnimationChannel cubic;
    cubic.node = 0;
    cubic.path = AnimationPath::Scale;
    cubic.interpolation = Interpolation::CubicSpline;
    cubic.firstKey = 3;
    cubic.keyCount = 2;
    cubic.firstValue = 3;
    rig.channels = {step, cubic};
    // Step values, then cubic (in-tangent, value, out-tangent) x 2 keys with flat tangents.
    rig.values = {vec4(1, 0, 0, 0), vec4(2, 0, 0, 0), vec4(3, 0, 0, 0),
                  vec4(0), vec4(1, 1, 1, 0), vec4(0), vec4(0), vec4(3, 3, 3, 0), vec4(0)};

    std::vector<Node> pose = rig.nodes;
    sampleAnimation(rig, 0, 0.99f, pose);
    CHECK(pose[0].translation.x == doctest::Approx(1.0f)); // step: holds until the next key
    sampleAnimation(rig, 0, 1.0f, pose);
    CHECK(pose[0].translation.x == doctest::Approx(2.0f));
    // Flat tangents make the Hermite curve a smoothstep: half way is half way, a quarter is 0.15625.
    sampleAnimation(rig, 0, 1.0f, pose);
    CHECK(pose[0].scale.x == doctest::Approx(2.0f));
    sampleAnimation(rig, 0, 0.5f, pose);
    CHECK(pose[0].scale.x == doctest::Approx(1.0f + 2.0f * 0.15625f));
}

TEST_CASE("The joint spheres bound the skinned mesh in any pose")
{
    const Model model = makeArm();
    std::mt19937 rng(7);
    std::uniform_real_distribution<f32> angle(-3.0f, 3.0f);
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<Node> pose = model.rig.nodes;
        pose[0].rotation = glm::angleAxis(angle(rng), glm::normalize(vec3(angle(rng), angle(rng), angle(rng))));
        pose[1].rotation = glm::angleAxis(angle(rng), glm::normalize(vec3(angle(rng), angle(rng), 1.0f)));
        pose[1].scale = vec3(1.0f + 0.2f * angle(rng) * angle(rng));
        std::vector<mat4> nodes(pose.size());
        nodeMatrices(pose, nodes);
        std::vector<mat4> joints(2);
        jointMatrices(model.rig, 0, nodes, joints);
        vec3 lo;
        vec3 hi;
        REQUIRE(skinnedBounds(model.rig, 0, joints, lo, hi));
        for (u32 v = 0; v < model.vertices.size(); ++v) {
            const vec3 p = skin(model, v, joints);
            CHECK(glm::all(glm::greaterThanEqual(p, lo - vec3(1e-4f))));
            CHECK(glm::all(glm::lessThanEqual(p, hi + vec3(1e-4f))));
        }
    }
}

TEST_CASE("The rig and skin weights survive a cooked model round trip")
{
    Model model = makeArm();
    buildMeshlets(model);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ember_rig_test.emodel";
    REQUIRE(writeCookedModel(path, model));
    const std::optional<Model> loaded = readCookedModel(path);
    std::filesystem::remove(path);
    REQUIRE(loaded);
    CHECK(loaded->rig.nodes.size() == 2);
    CHECK(loaded->rig.nodes[1].parent == 0);
    CHECK(loaded->rig.animations.size() == 1);
    CHECK(loaded->rig.animations[0].name == "bend");
    CHECK(loaded->instances[0].skin == 0);
    CHECK(loaded->skinVertices.size() == model.skinVertices.size());
    const std::vector<mat4> a = posedJoints(model, 0, 0.3f);
    const std::vector<mat4> b = posedJoints(*loaded, 0, 0.3f);
    CHECK(near(skin(model, 8, a), skin(*loaded, 8, b)));
}
