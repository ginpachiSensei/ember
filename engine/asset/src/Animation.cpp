#include "ember/asset/Animation.h"

#include "ember/core/Assert.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ember::asset {

namespace {

// The key interval holding t: keys[i] <= t < keys[i + 1], and how far along it t is.
struct KeySpan {
    u32 index = 0;
    f32 t = 0.0f;  // 0..1 inside the interval
    f32 dt = 0.0f; // the interval's length (seconds), for cubic tangents
    bool single = false; // t is outside the keys (or there's one key): use `index` as is
};

KeySpan findKeys(const f32* times, u32 count, f32 time)
{
    KeySpan s;
    if (count <= 1 || time <= times[0]) {
        s.single = true;
        return s;
    }
    if (time >= times[count - 1]) {
        s.index = count - 1;
        s.single = true;
        return s;
    }
    const f32* next = std::upper_bound(times, times + count, time); // first key after t
    s.index = static_cast<u32>(next - times) - 1;
    s.dt = times[s.index + 1] - times[s.index];
    s.t = s.dt > 0.0f ? (time - times[s.index]) / s.dt : 0.0f;
    return s;
}

// glTF cubic spline: values are (in-tangent, value, out-tangent) per key; tangents are per second.
vec4 hermite(const vec4* values, u32 index, f32 t, f32 dt)
{
    const vec4 p0 = values[index * 3 + 1];
    const vec4 m0 = values[index * 3 + 2] * dt;
    const vec4 p1 = values[(index + 1) * 3 + 1];
    const vec4 m1 = values[(index + 1) * 3 + 0] * dt;
    const f32 t2 = t * t;
    const f32 t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1;
}

quat toQuat(const vec4& v)
{
    return quat(v.w, v.x, v.y, v.z); // stored xyzw, glm's constructor takes w first
}

} // namespace

void sampleAnimation(const Rig& rig, u32 clip, f32 time, std::span<Node> pose)
{
    EMBER_ASSERT(pose.size() == rig.nodes.size());
    if (clip >= rig.animations.size()) {
        return;
    }
    const Animation& animation = rig.animations[clip];
    for (u32 c = animation.firstChannel; c < animation.firstChannel + animation.channelCount; ++c) {
        const AnimationChannel& channel = rig.channels[c];
        if (channel.node >= pose.size() || channel.keyCount == 0) {
            continue;
        }
        const f32* times = rig.times.data() + channel.firstKey;
        const vec4* values = rig.values.data() + channel.firstValue;
        const bool cubic = channel.interpolation == Interpolation::CubicSpline;
        const KeySpan k = findKeys(times, channel.keyCount, time);
        Node& node = pose[channel.node];

        // The value at a single key: for cubic splines it's the middle one of the three.
        auto at = [&](u32 index) { return values[cubic ? index * 3 + 1 : index]; };
        if (channel.path == AnimationPath::Rotation) {
            quat q;
            if (k.single || channel.interpolation == Interpolation::Step) {
                q = toQuat(at(k.index));
            } else if (cubic) {
                q = toQuat(hermite(values, k.index, k.t, k.dt));
            } else {
                q = glm::slerp(toQuat(at(k.index)), toQuat(at(k.index + 1)), k.t); // takes the short way
            }
            node.rotation = glm::normalize(q);
        } else {
            vec4 v;
            if (k.single || channel.interpolation == Interpolation::Step) {
                v = at(k.index);
            } else if (cubic) {
                v = hermite(values, k.index, k.t, k.dt);
            } else {
                v = glm::mix(at(k.index), at(k.index + 1), k.t);
            }
            (channel.path == AnimationPath::Translation ? node.translation : node.scale) = vec3(v);
        }
    }
}

mat4 nodeMatrix(const Node& node)
{
    return glm::translate(mat4(1.0f), node.translation) * glm::mat4_cast(node.rotation) *
           glm::scale(mat4(1.0f), node.scale);
}

void nodeMatrices(std::span<const Node> pose, std::span<mat4> out)
{
    EMBER_ASSERT(out.size() >= pose.size());
    for (usize i = 0; i < pose.size(); ++i) {
        const mat4 local = nodeMatrix(pose[i]);
        const i32 parent = pose[i].parent;
        EMBER_ASSERT(parent < static_cast<i32>(i)); // parents first
        out[i] = parent >= 0 ? out[static_cast<usize>(parent)] * local : local;
    }
}

void jointMatrices(const Rig& rig, u32 skin, std::span<const mat4> nodeMats, std::span<mat4> out)
{
    const Skin& s = rig.skins[skin];
    EMBER_ASSERT(out.size() >= s.jointCount);
    for (u32 j = 0; j < s.jointCount; ++j) {
        const u32 node = rig.joints[s.firstJoint + j];
        out[j] = (node < nodeMats.size() ? nodeMats[node] : mat4(1.0f)) * rig.inverseBindMatrices[s.firstJoint + j];
    }
}

bool skinnedBounds(const Rig& rig, u32 skin, std::span<const mat4> joints, vec3& outMin, vec3& outMax)
{
    const Skin& s = rig.skins[skin];
    vec3 lo(std::numeric_limits<f32>::max());
    vec3 hi(std::numeric_limits<f32>::lowest());
    bool any = false;
    for (u32 j = 0; j < s.jointCount && j < joints.size(); ++j) {
        const vec4 sphere = rig.jointBounds[s.firstJoint + j];
        if (sphere.w < 0.0f) {
            continue;
        }
        const mat4& m = joints[j];
        const vec3 center = vec3(m * vec4(vec3(sphere), 1.0f));
        const f32 scale = std::sqrt(std::max({glm::dot(vec3(m[0]), vec3(m[0])), glm::dot(vec3(m[1]), vec3(m[1])),
                                              glm::dot(vec3(m[2]), vec3(m[2]))}));
        const vec3 r(sphere.w * scale);
        lo = glm::min(lo, center - r);
        hi = glm::max(hi, center + r);
        any = true;
    }
    if (any) {
        outMin = lo;
        outMax = hi;
    }
    return any;
}

void computeJointBounds(Model& model)
{
    Rig& rig = model.rig;
    rig.jointBounds.assign(rig.joints.size(), vec4(0.0f, 0.0f, 0.0f, -1.0f));
    if (model.skinVertices.size() != model.vertices.size()) {
        return;
    }
    // Two passes per joint: the box around its vertices gives the center, the farthest vertex the radius.
    std::vector<vec3> lo(rig.joints.size(), vec3(std::numeric_limits<f32>::max()));
    std::vector<vec3> hi(rig.joints.size(), vec3(std::numeric_limits<f32>::lowest()));
    auto forEachInfluence = [&](auto&& fn) {
        for (const Instance& instance : model.instances) {
            if (instance.skin < 0 || static_cast<usize>(instance.skin) >= rig.skins.size()) {
                continue;
            }
            const Skin& skin = rig.skins[static_cast<usize>(instance.skin)];
            const Mesh& mesh = model.meshes[instance.mesh];
            for (u32 p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p) {
                const Primitive& prim = model.primitives[p];
                for (u32 v = prim.firstVertex; v < prim.firstVertex + prim.vertexCount; ++v) {
                    const SkinVertex& sv = model.skinVertices[v];
                    for (u32 k = 0; k < 4; ++k) {
                        if (sv.weights[k] > 0 && sv.joints[k] < skin.jointCount) {
                            fn(skin.firstJoint + sv.joints[k], model.vertices[v].position);
                        }
                    }
                }
            }
        }
    };
    forEachInfluence([&](u32 joint, const vec3& p) {
        lo[joint] = glm::min(lo[joint], p);
        hi[joint] = glm::max(hi[joint], p);
    });
    for (usize j = 0; j < rig.joints.size(); ++j) {
        if (lo[j].x <= hi[j].x) {
            rig.jointBounds[j] = vec4((lo[j] + hi[j]) * 0.5f, 0.0f);
        }
    }
    forEachInfluence([&](u32 joint, const vec3& p) {
        vec4& sphere = rig.jointBounds[joint];
        sphere.w = std::max(sphere.w, glm::length(p - vec3(sphere)));
    });
}

} // namespace ember::asset
