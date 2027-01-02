// GPU skinning: poses one primitive of a skinned instance (linear blend skinning), before anything
// culls or draws. One thread per vertex writes this frame's vertex (position, normal, UV) and last
// frame's position, posed by last frame's joints (motion vectors). Every draw path then reads the
// output as if it were static geometry (see docs/design/skinning.md).

#include "core/Common.slang"

// asset::SkinVertex: 4 u16 joint indices, then 4 unorm16 weights (they sum to 65535).
struct SkinVertex {
    uint2 joints;
    uint2 weights;
};

struct SkinPush {
    Vertex* source;        // the primitive's first bind-pose vertex
    SkinVertex* skin;      // its first joint weights
    float4x4* joints;      // this frame's joint matrices for the instance's skin
    float4x4* prevJoints;  // last frame's (the same as `joints` on the first frame)
    Vertex* target;        // where this primitive's skinned vertices go
    float4* prevTarget;    // and last frame's positions
    uint vertexCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] SkinPush pc;

float4x4 blend(float4x4* joints, SkinVertex s, out float total)
{
    uint4 j = uint4(s.joints.x & 0xffff, s.joints.x >> 16, s.joints.y & 0xffff, s.joints.y >> 16);
    float4 w = float4(s.weights.x & 0xffff, s.weights.x >> 16, s.weights.y & 0xffff, s.weights.y >> 16) / 65535.0;
    total = w.x + w.y + w.z + w.w;
    return joints[j.x] * w.x + joints[j.y] * w.y + joints[j.z] * w.z + joints[j.w] * w.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSkin(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= pc.vertexCount) {
        return;
    }
    Vertex v = pc.source[i];
    SkinVertex s = pc.skin[i];
    float total;
    float4x4 m = blend(pc.joints, s, total);
    float4x4 prev = blend(pc.prevJoints, s, total);
    if (total <= 0.0) {
        // No influences (an unskinned primitive in a skinned model): it stays where it is.
        pc.target[i] = v;
        pc.prevTarget[i] = float4(v.position, 1.0);
        return;
    }
    Vertex o;
    o.position = mul(m, float4(v.position, 1.0)).xyz;
    // The blended matrix's 3x3 part, not its inverse transpose: joints rarely scale unevenly, and
    // the shading path renormalizes (and rebuilds tangent frames from derivatives) anyway.
    o.normal = normalize(mul((float3x3)m, v.normal));
    o.uv = v.uv;
    pc.target[i] = o;
    pc.prevTarget[i] = float4(mul(prev, float4(v.position, 1.0)).xyz, 1.0);
}
