// Screen-space ambient occlusion from the depth buffer alone (no normal buffer in a forward renderer).
//
//   csViewDepth  depth buffer -> linear view depth (also used by TAA)            [graphics queue]
//   csSsao       for each pixel, sample nearby points on a disc; count how much
//                geometry rises above the surface's tangent plane                 [async compute]
//   csSsaoBlur   depth-aware blur that keeps edges sharp                         [async compute]
//
// The occlusion estimate is the "Alchemy" formula: McGuire et al., "The Alchemy Screen-Space Ambient
// Obscurance Algorithm" (HPG 2011). Noise rotates the sample pattern per pixel and per frame; TAA
// averages it out.

#include "core/Common.slang"

struct SsaoPush {
    FrameData* frame;
    uint source;  // sampled index (depth buffer, view depth, or raw AO)
    uint source2; // sampled index (view depth, for the blur)
    uint target;  // storage index
    float radius; // world units
    float intensity;
    float pad0;
    uint2 size;
};
[[vk::push_constant]] SsaoPush pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csViewDepth(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    float depth = gTexturesFloat[NonUniformResourceIndex(pc.source)].Load(int3(id.xy, 0));
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(linearDepth(depth, pc.frame->nearPlane), 0, 0, 0);
}

float loadViewZ(uint texture, int2 p)
{
    return gTextures[NonUniformResourceIndex(texture)].Load(int3(clamp(p, int2(0), int2(pc.size) - 1), 0)).r;
}

// View-space position of pixel p at view depth z (the camera looks down -Z).
float3 viewPosition(FrameData frame, float2 p, float z)
{
    float2 uv = (p + 0.5) / float2(pc.size);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return float3(ndc.x * z / frame.proj[0][0], ndc.y * z / frame.proj[1][1], -z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSsao(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    int2 p = int2(id.xy);
    float z = loadViewZ(pc.source, p);
    if (z > 1e8) {
        gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(1.0);
        return; // sky
    }
    float3 P = viewPosition(frame, float2(p), z);

    // Normal from depth: on each axis use the neighbor closer in depth, so edges don't smear normals.
    float3 left = viewPosition(frame, float2(p + int2(-1, 0)), loadViewZ(pc.source, p + int2(-1, 0)));
    float3 right = viewPosition(frame, float2(p + int2(1, 0)), loadViewZ(pc.source, p + int2(1, 0)));
    float3 up = viewPosition(frame, float2(p + int2(0, -1)), loadViewZ(pc.source, p + int2(0, -1)));
    float3 down = viewPosition(frame, float2(p + int2(0, 1)), loadViewZ(pc.source, p + int2(0, 1)));
    float3 dx = abs(right.z - P.z) < abs(P.z - left.z) ? right - P : P - left;
    float3 dy = abs(down.z - P.z) < abs(P.z - up.z) ? down - P : P - up;
    float3 N = normalize(cross(dy, dx));
    if (dot(N, -P) < 0.0) {
        N = -N; // face the camera
    }

    // Sample a disc of `radius` world units around the pixel, projected to the screen.
    const uint sampleCount = 12;
    float screenRadius = pc.radius * frame.proj[0][0] / z * float(pc.size.x) * 0.5;
    screenRadius = min(screenRadius, 128.0); // very close surfaces: limit the cache-thrashing spread
    float noise = interleavedGradientNoise(float2(p), frame.frameIndex);
    float rotation = noise * 2.0 * PI;
    float r2 = pc.radius * pc.radius;
    float sum = 0.0;
    for (uint i = 0; i < sampleCount; ++i) {
        float t = (float(i) + 0.5) / float(sampleCount);
        float angle = rotation + float(i) * 2.39996; // golden angle spiral
        float2 offset = float2(cos(angle), sin(angle)) * sqrt(t) * screenRadius;
        int2 q = p + int2(round(offset));
        if (all(q == p)) {
            continue;
        }
        float3 Q = viewPosition(frame, float2(q), loadViewZ(pc.source, q));
        float3 v = Q - P;
        float vv = dot(v, v);
        float vn = dot(v, N);
        float falloff = saturate(1.0 - vv / r2); // ignore geometry farther than the radius
        sum += max(0.0, vn - 0.002 * z) / (vv + 0.01) * falloff;
    }
    float ao = max(0.0, 1.0 - 2.0 * pc.intensity * sum / float(sampleCount) * pc.radius);
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(ao, 0, 0, 0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSsaoBlur(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    int2 p = int2(id.xy);
    float z = loadViewZ(pc.source2, p);
    float sum = 0.0;
    float weight = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 q = clamp(p + int2(x, y), int2(0), int2(pc.size) - 1);
            float ao = gTextures[NonUniformResourceIndex(pc.source)].Load(int3(q, 0)).r;
            // Only average with pixels at a similar depth (same surface).
            float w = exp(-abs(loadViewZ(pc.source2, q) - z) / (0.02 * z + 1e-3));
            sum += ao * w;
            weight += w;
        }
    }
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(sum / max(weight, 1e-4), 0, 0, 0);
}
