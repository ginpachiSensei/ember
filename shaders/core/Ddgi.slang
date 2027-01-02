#pragma once

// DDGI: a grid of irradiance probes updated with ray tracing every frame (ddgi.slang), sampled by
// any shading point. Each probe keeps two octahedral maps in an atlas: irradiance (the cosine-
// weighted mean radiance around a normal, like the irradiance map) and the mean and mean square of
// the distance to the nearest surface in each direction. Shading blends the 8 probes around a point,
// weighted by trilinear position, by which side of the surface they are on, and by a Chebyshev
// visibility test against the distance moments, so light doesn't leak through walls. Probes are
// moved off their grid positions out of geometry and away from surfaces (relocation); the cell a
// point falls in is still picked on the grid.
//
// References: Majercik et al., "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance
// Fields" (JCGT 2019); Majercik et al., "Scaling Probe-Based Real-Time Dynamic Global Illumination
// for Production" (JCGT 2021, RTXGI).

#include "core/Common.slang"

static const uint DDGI_IRRADIANCE_TEXELS = 8; // per probe, without the 1-texel border
static const uint DDGI_DEPTH_TEXELS = 16;

bool ddgiEnabled(FrameData frame)
{
    return frame.ddgiIrradiance != NO_TEXTURE;
}

float2 signNotZero(float2 v)
{
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

// Unit direction <-> [-1, 1]^2: the octahedron |x| + |y| + |z| = 1, its lower half folded out.
float2 octEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * signNotZero(n.xy);
}

float3 octDecode(float2 p)
{
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * signNotZero(n.xy);
    }
    return normalize(n);
}

uint ddgiProbeIndex(FrameData frame, uint3 c)
{
    return c.x + frame.ddgiCounts.x * (c.y + frame.ddgiCounts.y * c.z);
}

uint3 ddgiProbeCoord(FrameData frame, uint index)
{
    uint3 c;
    c.x = index % frame.ddgiCounts.x;
    c.y = (index / frame.ddgiCounts.x) % frame.ddgiCounts.y;
    c.z = index / (frame.ddgiCounts.x * frame.ddgiCounts.y);
    return c;
}

// Where the probe sits on the grid, and where relocation (ddgi.slang, csRelocate) actually put it.
float3 ddgiGridPosition(FrameData frame, uint3 c)
{
    return frame.ddgiOrigin + float3(c) * frame.ddgiSpacing;
}

float3 ddgiProbePosition(FrameData frame, uint3 c)
{
    return ddgiGridPosition(frame, c) + frame.ddgiProbeOffsets[ddgiProbeIndex(frame, c)].xyz;
}

// The atlas uv of direction `dir` in probe `index`'s tile (interior texels: `texels`).
float2 ddgiAtlasUv(FrameData frame, uint index, float3 dir, uint texels, uint2 atlasSize)
{
    uint tile = texels + 2;
    uint2 corner = uint2(index % frame.ddgiTilesPerRow, index / frame.ddgiTilesPerRow) * tile + 1;
    float2 inTile = (octEncode(dir) * 0.5 + 0.5) * float(texels);
    return (float2(corner) + inTile) / float2(atlasSize);
}

// Diffuse irradiance at P (normal N, V towards the viewer) from the probe atlases given.
float3 ddgiIrradianceFrom(FrameData frame, uint irradianceAtlas, uint depthAtlas, float3 P, float3 N, float3 V)
{
    Texture2D<float4> irradianceMap = gTextures[NonUniformResourceIndex(irradianceAtlas)];
    Texture2D<float4> depthMap = gTextures[NonUniformResourceIndex(depthAtlas)];
    SamplerState linear = gSamplers[frame.clampSampler];
    uint2 irradianceSize, depthSize;
    irradianceMap.GetDimensions(irradianceSize.x, irradianceSize.y);
    depthMap.GetDimensions(depthSize.x, depthSize.y);

    // Push the point off the surface (and towards the viewer) so the probes behind it and the
    // surface's own depth don't self-shadow.
    float3 biased = P + N * frame.ddgiNormalBias + V * frame.ddgiViewBias;
    float3 grid = (biased - frame.ddgiOrigin) / frame.ddgiSpacing;
    int3 base = clamp(int3(floor(grid)), int3(0), int3(frame.ddgiCounts) - 2);
    float3 alpha = saturate(grid - float3(base));

    float3 sum = 0.0;
    float weightSum = 0.0;
    float3 fallback = 0.0; // plain trilinear, for when every probe around is inside something
    for (uint i = 0; i < 8; ++i) {
        uint3 offset = uint3(i, i >> 1, i >> 2) & 1;
        uint3 c = uint3(base) + offset;
        uint index = ddgiProbeIndex(frame, c);
        float3 toProbe = ddgiProbePosition(frame, c) - biased;
        float distance = max(length(toProbe), 1e-4);
        float3 dirToProbe = toProbe / distance;

        // Probes behind the surface count less (smoothly, so there's no seam).
        float wrap = (dot(dirToProbe, N) + 1.0) * 0.5;
        float weight = wrap * wrap + 0.2;

        // Chebyshev: how likely the probe sees this point, from its distance moments that way.
        float2 moments = depthMap.SampleLevel(linear, ddgiAtlasUv(frame, index, -dirToProbe, DDGI_DEPTH_TEXELS, depthSize), 0).rg;
        if (distance > moments.x) {
            float variance = abs(moments.x * moments.x - moments.y);
            float d = distance - moments.x;
            float chebyshev = variance / (variance + d * d);
            weight *= max(chebyshev * chebyshev * chebyshev, 0.0);
        }
        weight = max(weight, 1e-6);
        // Crush tiny weights (a probe that barely sees the point shouldn't light it at all).
        const float crush = 0.2;
        if (weight < crush) {
            weight *= weight * weight / (crush * crush);
        }
        float3 trilinear = lerp(1.0 - alpha, alpha, float3(offset));
        float trilinearWeight = trilinear.x * trilinear.y * trilinear.z;
        weight *= trilinearWeight;

        float4 probe = irradianceMap.SampleLevel(linear, ddgiAtlasUv(frame, index, N, DDGI_IRRADIANCE_TEXELS, irradianceSize), 0);
        weight *= probe.a; // 0: the probe is inside geometry (ddgi.slang)
        sum += probe.rgb * weight;
        weightSum += weight;
        fallback += probe.rgb * trilinearWeight;
    }
    float3 irradiance = weightSum > 1e-6 ? sum / weightSum : fallback;

    // Outside the grid: fade to the irradiance map over one probe spacing.
    float3 lo = frame.ddgiOrigin;
    float3 hi = frame.ddgiOrigin + float3(frame.ddgiCounts - 1) * frame.ddgiSpacing;
    float3 outside = max(max(lo - P, P - hi), 0.0) / frame.ddgiSpacing;
    float fade = saturate(max(outside.x, max(outside.y, outside.z)));
    if (fade > 0.0) {
        float3 sky = sampleCube(frame.irradianceMap, frame.clampSampler, N, 0).rgb * frame.iblIntensity;
        irradiance = lerp(irradiance, sky, fade);
    }
    return irradiance;
}

float3 ddgiIrradiance(FrameData frame, float3 P, float3 N, float3 V)
{
    return ddgiIrradianceFrom(frame, frame.ddgiIrradiance, frame.ddgiDepth, P, N, V);
}
