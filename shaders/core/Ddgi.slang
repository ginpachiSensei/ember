#pragma once

// DDGI: cascades of irradiance probes around the camera, updated with ray tracing (ddgi.slang),
// sampled by any shading point. Each probe keeps two octahedral maps in an atlas: irradiance (the cosine-
// weighted mean radiance around a normal, like the irradiance map) and the mean and mean square of
// the distance to the nearest surface in each direction. Shading blends the 8 probes around a point,
// weighted by trilinear position, by which side of the surface they are on, and by a Chebyshev
// visibility test against the distance moments, so light doesn't leak through walls. Probes are
// moved off their grid positions out of geometry and away from surfaces (relocation); the cell a
// point falls in is still picked on the grid.
//
// Cascades: up to DDGI_MAX_CASCADES grids of the same probe counts, each twice as coarse as the one
// before, centered on the camera and snapped to whole cells. A probe at world cell w is stored in
// slot w mod counts, so when a grid moves, only the probes entering it (whose slot held a cell on
// the far side) start over. A point uses the finest cascade that holds it, blended into the next one
// near its edge, and the irradiance map beyond the last.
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

// Biases and limits scale with each cascade's spacing.
static const float DDGI_NORMAL_BIAS = 0.05;   // sample offsets, in cells
static const float DDGI_VIEW_BIAS = 0.2;
static const float DDGI_MAX_DISTANCE = 2.6;   // depth moments are clamped to this (~1.5 cell diagonals)
static const float DDGI_MIN_FRONT_DISTANCE = 0.3; // relocation keeps probes this far from surfaces

int3 positiveMod(int3 a, int3 m)
{
    return ((a % m) + m) % m;
}

uint3 ddgiSlotCoord(FrameData frame, uint slot)
{
    uint3 c;
    c.x = slot % frame.ddgiCounts.x;
    c.y = (slot / frame.ddgiCounts.x) % frame.ddgiCounts.y;
    c.z = slot / (frame.ddgiCounts.x * frame.ddgiCounts.y);
    return c;
}

// The slot (within its cascade) of the probe at world cell `cell`.
uint ddgiSlot(FrameData frame, int3 cell)
{
    uint3 s = uint3(positiveMod(cell, int3(frame.ddgiCounts)));
    return s.x + frame.ddgiCounts.x * (s.y + frame.ddgiCounts.y * s.z);
}

// The world cell a slot holds, for a grid starting at `originCell`.
int3 ddgiSlotCell(FrameData frame, int3 originCell, uint3 slot)
{
    return originCell + positiveMod(int3(slot) - originCell, int3(frame.ddgiCounts));
}

// A probe (global index) -> its cascade and world cell.
uint ddgiProbeCascade(FrameData frame, uint probe)
{
    return probe / frame.ddgiProbesPerCascade;
}

int3 ddgiProbeCell(FrameData frame, uint probe)
{
    DdgiCascade c = frame.ddgiCascades[ddgiProbeCascade(frame, probe)];
    return ddgiSlotCell(frame, c.originCell, ddgiSlotCoord(frame, probe % frame.ddgiProbesPerCascade));
}

float ddgiProbeSpacing(FrameData frame, uint probe)
{
    return frame.ddgiCascades[ddgiProbeCascade(frame, probe)].spacing;
}

// Where relocation (ddgi.slang, csRelocate) put the probe: its grid position plus its offset.
float3 ddgiProbePosition(FrameData frame, uint probe)
{
    return float3(ddgiProbeCell(frame, probe)) * ddgiProbeSpacing(frame, probe) + frame.ddgiProbeOffsets[probe].xyz;
}

// Does the probe's slot still hold the world cell it held when its cascade was last updated?
bool ddgiProbeHistory(FrameData frame, uint probe)
{
    DdgiCascade c = frame.ddgiCascades[ddgiProbeCascade(frame, probe)];
    uint3 slot = ddgiSlotCoord(frame, probe % frame.ddgiProbesPerCascade);
    return c.history != 0 && all(ddgiSlotCell(frame, c.originCell, slot) == ddgiSlotCell(frame, c.prevOriginCell, slot));
}

// The atlas uv of direction `dir` in probe `index`'s tile (interior texels: `texels`).
float2 ddgiAtlasUv(FrameData frame, uint index, float3 dir, uint texels, uint2 atlasSize)
{
    uint tile = texels + 2;
    uint2 corner = uint2(index % frame.ddgiTilesPerRow, index / frame.ddgiTilesPerRow) * tile + 1;
    float2 inTile = (octEncode(dir) * 0.5 + 0.5) * float(texels);
    return (float2(corner) + inTile) / float2(atlasSize);
}

// How far P is inside cascade k, in cells from its outer probes (< 0: outside).
float ddgiCascadeMargin(FrameData frame, uint k, float3 P)
{
    DdgiCascade c = frame.ddgiCascades[k];
    float3 grid = P / c.spacing - float3(c.originCell);
    float3 toEdge = min(grid, float3(frame.ddgiCounts - 1) - grid);
    return min(toEdge.x, min(toEdge.y, toEdge.z));
}

// Diffuse irradiance at P (normal N, V towards the viewer) from the 8 probes of cascade k around it.
float3 ddgiCascadeIrradiance(FrameData frame, uint k, Texture2D<float4> irradianceMap, Texture2D<float4> depthMap,
                             float3 P, float3 N, float3 V)
{
    SamplerState linear = gSamplers[frame.clampSampler];
    uint2 irradianceSize, depthSize;
    irradianceMap.GetDimensions(irradianceSize.x, irradianceSize.y);
    depthMap.GetDimensions(depthSize.x, depthSize.y);
    DdgiCascade c = frame.ddgiCascades[k];

    // Push the point off the surface (and towards the viewer) so the probes behind it and the
    // surface's own depth don't self-shadow.
    float3 biased = P + (N * DDGI_NORMAL_BIAS + V * DDGI_VIEW_BIAS) * c.spacing;
    float3 grid = biased / c.spacing - float3(c.originCell);
    int3 base = clamp(int3(floor(grid)), int3(0), int3(frame.ddgiCounts) - 2);
    float3 alpha = saturate(grid - float3(base));

    float3 sum = 0.0;
    float weightSum = 0.0;
    float3 fallback = 0.0; // plain trilinear, for when every probe around is inside something
    for (uint i = 0; i < 8; ++i) {
        uint3 offset = uint3(i, i >> 1, i >> 2) & 1;
        int3 cell = c.originCell + base + int3(offset);
        uint index = k * frame.ddgiProbesPerCascade + ddgiSlot(frame, cell);
        float3 toProbe = float3(cell) * c.spacing + frame.ddgiProbeOffsets[index].xyz - biased;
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
    return weightSum > 1e-6 ? sum / weightSum : fallback;
}

// Diffuse irradiance at P: the finest cascade that holds it, fading into the next one over its last
// cell, and into the irradiance map past the last cascade.
float3 ddgiIrradianceFrom(FrameData frame, uint irradianceAtlas, uint depthAtlas, float3 P, float3 N, float3 V)
{
    Texture2D<float4> irradianceMap = gTextures[NonUniformResourceIndex(irradianceAtlas)];
    Texture2D<float4> depthMap = gTextures[NonUniformResourceIndex(depthAtlas)];
    float3 result = 0.0;
    float remaining = 1.0;
    for (uint k = 0; k < frame.ddgiCascadeCount && remaining > 1e-3; ++k) {
        // Full weight from one cell inside the outer probes (where all 8 of a cell exist with room
        // for the bias), none at the outer probes.
        float weight = saturate(ddgiCascadeMargin(frame, k, P));
        if (weight <= 0.0) {
            continue;
        }
        result += remaining * weight * ddgiCascadeIrradiance(frame, k, irradianceMap, depthMap, P, N, V);
        remaining *= 1.0 - weight;
    }
    if (remaining > 1e-3) {
        result += remaining * sampleCube(frame.irradianceMap, frame.clampSampler, N, 0).rgb * frame.iblIntensity;
    }
    return result;
}

float3 ddgiIrradiance(FrameData frame, float3 P, float3 N, float3 V)
{
    return ddgiIrradianceFrom(frame, frame.ddgiIrradiance, frame.ddgiDepth, P, N, V);
}
