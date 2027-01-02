#pragma once

// Surface shading, shared by the two ways of finding what a pixel sees:
//   forward:           the rasterizer interpolates the attributes (psMain in mesh.slang)
//   visibility buffer: they're rebuilt from the triangle id (material_resolve.slang)
// Both fill in a ShadingPoint and call shadePoint, so the two paths light surfaces identically:
// the sun with cascaded shadows, clustered point/spot lights, image-based lighting with SSAO.

#include "core/Common.slang"
#include "core/Ddgi.slang"
#include "core/Pbr.slang"

// Everything shading needs to know about the visible point.
// Derivatives are per pixel: d/dx = one pixel right, d/dy = one pixel down.
struct ShadingPoint {
    float3 worldPos;
    float3 posDx;
    float3 posDy;
    float3 normal; // interpolated vertex normal, normalized, flipped on back faces
    float2 uv;
    float2 uvDx;
    float2 uvDy;
    float2 pixel;  // pixel center, in pixels
    uint cluster;  // debug views: an id per meshlet (or per draw)
    uint triangle; // debug views: an id per triangle (or per meshlet)
    uint lodLevel; // debug views: the meshlet's level in the LOD DAG (0 = full detail)
    bool screenAo; // apply SSAO: it describes the opaque surface in the depth buffer, so not for
                   // transparent surfaces in front of it
};

float4 sampleMaterial(uint texture, uint sampler, ShadingPoint p)
{
    return sampleTextureGrad(texture, sampler, p.uv, p.uvDx, p.uvDy);
}

// Normal mapping without stored tangents: build the tangent frame from the screen-space
// derivatives of position and uv. Schüler, "Normal Mapping Without Precomputed Tangents" (2013).
float3 perturbNormal(float3 N, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 mapNormal)
{
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invMax = rsqrt(max(dot(T, T), dot(B, B)));
    if (!(invMax < 1e10)) {
        return N; // degenerate uvs
    }
    // glTF normal maps are +Y up in uv space where v points down, hence -B.
    float3x3 tbn = float3x3(T * invMax, -B * invMax, N);
    return normalize(mul(mapNormal, tbn));
}

// ---------------------------------------------------------------------------------------------
// Cascaded shadow maps. The cascades share one atlas, 2x2 tiles.
// ---------------------------------------------------------------------------------------------

// Shadow from one cascade, or -1 if the point is outside it.
float sampleCascade(FrameData frame, uint cascade, float3 worldPos, float3 N, float3 L)
{
    // Offset along the normal (more at grazing angles) to fight shadow acne. Bigger cascades have
    // bigger texels, so the offset scales with them.
    float NoL = saturate(dot(N, L));
    float3 offset = N * frame.shadowNormalBias * frame.cascadeTexelWorld[cascade] * (1.0 - NoL * 0.5);
    float4 clip = mul(frame.cascadeViewProj[cascade], float4(worldPos + offset, 1.0));
    float3 ndc = clip.xyz / clip.w;
    float2 local = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    // Keep the 5x5 filter inside the tile.
    float margin = 3.0 * frame.shadowTexelSize * 2.0;
    if (any(local < margin) || any(local > 1.0 - margin)) {
        return -1.0;
    }
    float2 tile = float2(cascade & 1, cascade >> 1) * 0.5;
    float2 uv = tile + local * 0.5;
    float depth = saturate(ndc.z); // casters were depth-clamped to 0 as well

    // 5x5 PCF with hardware 2x2 filtering per tap = soft edges.
    Texture2D<float> map = gTexturesFloat[NonUniformResourceIndex(frame.shadowMap)];
    SamplerComparisonState cmp = gCompareSamplers[NonUniformResourceIndex(frame.shadowSampler)];
    float sum = 0.0;
    [unroll]
    for (int y = -2; y <= 2; ++y) {
        [unroll]
        for (int x = -2; x <= 2; ++x) {
            sum += map.SampleCmpLevelZero(cmp, uv + float2(x, y) * frame.shadowTexelSize, depth);
        }
    }
    return sum / 25.0;
}

float sunShadow(FrameData frame, float3 worldPos, float3 N, float3 L, float viewZ, float2 pixel, out uint cascade)
{
    cascade = frame.cascadeCount;
    if (viewZ >= frame.shadowDistance || frame.cascadeCount == 0) {
        return 1.0;
    }
    uint c = 0;
    while (c + 1 < frame.cascadeCount && viewZ > frame.cascadeSplits[c]) {
        ++c;
    }
    // Near the end of a cascade, a growing share of pixels use the next one (dithered; TAA smooths it).
    float start = c == 0 ? 0.0 : frame.cascadeSplits[c - 1];
    float end = frame.cascadeSplits[c];
    float blend = saturate((viewZ - lerp(start, end, 0.85)) / (end - lerp(start, end, 0.85)));
    if (c + 1 < frame.cascadeCount && interleavedGradientNoise(pixel, frame.frameIndex) < blend) {
        ++c;
    }
    float shadow = sampleCascade(frame, c, worldPos, N, L);
    if (shadow < 0.0 && c + 1 < frame.cascadeCount) {
        ++c;
        shadow = sampleCascade(frame, c, worldPos, N, L);
    }
    cascade = c;
    shadow = shadow < 0.0 ? 1.0 : shadow;
    // Fade out towards the shadow distance instead of a hard edge.
    float fade = saturate((viewZ - frame.shadowDistance * 0.9) / (frame.shadowDistance * 0.1));
    return lerp(shadow, 1.0, fade);
}

// ---------------------------------------------------------------------------------------------
// Clustered lights
// ---------------------------------------------------------------------------------------------

uint clusterIndex(FrameData frame, float2 pixel, float viewZ)
{
    float2 tileSize = frame.viewportSize / float2(frame.clusterGrid.xy);
    uint2 xy = min(uint2(pixel / tileSize), frame.clusterGrid.xy - 1);
    int slice = int(log(max(viewZ, frame.nearPlane)) * frame.clusterScale + frame.clusterBias);
    uint z = uint(clamp(slice, 0, int(frame.clusterGrid.z) - 1));
    return xy.x + xy.y * frame.clusterGrid.x + z * frame.clusterGrid.x * frame.clusterGrid.y;
}

// Inverse-square falloff, smoothly windowed to zero at the range. (Karis 2013, used by UE and Filament.)
float distanceAttenuation(float distanceSq, float range)
{
    float ratio = distanceSq / (range * range);
    float window = saturate(1.0 - ratio * ratio);
    return window * window / max(distanceSq, 1e-4);
}

float3 localLights(FrameData frame, Surface s, float3 worldPos, float3 V, uint cluster, out uint count)
{
    uint* list = frame.clusters + cluster * frame.clusterStride;
    count = list[0];
    float3 sum = 0.0;
    for (uint i = 0; i < count; ++i) {
        Light light = frame.lights[list[1 + i]];
        float3 toLight = light.position - worldPos;
        float distanceSq = dot(toLight, toLight);
        float3 L = toLight * rsqrt(max(distanceSq, 1e-8));
        float attenuation = distanceAttenuation(distanceSq, light.range);
        if (light.type == LIGHT_SPOT) {
            float cone = saturate(dot(-L, light.direction) * light.spotScale + light.spotOffset);
            attenuation *= cone * cone;
        }
        if (attenuation > 0.0) {
            sum += evaluateLight(s, V, L, light.color * attenuation);
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------------------------
// Image-based lighting
// ---------------------------------------------------------------------------------------------

// Screen-space GI at a pixel (ssgi.slang): its half-resolution irradiance upsampled with depth
// weights, so it doesn't bleed across edges. w = 0 where it has nothing (off, or no texel on this
// surface nearby).
float4 screenGi(FrameData frame, float2 pixel, float viewZ)
{
    if (frame.giTexture == NO_TEXTURE) {
        return 0.0;
    }
    Texture2D<float4> gi = gTextures[NonUniformResourceIndex(frame.giTexture)];
    uint width, height;
    gi.GetDimensions(width, height);
    float2 h = pixel * 0.5 - 0.5;
    int2 base = int2(floor(h));
    float2 f = h - float2(base);
    float3 sum = 0.0;
    float weight = 0.0;
    for (int k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        int2 q = clamp(base + o, int2(0), int2(width, height) - 1);
        float4 s = gi.Load(int3(q, 0));
        float bilinear = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float w = (bilinear + 1e-3) * exp(-abs(s.a - viewZ) / (0.03 * viewZ + 1e-3));
        sum += s.rgb * w;
        weight += w;
    }
    return weight > 1e-3 ? float4(sum / weight, 1.0) : 0.0;
}

float3 diffuseIrradiance(FrameData frame, Surface s, float4 gi, float materialAo)
{
    // With GI, SSAO stays on as short-range occlusion (contact detail that the half-resolution GI
    // blurs away), as Lumen's short-range AO does.
    return gi.w > 0.0 ? gi.rgb * s.occlusion
                      : sampleCube(frame.irradianceMap, frame.clampSampler, s.normal, 0).rgb * s.occlusion * frame.iblIntensity;
}

// `gi`: screen-space GI irradiance (w = 1) replaces the irradiance map for the diffuse term.
// Specular keeps the prefiltered environment. Both keep s.occlusion (texture * screen AO).
float3 ambientLighting(FrameData frame, Surface s, float3 V, float4 gi, float materialAo)
{
    float3 N = s.normal;
    float NoV = max(dot(N, V), 1e-4);
    float3 R = reflect(-V, N);
    float3 f0 = lerp(float3(0.04), s.baseColor, s.metallic);

    // Split-sum approximation: prefiltered radiance * (F0 * A + B) from the BRDF lookup table.
    float3 F = F_SchlickRoughness(f0, NoV, s.roughness);
    float2 brdf = sampleTextureLevel(frame.brdfLut, frame.clampSampler, float2(NoV, s.roughness), 0).rg;
    float lod = s.roughness * float(frame.prefilteredMipCount - 1);
    float3 prefiltered = sampleCube(frame.prefilteredMap, frame.clampSampler, R, lod).rgb;
    float3 specular = prefiltered * (f0 * brdf.x + brdf.y);

    float3 diffuse = diffuseIrradiance(frame, s, gi, materialAo) * s.baseColor * (1.0 - F) * (1.0 - s.metallic);

    return diffuse + specular * s.occlusion * frame.iblIntensity;
}

// ---------------------------------------------------------------------------------------------
// Debug views
// ---------------------------------------------------------------------------------------------

float3 heatmap(float t)
{
    return saturate(float3(t * 3.0 - 1.5, t < 0.5 ? t * 2.0 : 2.0 - t * 2.0, 1.5 - t * 3.0));
}

// A distinct color per id (meshlet, triangle, draw), from a hash of it.
float3 idColor(uint id)
{
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float3(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u) / 255.0 * 0.8 + 0.2;
}

// ---------------------------------------------------------------------------------------------
// The whole surface
// ---------------------------------------------------------------------------------------------

// Debug view 15: the diffuse irradiance the surface gets (screen-space GI, or the irradiance map
// and screen AO where GI has nothing), so the two can be compared.
static const uint DEBUG_VIEW_GI = 15;

// Debug view 13: a motion vector (uv units) as a color. Grey is still; red and green grow with
// rightward and downward motion, 16 pixels per frame saturating.
static const uint DEBUG_VIEW_MOTION = 13;
float3 motionColor(FrameData frame, float2 motion)
{
    float2 pixels = motion * frame.viewportSize;
    return float3(0.5 + 0.5 * clamp(pixels / 16.0, -1.0, 1.0), 0.5) * 0.4;
}

// Debug view 14 (visibility buffer only): which rasterizer drew the pixel. Hardware is blue,
// software (sw_raster.slang) orange, a little brighter or darker per meshlet.
static const uint DEBUG_VIEW_RASTERIZER = 14;
float3 rasterizerColor(FrameData frame, ShadingPoint p, bool software)
{
    float shade = 0.35 + 0.65 * saturate(dot(p.normal, normalize(frame.sunDirection)) * 0.5 + 0.5);
    float3 base = software ? float3(1.0, 0.55, 0.15) : float3(0.2, 0.45, 1.0);
    return base * (0.75 + 0.25 * idColor(p.cluster).g) * shade;
}

// The lit color of the point (or a debug view of it).
float3 shadePoint(FrameData frame, Material m, ShadingPoint p)
{
    float3 baseColor = sampleMaterial(m.baseColorTexture, frame.linearSampler, p).rgb * m.baseColorFactor.rgb;
    float4 mr = sampleMaterial(m.metallicRoughnessTexture, frame.linearSampler, p);
    float3 mapNormal = sampleMaterial(m.normalTexture, frame.linearSampler, p).xyz * 2.0 - 1.0;
    mapNormal.xy *= m.normalScale;
    float occlusion = sampleMaterial(m.occlusionTexture, frame.linearSampler, p).r;
    float3 emissive = sampleMaterial(m.emissiveTexture, frame.linearSampler, p).rgb * m.emissiveFactor;

    float3 N = perturbNormal(p.normal, p.posDx, p.posDy, p.uvDx, p.uvDy, normalize(mapNormal));

    // Distance along the view axis.
    float viewZ = -mul(frame.view, float4(p.worldPos, 1.0)).z;
    // A 1x1 white texture when SSAO is off; clamp the load so it stays in bounds.
    Texture2D<float4> aoMap = gTextures[NonUniformResourceIndex(frame.aoTexture)];
    uint aoWidth, aoHeight;
    aoMap.GetDimensions(aoWidth, aoHeight);
    float ao = p.screenAo ? aoMap.Load(int3(min(uint2(p.pixel), uint2(aoWidth, aoHeight) - 1), 0)).r : 1.0;

    Surface s;
    s.baseColor = baseColor;
    s.metallic = saturate(mr.b * m.metallicFactor);
    s.roughness = clamp(mr.g * m.roughnessFactor, 0.03, 1.0);
    s.normal = N;
    float materialAo = lerp(1.0, occlusion, m.occlusionStrength);
    s.occlusion = materialAo * ao;
    float4 gi = p.screenAo ? screenGi(frame, p.pixel, viewZ) : 0.0; // screen data is the opaque surface's
    s.emissive = emissive;

    float3 V = normalize(frame.cameraPosition - p.worldPos);
    if (gi.w <= 0.0 && ddgiEnabled(frame)) {
        gi = float4(ddgiIrradiance(frame, p.worldPos, N, V), 1.0); // no screen-space GI here: the probes
    }
    float3 L = normalize(frame.sunDirection);
    uint cascade;
    float shadow = sunShadow(frame, p.worldPos, p.normal, L, viewZ, p.pixel, cascade);

    uint lightCount;
    uint cluster = clusterIndex(frame, p.pixel, viewZ);
    float3 color = evaluateLight(s, V, L, frame.sunColor * frame.sunIntensity * shadow);
    color += localLights(frame, s, p.worldPos, V, cluster, lightCount);
    color += ambientLighting(frame, s, V, gi, materialAo);
    color += s.emissive;

    float diffuseShade = 0.35 + 0.65 * saturate(dot(N, L) * 0.5 + 0.5);
    switch (frame.debugView) {
    case 1: color = s.baseColor; break;
    case 2: color = N * 0.5 + 0.5; break;
    case 3: color = float3(s.roughness); break;
    case 4: color = float3(s.metallic); break;
    case 5: color = float3(s.occlusion); break;
    case 6: color = float3(shadow); break;
    case 7: {
        const float3 tints[5] = {float3(1, 0.3, 0.3), float3(0.3, 1, 0.3), float3(0.3, 0.3, 1), float3(1, 1, 0.3),
                                 float3(1, 1, 1)};
        color = tints[min(cascade, 4u)] * (0.4 + 0.6 * shadow);
        break;
    }
    case 8: color = float3(ao); break;
    case DEBUG_VIEW_GI: color = diffuseIrradiance(frame, s, gi, materialAo); break;
    case 9: color = lightCount == 0 ? float3(0.02) : heatmap(saturate(float(lightCount) / 16.0)); break;
    case 10: color = idColor(p.cluster) * diffuseShade; break;
    case 11: color = idColor(p.triangle) * diffuseShade; break;
    case 12: {
        // A color per LOD level (0 = full detail = grey), a little brighter or darker per meshlet.
        const float3 levels[8] = {float3(0.55), float3(0.2, 0.45, 1), float3(0.2, 0.85, 0.85), float3(0.3, 0.9, 0.3),
                                  float3(0.95, 0.9, 0.25), float3(1, 0.55, 0.15), float3(1, 0.25, 0.25), float3(0.85, 0.3, 1)};
        color = levels[min(p.lodLevel, 7u)] * (0.75 + 0.25 * idColor(p.cluster).g) * diffuseShade;
        break;
    }
    default: break;
    }
    return color;
}
