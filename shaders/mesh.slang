// Forward+ PBR mesh shading: the sun with cascaded shadows, clustered point/spot lights,
// image-based lighting with SSAO, and motion vectors for TAA.
// Also the depth-only entry points: depth prepass and shadow cascades.

#include "core/Common.slang"
#include "core/Pbr.slang"

[[vk::push_constant]] DrawPush pc;

struct VSOut {
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float2 uv : TEXCOORD0;
    float4 currClip : TEXCOORD1; // without jitter, for motion vectors
    float4 prevClip : TEXCOORD2;
};

// The depth prepass and the main pass must produce bit-identical depth (the main pass tests
// GreaterEqual against it), so both compute the position through this one function.
float4 clipPosition(float4x4 viewProj, float4 world)
{
    return mul(viewProj, world);
}

// SV_VulkanVertexID includes the draw's vertexOffset. SV_VertexID would subtract it (D3D rules),
// and every mesh after the first in a shared vertex buffer would read the wrong vertices.
[shader("vertex")]
VSOut vsMain(uint vertexId : SV_VulkanVertexID)
{
    Vertex v = pc.vertices[vertexId];
    DrawInstance inst = pc.instances[pc.instanceIndex];
    float4 world = mul(inst.model, float4(v.position, 1.0));
    float4 prevWorld = mul(inst.prevModel, float4(v.position, 1.0));

    VSOut o;
    o.position = clipPosition(pc.frame->viewProj, world);
    o.worldPos = world.xyz;
    o.normal = mul(cofactor(inst.model), v.normal);
    o.uv = v.uv;
    o.currClip = mul(pc.frame->viewProjNoJitter, world);
    o.prevClip = mul(pc.frame->prevViewProjNoJitter, prevWorld);
    return o;
}

// Normal mapping without stored tangents: build the tangent frame from screen-space derivatives.
// Schüler, "Normal Mapping Without Precomputed Tangents" (2013).
float3 perturbNormal(float3 N, float3 worldPos, float2 uv, float3 mapNormal)
{
    float3 dp1 = ddx(worldPos);
    float3 dp2 = ddy(worldPos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);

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
// Main pass
// ---------------------------------------------------------------------------------------------

float3 ambientLighting(FrameData frame, Surface s, float3 V)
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

    float3 irradiance = sampleCube(frame.irradianceMap, frame.clampSampler, N, 0).rgb;
    float3 diffuse = irradiance * s.baseColor * (1.0 - F) * (1.0 - s.metallic);

    return (diffuse + specular) * s.occlusion * frame.iblIntensity;
}

struct MainOut {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1; // uv-space motion since last frame (TAA)
};

float3 heatmap(float t)
{
    return saturate(float3(t * 3.0 - 1.5, t < 0.5 ? t * 2.0 : 2.0 - t * 2.0, 1.5 - t * 3.0));
}

[shader("fragment")]
MainOut psMain(VSOut input, bool frontFace : SV_IsFrontFace)
{
    FrameData frame = *pc.frame;
    Material m = pc.materials[pc.materialIndex];

    float4 baseColor = sampleTexture(m.baseColorTexture, frame.linearSampler, input.uv) * m.baseColorFactor;
    if ((m.flags & MATERIAL_ALPHA_MASK) != 0 && baseColor.a < m.alphaCutoff) {
        discard;
    }

    float4 mr = sampleTexture(m.metallicRoughnessTexture, frame.linearSampler, input.uv);
    float3 mapNormal = sampleTexture(m.normalTexture, frame.linearSampler, input.uv).xyz * 2.0 - 1.0;
    mapNormal.xy *= m.normalScale;
    float occlusion = sampleTexture(m.occlusionTexture, frame.linearSampler, input.uv).r;
    float3 emissive = sampleTexture(m.emissiveTexture, frame.linearSampler, input.uv).rgb * m.emissiveFactor;

    float3 geometricNormal = normalize(input.normal);
    if (!frontFace) {
        geometricNormal = -geometricNormal; // double-sided materials: light the back face as its own surface
    }
    float3 N = perturbNormal(geometricNormal, input.worldPos, input.uv, normalize(mapNormal));

    float2 pixel = input.position.xy;
    // Distance along the view axis. (Not SV_Position.w: in a fragment shader that holds 1/w.)
    float viewZ = -mul(frame.view, float4(input.worldPos, 1.0)).z;
    // A 1x1 white texture when SSAO is off; clamp the load so it stays in bounds.
    Texture2D<float4> aoMap = gTextures[NonUniformResourceIndex(frame.aoTexture)];
    uint aoWidth, aoHeight;
    aoMap.GetDimensions(aoWidth, aoHeight);
    float ao = aoMap.Load(int3(min(uint2(pixel), uint2(aoWidth, aoHeight) - 1), 0)).r;

    Surface s;
    s.baseColor = baseColor.rgb;
    s.metallic = saturate(mr.b * m.metallicFactor);
    s.roughness = clamp(mr.g * m.roughnessFactor, 0.03, 1.0);
    s.normal = N;
    s.occlusion = lerp(1.0, occlusion, m.occlusionStrength) * ao;
    s.emissive = emissive;

    float3 V = normalize(frame.cameraPosition - input.worldPos);
    float3 L = normalize(frame.sunDirection);
    uint cascade;
    float shadow = sunShadow(frame, input.worldPos, geometricNormal, L, viewZ, pixel, cascade);

    uint lightCount;
    uint cluster = clusterIndex(frame, pixel, viewZ);
    float3 color = evaluateLight(s, V, L, frame.sunColor * frame.sunIntensity * shadow);
    color += localLights(frame, s, input.worldPos, V, cluster, lightCount);
    color += ambientLighting(frame, s, V);
    color += s.emissive;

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
    case 9: color = lightCount == 0 ? float3(0.02) : heatmap(saturate(float(lightCount) / 16.0)); break;
    default: break;
    }

    MainOut o;
    o.color = float4(color, 1.0);
    float2 curr = input.currClip.xy / input.currClip.w;
    float2 prev = input.prevClip.xy / input.prevClip.w;
    o.velocity = (curr - prev) * float2(0.5, -0.5);
    return o;
}

// ---------------------------------------------------------------------------------------------
// Depth only: the depth prepass (camera) and shadow cascades (sun).
// ---------------------------------------------------------------------------------------------

struct DepthOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
DepthOut vsDepth(uint vertexId : SV_VulkanVertexID)
{
    Vertex v = pc.vertices[vertexId];
    DrawInstance inst = pc.instances[pc.instanceIndex];
    DepthOut o;
    o.position = clipPosition(pc.frame->viewProj, mul(inst.model, float4(v.position, 1.0)));
    o.uv = v.uv;
    return o;
}

[shader("vertex")]
DepthOut vsShadow(uint vertexId : SV_VulkanVertexID)
{
    Vertex v = pc.vertices[vertexId];
    DrawInstance inst = pc.instances[pc.instanceIndex];
    DepthOut o;
    o.position = mul(pc.frame->cascadeViewProj[pc.cascade], mul(inst.model, float4(v.position, 1.0)));
    o.uv = v.uv;
    return o;
}

// Only used for alpha-masked materials (leaves, fences), so their holes stay open.
[shader("fragment")]
void psDepthMasked(DepthOut input)
{
    Material m = pc.materials[pc.materialIndex];
    float alpha = sampleTexture(m.baseColorTexture, pc.frame->linearSampler, input.uv).a * m.baseColorFactor.a;
    if (alpha < m.alphaCutoff) {
        discard;
    }
}
