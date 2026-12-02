#pragma once

// Types shared with C++. Every struct here has a twin in engine/render/src/GpuTypes.h with the
// same field order; shaders are compiled with scalar layout, so no hidden padding is added.

#include "core/Bindless.slang"

static const float PI = 3.14159265359;

struct Vertex {
    float3 position;
    float3 normal;
    float2 uv;
};

static const uint MATERIAL_ALPHA_MASK = 1;
static const uint MATERIAL_DOUBLE_SIDED = 2;

struct Material {
    float4 baseColorFactor;
    float3 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    float alphaCutoff;
    uint baseColorTexture;
    uint metallicRoughnessTexture; // glTF: G = roughness, B = metallic
    uint normalTexture;
    uint occlusionTexture;
    uint emissiveTexture;
    uint flags;
    uint pad0;
    uint pad1;
};

static const uint MAX_CASCADES = 4;
static const uint LIGHT_POINT = 0;
static const uint LIGHT_SPOT = 1;

// A point or spot light (clustered shading).
struct Light {
    float3 position;
    float range;     // the light has no effect beyond this distance
    float3 color;    // already multiplied by intensity
    uint type;       // LIGHT_POINT or LIGHT_SPOT
    float3 direction; // spot: the direction it shines in
    float spotScale;  // spot cone: saturate(cos * scale + offset), squared
    float spotOffset;
    float3 pad;
};

struct FrameData {
    float4x4 view;
    float4x4 proj;               // with the TAA jitter
    float4x4 viewProj;           // with the TAA jitter
    float4x4 invViewProj;        // with the TAA jitter
    float4x4 viewProjNoJitter;   // for motion vectors
    float4x4 prevViewProjNoJitter;
    float4x4 invViewProjNoJitter;
    float4x4 cascadeViewProj[MAX_CASCADES]; // world -> shadow cascade clip space

    float4 cascadeSplits;     // view distance where each cascade ends
    float4 cascadeTexelWorld; // world size of one shadow texel, per cascade

    float3 cameraPosition;
    float time;

    float3 sunDirection; // points towards the sun
    float sunIntensity;
    float3 sunColor;
    float iblIntensity;

    uint irradianceMap;
    uint prefilteredMap;
    uint brdfLut;
    uint prefilteredMipCount;

    uint shadowMap;        // atlas: 2x2 tiles, one per cascade
    uint linearSampler;    // repeat, anisotropic
    uint clampSampler;     // clamp to edge, linear
    uint shadowSampler;    // comparison sampler

    float shadowNormalBias; // in shadow texels
    float shadowTexelSize;  // 1 / atlas size
    uint debugView;
    uint skyMap;

    float2 viewportSize;
    uint proceduralSky;
    float skyIntensity;

    float2 jitter;    // TAA sub-pixel offset, in NDC
    uint frameIndex;
    uint cascadeCount;

    float nearPlane;
    float shadowDistance;
    uint aoTexture;   // screen-space ambient occlusion (white texture when off)
    float pad0;

    Light* lights;
    uint* clusters;   // per cluster: [count, index0, index1, ...], clusterStride uints each
    uint lightCount;
    uint clusterStride;
    float clusterScale; // slice = log(viewZ) * scale + bias
    float clusterBias;
    uint3 clusterGrid;
    float clusterFar;
};

// One mesh instance's transforms. prevModel: last frame's, for motion vectors.
struct DrawInstance {
    float4x4 model;
    float4x4 prevModel;
};

// Push constants for mesh draws (depth, shadow and main passes).
struct DrawPush {
    FrameData* frame;
    Vertex* vertices;
    Material* materials;
    DrawInstance* instances;
    uint materialIndex;
    uint instanceIndex;
    uint cascade;
    uint pad;
};

// Per-pixel noise in [0, 1) that changes every frame; TAA averages it away.
// Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare" (2014).
float interleavedGradientNoise(float2 pixel, uint frame)
{
    pixel += float(frame % 64) * 5.588238;
    return frac(52.9829189 * frac(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

// Reverse-Z with an infinite far plane: depth = near / viewZ.
float linearDepth(float depth, float nearPlane)
{
    return depth > 0.0 ? nearPlane / depth : 1e9;
}

float luminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// A triangle that covers the whole screen: vertex ids 0, 1, 2 -> uv (0,0), (2,0), (0,2).
struct FullscreenOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // (0,0) top-left
};

FullscreenOut fullscreenTriangle(uint vertexId, float depth)
{
    FullscreenOut o;
    o.uv = float2((vertexId << 1) & 2, vertexId & 2);
    o.position = float4(o.uv.x * 2.0 - 1.0, 1.0 - o.uv.y * 2.0, depth, 1.0);
    return o;
}

// Transpose of the inverse of the upper 3x3, up to scale: transforms normals correctly under non-uniform scale.
// m[row][col] in Slang, whatever the memory layout.
float3x3 cofactor(float4x4 m)
{
    float3 a0 = float3(m[0][0], m[1][0], m[2][0]); // column 0
    float3 a1 = float3(m[0][1], m[1][1], m[2][1]);
    float3 a2 = float3(m[0][2], m[1][2], m[2][2]);
    // The cofactor matrix's columns are cross products of pairs of columns.
    float3 k0 = cross(a1, a2);
    float3 k1 = cross(a2, a0);
    float3 k2 = cross(a0, a1);
    return float3x3(k0.x, k1.x, k2.x, // the constructor takes rows
                    k0.y, k1.y, k2.y,
                    k0.z, k1.z, k2.z);
}
