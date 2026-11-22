#pragma once

// C++ twins of the structs in shaders/core/Common.slang (and the push constants of each shader).
// Same field order, scalar layout (no implicit padding on either side), so they can be memcpy'd
// straight into GPU buffers. Pointers on the shader side are u64 device addresses here.

#include "ember/core/Math.h"

namespace ember::render::gpu {

inline constexpr u32 kMaxCascades = 4;

struct Material {
    vec4 baseColorFactor;
    vec3 emissiveFactor;
    f32 metallicFactor;
    f32 roughnessFactor;
    f32 normalScale;
    f32 occlusionStrength;
    f32 alphaCutoff;
    u32 baseColorTexture;
    u32 metallicRoughnessTexture;
    u32 normalTexture;
    u32 occlusionTexture;
    u32 emissiveTexture;
    u32 flags;
    u32 pad0;
    u32 pad1;
};
static_assert(sizeof(Material) == 80);

inline constexpr u32 kMaterialAlphaMask = 1;
inline constexpr u32 kMaterialDoubleSided = 2;

inline constexpr u32 kLightPoint = 0;
inline constexpr u32 kLightSpot = 1;

struct Light {
    vec3 position;
    f32 range;
    vec3 color;
    u32 type;
    vec3 direction;
    f32 spotScale;
    f32 spotOffset;
    vec3 pad;
};
static_assert(sizeof(Light) == 64);

struct FrameData {
    mat4 view;
    mat4 proj;
    mat4 viewProj;
    mat4 invViewProj;
    mat4 viewProjNoJitter;
    mat4 prevViewProjNoJitter;
    mat4 invViewProjNoJitter;
    mat4 cascadeViewProj[kMaxCascades];

    vec4 cascadeSplits;
    vec4 cascadeTexelWorld;

    vec3 cameraPosition;
    f32 time;

    vec3 sunDirection;
    f32 sunIntensity;
    vec3 sunColor;
    f32 iblIntensity;

    u32 irradianceMap;
    u32 prefilteredMap;
    u32 brdfLut;
    u32 prefilteredMipCount;

    u32 shadowMap;
    u32 linearSampler;
    u32 clampSampler;
    u32 shadowSampler;

    f32 shadowNormalBias;
    f32 shadowTexelSize;
    u32 debugView;
    u32 skyMap;

    vec2 viewportSize;
    u32 proceduralSky;
    f32 skyIntensity;

    vec2 jitter;
    u32 frameIndex;
    u32 cascadeCount;

    f32 nearPlane;
    f32 shadowDistance;
    u32 aoTexture;
    f32 pad0;

    u64 lights;
    u64 clusters;
    u32 lightCount;
    u32 clusterStride;
    f32 clusterScale;
    f32 clusterBias;
    uvec3 clusterGrid;
    f32 clusterFar;
};
static_assert(sizeof(FrameData) == 928); // 11 matrices + 14 rows of 16 bytes

struct DrawInstance {
    mat4 model;
    mat4 prevModel;
};
static_assert(sizeof(DrawInstance) == 128);

struct DrawPush {
    u64 frame;
    u64 vertices;
    u64 materials;
    u64 instances;
    u32 materialIndex;
    u32 instanceIndex;
    u32 cascade;
    u32 pad;
};
static_assert(sizeof(DrawPush) == 48);

struct SkyPush {
    u64 frame;
};

struct TonemapPush {
    u32 hdrTexture;
    u32 sampler;
    u32 tonemapper;
    u32 outputSrgb;
    f32 exposure;
    u32 bloomTexture;
    f32 bloomStrength;
    u32 exposureTexture; // ~0u: manual exposure
};
static_assert(sizeof(TonemapPush) == 32);

struct IblPush {
    u32 source;
    u32 target;
    u32 sampler;
    u32 size;
    f32 roughness;
    f32 sourceSize;
    f32 pad0;
    f32 pad1;
    vec3 sunDirection;
    f32 pad2;
};
static_assert(sizeof(IblPush) == 48);

struct CullPush {
    u64 frame;
};

struct SsaoPush {
    u64 frame;
    u32 source;
    u32 source2;
    u32 target;
    f32 radius;
    f32 intensity;
    f32 pad0;
    uvec2 size;
};
static_assert(sizeof(SsaoPush) == 40);

struct TaaPush {
    u64 frame;
    u32 current;
    u32 velocity;
    u32 viewDepth;
    u32 history;
    u32 target;
    u32 sampler;
    u32 reset;
    f32 pad;
    uvec2 size;
};
static_assert(sizeof(TaaPush) == 48);

struct BloomPush {
    u32 source;
    u32 sampler;
    u32 target;
    u32 karis;
    vec2 sourceTexel;
    f32 sourceLod;
    f32 radius;
    uvec2 size;
};
static_assert(sizeof(BloomPush) == 40);

struct ExposurePush {
    u32 source;
    u32 sampler;
    u32 target;
    u32 reset;
    f32 minEv;
    f32 maxEv;
    f32 speedUp;
    f32 speedDown;
    f32 deltaTime;
    f32 lowPercent;
    f32 highPercent;
    f32 pad;
};
static_assert(sizeof(ExposurePush) == 48);

} // namespace ember::render::gpu
