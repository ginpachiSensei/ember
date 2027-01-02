#pragma once

// The global bindless table (descriptor set 0). Must match engine/rhi/src/vulkan/VulkanCommon.h.
// Several typed views share each binding: a texture index is valid for whichever view
// matches how the texture was created (2D or cube).

[[vk::binding(0, 0)]] Texture2D<float4> gTextures[];
[[vk::binding(0, 0)]] Texture2D<float> gTexturesFloat[]; // depth textures, for SampleCmp
[[vk::binding(0, 0)]] Texture2D<uint> gTexturesUint[];   // integer textures (the visibility buffer), for Load
[[vk::binding(0, 0)]] TextureCube<float4> gCubes[];

[[vk::binding(1, 0)]] SamplerState gSamplers[];
[[vk::binding(1, 0)]] SamplerComparisonState gCompareSamplers[];

// Storage images: one index per mip. Cubes are written as 2D arrays with one layer per face.
[[vk::binding(2, 0)]] RWTexture2D<float4> gStorage[];
[[vk::binding(2, 0)]] RWTexture2DArray<float4> gStorageArray[];

// Top-level acceleration structures (only on GPUs with ray queries; Device::bindlessIndex).
[[vk::binding(3, 0)]] RaytracingAccelerationStructure gScenes[];

float4 sampleTexture(uint texture, uint sampler, float2 uv)
{
    return gTextures[NonUniformResourceIndex(texture)].Sample(gSamplers[NonUniformResourceIndex(sampler)], uv);
}

float4 sampleTextureLevel(uint texture, uint sampler, float2 uv, float lod)
{
    return gTextures[NonUniformResourceIndex(texture)].SampleLevel(gSamplers[NonUniformResourceIndex(sampler)], uv, lod);
}

// With explicit screen-space derivatives of uv (one pixel right, one pixel down): what picks the
// mip level and the anisotropy. Compute shaders have no implicit derivatives, so they pass their own.
float4 sampleTextureGrad(uint texture, uint sampler, float2 uv, float2 dx, float2 dy)
{
    return gTextures[NonUniformResourceIndex(texture)].SampleGrad(gSamplers[NonUniformResourceIndex(sampler)], uv, dx, dy);
}

float4 sampleCube(uint texture, uint sampler, float3 dir, float lod)
{
    return gCubes[NonUniformResourceIndex(texture)].SampleLevel(gSamplers[NonUniformResourceIndex(sampler)], dir, lod);
}
