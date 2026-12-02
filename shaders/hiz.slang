// Hierarchical-Z pyramid for occlusion culling: each texel holds the *farthest* depth of the area it
// covers (reverse-Z: the minimum), so "behind every texel under its rectangle" is one comparison.
//
// Mip 0 is a power of two at most the screen size, each mip half the previous. Every texel takes one
// sample through a min-reduction sampler (hardware returns the min of the 2x2 footprint instead of
// a blend). Kapoulkine's niagara does the same.

#include "core/Common.slang"

struct HizPush {
    uint source;     // depth buffer (mip 0) or the pyramid itself (reading mip sourceLod)
    uint sampler;    // min reduction, clamp
    uint target;     // storage index of the mip being written
    float sourceLod;
    uint2 size;      // target mip size
};

[[vk::push_constant]] HizPush pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csReduce(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    Texture2D<float> source = gTexturesFloat[NonUniformResourceIndex(pc.source)];
    float depth = source.SampleLevel(gSamplers[NonUniformResourceIndex(pc.sampler)], uv, pc.sourceLod);
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(depth, 0.0, 0.0, 0.0);
}
