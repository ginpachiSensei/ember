// Physically based bloom: a mip chain of the HDR image, blurred on the way down and summed on the
// way back up, so bright areas spread light over a wide, natural-looking falloff.
// Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare" (SIGGRAPH 2014).

#include "core/Common.slang"

struct BloomPush {
    uint source;    // sampled texture to read
    uint sampler;   // linear clamp
    uint target;    // storage index of the mip being written
    uint karis;     // 1 on the first downsample: average by luminance, so single bright pixels don't flicker
    float2 sourceTexel; // 1 / size of the mip being read
    float sourceLod;
    float radius;   // upsample filter radius, in source texels
    uint2 size;     // target mip size
};
[[vk::push_constant]] BloomPush pc;

float3 tap(float2 uv)
{
    return sampleTextureLevel(pc.source, pc.sampler, uv, pc.sourceLod).rgb;
}

float karisWeight(float3 c)
{
    return 1.0 / (1.0 + luminance(c));
}

// 13 taps in 5 overlapping 2x2 boxes, weighted so the result doesn't alias when downsampling.
[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsample(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 t = pc.sourceTexel;
    float3 a = tap(uv + t * float2(-2, -2)), b = tap(uv + t * float2(0, -2)), c = tap(uv + t * float2(2, -2));
    float3 d = tap(uv + t * float2(-1, -1)), e = tap(uv + t * float2(1, -1));
    float3 f = tap(uv + t * float2(-2, 0)), g = tap(uv), h = tap(uv + t * float2(2, 0));
    float3 i = tap(uv + t * float2(-1, 1)), j = tap(uv + t * float2(1, 1));
    float3 k = tap(uv + t * float2(-2, 2)), l = tap(uv + t * float2(0, 2)), m = tap(uv + t * float2(2, 2));

    float3 color;
    if (pc.karis != 0) {
        float3 box0 = (d + e + i + j) * 0.25;
        float3 box1 = (a + b + f + g) * 0.25;
        float3 box2 = (b + c + g + h) * 0.25;
        float3 box3 = (f + g + k + l) * 0.25;
        float3 box4 = (g + h + l + m) * 0.25;
        float w0 = karisWeight(box0) * 0.5, w1 = karisWeight(box1) * 0.125, w2 = karisWeight(box2) * 0.125;
        float w3 = karisWeight(box3) * 0.125, w4 = karisWeight(box4) * 0.125;
        color = (box0 * w0 + box1 * w1 + box2 * w2 + box3 * w3 + box4 * w4) / (w0 + w1 + w2 + w3 + w4);
    } else {
        color = (d + e + i + j) * 0.125 + (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625 + g * 0.125;
    }
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(max(color, 0.0), 1.0);
}

// 3x3 tent filter of the smaller mip, added to this mip's own downsampled content.
[shader("compute")]
[numthreads(8, 8, 1)]
void csUpsample(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 t = pc.sourceTexel * pc.radius;
    float3 sum = tap(uv) * 4.0;
    sum += (tap(uv + float2(-t.x, 0)) + tap(uv + float2(t.x, 0)) + tap(uv + float2(0, -t.y)) + tap(uv + float2(0, t.y))) * 2.0;
    sum += tap(uv + float2(-t.x, -t.y)) + tap(uv + float2(t.x, -t.y)) + tap(uv + float2(-t.x, t.y)) + tap(uv + float2(t.x, t.y));
    float3 own = gStorage[NonUniformResourceIndex(pc.target)][id.xy].rgb;
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(own + sum / 16.0, 1.0);
}
