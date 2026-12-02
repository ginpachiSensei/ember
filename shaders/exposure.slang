// Auto exposure, like a camera's light meter. One workgroup builds a histogram of the scene's
// log-luminance, averages the middle of it (ignoring the darkest and brightest pixels, e.g. the sun),
// and eases the exposure towards the value that maps that average to middle grey.
// Reference: UE's "Auto Exposure Histogram" method; Lagarde & de Rousiers, "Moving Frostbite to PBR" (2014).

#include "core/Common.slang"

struct ExposurePush {
    uint source;   // HDR scene color (sampled)
    uint sampler;  // linear clamp
    uint target;   // storage index of the 1x1 exposure texture (read and written)
    uint reset;    // 1: jump straight to the target exposure
    float minEv;   // limits for the exposure, in stops
    float maxEv;
    float speedUp;   // adaptation speed (stops per second, roughly) towards brighter...
    float speedDown; // ...and darker exposure
    float deltaTime;
    float lowPercent;  // ignore the darkest X of pixels
    float highPercent; // ...and everything brighter than this percentile
    float pad;
};
[[vk::push_constant]] ExposurePush pc;

static const uint BIN_COUNT = 64;
static const float MIN_LOG_LUM = -10.0;
static const float MAX_LOG_LUM = 14.0;
static const uint THREADS = 256;

groupshared uint histogram[BIN_COUNT];

[shader("compute")]
[numthreads(16, 16, 1)]
void csExposure(uint3 local : SV_GroupThreadID, uint flat : SV_GroupIndex)
{
    if (flat < BIN_COUNT) {
        histogram[flat] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // A 128x72 grid of samples over the screen; each thread takes every 16th row and column.
    const uint2 grid = uint2(128, 72);
    for (uint y = local.y; y < grid.y; y += 16) {
        for (uint x = local.x; x < grid.x; x += 16) {
            float2 uv = (float2(x, y) + 0.5) / float2(grid);
            float lum = luminance(sampleTextureLevel(pc.source, pc.sampler, uv, 0).rgb);
            float t = saturate((log2(max(lum, 1e-6)) - MIN_LOG_LUM) / (MAX_LOG_LUM - MIN_LOG_LUM));
            uint bin = min(uint(t * float(BIN_COUNT)), BIN_COUNT - 1);
            InterlockedAdd(histogram[bin], 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (flat != 0) {
        return;
    }

    // Average log-luminance of the samples between the two percentiles.
    float total = float(grid.x * grid.y);
    float low = total * pc.lowPercent;
    float high = total * pc.highPercent;
    float seen = 0.0;
    float sum = 0.0;
    float weight = 0.0;
    for (uint i = 0; i < BIN_COUNT; ++i) {
        float count = float(histogram[i]);
        // The part of this bin that falls between low and high.
        float inside = max(0.0, min(seen + count, high) - max(seen, low));
        float logLum = MIN_LOG_LUM + (float(i) + 0.5) / float(BIN_COUNT) * (MAX_LOG_LUM - MIN_LOG_LUM);
        sum += logLum * inside;
        weight += inside;
        seen += count;
    }
    float averageLogLum = weight > 0.0 ? sum / weight : 0.0;

    // Exposure that maps the average to middle grey (0.18), within the allowed range.
    float targetEv = clamp(log2(0.18) - averageLogLum, pc.minEv, pc.maxEv);
    float previous = gStorage[NonUniformResourceIndex(pc.target)][uint2(0, 0)].r;
    float ev = targetEv;
    if (pc.reset == 0 && previous > 0.0) {
        float previousEv = log2(previous);
        float speed = targetEv > previousEv ? pc.speedUp : pc.speedDown;
        ev = lerp(previousEv, targetEv, 1.0 - exp(-pc.deltaTime * speed));
    }
    gStorage[NonUniformResourceIndex(pc.target)][uint2(0, 0)] = float4(exp2(ev), ev, averageLogLum, 1.0);
}
