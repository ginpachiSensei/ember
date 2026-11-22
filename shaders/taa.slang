// Temporal anti-aliasing. The camera is jittered by a sub-pixel offset every frame, so over several
// frames each pixel sees different points inside it. TAA blends the current frame into a running
// history, reprojected with motion vectors, and clamps the history to the colors around the pixel
// this frame so stale colors (disocclusion, moving objects) don't ghost.
//
// References: Karis, "High Quality Temporal Supersampling" (SIGGRAPH 2014);
// Salvi, "An Excursion in Temporal Supersampling" (GDC 2016) for variance clipping.

#include "core/Common.slang"

struct TaaPush {
    FrameData* frame;
    uint current;   // this frame's HDR color (sampled)
    uint velocity;  // motion vectors (sampled)
    uint viewDepth; // linear depth (sampled)
    uint history;   // last frame's output (sampled)
    uint target;    // storage index: this frame's output, next frame's history
    uint sampler;   // linear clamp
    uint reset;     // 1: no valid history (first frame, resize)
    float pad;
    uint2 size;
};
[[vk::push_constant]] TaaPush pc;

float3 loadColor(int2 p)
{
    p = clamp(p, int2(0), int2(pc.size) - 1);
    return gTextures[NonUniformResourceIndex(pc.current)].Load(int3(p, 0)).rgb;
}

// Blending in a tonemapped space keeps a few very bright pixels from dominating (less flicker).
float3 tonemapWeight(float3 c)
{
    return c / (1.0 + luminance(c));
}

float3 inverseTonemapWeight(float3 c)
{
    return c / max(1.0 - luminance(c), 1e-4);
}

float3 rgbToYCoCg(float3 c)
{
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 yCoCgToRgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// 5-tap Catmull-Rom history fetch: sharper than bilinear, so the image doesn't blur over time.
// Jimenez's optimized version (bilinear taps combine 4 texels each, corners dropped).
float3 sampleHistory(float2 uv)
{
    Texture2D<float4> tex = gTextures[NonUniformResourceIndex(pc.history)];
    SamplerState s = gSamplers[NonUniformResourceIndex(pc.sampler)];
    float2 size = float2(pc.size);
    float2 position = uv * size;
    float2 center = floor(position - 0.5) + 0.5;
    float2 f = position - center;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 tc0 = (center - 1.0) / size;
    float2 tc3 = (center + 2.0) / size;
    float2 tc12 = (center + w2 / w12) / size;
    float3 c = tex.SampleLevel(s, float2(tc12.x, tc0.y), 0).rgb * (w12.x * w0.y) +
               tex.SampleLevel(s, float2(tc0.x, tc12.y), 0).rgb * (w0.x * w12.y) +
               tex.SampleLevel(s, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y) +
               tex.SampleLevel(s, float2(tc3.x, tc12.y), 0).rgb * (w3.x * w12.y) +
               tex.SampleLevel(s, float2(tc12.x, tc3.y), 0).rgb * (w12.x * w3.y);
    float weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(c / weight, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTaa(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    int2 p = int2(id.xy);
    float2 uv = (float2(p) + 0.5) / float2(pc.size);

    // Neighborhood statistics (in tonemapped YCoCg) and the closest depth around the pixel:
    // using the nearest surface's motion keeps object edges from trailing the background.
    float3 m1 = 0.0;
    float3 m2 = 0.0;
    float closestZ = 1e30;
    int2 closest = p;
    float3 current = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int2 q = p + int2(x, y);
            float3 c = rgbToYCoCg(tonemapWeight(loadColor(q)));
            if (x == 0 && y == 0) {
                current = c;
            }
            m1 += c;
            m2 += c * c;
            int2 qc = clamp(q, int2(0), int2(pc.size) - 1);
            float z = gTextures[NonUniformResourceIndex(pc.viewDepth)].Load(int3(qc, 0)).r;
            if (z < closestZ) {
                closestZ = z;
                closest = qc;
            }
        }
    }
    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));

    float2 velocity;
    if (closestZ > 1e8) {
        // Sky: no motion vector was written. Reproject the direction from the camera motion.
        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        float4 world = mul(frame.invViewProjNoJitter, float4(ndc, 1e-7, 1.0));
        float4 prev = mul(frame.prevViewProjNoJitter, world);
        float2 prevNdc = prev.xy / prev.w;
        velocity = (ndc - prevNdc) * float2(0.5, -0.5);
    } else {
        velocity = gTextures[NonUniformResourceIndex(pc.velocity)].Load(int3(closest, 0)).rg;
    }
    float2 prevUv = uv - velocity;

    float3 result;
    if (pc.reset != 0 || any(prevUv < 0.0) || any(prevUv > 1.0)) {
        result = yCoCgToRgb(current); // no history for this pixel
    } else {
        float3 history = rgbToYCoCg(tonemapWeight(sampleHistory(prevUv)));
        // Variance clipping: pull the history towards the mean until it's inside the
        // mean +- sigma box of this frame's neighborhood.
        float3 boxMin = mean - sigma * 1.25;
        float3 boxMax = mean + sigma * 1.25;
        float3 center = (boxMin + boxMax) * 0.5;
        float3 extent = max((boxMax - boxMin) * 0.5, 1e-5);
        float3 offset = history - center;
        float3 units = abs(offset / extent);
        float maxUnit = max(units.x, max(units.y, units.z));
        if (maxUnit > 1.0) {
            history = center + offset / maxUnit;
        }
        // Moving pixels lean on the current frame more (their history is less reliable).
        float speed = length(velocity * float2(pc.size));
        float alpha = lerp(0.08, 0.2, saturate(speed / 8.0));
        result = yCoCgToRgb(lerp(history, current, alpha));
    }
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(inverseTonemapWeight(max(result, 0.0)), 1.0);
}
