// Screen-space global illumination: diffuse light bounced off what the camera sees.
//
//   csTrace     half resolution, one ray per pixel: a cosine-weighted direction around the depth
//               buffer's normal, marched through the view depth. A hit takes last frame's lit color
//               there (the TAA history, reprojected), a miss the environment in that direction.
//   csTemporal  blends that into last frame's GI where the reprojected depth agrees (camera
//               reprojection; a disocclusion starts over)
//   csBlur      depth-aware 5x5 blur
//
// The output is irradiance (rgb, in the same units as the irradiance map times iblIntensity) and the
// sample's view depth (a), which the shading upsamples with depth weights (screenGi in
// core/Shading.slang) and uses for the diffuse ambient term instead of the irradiance map and SSAO.
// Lit color from last frame includes last frame's GI, so light keeps bouncing, one bounce a frame.
// What the screen doesn't show (behind the camera, off the edges, behind the first layer of depth)
// can't be hit: rays that leave the screen count as misses.
//
// References: Ritschel et al., "Approximating Dynamic Global Illumination in Image Space" (I3D 2009);
// McGuire & Mara, "Efficient GPU Screen-Space Ray Tracing" (JCGT 2014); Wright, "Radiance Caching
// for Real-Time Global Illumination" (UE5's screen traces, SIGGRAPH 2021).

#include "core/Common.slang"
#include "core/Ddgi.slang"

struct SsgiPush {
    FrameData* frame;
    uint viewDepth; // sampled: full-resolution linear view depth
    uint depth;     // sampled: the depth buffer (to unproject)
    uint history;   // sampled: trace: last frame's lit color; temporal: last frame's GI
    uint source;    // sampled: this pass's input
    uint target;    // storage
    uint sampler;   // linear, clamp to edge
    float radius;   // longest ray, meters
    float thickness; // how far behind the depth buffer a ray still hits, meters (grows with distance)
    uint flags;     // SSGI_*
    uint pad;
    uint2 size;     // half resolution
    uint2 fullSize;
};
[[vk::push_constant]] SsgiPush pc;

static const uint SSGI_HISTORY = 1; // `history` holds valid data
static const float SSGI_SKY_Z = 60000.0; // view depth stored for sky pixels (fits in a half float)
static const uint SSGI_STEPS = 16;

float loadViewZ(int2 p)
{
    return gTextures[NonUniformResourceIndex(pc.viewDepth)].Load(int3(clamp(p, int2(0), int2(pc.fullSize) - 1), 0)).r;
}

// The full-resolution pixel a half-resolution texel samples this frame: one of its four, in turn.
int2 samplePixel(FrameData frame, uint2 id)
{
    uint k = frame.frameIndex & 3;
    return min(int2(id) * 2 + int2(k & 1, k >> 1), int2(pc.fullSize) - 1);
}

// View-space position of pixel p at view depth z (the camera looks down -Z).
float3 viewPosition(FrameData frame, float2 p, float z)
{
    float2 uv = (p + 0.5) / float2(pc.fullSize);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return float3(ndc.x * z / frame.proj[0][0], ndc.y * z / frame.proj[1][1], -z);
}

// World position of pixel p from the depth buffer (rendered with this frame's jitter).
float3 worldPosition(FrameData frame, int2 p)
{
    float depth = gTexturesFloat[NonUniformResourceIndex(pc.depth)].Load(int3(p, 0));
    float2 uv = (float2(p) + 0.5) / float2(pc.fullSize);
    float4 world = mul(frame.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0));
    return world.xyz / world.w;
}

// Where a world position was on screen last frame (uv), and its view depth then (z).
float3 reproject(FrameData frame, float3 world)
{
    float4 clip = mul(frame.prevViewProjNoJitter, float4(world, 1.0));
    return float3(clip.xy / clip.w * float2(0.5, -0.5) + 0.5, clip.w);
}

bool onScreen(float2 uv)
{
    return all(uv >= 0.0) && all(uv <= 1.0);
}

// Two uniform random numbers per pixel and frame (PCG hash).
float2 random2(uint2 p, uint frame)
{
    uint h = p.x * 1973u + p.y * 9277u + frame * 26699u;
    h = h * 747796405u + 2891336453u;
    uint a = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    a = (a >> 22u) ^ a;
    uint b = a * 747796405u + 2891336453u;
    b = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
    b = (b >> 22u) ^ b;
    return float2(a >> 8, b >> 8) / 16777216.0;
}

// A direction around N, with density cos(theta) / pi.
float3 cosineDirection(float3 N, float2 u)
{
    float r = sqrt(u.x);
    float phi = 2.0 * PI * u.y;
    float3 tangent = normalize(abs(N.y) < 0.99 ? cross(N, float3(0, 1, 0)) : cross(N, float3(1, 0, 0)));
    float3 bitangent = cross(N, tangent);
    return normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) + N * sqrt(max(0.0, 1.0 - u.x)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTrace(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    RWTexture2D<float4> target = gStorage[NonUniformResourceIndex(pc.target)];
    int2 p = samplePixel(frame, id.xy);
    float z = loadViewZ(p);
    if (z > 1e8) {
        target[id.xy] = float4(0.0, 0.0, 0.0, SSGI_SKY_Z);
        return;
    }
    float3 P = viewPosition(frame, float2(p), z);

    // Normal from depth, as SSAO does: on each axis the neighbor closer in depth.
    float3 left = viewPosition(frame, float2(p + int2(-1, 0)), loadViewZ(p + int2(-1, 0)));
    float3 right = viewPosition(frame, float2(p + int2(1, 0)), loadViewZ(p + int2(1, 0)));
    float3 up = viewPosition(frame, float2(p + int2(0, -1)), loadViewZ(p + int2(0, -1)));
    float3 down = viewPosition(frame, float2(p + int2(0, 1)), loadViewZ(p + int2(0, 1)));
    float3 dx = abs(right.z - P.z) < abs(P.z - left.z) ? right - P : P - left;
    float3 dy = abs(down.z - P.z) < abs(P.z - up.z) ? down - P : P - up;
    float3 N = normalize(cross(dy, dx));
    if (dot(N, -P) < 0.0) {
        N = -N;
    }
    float3x3 view3 = (float3x3)frame.view;
    float3 worldN = mul(transpose(view3), N);

    float2 u = random2(uint2(p), frame.frameIndex);
    float3 worldDir = cosineDirection(worldN, u);
    float3 dir = mul(view3, worldDir);

    // March: steps closer together near the start (contact detail), jittered per pixel.
    float jitter = interleavedGradientNoise(float2(p), frame.frameIndex);
    float3 origin = P + N * (0.01 + 0.002 * z);
    bool hit = false;
    int2 hitPixel = int2(0);
    for (uint i = 0; i < SSGI_STEPS; ++i) {
        float s = (float(i) + jitter) / float(SSGI_STEPS);
        float3 Q = origin + dir * (pc.radius * s * s + 0.02);
        float rayZ = -Q.z;
        if (rayZ < frame.nearPlane) {
            break; // towards the camera, past the near plane
        }
        float2 uv = float2(Q.x * frame.proj[0][0], Q.y * frame.proj[1][1]) / rayZ * float2(0.5, -0.5) + 0.5;
        if (!onScreen(uv)) {
            break;
        }
        int2 q = int2(uv * float2(pc.fullSize));
        float behind = rayZ - loadViewZ(q);
        if (behind > 0.0 && behind < pc.thickness * (1.0 + 0.05 * rayZ)) {
            hit = any(q != p);
            hitPixel = q;
            break;
        }
    }

    float3 radiance;
    bool fromScreen = false;
    if (hit) {
        float3 prev = reproject(frame, worldPosition(frame, hitPixel));
        if (onScreen(prev.xy)) {
            fromScreen = true;
            radiance = (pc.flags & SSGI_HISTORY) != 0
                           ? gTextures[NonUniformResourceIndex(pc.history)].SampleLevel(gSamplers[pc.sampler], prev.xy, 0).rgb
                           : float3(0.0);
        }
    }
    if (!fromScreen && ddgiEnabled(frame)) {
        // What the screen can't show, the probes know: their irradiance here stands in for the
        // missed ray (all rays missing gives exactly DDGI; all hitting, pure screen-space GI).
        float3 worldP = worldPosition(frame, p);
        radiance = ddgiIrradiance(frame, worldP, worldN, normalize(frame.cameraPosition - worldP));
    } else if (!fromScreen) {
        // The environment, blurred a little (a cosine lobe's worth of it would be the irradiance map).
        float lod = 0.6 * float(frame.prefilteredMipCount - 1);
        radiance = sampleCube(frame.prefilteredMap, frame.clampSampler, worldDir, lod).rgb * frame.iblIntensity;
    }
    // Fireflies: a ray that finds a tiny bright spot (the sun's highlight) would ring through the
    // temporal filter for many frames.
    float lum = luminance(radiance);
    radiance *= lum > 16.0 ? 16.0 / lum : 1.0;
    target[id.xy] = float4(radiance, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTemporal(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    RWTexture2D<float4> target = gStorage[NonUniformResourceIndex(pc.target)];
    float4 current = gTextures[NonUniformResourceIndex(pc.source)].Load(int3(id.xy, 0));
    if (current.a >= SSGI_SKY_Z) {
        target[id.xy] = current;
        return;
    }
    float alpha = 1.0;
    float3 history = 0.0;
    if ((pc.flags & SSGI_HISTORY) != 0) {
        float3 prev = reproject(frame, worldPosition(frame, samplePixel(frame, id.xy)));
        if (onScreen(prev.xy)) {
            float4 h = gTextures[NonUniformResourceIndex(pc.history)].SampleLevel(gSamplers[pc.sampler], prev.xy, 0);
            // The same surface last frame? (Its depth then, as seen from last frame's camera.)
            if (abs(h.a - prev.z) < 0.05 * prev.z + 0.05) {
                history = h.rgb;
                alpha = 0.08;
            }
        }
    }
    target[id.xy] = float4(lerp(history, current.rgb, alpha), current.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBlur(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    Texture2D<float4> source = gTextures[NonUniformResourceIndex(pc.source)];
    float4 center = source.Load(int3(id.xy, 0));
    if (center.a >= SSGI_SKY_Z) {
        gStorage[NonUniformResourceIndex(pc.target)][id.xy] = center;
        return;
    }
    float3 sum = 0.0;
    float weight = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 q = clamp(int2(id.xy) + int2(x, y), int2(0), int2(pc.size) - 1);
            float4 s = source.Load(int3(q, 0));
            float w = exp(-abs(s.a - center.a) / (0.03 * center.a + 1e-3)) * exp(-0.18 * float(x * x + y * y));
            sum += s.rgb * w;
            weight += w;
        }
    }
    gStorage[NonUniformResourceIndex(pc.target)][id.xy] = float4(sum / max(weight, 1e-4), center.a);
}
