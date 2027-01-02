// The ray traced debug view (DebugView::RayTraced): one primary ray per pixel against the ray
// tracing scene, shaded with the sun (and a ray traced shadow), DDGI (or the irradiance map) and emission.
// Shows exactly what GI rays see: the models' proxies, without blended surfaces or skinned meshes.
// The DDGI probes view (DEBUG_VIEW_DDGI_PROBES) adds every probe as a small sphere at its relocated
// position, showing its irradiance map in each direction; inactive probes (inside geometry) are red,
// relocated ones blue.

#include "core/Ddgi.slang"
#include "core/RayTracing.slang"
#include "core/Sky.slang"

struct RayTracedPush {
    FrameData* frame;
    uint target; // storage: HDR color
    uint pad;
    uint2 size;
};
[[vk::push_constant]] RayTracedPush pc;

static const uint DEBUG_VIEW_DDGI_PROBES = 17;

// The nearest probe sphere along the ray before tMax (brute force: it's a debug view).
bool probeHit(FrameData frame, float3 origin, float3 direction, inout float tMax, out uint probe, out float3 normal)
{
    float radius = 0.08 * min(frame.ddgiSpacing.x, min(frame.ddgiSpacing.y, frame.ddgiSpacing.z));
    uint count = frame.ddgiCounts.x * frame.ddgiCounts.y * frame.ddgiCounts.z;
    bool found = false;
    probe = 0;
    normal = 0.0;
    for (uint i = 0; i < count; ++i) {
        float3 center = ddgiProbePosition(frame, ddgiProbeCoord(frame, i));
        float3 oc = origin - center;
        float b = dot(oc, direction);
        float c = dot(oc, oc) - radius * radius;
        float h = b * b - c;
        if (h < 0.0) {
            continue;
        }
        float t = -b - sqrt(h);
        if (t > 0.0 && t < tMax) {
            tMax = t;
            probe = i;
            normal = normalize(oc + direction * t);
            found = true;
        }
    }
    return found;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRayTraced(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    float2 ndc = (float2(id.xy) + 0.5) / float2(pc.size) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float4 nearPoint = mul(frame.invViewProj, float4(ndc, 1.0, 1.0));
    float3 direction = normalize(nearPoint.xyz / nearPoint.w - frame.cameraPosition);

    float3 color;
    RtHit hit = rtTraceClosest(frame, frame.cameraPosition, direction, frame.nearPlane, 1e30);
    if (hit.t < 0.0) {
        color = backgroundColor(frame, ndc);
    } else {
        RtSurface s = rtSurface(frame, hit, direction);
        float3 albedo = rtBaseColor(frame, s);
        float3 L = normalize(frame.sunDirection);
        float NdotL = saturate(dot(s.normal, L));
        float3 origin = s.position + s.normal * (0.01 + 0.001 * hit.t);
        float shadow = NdotL > 0.0 && !rtOccluded(frame, origin, L, 0.0, 1e30) ? 1.0 : 0.0;
        float3 ambient = ddgiEnabled(frame) ? ddgiIrradiance(frame, s.position, s.normal, -direction)
                                            : sampleCube(frame.irradianceMap, frame.clampSampler, s.normal, 0).rgb * frame.iblIntensity;
        color = albedo / PI * (frame.sunColor * frame.sunIntensity * NdotL * shadow) + albedo * ambient + rtEmissive(frame, s);
    }
    if (frame.debugView == DEBUG_VIEW_DDGI_PROBES && ddgiEnabled(frame)) {
        float tMax = hit.t < 0.0 ? 1e30 : hit.t;
        uint probe;
        float3 normal;
        if (probeHit(frame, frame.cameraPosition, direction, tMax, probe, normal)) {
            Texture2D<float4> atlas = gTextures[NonUniformResourceIndex(frame.ddgiIrradiance)];
            uint2 atlasSize;
            atlas.GetDimensions(atlasSize.x, atlasSize.y);
            float4 irradiance =
                atlas.SampleLevel(gSamplers[frame.clampSampler], ddgiAtlasUv(frame, probe, normal, DDGI_IRRADIANCE_TEXELS, atlasSize), 0);
            float shade = 0.3 + 0.7 * saturate(normal.y * 0.5 + 0.5);
            bool moved = length(frame.ddgiProbeOffsets[probe].xyz) > 1e-3;
            color = irradiance.a < 0.5 ? float3(1.0, 0.05, 0.05) * shade // inactive
                    : moved           ? lerp(irradiance.rgb, float3(0.1, 0.3, 1.0) * luminance(irradiance.rgb) * 3.0, 0.7)
                                      : irradiance.rgb;
        }
    }
    gStorage[pc.target][id.xy] = float4(color, 1.0);
}
