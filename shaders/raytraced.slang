// The ray traced debug view (DebugView::RayTraced): one primary ray per pixel against the ray
// tracing scene, shaded with the sun (and a ray traced shadow), DDGI (or the irradiance map) and emission.
// Shows exactly what GI rays see: the models' proxies, without blended surfaces or skinned meshes.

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
    gStorage[pc.target][id.xy] = float4(color, 1.0);
}
