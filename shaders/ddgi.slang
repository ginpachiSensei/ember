// DDGI probe update (core/Ddgi.slang has the layout and the sampling). Each frame updates some
// cascades (DdgiPush::updateCascades): the finest every frame, the others in turn, and any that
// moved. Dispatch rows are the probes of those cascades, in order.
//
//   csTrace             one thread per ray: rayCount rays per probe in a spherical Fibonacci
//                       spiral, randomly rotated each frame. A hit is shaded with the sun (and a
//                       ray traced shadow), emission and last frame's probes (so light bounces
//                       again every frame); a miss sees the environment. Writes radiance and hit
//                       distance (negative: the back of a single-sided surface, i.e. the probe is
//                       inside something).
//   csUpdateIrradiance  one group per probe: each texel of its octahedral map (border included,
//                       as a copy of the interior texel it mirrors) averages the rays around its
//                       direction, cosine weighted, and blends that into its last value (in place:
//                       each thread reads and writes only its own texel).
//   csRelocate          one thread per probe, after the trace: moves the probe (an offset from its
//                       grid position, at most 45% of a cell; finest cascade only) out of geometry it is inside, and
//                       away from surfaces it is too close to; otherwise back towards the grid.
//   csUpdateDepth       the same for the distance moments, with a much sharper lobe.

#include "core/Ddgi.slang"
#include "core/RayTracing.slang"

struct DdgiPush {
    FrameData* frame;
    uint rays;       // trace: storage; update: sampled
    uint irradiance; // trace: sampled irradiance atlas (last values)
    uint depth;      // trace: sampled depth atlas
    uint target;     // update: storage, the atlas being updated in place
    uint rayCount;
    uint probeCount; // rows: updateCount whole cascades
    float hysteresis;
    uint flags;      // DDGI_*
    uint updateCascades; // 8 bits per updated cascade
    uint updateCount;
    float4 rotation[3]; // rows
};
[[vk::push_constant]] DdgiPush pc;

static const uint DDGI_HISTORY = 1; // the atlases hold data (per probe, see probeHistory)
static const float DDGI_BACKFACE_SCALE = 0.2; // back face hits store -distance * this
static const uint DDGI_MAX_RAYS = 256;

// Ray `i` of `n`: points spread evenly over the sphere (spherical Fibonacci), then rotated.
float3 rayDirection(uint i)
{
    const float goldenAngle = 2.39996323;
    float z = 1.0 - (2.0 * float(i) + 1.0) / float(pc.rayCount);
    float r = sqrt(saturate(1.0 - z * z));
    float phi = float(i) * goldenAngle;
    float3 d = float3(r * cos(phi), r * sin(phi), z);
    return float3(dot(pc.rotation[0].xyz, d), dot(pc.rotation[1].xyz, d), dot(pc.rotation[2].xyz, d));
}

// Dispatch row -> global probe index.
uint rowProbe(FrameData frame, uint row)
{
    uint cascade = (pc.updateCascades >> (8 * (row / frame.ddgiProbesPerCascade))) & 0xff;
    return cascade * frame.ddgiProbesPerCascade + row % frame.ddgiProbesPerCascade;
}

// Keeps its old values: the atlas has data and the probe's slot still holds the same world cell.
bool probeHistory(FrameData frame, uint probe)
{
    return (pc.flags & DDGI_HISTORY) != 0 && ddgiProbeHistory(frame, probe);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csTrace(uint3 id : SV_DispatchThreadID)
{
    uint ray = id.x;
    uint row = id.y;
    if (ray >= pc.rayCount || row >= pc.probeCount) {
        return;
    }
    FrameData frame = *pc.frame;
    uint probe = rowProbe(frame, row);
    // A probe that just entered its grid starts at the grid position (relocation runs after this).
    float3 origin = probeHistory(frame, probe) ? ddgiProbePosition(frame, probe)
                                               : float3(ddgiProbeCell(frame, probe)) * ddgiProbeSpacing(frame, probe);
    float3 direction = rayDirection(ray);

    float4 result;
    RtHit hit = rtTraceClosest(frame, origin, direction, 0.0, 1e27);
    if (hit.t < 0.0) {
        // The environment the irradiance map is made from (the sun is lit directly, not in it).
        float3 sky = sampleCube(frame.skyMap, frame.clampSampler, direction, 0).rgb * frame.iblIntensity;
        result = float4(sky, 1e27);
    } else {
        RtSurface s = rtSurface(frame, hit, direction);
        if (s.backFace) {
            result = float4(0.0, 0.0, 0.0, -hit.t * DDGI_BACKFACE_SCALE); // shortened: the probe sees a wall close by
        } else {
            float3 albedo = rtBaseColor(frame, s);
            float3 L = normalize(frame.sunDirection);
            float NdotL = saturate(dot(s.normal, L));
            float3 surface = s.position + s.normal * 0.02;
            float shadow = NdotL > 0.0 && !rtOccluded(frame, surface, L, 0.0, 1e27) ? 1.0 : 0.0;
            float3 radiance = albedo / PI * (frame.sunColor * frame.sunIntensity * NdotL * shadow) + rtEmissive(frame, s);
            if ((pc.flags & DDGI_HISTORY) != 0) {
                // Last frame's probes light the hit: one more bounce each frame.
                radiance += albedo * ddgiIrradianceFrom(frame, pc.irradiance, pc.depth, s.position, s.normal, -direction);
            } else {
                radiance += albedo * sampleCube(frame.irradianceMap, frame.clampSampler, s.normal, 0).rgb * frame.iblIntensity;
            }
            result = float4(radiance, hit.t);
        }
    }
    gStorage[NonUniformResourceIndex(pc.rays)][uint2(ray, row)] = result;
}

// Relocation (RTXGI's rules, Majercik et al. 2021): from this frame's rays, each probe moves
//   - out of geometry it is inside (over a quarter of its rays hit back faces): through the
//     closest back face, a little past it;
//   - away from a surface closer than ddgiMinFrontDistance: towards its farthest hit, if that
//     points away from the closest one;
//   - otherwise back towards its grid position, as far as the clearance allows.
// A move that would take it further than 45% of a cell from the grid (an ellipsoid) is dropped.
// A probe that just entered its grid starts from zero.
[shader("compute")]
[numthreads(64, 1, 1)]
void csRelocate(uint3 id : SV_DispatchThreadID)
{
    uint row = id.x;
    if (row >= pc.probeCount) {
        return;
    }
    FrameData frame = *pc.frame;
    uint probe = rowProbe(frame, row);
    float4* offsets = frame.ddgiProbeOffsets;
    // Only the finest cascade moves. A coarse cell's 45% is more than a wall is thick: a probe
    // inside one would be pushed out the far side (outdoors, say) and leak its light back in along
    // the wall's base. Coarse cascades shade what is far away; their probes inside geometry are
    // simply switched off (classification, in the irradiance update).
    if (ddgiProbeCascade(frame, probe) > 0) {
        offsets[probe] = float4(0.0);
        return;
    }
    float spacing = ddgiProbeSpacing(frame, probe);
    Texture2D<float4> rays = gTextures[NonUniformResourceIndex(pc.rays)];
    float3 offset = probeHistory(frame, probe) ? offsets[probe].xyz : float3(0.0);

    uint backFaces = 0;
    float closestBack = 1e27;
    uint closestBackRay = 0;
    float closestFront = 1e27;
    uint closestFrontRay = 0;
    float farthestFront = 0.0;
    uint farthestFrontRay = 0;
    for (uint i = 0; i < pc.rayCount; ++i) {
        float d = rays.Load(int3(i, row, 0)).a;
        if (d < 0.0) {
            ++backFaces;
            float distance = -d / DDGI_BACKFACE_SCALE;
            if (distance < closestBack) {
                closestBack = distance;
                closestBackRay = i;
            }
        } else {
            if (d < closestFront) {
                closestFront = d;
                closestFrontRay = i;
            }
            if (d > farthestFront) {
                farthestFront = d;
                farthestFrontRay = i;
            }
        }
    }

    float3 moved = offset;
    float minFront = DDGI_MIN_FRONT_DISTANCE * spacing;
    if (backFaces * 4 > pc.rayCount) {
        moved = offset + rayDirection(closestBackRay) * (closestBack + minFront * 0.5);
    } else if (closestFront < minFront) {
        float3 closestDir = rayDirection(closestFrontRay);
        float3 farthestDir = rayDirection(farthestFrontRay);
        if (dot(closestDir, farthestDir) <= 0.0) {
            moved = offset + farthestDir * min(farthestFront, minFront); // a step at a time
        }
    } else if (closestFront > minFront) {
        float back = min(closestFront - minFront, length(offset));
        if (back > 0.0) {
            moved = offset - normalize(offset) * back;
        }
    }
    float3 normalized = moved / spacing;
    if (dot(normalized, normalized) < 0.45 * 0.45) {
        offset = moved;
    }
    offsets[probe] = float4(offset, 0.0);
}

groupshared float4 sDirectionDistance[DDGI_MAX_RAYS];
groupshared float3 sRadiance[DDGI_MAX_RAYS];

// The probe's rays, shared by the group: direction and hit distance together (what both updates
// test first), radiance apart.
void loadRays(uint row, uint thread, uint threads)
{
    Texture2D<float4> rays = gTextures[NonUniformResourceIndex(pc.rays)];
    for (uint i = thread; i < pc.rayCount; i += threads) {
        float4 ray = rays.Load(int3(i, row, 0));
        sDirectionDistance[i] = float4(rayDirection(i), ray.a);
        sRadiance[i] = ray.rgb;
    }
    GroupMemoryBarrierWithGroupSync();
}

// A tile texel (border included) -> the direction of the interior texel it shows. Border texels
// copy the interior texel across the octahedron's fold, so bilinear filtering wraps correctly.
float3 texelDirection(uint2 texel, uint texels)
{
    int2 t = int2(texel);
    int n = int(texels);
    if (t.y == 0) {
        t = int2(n + 1 - t.x, 1);
    } else if (t.y == n + 1) {
        t = int2(n + 1 - t.x, n);
    }
    if (t.x == 0) {
        t = int2(1, n + 1 - t.y);
    } else if (t.x == n + 1) {
        t = int2(n, n + 1 - t.y);
    }
    float2 p = (float2(t - 1) + 0.5) / float(n) * 2.0 - 1.0;
    return octDecode(p);
}

uint2 tileCorner(FrameData frame, uint probe, uint texels)
{
    return uint2(probe % frame.ddgiTilesPerRow, probe / frame.ddgiTilesPerRow) * (texels + 2);
}

[shader("compute")]
[numthreads(10, 10, 1)]
void csUpdateIrradiance(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    FrameData frame = *pc.frame;
    uint probe = rowProbe(frame, group.x);
    loadRays(group.x, index, 100);
    float3 dir = texelDirection(local.xy, DDGI_IRRADIANCE_TEXELS);

    float3 sum = 0.0;
    float weightSum = 0.0;
    uint backFaces = 0;
    for (uint i = 0; i < pc.rayCount; ++i) {
        float4 ray = sDirectionDistance[i];
        backFaces += ray.w < 0.0 ? 1 : 0;
        float weight = dot(dir, ray.xyz);
        if (weight <= 0.0 || ray.w < 0.0) {
            continue; // behind the texel's direction, or a back face (no light)
        }
        sum += sRadiance[i] * weight;
        weightSum += weight;
    }
    float3 irradiance = weightSum > 1e-4 ? sum / weightSum : 0.0;
    // A probe whose rays often hit back faces is inside something: what it sees is the inside of a
    // wall, not the room. The alpha channel marks it, and sampling leaves it out (every texel of the
    // tile counts the same rays, so the whole tile agrees). Decided afresh every frame.
    float active = backFaces * 4 < pc.rayCount ? 1.0 : 0.0;

    uint2 texel = tileCorner(frame, probe, DDGI_IRRADIANCE_TEXELS) + local.xy;
    RWTexture2D<float4> atlas = gStorage[NonUniformResourceIndex(pc.target)];
    if (probeHistory(frame, probe)) {
        irradiance = lerp(irradiance, atlas[texel].rgb, pc.hysteresis);
    }
    atlas[texel] = float4(irradiance, active);
}

[shader("compute")]
[numthreads(18, 18, 1)]
void csUpdateDepth(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    FrameData frame = *pc.frame;
    uint probe = rowProbe(frame, group.x);
    loadRays(group.x, index, 324);
    float maxDistance = DDGI_MAX_DISTANCE * ddgiProbeSpacing(frame, probe);
    float3 dir = texelDirection(local.xy, DDGI_DEPTH_TEXELS);

    float2 sum = 0.0;
    float weightSum = 0.0;
    for (uint i = 0; i < pc.rayCount; ++i) {
        float4 ray = sDirectionDistance[i];
        float cosine = dot(dir, ray.xyz);
        if (cosine < 0.87) {
            continue; // weight < 1e-3: not worth the pow (rays far from this texel's direction)
        }
        float weight = pow(cosine, 50.0);
        float distance = min(abs(ray.w), maxDistance);
        sum += float2(distance, distance * distance) * weight;
        weightSum += weight;
    }
    float2 moments = weightSum > 1e-6 ? sum / weightSum : float2(maxDistance, maxDistance * maxDistance);

    uint2 texel = tileCorner(frame, probe, DDGI_DEPTH_TEXELS) + local.xy;
    RWTexture2D<float4> atlas = gStorage[NonUniformResourceIndex(pc.target)];
    if (probeHistory(frame, probe)) {
        moments = lerp(moments, atlas[texel].rg, pc.hysteresis);
    }
    atlas[texel] = float4(moments, 0.0, 1.0);
}
