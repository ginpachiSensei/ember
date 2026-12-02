// Clustered light culling. The view frustum is cut into a 3D grid of clusters: screen tiles in x/y,
// exponentially spaced slices in depth. Each cluster gets the list of lights that can reach it, so
// a pixel only shades the few lights near it instead of all of them.
// Reference: Olsson et al., "Clustered Deferred and Forward Shading" (HPG 2012).

#include "core/Common.slang"

struct CullPush {
    FrameData* frame;
};
[[vk::push_constant]] CullPush pc;

// One thread per cluster: build its view-space box, then test every light's sphere against it.
[shader("compute")]
[numthreads(64, 1, 1)]
void csCullLights(uint3 id : SV_DispatchThreadID)
{
    FrameData frame = *pc.frame;
    uint3 grid = frame.clusterGrid;
    uint clusterCount = grid.x * grid.y * grid.z;
    uint index = id.x;
    if (index >= clusterCount) {
        return;
    }
    uint3 cell = uint3(index % grid.x, (index / grid.x) % grid.y, index / (grid.x * grid.y));

    // Depth range of the slice (the inverse of the slice formula in mesh.slang).
    float sliceNear = exp((float(cell.z) - frame.clusterBias) / frame.clusterScale);
    float sliceFar = cell.z + 1 == grid.z ? 1e6 : exp((float(cell.z + 1) - frame.clusterBias) / frame.clusterScale);
    if (cell.z == 0) {
        sliceNear = frame.nearPlane;
    }

    // Tile corners in NDC (y up). View-space point at distance z: (ndc.x * z / P00, ndc.y * z / P11, -z).
    float2 uvMin = float2(cell.xy) / float2(grid.xy);
    float2 uvMax = float2(cell.xy + 1) / float2(grid.xy);
    float2 ndcA = float2(uvMin.x * 2.0 - 1.0, 1.0 - uvMin.y * 2.0);
    float2 ndcB = float2(uvMax.x * 2.0 - 1.0, 1.0 - uvMax.y * 2.0);
    float2 scale = float2(1.0 / frame.proj[0][0], 1.0 / frame.proj[1][1]);
    float3 boxMin = 1e30;
    float3 boxMax = -1e30;
    for (uint c = 0; c < 4; ++c) {
        float2 ndc = float2((c & 1) != 0 ? ndcB.x : ndcA.x, (c & 2) != 0 ? ndcB.y : ndcA.y);
        for (uint k = 0; k < 2; ++k) {
            float z = k == 0 ? sliceNear : sliceFar;
            float3 p = float3(ndc * scale * z, -z);
            boxMin = min(boxMin, p);
            boxMax = max(boxMax, p);
        }
    }

    uint* list = frame.clusters + index * frame.clusterStride;
    uint count = 0;
    for (uint i = 0; i < frame.lightCount && count + 1 < frame.clusterStride; ++i) {
        Light light = frame.lights[i];
        float3 center = mul(frame.view, float4(light.position, 1.0)).xyz;
        float3 d = max(boxMin - center, 0.0) + max(center - boxMax, 0.0); // distance to the box, per axis
        if (dot(d, d) <= light.range * light.range) {
            list[1 + count] = i;
            ++count;
        }
    }
    list[0] = count;
}
