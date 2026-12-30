// Task shader for the mesh shading path: culls meshlets, launches mesh workgroups for the survivors.
//
// A culling pass (cull.slang) has already turned each visible Draw into task items of up to 32
// meshlets each. One task workgroup = one item: each of its 32 threads tests one meshlet
// (with DRAW_LOD: is it in the camera's cut through the LOD DAG; then frustum, normal cone, Hi-Z
// occlusion) and the survivors go to the mesh shaders (meshlet.slang,
// meshlet_depth.slang, meshlet_vis.slang), one mesh workgroup per meshlet. For the visibility pass
// the survivors are also appended to the visible cluster list, which the visibility buffer's
// pixels point into. One entry point per file: see core/Meshlet.slang.

#include "core/Meshlet.slang"

groupshared Payload sPayload;
groupshared uint sCount;
groupshared uint sBase;
groupshared uint sFrustumCulled;
groupshared uint sBackfacing;
groupshared uint sOccluded;
groupshared uint sTriangles;
groupshared uint sSwCount;            // meshlets for the software rasterizer
groupshared uint sSwMeshlets[TASK_GROUP_SIZE];
groupshared uint sSwTriangles;
groupshared uint sSwBase;             // where they go in the software raster list

// Software raster (DRAW_SW_RASTER, visibility passes): is this visible meshlet's triangles' size on
// screen under the threshold? The estimate is the bounding sphere's projected diameter (seen from
// its nearest point) over sqrt(triangles). Spheres touching the near plane stay in hardware, which
// clips; so do alpha-masked bins (per-pixel texture tests) and skinned draws (bind-pose bounds).
bool wantsSoftware(Draw draw, Meshlet m, bool skinned)
{
    if ((pc.flags & DRAW_SW_RASTER) == 0 || skinned || draw.bin == BIN_MASKED) {
        return false;
    }
    CullView camera = pc.views[0];
    float3 center = mul(draw.model, float4(m.center, 1.0)).xyz;
    float radius = m.radius * draw.maxScale;
    float nearest = -mul(camera.view, float4(center, 1.0)).z - radius;
    if (nearest <= camera.nearPlane * 2.0) {
        return false;
    }
    float diameter = 2.0 * radius * camera.pixelScale / nearest;
    return diameter < camera.swRasterPixels * sqrt(float(max(m.triangleCount, 1u)));
}

[shader("amplification")]
[numthreads(TASK_GROUP_SIZE, 1, 1)]
void tsMain(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex)
{
    TaskItem item = pc.items[groupId.x];
    Draw draw = pc.draws[item.drawIndex];
    if (lane == 0) {
        sCount = 0;
        sFrustumCulled = 0;
        sBackfacing = 0;
        sOccluded = 0;
        sTriangles = 0;
        sSwCount = 0;
        sSwTriangles = 0;
        sPayload.drawIndex = item.drawIndex;
    }
    GroupMemoryBarrierWithGroupSync();

    uint index = item.firstMeshlet + lane;
    bool skinned = (draw.flags & DRAW_FLAG_SKINNED) != 0;
    bool streamed = (draw.flags & DRAW_FLAG_STREAMED) != 0;
    bool lod = (pc.flags & DRAW_LOD) != 0 && !skinned; // a skinned draw's DAG is bind pose: level 0 only
    if (index < (lod ? draw.lodMeshletCount : draw.meshletCount)) {
        Meshlet m = draw.meshlets[index]; // bounds only: no need for loadMeshlet
        // The LOD cut is always the camera's (view 0), shadow passes included: shadows are cast by
        // the same geometry the camera sees. Streamed draws also need the groups resident.
        MeshletLod mlod = draw.meshletLods[index];
        bool wantsFiner = false;
        bool visible = streamed ? streamedInCut(pc.views[0], draw, mlod, lod, wantsFiner)
                                : !lod || lodInCut(pc.views[0], draw, mlod);
        if (visible && (pc.flags & DRAW_MESHLET_CULLING) != 0 && !skinned) {
            CullView view = pc.views[pc.view];
            float3 center = mul(draw.model, float4(m.center, 1.0)).xyz;
            float radius = m.radius * draw.maxScale;
            if (!sphereInFrustum(view, float4(center, radius))) {
                visible = false;
                InterlockedAdd(sFrustumCulled, 1);
            }
            // Normal cone: every triangle faces away from the eye. Only for back-face-culled draws.
            if (visible && (view.flags & CULL_VIEW_CONE) != 0 && draw.bin == BIN_OPAQUE) {
                float3 axis = normalize(mul((float3x3)draw.model, m.coneAxis));
                float3 toCenter = center - view.eye;
                if (dot(toCenter, axis) >= m.coneCutoff * length(toCenter) + radius) {
                    visible = false;
                    InterlockedAdd(sBackfacing, 1);
                }
            }
            if (visible && (pc.flags & DRAW_OCCLUSION) != 0 && sphereOccluded(view, center, radius)) {
                visible = false;
                InterlockedAdd(sOccluded, 1);
            }
        }
        // Streaming: the camera passes report what the visible part of the cut uses, and the finer
        // groups it lacks. Culled meshlets report nothing: their groups may be evicted.
        if (visible && streamed && (pc.flags & DRAW_STREAM_REQUESTS) != 0) {
            streamRequest(pc.frame, draw.firstGroup + mlod.group);
            if (wantsFiner) {
                streamRequest(pc.frame, draw.firstGroup + mlod.selfGroup);
            }
        }
        if (visible) {
            uint slot;
            if (wantsSoftware(draw, m, skinned)) {
                InterlockedAdd(sSwCount, 1, slot);
                sSwMeshlets[slot] = index;
                InterlockedAdd(sSwTriangles, m.triangleCount);
            } else {
                InterlockedAdd(sCount, 1, slot);
                sPayload.meshlets[slot] = index;
            }
            InterlockedAdd(sTriangles, m.triangleCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool appendClusters = (pc.flags & DRAW_VISIBILITY) != 0;
    if (lane == 0) {
        if ((pc.flags & DRAW_STATS) != 0) {
            InterlockedAdd(pc.stats->meshletsDrawn, sCount + sSwCount);
            InterlockedAdd(pc.stats->meshletsFrustumCulled, sFrustumCulled);
            InterlockedAdd(pc.stats->meshletsBackfacing, sBackfacing);
            InterlockedAdd(pc.stats->meshletsOccluded, sOccluded);
            InterlockedAdd(pc.stats->triangles, sTriangles);
            InterlockedAdd(pc.stats->swMeshlets, sSwCount);
            InterlockedAdd(pc.stats->swTriangles, sSwTriangles);
        }
        sBase = 0;
        if (appendClusters) {
            // One atomic per workgroup reserves a slot for each surviving meshlet: the hardware ones,
            // then the software ones. The capacity is sized for every meshlet in the scene, so this
            // only drops meshlets past the 25-bit limit.
            uint capacity = pc.clusters[1];
            InterlockedAdd(pc.clusters[0], sCount + sSwCount, sBase);
            uint room = capacity - min(sBase, capacity);
            sCount = min(sCount, room);
            sSwCount = min(sSwCount, room - sCount);
            if (sSwCount > 0) {
                InterlockedAdd(pc.swList[0], sSwCount, sSwBase);
                // The raster's dispatch: a workgroup per meshlet, up to a limit (then they loop).
                InterlockedMax(pc.swArgs[0], min(sSwBase + sSwCount, SW_RASTER_MAX_GROUPS));
            }
        } else {
            sSwCount = 0;
        }
        sPayload.clusterBase = sBase;
    }
    GroupMemoryBarrierWithGroupSync();

    if (appendClusters && lane < sCount) {
        VisibleCluster cluster;
        cluster.drawIndex = item.drawIndex;
        cluster.meshletIndex = sPayload.meshlets[lane];
        clusterEntries(pc.clusters)[sBase + lane] = cluster;
    }
    if (lane < sSwCount) {
        uint slot = sBase + sCount + lane;
        VisibleCluster cluster;
        cluster.drawIndex = item.drawIndex;
        cluster.meshletIndex = sSwMeshlets[lane] | CLUSTER_SOFTWARE;
        clusterEntries(pc.clusters)[slot] = cluster;
        pc.swList[SW_LIST_HEADER + sSwBase + lane] = slot;
    }
    DispatchMesh(sCount, 1, 1, sPayload);
}
