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
        sPayload.drawIndex = item.drawIndex;
    }
    GroupMemoryBarrierWithGroupSync();

    uint index = item.firstMeshlet + lane;
    bool skinned = (draw.flags & DRAW_FLAG_SKINNED) != 0;
    bool lod = (pc.flags & DRAW_LOD) != 0 && !skinned; // a skinned draw's DAG is bind pose: level 0 only
    if (index < (lod ? draw.lodMeshletCount : draw.meshletCount)) {
        Meshlet m = draw.meshlets[index];
        // The LOD cut is always the camera's (view 0), shadow passes included: shadows are cast by
        // the same geometry the camera sees.
        bool visible = !lod || lodInCut(pc.views[0], draw, draw.meshletLods[index]);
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
        if (visible) {
            uint slot;
            InterlockedAdd(sCount, 1, slot);
            sPayload.meshlets[slot] = index;
            InterlockedAdd(sTriangles, m.triangleCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool appendClusters = (pc.flags & DRAW_VISIBILITY) != 0;
    if (lane == 0) {
        if ((pc.flags & DRAW_STATS) != 0) {
            InterlockedAdd(pc.stats->meshletsDrawn, sCount);
            InterlockedAdd(pc.stats->meshletsFrustumCulled, sFrustumCulled);
            InterlockedAdd(pc.stats->meshletsBackfacing, sBackfacing);
            InterlockedAdd(pc.stats->meshletsOccluded, sOccluded);
            InterlockedAdd(pc.stats->triangles, sTriangles);
        }
        sBase = 0;
        if (appendClusters) {
            // One atomic per workgroup reserves a slot for each surviving meshlet. The capacity is
            // sized for every meshlet in the scene, so this only drops meshlets past the 25-bit limit.
            uint capacity = pc.clusters[1];
            InterlockedAdd(pc.clusters[0], sCount, sBase);
            sCount = min(sCount, capacity - min(sBase, capacity));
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
    DispatchMesh(sCount, 1, 1, sPayload);
}
