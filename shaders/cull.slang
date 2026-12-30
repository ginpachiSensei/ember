// GPU culling: turns the frame's Draw array into draw lists, one per (view, bin).
//
// Two-pass occlusion culling (Haar & Aaltonen, "GPU-Driven Rendering Pipelines", SIGGRAPH 2015):
//   early: draw what was visible last frame (and is in the frustum) -> depth -> Hi-Z pyramid
//   late:  test everything against that pyramid; draw what's visible but wasn't drawn early,
//          and remember who is visible for the next frame.
// Nothing visible is ever missed: whatever the early pass skipped, the late pass catches.
//
// A list is a header (16 bytes: x, y, z, requested) in `args`, plus `capacity` items in `items`:
//   mesh shaders:  header = DrawMeshTasksIndirectCommand; items = TaskItems (32 meshlets each)
//   indirect draws: header.x = draw count; items = DrawIndirectCommands
//   (firstInstance = the draw's index, which the vertex shader reads as SV_VulkanInstanceID).

#include "core/Common.slang"

static const uint CULL_MODE_ALL = 0;   // no occlusion: everything in the frustum
static const uint CULL_MODE_EARLY = 1;
static const uint CULL_MODE_LATE = 2;

static const uint CULL_MESH_TASKS = 1;       // write task items (else indirect draw commands)
static const uint CULL_FRUSTUM = 2;          // frustum test (off: everything is "in view")
static const uint CULL_STATS = 4;            // count into CullStats (camera)
static const uint CULL_WRITE_VISIBILITY = 8; // CULL_MODE_ALL: keep the visibility history up to date
static const uint CULL_OCCLUSION = 16;       // CULL_MODE_LATE: test against Hi-Z
static const uint CULL_CLEAR_STATS = 32;     // csClearLists: zero the stats (first pass of the frame)
static const uint CULL_CLEAR_CLUSTERS = 64;  // csClearLists: empty the visible cluster list (first pass)
static const uint CULL_LOD = 128;            // task items cover every LOD level (the task shader picks the cut)

struct CullPush {
    Draw* draws;
    CullView* views;
    uint* visibility; // per draw: visible at the end of last frame
    uint* args;       // per list: x, y, z, requested
    uint* items;
    CullStats* stats;
    uint* clusters;   // the visible cluster list (CULL_CLEAR_CLUSTERS)
    uint drawCount;
    uint firstView;   // view = firstView + SV_GroupID.y
    uint mode;        // CULL_MODE_*
    uint flags;       // CULL_*
    uint capacity;    // items per list
    uint bins;        // lists per view: CAMERA_BINS or SHADOW_BINS
    uint clusterCapacity;
    uint pad;
};

[[vk::push_constant]] CullPush pc;

// Resets the list headers (and the stats, once a frame). Runs before csCull, with a barrier between.
[shader("compute")]
[numthreads(64, 1, 1)]
void csClearLists(uint3 id : SV_DispatchThreadID)
{
    // pc.drawCount is reused as the number of lists here.
    if (id.x < pc.drawCount) {
        uint* header = pc.args + id.x * 4;
        header[0] = 0; // x / draw count
        header[1] = 1; // y
        header[2] = 1; // z
        header[3] = 0; // items requested (may exceed capacity)
    }
    if (id.x == 0 && (pc.flags & CULL_CLEAR_STATS) != 0) {
        *pc.stats = (CullStats)0;
    }
    if (id.x == 0 && (pc.flags & CULL_CLEAR_CLUSTERS) != 0) {
        pc.clusters[0] = 0;                  // count
        pc.clusters[1] = pc.clusterCapacity; // the task shaders stop appending here
    }
}

// Appends `count` items to a list; returns the first slot (items past capacity are dropped).
uint allocate(uint list, uint count)
{
    uint* header = pc.args + list * 4;
    uint first;
    InterlockedAdd(header[3], count, first);
    // The dispatched count never exceeds capacity; InterlockedMax makes it end at min(total, capacity).
    InterlockedMax(header[0], min(first + count, pc.capacity));
    return first;
}

void emit(Draw draw, uint drawIndex, uint list)
{
    if ((pc.flags & CULL_MESH_TASKS) != 0) {
        uint meshlets = (pc.flags & CULL_LOD) != 0 ? draw.lodMeshletCount : draw.meshletCount;
        uint count = (meshlets + TASK_GROUP_SIZE - 1) / TASK_GROUP_SIZE;
        uint first = allocate(list, count);
        TaskItem* items = (TaskItem*)pc.items + list * pc.capacity;
        for (uint i = 0; i < count && first + i < pc.capacity; ++i) {
            TaskItem item;
            item.drawIndex = drawIndex;
            item.firstMeshlet = i * TASK_GROUP_SIZE;
            items[first + i] = item;
        }
    } else {
        uint slot = allocate(list, 1);
        if (slot < pc.capacity) {
            uint* command = pc.items + (list * pc.capacity + slot) * 4;
            command[0] = draw.indexCount; // vertexCount: one vertex per index (pulled in the shader)
            command[1] = 1;               // instanceCount
            command[2] = 0;               // firstVertex
            command[3] = drawIndex;       // firstInstance
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID)
{
    uint drawIndex = id.x;
    if (drawIndex >= pc.drawCount) {
        return;
    }
    uint viewIndex = pc.firstView + groupId.y;
    Draw draw = pc.draws[drawIndex];
    CullView view = pc.views[viewIndex];
    bool stats = (pc.flags & CULL_STATS) != 0;

    bool inFrustum = (pc.flags & CULL_FRUSTUM) == 0 || sphereInFrustum(view, draw.sphere);
    bool emitDraw = false;
    if (pc.mode == CULL_MODE_EARLY) {
        emitDraw = inFrustum && pc.visibility[drawIndex] != 0;
    } else if (pc.mode == CULL_MODE_LATE) {
        bool visible = inFrustum;
        if (visible && (pc.flags & CULL_OCCLUSION) != 0 && sphereOccluded(view, draw.sphere.xyz, draw.sphere.w)) {
            visible = false;
            if (stats) {
                InterlockedAdd(pc.stats->drawsOccluded, 1);
            }
        }
        emitDraw = visible && pc.visibility[drawIndex] == 0; // the early pass drew the others
        pc.visibility[drawIndex] = visible ? 1 : 0;
    } else {
        emitDraw = inFrustum;
        if ((pc.flags & CULL_WRITE_VISIBILITY) != 0) {
            pc.visibility[drawIndex] = inFrustum ? 1 : 0;
        }
    }

    if (stats) {
        // Totals are counted once: in the late pass, or the only pass.
        if (pc.mode != CULL_MODE_EARLY) {
            InterlockedAdd(pc.stats->draws, 1);
            if (!inFrustum) {
                InterlockedAdd(pc.stats->drawsFrustumCulled, 1);
            }
        }
        if (emitDraw) {
            if (pc.mode == CULL_MODE_LATE) {
                InterlockedAdd(pc.stats->drawsLate, 1);
            } else {
                InterlockedAdd(pc.stats->drawsEarly, 1);
            }
            if ((pc.flags & CULL_MESH_TASKS) == 0) {
                InterlockedAdd(pc.stats->triangles, draw.indexCount / 3); // (task shaders count their own)
            }
        }
    }
    if (emitDraw) {
        // Shadow views have two bins: masked, or not (both sides of everything are drawn anyway).
        uint bin = pc.bins == SHADOW_BINS ? (draw.bin == BIN_MASKED ? 1 : 0) : draw.bin;
        emit(draw, drawIndex, groupId.y * pc.bins + bin);
    }
}
