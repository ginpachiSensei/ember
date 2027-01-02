// Software rasterizer for small triangles (see docs/design/software-raster.md).
//
// The hardware rasterizer works on 2x2 pixel quads and sets up every triangle at a fixed cost, so
// triangles that cover a pixel or two waste most of its time. The task shader (meshlet_task.slang,
// with DRAW_SW_RASTER) sends meshlets whose triangles are that small here instead: it gives them
// visible cluster slots like any other, and appends the slots to the software raster list.
//
//   csRaster  one workgroup per meshlet (an indirect dispatch the task shaders size, looping over the
//             list): the vertices are projected once into shared memory, then each thread scans one
//             triangle's pixels and keeps the nearest with a 64-bit atomic max of
//             (depth << 32 | visibility id) into a buffer of one u64 per pixel. Reverse-Z: a bigger
//             depth is nearer, and positive floats compare like their bits. The 8x8 pixel tiles it
//             touches go into a list (once each, through a bit mask).
//   csReset   empties the list (and the dispatch) for the next visibility pass.
//   csClearTiles  empties the tile mask and list (before the frame's first csRaster).
//   vsMerge / psMerge  once after the last visibility pass, a quad per touched tile (an indirect
//             draw) writes the software pixels into the visibility buffer and the depth buffer (depth
//             test Greater against the hardware pixels), and zeroes them again. Nothing else is
//             touched, so with nothing small on screen the software rasterizer costs next to nothing.
//
// Keeping the nearest of the hardware and software pixels doesn't depend on the order they arrive
// in, so one merge serves both visibility passes. The cost: the Hi-Z pyramid between them sees only
// the hardware pixels, so small far geometry doesn't occlude anything (culling stays conservative).
//
// The rules match the hardware's, so the two can share one image: pixel centers, 8 bits of subpixel
// precision, the top-left fill rule, counter-clockwise front faces, and depth interpolated linearly
// in screen space (z/w is). Nothing is clipped: the task shader only sends meshlets that are entirely
// in front of the near plane.
//
// References: Pineda, "A Parallel Algorithm for Polygon Rasterization" (SIGGRAPH 1988); Karis,
// "Nanite: A Deep Dive" (SIGGRAPH 2021).

#include "core/Common.slang"

struct SwRasterPush {
    FrameData* frame;
    Draw* draws;
    uint* clusters;     // the visible cluster list
    uint* list;         // the software raster list: SW_LIST_HEADER uints (count, ...), then cluster slots
    uint* args;         // csRaster's dispatch (x, 1, 1): min(count, SW_RASTER_MAX_GROUPS)
    uint64_t* pixels;   // one per pixel: asuint(depth) << 32 | visibility id; 0 = nothing
    uint* tiles;        // one bit per 8x8 pixel tile: in tileList already
    uint* tileList;     // touched tiles, y << 16 | x
    uint* tileArgs;     // the merge's draw: DrawIndirectCommand (6 vertices, a tile per instance), then a
                        // draw count of 1
    uint2 size;
    uint tilesX;        // tiles per row
    uint tileWords;     // uints in the tile mask
};
[[vk::push_constant]] SwRasterPush pc;

static const uint RASTER_GROUP_SIZE = 64; // >= a meshlet's vertices (MAX_VERTICES)
static const float SUBPIXEL = 256.0;      // 8 bits of subpixel precision, as GPUs snap vertices
// Vertices farther off screen than this (pixels) would overflow the fixed-point coordinates. A
// triangle reaching that far isn't small: the task shader doesn't send those (with meshlet culling
// on, it only sends meshlets inside the frustum), so such triangles are skipped.
static const float GUARD_BAND = 16384.0;
static const uint TILE_SHIFT = 3; // 8x8 pixel tiles

void markTile(uint tx, uint ty)
{
    uint tile = ty * pc.tilesX + tx;
    uint bit = 1u << (tile & 31);
    uint before;
    InterlockedOr(pc.tiles[tile >> 5], bit, before);
    if ((before & bit) == 0) {
        uint index;
        InterlockedAdd(pc.tileArgs[1], 1, index); // instanceCount
        pc.tileList[index] = (ty << 16) | tx;
    }
}

groupshared float3 sVertices[RASTER_GROUP_SIZE]; // pixel x, y (y down) and depth z/w
groupshared int2 sBoundsMin; // the meshlet's pixels on screen (its tiles get marked)
groupshared int2 sBoundsMax;

void rasterTriangle(uint slot, uint triangle, float3 a, float3 b, float3 c, bool cullBack)
{
    float2 lo = min(a.xy, min(b.xy, c.xy));
    float2 hi = max(a.xy, max(b.xy, c.xy));
    if (any(lo < -GUARD_BAND) || any(hi > float2(pc.size) + GUARD_BAND)) {
        return;
    }
    // The pixels whose centers (p + 0.5) can be inside.
    int2 first = max(int2(ceil(lo - 0.5)), int2(0, 0));
    int2 last = min(int2(floor(hi - 0.5)), int2(pc.size) - 1);
    if (any(first > last)) {
        return; // off screen, or between pixel centers
    }

    // Snap to fixed point, like the hardware.
    int2 p0 = int2(round(a.xy * SUBPIXEL));
    int2 p1 = int2(round(b.xy * SUBPIXEL));
    int2 p2 = int2(round(c.xy * SUBPIXEL));
    float z0 = a.z;
    float z1 = b.z;
    float z2 = c.z;
    // Twice the signed area, y down. Counter-clockwise in NDC (y up: glTF front faces, what the
    // hardware pipelines cull against) comes out negative here.
    int64_t area = int64_t(p1.x - p0.x) * int64_t(p2.y - p0.y) - int64_t(p2.x - p0.x) * int64_t(p1.y - p0.y);
    if (area == 0 || (cullBack && area > 0)) {
        return;
    }
    if (area < 0) {
        // Make it positive (clockwise on screen): then every edge function is >= 0 inside.
        int2 pt = p1; p1 = p2; p2 = pt;
        float zt = z1; z1 = z2; z2 = zt;
        area = -area;
    }

    // Edge functions E(p) = (b - a) x (p - a) for the edges 1->2, 2->0, 0->1 (each is zero on its
    // edge and equals the area at the opposite vertex). Pixels exactly on an edge belong to the
    // triangle only if the edge is a top or left one (D3D's rule, which GPUs follow), so neighbors
    // sharing an edge never both draw a pixel: such edges compare >= 0, the others > 0.
    int2 e0 = p2 - p1;
    int2 e1 = p0 - p2;
    int2 e2 = p1 - p0;
    int3 bias = int3(((e0.y < 0) || (e0.y == 0 && e0.x > 0)) ? 0 : -1,
                     ((e1.y < 0) || (e1.y == 0 && e1.x > 0)) ? 0 : -1,
                     ((e2.y < 0) || (e2.y == 0 && e2.x > 0)) ? 0 : -1);
    int2 origin = first * int(SUBPIXEL) + int(SUBPIXEL / 2); // the first pixel's center
    int64_t row0 = int64_t(e0.x) * int64_t(origin.y - p1.y) - int64_t(e0.y) * int64_t(origin.x - p1.x) + bias.x;
    int64_t row1 = int64_t(e1.x) * int64_t(origin.y - p2.y) - int64_t(e1.y) * int64_t(origin.x - p2.x) + bias.y;
    int64_t row2 = int64_t(e2.x) * int64_t(origin.y - p0.y) - int64_t(e2.y) * int64_t(origin.x - p0.x) + bias.z;
    // One pixel right / down.
    int64_t3 stepX = -int64_t3(e0.y, e1.y, e2.y) * int64_t(SUBPIXEL);
    int64_t3 stepY = int64_t3(e0.x, e1.x, e2.x) * int64_t(SUBPIXEL);

    // Depth: a plane in screen space through the snapped vertices.
    float2 q0 = float2(p0) / SUBPIXEL;
    float2 d1 = float2(p1) / SUBPIXEL - q0;
    float2 d2 = float2(p2) / SUBPIXEL - q0;
    float det = d1.x * d2.y - d2.x * d1.y;
    float dzdx = ((z1 - z0) * d2.y - (z2 - z0) * d1.y) / det;
    float dzdy = ((z2 - z0) * d1.x - (z1 - z0) * d2.x) / det;

    uint vis = packVisibility(slot, triangle);
    for (int y = first.y; y <= last.y; ++y) {
        int64_t3 e = int64_t3(row0, row1, row2);
        for (int x = first.x; x <= last.x; ++x) {
            if (e.x >= 0 && e.y >= 0 && e.z >= 0) {
                float z = z0 + dzdx * (float(x) + 0.5 - q0.x) + dzdy * (float(y) + 0.5 - q0.y);
                z = clamp(z, 1e-30, 1.0); // > 0: 0 means "no pixel"
                uint64_t value = (uint64_t(asuint(z)) << 32) | uint64_t(vis);
                InterlockedMax(pc.pixels[uint(y) * pc.size.x + uint(x)], value);
            }
            e += stepX;
        }
        row0 += stepY.x;
        row1 += stepY.y;
        row2 += stepY.z;
    }
}

[shader("compute")]
[numthreads(RASTER_GROUP_SIZE, 1, 1)]
void csRaster(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex)
{
    FrameData frame = *pc.frame;
    uint count = pc.list[0];
    uint groups = min(count, SW_RASTER_MAX_GROUPS); // as dispatched
    for (uint item = groupId.x; item < count; item += groups) {
        uint slot = pc.list[SW_LIST_HEADER + item];
        VisibleCluster cluster = clusterEntries(pc.clusters)[slot];
        Draw draw = pc.draws[cluster.drawIndex];
        Meshlet m = loadMeshlet(draw, cluster.meshletIndex & CLUSTER_MESHLET_MASK);

        if (lane == 0) {
            sBoundsMin = int2(pc.size);
            sBoundsMax = int2(-1, -1);
        }
        GroupMemoryBarrierWithGroupSync();

        // The same transform as the visibility pass (depthVertex), then the viewport's.
        if (lane < m.vertexCount) {
            Vertex v = meshletVertex(draw, m, lane);
            float4 clip = mul(frame.viewProj, mul(draw.model, float4(v.position, 1.0)));
            float3 ndc = clip.xyz / clip.w;
            float3 p = float3((ndc.x * 0.5 + 0.5) * float(pc.size.x), (0.5 - ndc.y * 0.5) * float(pc.size.y), ndc.z);
            sVertices[lane] = p;
            int2 pixel = int2(clamp(floor(p.xy), -1.0, float2(pc.size)));
            InterlockedMin(sBoundsMin.x, pixel.x);
            InterlockedMin(sBoundsMin.y, pixel.y);
            InterlockedMax(sBoundsMax.x, pixel.x);
            InterlockedMax(sBoundsMax.y, pixel.y);
        }
        GroupMemoryBarrierWithGroupSync();

        // Mark the tiles under the meshlet's bounds (once per meshlet, not per triangle: far fewer
        // atomics; the merge skips the few pixels nothing covered).
        int2 lo = max(sBoundsMin, int2(0, 0)) >> TILE_SHIFT;
        int2 hi = min(sBoundsMax, int2(pc.size) - 1) >> TILE_SHIFT;
        if (all(lo <= hi)) {
            uint width = uint(hi.x - lo.x + 1);
            uint tiles = width * uint(hi.y - lo.y + 1);
            for (uint i = lane; i < tiles; i += RASTER_GROUP_SIZE) {
                markTile(uint(lo.x) + i % width, uint(lo.y) + i / width);
            }
        }

        bool cullBack = draw.bin == BIN_OPAQUE;
        for (uint t = lane; t < m.triangleCount; t += RASTER_GROUP_SIZE) {
            uint3 corner = meshletTriangle(draw, m, t);
            rasterTriangle(slot, t, sVertices[corner.x], sVertices[corner.y], sVertices[corner.z], cullBack);
        }
        GroupMemoryBarrierWithGroupSync(); // before the next meshlet overwrites the vertices
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csReset()
{
    pc.list[0] = 0;
    pc.args[0] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClearTiles(uint3 id : SV_DispatchThreadID)
{
    if (id.x < pc.tileWords) {
        pc.tiles[id.x] = 0;
    }
    if (id.x == 0) {
        pc.tileArgs[0] = 6; // vertices: a quad
        pc.tileArgs[1] = 0; // instances: tiles
        pc.tileArgs[2] = 0;
        pc.tileArgs[3] = 0;
        pc.tileArgs[4] = 1; // draw count
    }
}

// --- Merge: into the visibility and depth buffers ---------------------------------------------------

// One quad per touched tile (instance), clipped to the screen.
[shader("vertex")]
float4 vsMerge(uint vertexId : SV_VertexID, uint instance : SV_InstanceID) : SV_Position
{
    uint tile = pc.tileList[instance];
    const uint2 corners[6] = {uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(1, 0), uint2(1, 1), uint2(0, 1)};
    uint2 pixel = min((uint2(tile & 0xffff, tile >> 16) + corners[vertexId]) << TILE_SHIFT, pc.size);
    float2 uv = float2(pixel) / float2(pc.size);
    return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

struct MergeOut {
    uint vis : SV_Target0;
    float depth : SV_Depth;
};

// Writing SV_Depth turns off early depth testing, so this runs for every pixel of the tile and
// every software pixel gets cleared, whether or not a hardware pixel in front of it wins.
[shader("fragment")]
MergeOut psMerge(float4 position : SV_Position)
{
    uint index = uint(position.y) * pc.size.x + uint(position.x);
    uint64_t value = pc.pixels[index];
    if (value == 0) {
        discard;
    }
    pc.pixels[index] = 0;
    MergeOut o;
    o.vis = uint(value & 0xffffffffull);
    o.depth = asfloat(uint(value >> 32));
    return o;
}
