#pragma once

// Types shared with C++. Every struct here has a twin in engine/render/src/GpuTypes.h with the
// same field order; shaders are compiled with scalar layout, so no hidden padding is added.

#include "core/Bindless.slang"

static const float PI = 3.14159265359;

struct Vertex {
    float3 position;
    float3 normal;
    float2 uv;
};

static const uint MATERIAL_ALPHA_MASK = 1;
static const uint MATERIAL_DOUBLE_SIDED = 2;
static const uint MATERIAL_BLEND = 4; // alpha blended: drawn sorted, after the opaque surfaces

struct Material {
    float4 baseColorFactor;
    float3 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    float alphaCutoff;
    uint baseColorTexture;
    uint metallicRoughnessTexture; // glTF: G = roughness, B = metallic
    uint normalTexture;
    uint occlusionTexture;
    uint emissiveTexture;
    uint flags;
    uint pad0;
    uint pad1;
};

static const uint MAX_CASCADES = 4;
static const uint LIGHT_POINT = 0;
static const uint LIGHT_SPOT = 1;

// A point or spot light (clustered shading).
struct Light {
    float3 position;
    float range;     // the light has no effect beyond this distance
    float3 color;    // already multiplied by intensity
    uint type;       // LIGHT_POINT or LIGHT_SPOT
    float3 direction; // spot: the direction it shines in
    float spotScale;  // spot cone: saturate(cos * scale + offset), squared
    float spotOffset;
    float3 pad;
};

static const uint NO_TEXTURE = 0xffffffffu; // a bindless index that means "none"

// Ray tracing: what a TLAS instance (by customIndex) is made of (core/RayTracing.slang).
struct RtGeometry {
    uint firstIndex; // the primitive's triangles in RtInstance::indices
    uint material;
};
struct RtInstance {
    Vertex* vertices; // the model's ray tracing proxy
    uint* indices;
    RtGeometry* geometries; // by the hit's geometry index
    Material* materials;
};

// One DDGI cascade (core/Ddgi.slang): probes around the camera, snapped to whole cells, stored
// wrapped around (world cell w in slot w mod counts).
static const uint DDGI_MAX_CASCADES = 4;
struct DdgiCascade {
    int3 originCell;     // the grid's lowest world cell (cells of `spacing` meters)
    float spacing;
    int3 prevOriginCell; // originCell when the cascade was last updated
    uint history;        // 1: its probes have history
};

struct FrameData {
    float4x4 view;
    float4x4 proj;               // with the TAA jitter
    float4x4 viewProj;           // with the TAA jitter
    float4x4 invViewProj;        // with the TAA jitter
    float4x4 viewProjNoJitter;   // for motion vectors
    float4x4 prevViewProjNoJitter;
    float4x4 invViewProjNoJitter;
    float4x4 cascadeViewProj[MAX_CASCADES]; // world -> shadow cascade clip space

    float4 cascadeSplits;     // view distance where each cascade ends
    float4 cascadeTexelWorld; // world size of one shadow texel, per cascade

    float3 cameraPosition;
    float time;

    float3 sunDirection; // points towards the sun
    float sunIntensity;
    float3 sunColor;
    float iblIntensity;

    uint irradianceMap;
    uint prefilteredMap;
    uint brdfLut;
    uint prefilteredMipCount;

    uint shadowMap;        // atlas: 2x2 tiles, one per cascade
    uint linearSampler;    // repeat, anisotropic
    uint clampSampler;     // clamp to edge, linear
    uint shadowSampler;    // comparison sampler

    float shadowNormalBias; // in shadow texels
    float shadowTexelSize;  // 1 / atlas size
    uint debugView;
    uint skyMap;

    float2 viewportSize;
    uint proceduralSky;
    float skyIntensity;

    float2 jitter;    // TAA sub-pixel offset, in NDC
    uint frameIndex;
    uint cascadeCount;

    float nearPlane;
    float shadowDistance;
    uint aoTexture;   // screen-space ambient occlusion (white texture when off)
    float pad0;

    Light* lights;
    uint* clusters;   // per cluster: [count, index0, index1, ...], clusterStride uints each
    uint lightCount;
    uint clusterStride;
    float clusterScale; // slice = log(viewZ) * scale + bias
    float clusterBias;
    uint3 clusterGrid;
    float clusterFar;

    uint* streamRequests; // cluster streaming: this frame's request list (STREAM_REQUEST_HEADER, then ids)
    uint* streamFrames;   // per global DAG group: the last streamFrame it was requested in
    uint streamCapacity;  // entries the request list holds
    uint streamFrame;     // never 0, so cleared words never match
    uint giTexture;       // sampled index: screen-space GI (ssgi.slang), half resolution; NO_TEXTURE: off
    uint pad2;

    RtInstance* rtInstances; // ray tracing (core/RayTracing.slang): per TLAS instance (customIndex)
    uint scene;              // the TLAS in gScenes; NO_TEXTURE: no ray tracing
    uint pad3;

    // DDGI (ddgi.slang, core/Ddgi.slang): camera-following probe cascades
    uint ddgiIrradiance;       // sampled: the irradiance atlas; NO_TEXTURE: no DDGI
    uint ddgiDepth;            // sampled: the depth moments atlas
    uint ddgiTilesPerRow;      // atlas layout: probe i is tile (i % tilesPerRow, i / tilesPerRow)
    uint ddgiCascadeCount;
    uint3 ddgiCounts;          // probes per axis, the same in every cascade
    uint ddgiProbesPerCascade; // cascade k's probes are [k * this, (k + 1) * this)
    float4* ddgiProbeOffsets;  // per probe: where relocation moved it from its grid position (xyz)
    uint pad4;
    uint pad5;
    DdgiCascade ddgiCascades[DDGI_MAX_CASCADES];
};

// ---------------------------------------------------------------------------------------------
// GPU-driven rendering: draws, meshlets, culling views
// ---------------------------------------------------------------------------------------------

// A cluster of up to 64 vertices / 124 triangles of one primitive (see asset::Meshlet).
struct Meshlet {
    float3 center; // bounding sphere, object space
    float radius;
    float3 coneAxis; // normal cone (back-face culling of the whole meshlet)
    float coneCutoff;
    uint vertexOffset;   // into Draw::meshletVertices
    uint triangleOffset; // into Draw::meshletTriangles, in bytes
    uint vertexCount;
    uint triangleCount;
};

// A meshlet's place in its primitive's cluster LOD DAG (see asset::MeshletLod): the bounds and
// error of the group it was simplified from (self) and of the group it is merged into (parent).
struct MeshletLod {
    float3 center;
    float radius;
    float3 parentCenter;
    float parentRadius;
    float error;       // object space; 0 at level 0
    float parentError; // FLT_MAX at the roots
    uint level;        // 0 = full detail
    uint group;        // the DAG group it is a member of (streaming; primitive-relative)
    uint selfGroup;    // the group it was simplified from; NO_LOD_GROUP at level 0
    uint pad;
};

static const uint NO_LOD_GROUP = 0xffffffffu;

// Which pipeline draws a draw (they differ in culling and alpha testing).
static const uint BIN_OPAQUE = 0;       // back faces culled
static const uint BIN_DOUBLE_SIDED = 1;
static const uint BIN_MASKED = 2;       // alpha tested, double-sided
static const uint CAMERA_BINS = 3;
static const uint SHADOW_BINS = 2;      // shadows draw both sides anyway: opaque + masked
// Blended draws sit after every binned draw in the Draw array: they're never GPU culled, never in
// the depth/visibility passes or the shadows. The transparent pass draws them sorted (mesh.slang).

// One mesh primitive placed in the world: everything culling and drawing it needs.
// The CPU writes the array every frame; culling shaders turn it into draw lists.
struct Draw {
    float4x4 model;
    float4x4 prevModel; // last frame's, for motion vectors
    Vertex* vertices;
    uint* indices;            // indirect-draw path: vertices are pulled through these
    Material* materials;
    Meshlet* meshlets;        // this primitive's first meshlet
    uint* meshletVertices;
    uint* meshletTriangles;   // bytes, 4 per uint
    MeshletLod* meshletLods;  // one per meshlet
    float4 sphere;            // world-space bounding sphere
    uint materialIndex;
    uint meshletCount;        // level 0 of the LOD DAG: the full-detail mesh
    uint firstIndex;
    uint indexCount;
    uint firstVertex;
    uint bin;
    float maxScale;           // largest axis scale of `model` (scales meshlet spheres)
    uint lodMeshletCount;     // every level of the LOD DAG, level 0 first
    float4* prevPositions;    // skinned: last frame's positions (xyz), indexed like `vertices`
    uint* groupResidency;     // streamed: per DAG group of the primitive, its page's pool offset
                              // (in Vertex units), or NOT_RESIDENT
    uint flags;               // DRAW_FLAG_*
    uint firstGroup;          // streamed: the global id of the primitive's first group
};

// Draw::flags
// Skinned: `vertices` are this frame's skinned copy (skinning.slang). Meshlet bounds and the LOD
// DAG describe the bind pose, so such draws skip meshlet culling and draw LOD level 0.
static const uint DRAW_FLAG_SKINNED = 1;
// Streamed (docs/design/cluster-streaming.md): `vertices` and `meshletTriangles` point at the cluster
// page pool, and `meshlets` hold offsets into their group's page: loadMeshlet adds where the page is.
// Only resident groups are drawn. meshletCount == lodMeshletCount: every level is a candidate.
static const uint DRAW_FLAG_STREAMED = 2;
static const uint NOT_RESIDENT = 0xffffffffu;
static const uint PAGE_ALIGNMENT = 32; // bytes per pool unit (one Vertex)

// Where a vertex (an index into draw.vertices) was last frame, in the draw's object space.
float3 previousPosition(Draw draw, uint vertex, float3 current)
{
    return (draw.flags & DRAW_FLAG_SKINNED) != 0 ? draw.prevPositions[vertex].xyz : current;
}

static const uint CULL_VIEW_OCCLUSION = 1; // test against the Hi-Z pyramid (camera only)
static const uint CULL_VIEW_CONE = 2;      // back-face cull meshlets by their normal cone

// A view that things are culled for: the camera, or one shadow cascade.
struct CullView {
    float4 planes[5]; // inside when dot(xyz, p) + w >= 0; camera: sides + near, cascade: sides + far
    float4x4 view;    // world -> view (occlusion)
    float3 eye;       // camera position (cone culling)
    uint flags;       // CULL_VIEW_*
    float P00;        // projection scale x, y (occlusion: sphere -> screen rectangle)
    float P11;
    float nearPlane;
    uint hizTexture;  // depth pyramid (min of each texel's footprint), bindless
    float2 hizSize;   // its mip 0 size
    uint hizSampler;  // min-reduction sampler
    uint hizMips;
    float lodScale;   // camera: pixels per unit of error at distance 1, over the error threshold
    float pixelScale; // camera: pixels per unit at distance 1 (P11 * height / 2)
    float swRasterPixels; // camera: meshlets with triangles smaller than this (edge, pixels) go to software
    uint pad0;
};

// Work for one task shader workgroup: up to 32 meshlets of one draw.
struct TaskItem {
    uint drawIndex;
    uint firstMeshlet; // relative to the draw's meshlets
};

static const uint TASK_GROUP_SIZE = 32;

// Counters written by the culling and task shaders, read back by the CPU (stats).
struct CullStats {
    uint draws;              // considered by camera culling
    uint drawsEarly;         // drawn in the first pass (visible last frame)
    uint drawsLate;          // drawn in the second pass (newly visible)
    uint drawsFrustumCulled;
    uint drawsOccluded;
    uint meshletsDrawn;
    uint meshletsFrustumCulled;
    uint meshletsBackfacing;
    uint meshletsOccluded;
    uint triangles;
    uint swMeshlets;  // of meshletsDrawn: rasterized in software
    uint swTriangles; // of triangles
    uint pad[4];
};

static const uint DRAW_OCCLUSION = 1;      // task shader: test meshlets against the Hi-Z pyramid
static const uint DRAW_STATS = 2;          // count meshlets/triangles into CullStats
static const uint DRAW_MESHLET_CULLING = 4; // task shader: cull meshlets at all
static const uint DRAW_VISIBILITY = 8;     // task shader: append the meshlets it keeps to the visible cluster list
static const uint DRAW_LOD = 16;           // task shader: consider every LOD level, keep the meshlets in the camera's cut
static const uint DRAW_SW_RASTER = 32;     // task shader: small-triangle meshlets go to the software raster list
static const uint DRAW_STREAM_REQUESTS = 64; // task shader: report the streamed groups the cut uses or wants

// The software raster list: SW_LIST_HEADER uints (count, 3 unused), then for each meshlet its slot
// in the visible cluster list. sw_raster.slang rasterizes and empties it after each visibility pass.
static const uint SW_LIST_HEADER = 4;
static const uint SW_RASTER_MAX_GROUPS = 1024; // the raster's workgroups: enough to fill the GPU
static const uint NO_CASCADE = 0xffffffff;

// Push constants for mesh draws (depth, shadow, main and visibility passes).
struct DrawPush {
    FrameData* frame;
    Draw* draws;
    TaskItem* items; // mesh shaders: this list's task items
    CullView* views;
    CullStats* stats;
    uint* clusters;  // visibility pass: the visible cluster list
    uint* swList;    // visibility pass with DRAW_SW_RASTER: the software raster list (SW_LIST_HEADER, then slots)
    uint* swArgs;    // and its dispatch (x, 1, 1)
    uint view;    // which CullView the task shader culls meshlets against
    uint cascade; // shadow cascade; NO_CASCADE = camera
    uint flags;   // DRAW_*
    uint pad;
};

// ---------------------------------------------------------------------------------------------
// Visibility buffer
// ---------------------------------------------------------------------------------------------

// The visible cluster list: every meshlet the camera's visibility passes drew this frame, appended
// by the task shaders. A buffer of CLUSTER_LIST_HEADER uints (count, capacity, 2 unused), then the
// entries. Pixels of the visibility buffer point into it.
struct VisibleCluster {
    uint drawIndex;
    uint meshletIndex; // relative to the draw's first meshlet; CLUSTER_SOFTWARE marks software raster
};

static const uint CLUSTER_SOFTWARE = 0x80000000u; // high bit of meshletIndex (debug view 14)
static const uint CLUSTER_MESHLET_MASK = 0x7fffffffu;

static const uint CLUSTER_LIST_HEADER = 4;

VisibleCluster* clusterEntries(uint* list)
{
    return (VisibleCluster*)(list + CLUSTER_LIST_HEADER);
}

// A visibility buffer pixel: 0 = nothing drawn, otherwise (slot + 1) << 7 | triangle, where slot is
// the meshlet's place in the visible cluster list and triangle its triangle (meshlets have at most
// 124, so 7 bits). 25 bits are left for the slot: up to 33 million clusters a frame.
static const uint VIS_TRIANGLE_BITS = 7;

uint packVisibility(uint slot, uint triangle)
{
    return ((slot + 1) << VIS_TRIANGLE_BITS) | triangle;
}

uint visibilitySlot(uint vis)
{
    return (vis >> VIS_TRIANGLE_BITS) - 1;
}

uint visibilityTriangle(uint vis)
{
    return vis & ((1u << VIS_TRIANGLE_BITS) - 1);
}

// A meshlet triangle's three meshlet-local vertex indices, one byte each.
uint3 meshletTriangle(Draw draw, Meshlet m, uint triangle)
{
    uint3 result;
    [unroll]
    for (uint k = 0; k < 3; ++k) {
        uint byteIndex = m.triangleOffset + triangle * 3 + k;
        result[k] = (draw.meshletTriangles[byteIndex >> 2] >> ((byteIndex & 3) * 8)) & 0xff;
    }
    return result;
}

// A meshlet's header, with its data's place filled in for streamed draws (whose group must be
// resident: only those are drawn).
Meshlet loadMeshlet(Draw draw, uint index)
{
    Meshlet m = draw.meshlets[index];
    if ((draw.flags & DRAW_FLAG_STREAMED) != 0) {
        uint page = draw.groupResidency[draw.meshletLods[index].group];
        m.vertexOffset += page;
        m.triangleOffset += page * PAGE_ALIGNMENT;
    }
    return m;
}

// The vertex behind one of a meshlet's local vertex indices, and its index into draw.vertices.
// A page holds its meshlets' vertices in order, so streamed ones need no index list.
uint meshletVertexIndex(Draw draw, Meshlet m, uint localIndex)
{
    if ((draw.flags & DRAW_FLAG_STREAMED) != 0) {
        return m.vertexOffset + localIndex;
    }
    return draw.meshletVertices[m.vertexOffset + localIndex];
}

Vertex meshletVertex(Draw draw, Meshlet m, uint localIndex)
{
    return draw.vertices[meshletVertexIndex(draw, m, localIndex)];
}

// Cluster LOD: is a (sphere, error) pair, given in the draw's object space, fine for the camera,
// i.e. does its error, seen from the sphere's nearest point, project to at most the threshold?
// (lodScale already divides by the threshold.)
bool lodAcceptable(CullView camera, Draw draw, float3 center, float radius, float error)
{
    precise float3 c = mul(draw.model, float4(center, 1.0)).xyz;
    precise float distance = max(length(c - camera.eye) - radius * draw.maxScale, camera.nearPlane);
    precise float projected = error * draw.maxScale * camera.lodScale;
    return projected <= distance;
}

// The cut through the DAG: a meshlet is drawn when it is fine and what replaces it is not. The
// projected error only grows towards the roots, so exactly one meshlet on every path is drawn.
//
// A meshlet's parent test and the self test of the meshlets that replace its group run on the same
// numbers, in different threads, and must agree bit for bit, or both get drawn (overlap) or
// neither (a hole). So both tests run through one loop body: the same instructions, whatever the
// compiler fuses or reorders (`precise` alone doesn't reach every operation).
bool2 lodAcceptablePair(CullView camera, Draw draw, MeshletLod lod)
{
    bool acceptable[2];
    [loop]
    for (uint k = 0; k < 2; ++k) {
        float4 sphere = k == 0 ? float4(lod.center, lod.radius) : float4(lod.parentCenter, lod.parentRadius);
        float error = k == 0 ? lod.error : lod.parentError;
        acceptable[k] = lodAcceptable(camera, draw, sphere.xyz, sphere.w, error);
    }
    return bool2(acceptable[0], acceptable[1]);
}

bool lodInCut(CullView camera, Draw draw, MeshletLod lod)
{
    bool2 acceptable = lodAcceptablePair(camera, draw, lod);
    return acceptable.x && !acceptable.y;
}

// The cut of a streamed draw, where only some groups are resident: a meshlet is drawn when its own
// group is resident, its parent's error is too big, and either its own error is small enough or the
// finer group that would replace it is missing. The loader keeps the resident set closed (a group
// only with the groups of the meshlets made from it), so this never leaves holes or overlaps
// (tested on the CPU in ClusterLodTests.cpp). Without LOD (useLod false), only full detail is
// acceptable: the finest resident level is drawn. `wantsFiner`: drawn only because the finer group
// is missing (the loader should bring it in).
bool streamedInCut(CullView camera, Draw draw, MeshletLod lod, bool useLod, out bool wantsFiner)
{
    wantsFiner = false;
    bool2 acceptable = useLod ? lodAcceptablePair(camera, draw, lod) : bool2(lod.error <= 0.0, lod.parentError <= 0.0);
    if (draw.groupResidency[lod.group] == NOT_RESIDENT || acceptable.y) {
        return false;
    }
    if (lod.selfGroup == NO_LOD_GROUP || acceptable.x) {
        return true;
    }
    wantsFiner = draw.groupResidency[lod.selfGroup] == NOT_RESIDENT;
    return wantsFiner;
}

// Cluster streaming requests (ClusterStreaming.h): a list of global group ids, each at most once a
// frame. A group in the list is either drawn (resident: it was used) or wanted (not resident).
static const uint STREAM_REQUEST_HEADER = 4; // uints before the ids: count, 3 unused

void streamRequest(FrameData* frame, uint group)
{
    if (frame.streamFrames[group] == frame.streamFrame) {
        return; // the common case, without an atomic
    }
    uint previous;
    InterlockedExchange(frame.streamFrames[group], frame.streamFrame, previous);
    if (previous != frame.streamFrame) {
        uint slot;
        InterlockedAdd(frame.streamRequests[0], 1, slot);
        if (slot < frame.streamCapacity) {
            frame.streamRequests[STREAM_REQUEST_HEADER + slot] = group;
        }
    }
}

// Bounding sphere vs. the view's planes.
bool sphereInFrustum(CullView v, float4 sphere)
{
    for (uint i = 0; i < 5; ++i) {
        if (dot(v.planes[i].xyz, sphere.xyz) + v.planes[i].w < -sphere.w) {
            return false;
        }
    }
    return true;
}

// Screen rectangle (uv, y down) of a sphere given in view space with z pointing forward.
// Mara & McGuire, "2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere" (2013),
// as used by Kapoulkine's niagara. False if the sphere crosses the near plane.
bool projectSphere(float3 c, float r, float nearPlane, float P00, float P11, out float4 aabb)
{
    aabb = 0.0;
    if (c.z < r + nearPlane) {
        return false;
    }
    float3 cr = c * r;
    float czr2 = c.z * c.z - r * r;
    float vx = sqrt(c.x * c.x + czr2);
    float minx = (vx * c.x - cr.z) / (vx * c.z + cr.x);
    float maxx = (vx * c.x + cr.z) / (vx * c.z - cr.x);
    float vy = sqrt(c.y * c.y + czr2);
    float miny = (vy * c.y - cr.z) / (vy * c.z + cr.y);
    float maxy = (vy * c.y + cr.z) / (vy * c.z - cr.y);
    aabb = float4(minx * P00, miny * P11, maxx * P00, maxy * P11);
    aabb = aabb.xwzy * float4(0.5, -0.5, 0.5, -0.5) + 0.5; // NDC (y up) -> uv (y down)
    return true;
}

// Hierarchical-Z occlusion: hidden if the sphere's nearest point is behind the farthest depth
// in its screen rectangle. One sample is enough: the pyramid level is chosen so the rectangle
// spans at most 2x2 texels, and the min-reduction sampler takes the minimum of those 4.
// Reverse-Z: smaller depth = farther away.
bool sphereOccluded(CullView v, float3 center, float radius)
{
    float3 c = mul(v.view, float4(center, 1.0)).xyz;
    c.z = -c.z; // view space looks down -z
    float4 aabb;
    if (!projectSphere(c, radius, v.nearPlane, v.P00, v.P11, aabb)) {
        return false; // touches the near plane: can't be hidden
    }
    float2 size = (aabb.zw - aabb.xy) * v.hizSize;
    float level = clamp(floor(log2(max(size.x, size.y))), 0.0, float(v.hizMips - 1));
    Texture2D<float> pyramid = gTexturesFloat[NonUniformResourceIndex(v.hizTexture)];
    float depth = pyramid.SampleLevel(gSamplers[NonUniformResourceIndex(v.hizSampler)], (aabb.xy + aabb.zw) * 0.5, level);
    float sphereDepth = v.nearPlane / (c.z - radius);
    return sphereDepth < depth;
}

// Per-pixel noise in [0, 1) that changes every frame; TAA averages it away.
// Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare" (2014).
float interleavedGradientNoise(float2 pixel, uint frame)
{
    pixel += float(frame % 64) * 5.588238;
    return frac(52.9829189 * frac(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

// Reverse-Z with an infinite far plane: depth = near / viewZ.
float linearDepth(float depth, float nearPlane)
{
    return depth > 0.0 ? nearPlane / depth : 1e9;
}

float luminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// A triangle that covers the whole screen: vertex ids 0, 1, 2 -> uv (0,0), (2,0), (0,2).
struct FullscreenOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // (0,0) top-left
};

FullscreenOut fullscreenTriangle(uint vertexId, float depth)
{
    FullscreenOut o;
    o.uv = float2((vertexId << 1) & 2, vertexId & 2);
    o.position = float4(o.uv.x * 2.0 - 1.0, 1.0 - o.uv.y * 2.0, depth, 1.0);
    return o;
}

// Transpose of the inverse of the upper 3x3, up to scale: transforms normals correctly under non-uniform scale.
// m[row][col] in Slang, whatever the memory layout.
float3x3 cofactor(float4x4 m)
{
    float3 a0 = float3(m[0][0], m[1][0], m[2][0]); // column 0
    float3 a1 = float3(m[0][1], m[1][1], m[2][1]);
    float3 a2 = float3(m[0][2], m[1][2], m[2][2]);
    // The cofactor matrix's columns are cross products of pairs of columns.
    float3 k0 = cross(a1, a2);
    float3 k1 = cross(a2, a0);
    float3 k2 = cross(a0, a1);
    return float3x3(k0.x, k1.x, k2.x, // the constructor takes rows
                    k0.y, k1.y, k2.y,
                    k0.z, k1.z, k2.z);
}
