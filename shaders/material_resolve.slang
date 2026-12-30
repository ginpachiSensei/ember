// Material resolve: turns the visibility buffer into the lit HDR image and motion vectors.
// One thread per pixel, after every pass that rasterizes the camera view.
//
// A pixel of the visibility buffer only says "triangle t of visible cluster s" (packVisibility in
// Common.slang). From that the resolve
//   1. finds the triangle's three vertices (visible cluster -> draw + meshlet -> vertex indices),
//   2. projects them exactly as the visibility pass did, and finds where the pixel center lies in
//      the triangle: perspective-correct barycentrics, plus how they change one pixel right / down,
//   3. interpolates position, normal and uv (and their screen-space derivatives) with them,
//   4. shades the point with the same code as forward shading (core/Shading.slang).
// Each pixel is shaded exactly once, however many triangles overlapped it, and the cost of the
// geometry passes no longer depends on how expensive the materials are. Every material here shares
// one shader (the parameters are data), so a single pass resolves them all; engines with many
// material shaders sort the pixels by material first (UE5's Nanite does that with material tiles).
//
// References: Burns & Hunt, "The Visibility Buffer: A Cache-Friendly Approach to Deferred Shading"
// (JCGT 2013); Schied & Dachsbacher, "Deferred Attribute Interpolation for Memory-Efficient
// Deferred Shading" (HPG 2015); Karis, "Nanite: A Deep Dive" (SIGGRAPH 2021).

#include "core/Shading.slang"
#include "core/Sky.slang"

struct ResolvePush {
    FrameData* frame;
    Draw* draws;
    uint* clusters;  // the visible cluster list
    uint visibility; // sampled index: the visibility buffer (R32 uint)
    uint hdr;        // storage index: lit color
    uint velocity;   // storage index: motion vectors (TAA)
    uint pad;
    uint2 size;
};
[[vk::push_constant]] ResolvePush pc;

// Perspective-correct barycentrics of a pixel, and their change one pixel right (dx) and down (dy).
struct Barycentrics {
    float3 value;
    float3 dx;
    float3 dy;
};

// Olano & Greer, "Triangle Scan Conversion using 2D Homogeneous Coordinates" (1997). In clip space,
// q = M^-1 (x, y, 1), with the columns of M the vertices' (x, y, w), is linear across the screen and
// proportional to the perspective-correct barycentrics. Rows of M^-1 are cross products of the
// columns (up to 1 / det(M), which cancels when q is normalized). No division by w per vertex, so
// triangles that cross the near plane (w <= 0 at a vertex) still come out right.
Barycentrics barycentrics(float4 c0, float4 c1, float4 c2, float2 ndc, float2 size)
{
    float3 r0 = cross(c1.xyw, c2.xyw);
    float3 r1 = cross(c2.xyw, c0.xyw);
    float3 r2 = cross(c0.xyw, c1.xyw);
    float3 q = float3(dot(r0, float3(ndc, 1.0)), dot(r1, float3(ndc, 1.0)), dot(r2, float3(ndc, 1.0)));
    float3 qPerX = float3(r0.x, r1.x, r2.x); // change of q per unit of NDC x
    float3 qPerY = float3(r0.y, r1.y, r2.y);

    // One pixel right is +2/width in NDC; one pixel down is -2/height (NDC y points up).
    // These are differences across one pixel, as a 2x2 pixel quad gives a fragment shader's ddx/ddy.
    float3 qRight = q + qPerX * (2.0 / size.x);
    float3 qDown = q - qPerY * (2.0 / size.y);

    Barycentrics b;
    b.value = q / (q.x + q.y + q.z);
    b.dx = qRight / (qRight.x + qRight.y + qRight.z) - b.value;
    b.dy = qDown / (qDown.x + qDown.y + qDown.z) - b.value;
    return b;
}

float3 interpolate(float3 weights, float3 a, float3 b, float3 c)
{
    return weights.x * a + weights.y * b + weights.z * c;
}

float2 interpolate(float3 weights, float2 a, float2 b, float2 c)
{
    return weights.x * a + weights.y * b + weights.z * c;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csResolve(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size)) {
        return;
    }
    FrameData frame = *pc.frame;
    float2 pixel = float2(id.xy) + 0.5; // the rasterizer samples pixel centers
    float2 ndc = float2(pixel.x / float(pc.size.x) * 2.0 - 1.0, 1.0 - pixel.y / float(pc.size.y) * 2.0);
    RWTexture2D<float4> hdrOut = gStorage[pc.hdr];
    RWTexture2D<float4> velocityOut = gStorage[pc.velocity];

    uint vis = gTexturesUint[pc.visibility].Load(int3(id.xy, 0));
    if (vis == 0) {
        hdrOut[id.xy] = float4(backgroundColor(frame, ndc), 1.0);
        velocityOut[id.xy] = 0.0; // TAA reprojects background pixels from the camera motion instead
        return;
    }

    // 1. Which triangle, and its vertices.
    VisibleCluster cluster = clusterEntries(pc.clusters)[visibilitySlot(vis)];
    uint triangle = visibilityTriangle(vis);
    Draw draw = pc.draws[cluster.drawIndex];
    bool software = (cluster.meshletIndex & CLUSTER_SOFTWARE) != 0; // drawn by sw_raster.slang
    uint meshletIndex = cluster.meshletIndex & CLUSTER_MESHLET_MASK;
    Meshlet m = loadMeshlet(draw, meshletIndex);
    uint3 corner = meshletTriangle(draw, m, triangle);
    Vertex v0 = meshletVertex(draw, m, corner.x);
    Vertex v1 = meshletVertex(draw, m, corner.y);
    Vertex v2 = meshletVertex(draw, m, corner.z);

    // 2. Project them the way the visibility pass did (depthVertex in core/Geometry.slang).
    float4 world0 = mul(draw.model, float4(v0.position, 1.0));
    float4 world1 = mul(draw.model, float4(v1.position, 1.0));
    float4 world2 = mul(draw.model, float4(v2.position, 1.0));
    Barycentrics b = barycentrics(mul(frame.viewProj, world0), mul(frame.viewProj, world1),
                                  mul(frame.viewProj, world2), ndc, float2(pc.size));

    // 3. Interpolate the attributes.
    ShadingPoint p;
    p.worldPos = interpolate(b.value, world0.xyz, world1.xyz, world2.xyz);
    p.posDx = interpolate(b.dx, world0.xyz, world1.xyz, world2.xyz);
    p.posDy = interpolate(b.dy, world0.xyz, world1.xyz, world2.xyz);
    float3x3 normalMatrix = cofactor(draw.model);
    p.normal = normalize(interpolate(b.value, mul(normalMatrix, v0.normal), mul(normalMatrix, v1.normal),
                                     mul(normalMatrix, v2.normal)));
    // The rasterizer's front face: counter-clockwise as seen from the eye (glTF), which in world
    // space means the triangle's winding normal points towards the camera.
    float3 faceNormal = cross(world1.xyz - world0.xyz, world2.xyz - world0.xyz);
    if (dot(faceNormal, frame.cameraPosition - world0.xyz) < 0.0) {
        p.normal = -p.normal; // a double-sided material seen from behind
    }
    p.uv = interpolate(b.value, v0.uv, v1.uv, v2.uv);
    p.uvDx = interpolate(b.dx, v0.uv, v1.uv, v2.uv);
    p.uvDy = interpolate(b.dy, v0.uv, v1.uv, v2.uv);
    p.pixel = pixel;
    p.cluster = cluster.drawIndex * 4096 + meshletIndex; // same ids as forward's meshlet view
    p.triangle = p.cluster * 128 + triangle;
    p.lodLevel = draw.meshletLods[meshletIndex].level;
    p.screenAo = true;

    // 4. Shade.
    Material material = draw.materials[draw.materialIndex];
    hdrOut[id.xy] = float4(shadePoint(frame, material, p), 1.0);

    // Motion vectors: where this surface point was last frame (its object may have moved too).
    float3 prev0 = mul(draw.prevModel, float4(previousPosition(draw, meshletVertexIndex(draw, m, corner.x), v0.position), 1.0)).xyz;
    float3 prev1 = mul(draw.prevModel, float4(previousPosition(draw, meshletVertexIndex(draw, m, corner.y), v1.position), 1.0)).xyz;
    float3 prev2 = mul(draw.prevModel, float4(previousPosition(draw, meshletVertexIndex(draw, m, corner.z), v2.position), 1.0)).xyz;
    float4 currClip = mul(frame.viewProjNoJitter, float4(p.worldPos, 1.0));
    float4 prevClip = mul(frame.prevViewProjNoJitter, float4(interpolate(b.value, prev0, prev1, prev2), 1.0));
    float2 motion = (currClip.xy / currClip.w - prevClip.xy / prevClip.w) * float2(0.5, -0.5);
    velocityOut[id.xy] = float4(motion, 0.0, 0.0);
    if (frame.debugView == DEBUG_VIEW_MOTION) {
        hdrOut[id.xy] = float4(motionColor(frame, motion), 1.0);
    } else if (frame.debugView == DEBUG_VIEW_RASTERIZER) {
        hdrOut[id.xy] = float4(rasterizerColor(frame, p, software), 1.0);
    }
}
