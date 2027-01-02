#pragma once

// Ray queries against the ray tracing scene (engine/render/src/RayTracing.h): FrameData::scene is
// this frame's TLAS, and FrameData::rtInstances says what each instance is made of. Geometry is the
// models' fixed-detail proxies; alpha-masked materials are tested in the query loop.

#include "core/Common.slang"

struct RtHit {
    float t;          // distance along the (normalized) direction; < 0: missed
    uint instance;    // RtInstance index (the TLAS instance's customIndex)
    uint geometry;    // RtInstance::geometries index
    uint primitive;   // triangle within the geometry
    float2 barycentrics;
    bool frontFace;
    float3x4 objectToWorld;
};

// What a hit point looks like, enough to shade it simply (GI, shadows, the debug view).
struct RtSurface {
    float3 position; // world space
    float3 normal;   // world space, interpolated, facing the ray
    bool backFace;   // the ray hit the back of a single-sided surface (it started inside something)
    float2 uv;
    Material material;
};

bool rtEnabled(FrameData frame)
{
    return frame.scene != NO_TEXTURE;
}

uint3 rtTriangle(RtInstance instance, RtGeometry geometry, uint primitive)
{
    uint first = geometry.firstIndex + primitive * 3;
    return uint3(instance.indices[first], instance.indices[first + 1], instance.indices[first + 2]);
}

float3 rtWeights(float2 barycentrics)
{
    return float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
}

// Masked materials: does the candidate triangle's texel pass the alpha test?
bool rtAlphaTest(FrameData frame, uint instanceIndex, uint geometryIndex, uint primitive, float2 barycentrics)
{
    RtInstance instance = frame.rtInstances[instanceIndex];
    RtGeometry geometry = instance.geometries[geometryIndex];
    Material m = instance.materials[geometry.material];
    uint3 tri = rtTriangle(instance, geometry, primitive);
    float3 w = rtWeights(barycentrics);
    float2 uv = instance.vertices[tri.x].uv * w.x + instance.vertices[tri.y].uv * w.y + instance.vertices[tri.z].uv * w.z;
    float alpha = m.baseColorFactor.a * sampleTextureLevel(m.baseColorTexture, frame.linearSampler, uv, 0).a;
    return alpha >= m.alphaCutoff;
}

// The closest hit along the ray within [tMin, tMax].
RtHit rtTraceClosest(FrameData frame, float3 origin, float3 direction, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScenes[frame.scene], RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            rtAlphaTest(frame, q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics())) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    RtHit hit;
    hit.t = -1.0;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        hit.t = q.CommittedRayT();
        hit.instance = q.CommittedInstanceID();
        hit.geometry = q.CommittedGeometryIndex();
        hit.primitive = q.CommittedPrimitiveIndex();
        hit.barycentrics = q.CommittedTriangleBarycentrics();
        hit.frontFace = q.CommittedTriangleFrontFace();
        hit.objectToWorld = q.CommittedObjectToWorld3x4();
    }
    return hit;
}

// Anything between? (shadow rays: the first opaque hit ends the query)
bool rtOccluded(FrameData frame, float3 origin, float3 direction, float tMin, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScenes[frame.scene], RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            rtAlphaTest(frame, q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(),
                        q.CandidateTriangleBarycentrics())) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

RtSurface rtSurface(FrameData frame, RtHit hit, float3 direction)
{
    RtInstance instance = frame.rtInstances[hit.instance];
    RtGeometry geometry = instance.geometries[hit.geometry];
    uint3 tri = rtTriangle(instance, geometry, hit.primitive);
    Vertex a = instance.vertices[tri.x];
    Vertex b = instance.vertices[tri.y];
    Vertex c = instance.vertices[tri.z];
    float3 w = rtWeights(hit.barycentrics);

    RtSurface s;
    s.position = mul(hit.objectToWorld, float4(a.position * w.x + b.position * w.y + c.position * w.z, 1.0));
    // Normals by the inverse transpose; the adjugate of the 3x3 part does it up to a scale.
    float3x3 m = (float3x3)hit.objectToWorld;
    float3x3 cofactor = float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
    float3 n = a.normal * w.x + b.normal * w.y + c.normal * w.z;
    s.normal = normalize(mul(transpose(cofactor), n));
    // glTF front faces wind counter-clockwise: the geometric normal says which side was hit.
    float3 geometric = mul(transpose(cofactor), cross(b.position - a.position, c.position - a.position));
    if (determinant(m) < 0.0) {
        geometric = -geometric; // a mirroring transform flips the winding
    }
    s.material = instance.materials[geometry.material];
    s.backFace = dot(geometric, direction) > 0.0 && (s.material.flags & MATERIAL_DOUBLE_SIDED) == 0;
    if (dot(s.normal, direction) > 0.0) {
        s.normal = -s.normal; // face the ray (double-sided surfaces, or the inside of a wall)
    }
    s.uv = a.uv * w.x + b.uv * w.y + c.uv * w.z;
    return s;
}

// Base color at the hit (mip 0: rays have no footprint here).
float3 rtBaseColor(FrameData frame, RtSurface s)
{
    return s.material.baseColorFactor.rgb * sampleTextureLevel(s.material.baseColorTexture, frame.linearSampler, s.uv, 0).rgb;
}

float3 rtEmissive(FrameData frame, RtSurface s)
{
    return s.material.emissiveFactor * sampleTextureLevel(s.material.emissiveTexture, frame.linearSampler, s.uv, 0).rgb;
}
