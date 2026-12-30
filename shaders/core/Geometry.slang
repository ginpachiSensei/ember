#pragma once

// What the vertex stage of a mesh draw outputs, shared by the two ways of drawing:
// vertex shaders fed by indirect draws (mesh.slang) and task + mesh shaders (meshlet_task.slang,
// meshlet.slang, meshlet_depth.slang).
// Both build their vertices with the functions here, so the depth prepass and the main pass
// compute bit-identical positions (the main pass tests GreaterEqual against the prepass depth).

#include "core/Common.slang"

[[vk::push_constant]] DrawPush pc;

struct VSOut {
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float2 uv : TEXCOORD0;
    float4 currClip : TEXCOORD1; // without jitter, for motion vectors
    float4 prevClip : TEXCOORD2;
    nointerpolation uint drawIndex : TEXCOORD3;
    nointerpolation uint cluster : TEXCOORD4; // meshlet (or draw) id, for the debug view
    nointerpolation uint lodLevel : TEXCOORD5; // the meshlet's LOD level, for the debug view
};

struct DepthOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint drawIndex : TEXCOORD1;
};

float4 clipPosition(float4x4 viewProj, float4 world)
{
    return mul(viewProj, world);
}

// prevPosition: where the vertex was last frame in object space (moves when skinned).
VSOut mainVertex(Draw draw, Vertex v, float3 prevPosition, uint drawIndex, uint cluster)
{
    float4 world = mul(draw.model, float4(v.position, 1.0));
    float4 prevWorld = mul(draw.prevModel, float4(prevPosition, 1.0));
    VSOut o;
    o.position = clipPosition(pc.frame->viewProj, world);
    o.worldPos = world.xyz;
    o.normal = mul(cofactor(draw.model), v.normal);
    o.uv = v.uv;
    o.currClip = mul(pc.frame->viewProjNoJitter, world);
    o.prevClip = mul(pc.frame->prevViewProjNoJitter, prevWorld);
    o.drawIndex = drawIndex;
    o.cluster = cluster;
    o.lodLevel = 0; // (mesh shaders fill it in)
    return o;
}

// Camera depth prepass, or a shadow cascade (pc.cascade).
DepthOut depthVertex(Draw draw, Vertex v, uint drawIndex)
{
    float4 world = mul(draw.model, float4(v.position, 1.0));
    float4x4 viewProj = pc.cascade == NO_CASCADE ? pc.frame->viewProj : pc.frame->cascadeViewProj[pc.cascade];
    DepthOut o;
    o.position = clipPosition(viewProj, world);
    o.uv = v.uv;
    o.drawIndex = drawIndex;
    return o;
}
