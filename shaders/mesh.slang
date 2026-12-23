// Forward shading: the main pass draws every visible triangle again (after the depth prepass) and
// lights it in the fragment shader. Used when the visibility buffer is off or unavailable (no mesh
// shaders); the lighting itself is shared with the material resolve (core/Shading.slang).
// The fragment shaders here are used by both draw paths; the vertex shaders are the indirect-draw
// path (meshlet_task.slang, meshlet.slang, meshlet_depth.slang: the mesh shader path).

#include "core/Geometry.slang"
#include "core/Shading.slang"

// Indirect draws come from a culling shader: one non-indexed draw per visible Draw, with
// firstInstance = the draw's index. The vertex shader pulls its index from the draw's index
// buffer itself, so draws of different models (different buffers) fit in one indirect call.
// (SV_Vulkan* = the raw Vulkan values; SV_VertexID/SV_InstanceID would subtract the bases.)
Vertex pullVertex(Draw draw, uint vertexId)
{
    return draw.vertices[draw.indices[draw.firstIndex + vertexId] + draw.firstVertex];
}

[shader("vertex")]
VSOut vsMain(uint vertexId : SV_VulkanVertexID, uint drawIndex : SV_VulkanInstanceID)
{
    Draw draw = pc.draws[drawIndex];
    return mainVertex(draw, pullVertex(draw, vertexId), drawIndex, drawIndex);
}

struct MainOut {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1; // uv-space motion since last frame (TAA)
};

[shader("fragment")]
MainOut psMain(VSOut input, bool frontFace : SV_IsFrontFace)
{
    FrameData frame = *pc.frame;
    Draw draw = pc.draws[input.drawIndex];
    Material m = draw.materials[draw.materialIndex];

    ShadingPoint p;
    p.worldPos = input.worldPos;
    p.posDx = ddx(input.worldPos);
    p.posDy = ddy(input.worldPos);
    p.normal = normalize(input.normal);
    if (!frontFace) {
        p.normal = -p.normal; // double-sided materials: light the back face as its own surface
    }
    p.uv = input.uv;
    p.uvDx = ddx(input.uv);
    p.uvDy = ddy(input.uv);
    p.pixel = input.position.xy;
    p.cluster = input.cluster;
    p.triangle = input.cluster; // no triangle ids here: the Triangles view shows meshlets
    p.lodLevel = input.lodLevel;

    if ((m.flags & MATERIAL_ALPHA_MASK) != 0 &&
        sampleMaterial(m.baseColorTexture, frame.linearSampler, p).a * m.baseColorFactor.a < m.alphaCutoff) {
        discard;
    }

    MainOut o;
    o.color = float4(shadePoint(frame, m, p), 1.0);
    float2 curr = input.currClip.xy / input.currClip.w;
    float2 prev = input.prevClip.xy / input.prevClip.w;
    o.velocity = (curr - prev) * float2(0.5, -0.5);
    return o;
}

// ---------------------------------------------------------------------------------------------
// Depth only: the depth prepass (camera) and shadow cascades (sun).
// ---------------------------------------------------------------------------------------------

// Camera depth prepass, or a shadow cascade (pc.cascade).
[shader("vertex")]
DepthOut vsDepth(uint vertexId : SV_VulkanVertexID, uint drawIndex : SV_VulkanInstanceID)
{
    Draw draw = pc.draws[drawIndex];
    return depthVertex(draw, pullVertex(draw, vertexId), drawIndex);
}

// Only used for alpha-masked materials (leaves, fences), so their holes stay open.
[shader("fragment")]
void psDepthMasked(DepthOut input)
{
    Draw draw = pc.draws[input.drawIndex];
    Material m = draw.materials[draw.materialIndex];
    float alpha = sampleTexture(m.baseColorTexture, pc.frame->linearSampler, input.uv).a * m.baseColorFactor.a;
    if (alpha < m.alphaCutoff) {
        discard;
    }
}
