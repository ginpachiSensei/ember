// Background: drawn after opaque meshes as a fullscreen triangle at the far plane (depth 0, reverse-Z),
// so it only covers pixels no mesh wrote to.

#include "core/Common.slang"
#include "core/Sky.slang"

struct SkyPush {
    FrameData* frame;
};
[[vk::push_constant]] SkyPush pc;

[shader("vertex")]
FullscreenOut vsMain(uint vertexId : SV_VertexID)
{
    return fullscreenTriangle(vertexId, 0.0);
}

struct SkyOut {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1; // 0: TAA reprojects sky pixels from the camera motion instead
};

[shader("fragment")]
SkyOut psMain(FullscreenOut input)
{
    float2 ndc = float2(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
    SkyOut o;
    o.color = float4(backgroundColor(*pc.frame, ndc), 1.0);
    o.velocity = 0.0;
    return o;
}
