#pragma once

#include "ember/core/Types.h"
#include "ember/platform/Window.h"
#include "ember/render/Renderer.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ember::runtime {

// An automated screenshot: render until every asset is loaded, save an image, quit.
struct CaptureDesc {
    std::filesystem::path path; // empty: run normally
    u32 frames = 5;             // frames to render once assets are loaded
    bool includeUi = false;

    bool enabled() const { return !path.empty(); }
};

struct EngineDesc {
    std::string title = "Ember";
    u32 width = 1600;
    u32 height = 900;
    // The display the window opens on (see platform::WindowDesc::display): --display <n>, or the
    // EMBER_DISPLAY environment variable. Default: wherever the OS puts it.
    i32 display = platform::WindowDesc::kAnyDisplay;

    // The app decides where its files are; the engine has no paths of its own.
    std::filesystem::path contentDir; // source assets, and fonts/ for the UI
    std::filesystem::path cookedDir;
    std::filesystem::path cookerExe;  // empty = no asset hot reload
    std::filesystem::path screenshotDir;

    bool validation = true; // Vulkan validation layer (Debug builds only)
    bool vsync = true;
    render::RenderSettings render; // the renderer's initial settings
    CaptureDesc capture;
    // Lets programs on this machine inspect and change the running world over TCP, e.g. the MCP server
    // in tools/mcp (see remote/Server.h). Unset: off. 0: any free port, written to the log.
    std::optional<u16> remotePort;
    bool remoteExit = false; // quit once the last remote client disconnects
    bool logGpuTimes = false; // log each pass's median GPU time at exit
};

// Applies the engine's command line flags to `desc` and returns the arguments it doesn't know, in
// order, for the app to parse. (argv[0] is skipped.)
//   --capture <file.png> render until assets are loaded, save a screenshot and exit
//   --frames <n>         frames to render before --capture (default 5)
//   --capture-ui         include the UI in the --capture screenshot
//   --no-validation      run Debug builds without the Vulkan validation layer
//   --no-vsync           present immediately; for benchmarks (with vsync an idle GPU clocks down)
//   --gpu-times          log each render pass's median GPU time at exit (frames after loading only)
//   --view <n>           debug view (0 lit, 1 base color, 2 normals, 3 roughness, 4 metallic, 5 AO, 6 shadow,
//                        7 cascades, 8 SSAO, 9 lights per cluster, 10 meshlets, 11 triangles, 12 LOD levels,
//                        13 motion vectors, 14 rasterizer)
//   --no-mesh-shaders    draw with vertex shaders + indirect draws even if mesh shaders are available
//   --no-visibility-buffer   forward shading (depth prepass + main pass) instead of visibility buffer + resolve
//   --no-occlusion       GPU frustum culling only (no two-pass Hi-Z occlusion culling)
//   --no-frustum         no frustum culling
//   --no-meshlet-culling no per-meshlet culling (task shader)
//   --no-lod             no cluster LOD: draw every mesh at full detail
//   --lod-error <px>     cluster LOD error threshold, in pixels (default 1)
//   --no-streaming       upload every model whole (no cluster page streaming)
//   --streaming-pool-mb <n>  cluster page pool size in MiB, fractions allowed (default 64)
//   --no-sw-raster       no software rasterizer: the hardware draws every triangle
//   --sw-raster-px <px>  software raster threshold: estimated triangle edge, in pixels (default 1)
//   --no-async-compute   run light culling, shadow culling and SSAO on the graphics queue
//   --display <n|off>    open the window on display n (-1 = the last) or off screen ("off"),
//                        without taking the focus; also EMBER_DISPLAY=<n|off>
//   --remote <port>      accept remote control from this machine (0 = any free port; see the log)
//   --remote-exit        quit when the remote control client disconnects
//   --no-ssgi            no screen-space GI (diffuse ambient from the irradiance map and SSAO)
//   --no-taa             no temporal anti-aliasing (and no jitter; also turns off screen-space GI)
std::vector<std::string> parseEngineArgs(int argc, const char* const* argv, EngineDesc& desc);

} // namespace ember::runtime
