#include "ember/runtime/EngineDesc.h"

#include <cstdlib>

namespace ember::runtime {

std::vector<std::string> parseEngineArgs(int argc, const char* const* argv, EngineDesc& desc)
{
    std::vector<std::string> rest;
    auto parseDisplay = [](const std::string& text) {
        return text == "off" ? platform::WindowDesc::kOffscreen : std::stoi(text);
    };
#if defined(_MSC_VER)
    char* display = nullptr;
    size_t length = 0;
    if (_dupenv_s(&display, &length, "EMBER_DISPLAY") == 0 && display) {
        if (*display) {
            desc.display = parseDisplay(display);
        }
        std::free(display);
    }
#else
    if (const char* display = std::getenv("EMBER_DISPLAY"); display && *display) {
        desc.display = parseDisplay(display);
    }
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--capture" && hasValue) {
            desc.capture.path = argv[++i];
        } else if (arg == "--frames" && hasValue) {
            desc.capture.frames = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--capture-ui") {
            desc.capture.includeUi = true;
        } else if (arg == "--no-validation") {
            desc.validation = false;
        } else if (arg == "--no-vsync") {
            desc.vsync = false;
        } else if (arg == "--gpu-times") {
            desc.logGpuTimes = true;
        } else if (arg == "--view" && hasValue) {
            desc.render.debugView = static_cast<render::DebugView>(std::stoul(argv[++i]));
        } else if (arg == "--no-mesh-shaders") {
            desc.render.meshShaders = false;
        } else if (arg == "--no-visibility-buffer") {
            desc.render.visibilityBuffer = false;
        } else if (arg == "--no-occlusion") {
            desc.render.occlusionCulling = false;
        } else if (arg == "--no-frustum") {
            desc.render.frustumCulling = false;
        } else if (arg == "--no-lod") {
            desc.render.clusterLod = false;
        } else if (arg == "--lod-error" && hasValue) {
            desc.render.lodErrorPixels = std::stof(argv[++i]);
        } else if (arg == "--no-streaming") {
            desc.render.clusterStreaming = false;
        } else if (arg == "--streaming-pool-mb" && hasValue) {
            desc.render.streamingPoolMb = std::stof(argv[++i]);
        } else if (arg == "--no-sw-raster") {
            desc.render.softwareRaster = false;
        } else if (arg == "--sw-raster-px" && hasValue) {
            desc.render.swRasterPixels = std::stof(argv[++i]);
        } else if (arg == "--no-meshlet-culling") {
            desc.render.meshletCulling = false;
        } else if (arg == "--no-async-compute") {
            desc.render.asyncCompute = false;
        } else if (arg == "--display" && hasValue) {
            desc.display = parseDisplay(argv[++i]);
        } else if (arg == "--remote" && hasValue) {
            const unsigned long port = std::stoul(argv[++i]);
            if (port <= 65535) {
                desc.remotePort = static_cast<u16>(port);
            } else {
                rest.insert(rest.end(), {arg, argv[i]}); // the app reports it
            }
        } else if (arg == "--remote-exit") {
            desc.remoteExit = true;
        } else if (arg == "--no-ssgi") {
            desc.render.ssgi = false;
        } else if (arg == "--no-ddgi") {
            desc.render.ddgi = false;
        } else if (arg == "--no-ddgi-relocation") {
            desc.render.ddgiRelocation = false;
        } else if (arg == "--ddgi-rays" && hasValue) {
            desc.render.ddgiRaysPerProbe = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--ddgi-cascades" && hasValue) {
            desc.render.ddgiCascades = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--ddgi-spacing" && hasValue) {
            desc.render.ddgiSpacing = std::stof(argv[++i]);
        } else if (arg == "--ddgi-hysteresis" && hasValue) {
            desc.render.ddgiHysteresis = std::stof(argv[++i]);
        } else if (arg == "--no-taa") {
            desc.render.taa = false;
        } else {
            rest.push_back(arg);
        }
    }
    return rest;
}

} // namespace ember::runtime
