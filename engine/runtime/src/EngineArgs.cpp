#include "ember/runtime/EngineDesc.h"

namespace ember::runtime {

std::vector<std::string> parseEngineArgs(int argc, const char* const* argv, EngineDesc& desc)
{
    std::vector<std::string> rest;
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
            desc.render.streamingPoolMb = static_cast<u32>(std::stoul(argv[++i]));
        } else if (arg == "--no-sw-raster") {
            desc.render.softwareRaster = false;
        } else if (arg == "--sw-raster-px" && hasValue) {
            desc.render.swRasterPixels = std::stof(argv[++i]);
        } else if (arg == "--no-meshlet-culling") {
            desc.render.meshletCulling = false;
        } else if (arg == "--no-async-compute") {
            desc.render.asyncCompute = false;
        } else if (arg == "--no-taa") {
            desc.render.taa = false;
        } else {
            rest.push_back(arg);
        }
    }
    return rest;
}

} // namespace ember::runtime
