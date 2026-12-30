#include "ember/runtime/EngineDesc.h"

#include <doctest/doctest.h>

using namespace ember;
using namespace ember::runtime;

TEST_CASE("engine flags fill the desc; the rest goes to the app in order")
{
    const char* argv[] = {"app.exe", "--stress", "64",  "--capture", "out.png",       "--frames",    "300", "--hdr",
                          "--view",  "11",       "--no-occlusion", "--no-vsync", "--lod-error", "4.5"};
    EngineDesc desc;
    const std::vector<std::string> rest = parseEngineArgs(14, argv, desc);

    CHECK(rest == std::vector<std::string>{"--stress", "64", "--hdr"});
    CHECK(desc.capture.enabled());
    CHECK(desc.capture.path == "out.png");
    CHECK(desc.capture.frames == 300);
    CHECK(desc.render.debugView == render::DebugView::Triangles);
    CHECK_FALSE(desc.render.occlusionCulling);
    CHECK_FALSE(desc.vsync);
    CHECK(desc.render.lodErrorPixels == 4.5f);
    CHECK(desc.render.meshShaders); // untouched flags keep their defaults
    CHECK(desc.render.clusterLod);
    CHECK(desc.validation);
}

TEST_CASE("an engine flag missing its value is left for the app to report")
{
    const char* argv[] = {"app.exe", "--capture"};
    EngineDesc desc;
    CHECK(parseEngineArgs(2, argv, desc) == std::vector<std::string>{"--capture"});
    CHECK_FALSE(desc.capture.enabled());
}

TEST_CASE("no arguments")
{
    const char* argv[] = {"app.exe"};
    EngineDesc desc;
    CHECK(parseEngineArgs(1, argv, desc).empty());
}
