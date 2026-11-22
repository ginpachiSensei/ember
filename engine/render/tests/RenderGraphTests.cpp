// Render graph compile logic, without a GPU (RenderGraph(nullptr) estimates memory sizes).

#include "ember/render/RenderGraph.h"

#include <doctest/doctest.h>

using namespace ember;
using namespace ember::render;
using rhi::Format;
using rhi::LoadOp;
using rhi::ResourceState;

namespace {

constexpr RGTextureDesc kBig{.width = 1024, .height = 1024, .format = Format::RGBA16Float};
constexpr RGTextureDesc kSmall{.width = 64, .height = 64, .format = Format::RGBA8Unorm};

rhi::TextureHandle fakeTexture(u32 index)
{
    return rhi::TextureHandle{index, 1};
}

auto noop = [](RGContext&) {};

const RGResourceInfo& resource(const RenderGraph& graph, RGTexture t)
{
    return graph.resources()[t.index];
}

} // namespace

TEST_CASE("RenderGraph culls passes whose output nobody uses")
{
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture output = graph.importTexture("Output", fakeTexture(0));
    RGTexture used;
    RGTexture unused;
    graph.addPass("Producer", RGQueue::Graphics, [&](RGBuilder& b) {
        used = b.createTexture("Used", kSmall);
        b.colorAttachment(used);
    }, noop);
    graph.addPass("Dead end", RGQueue::Graphics, [&](RGBuilder& b) {
        unused = b.createTexture("Unused", kSmall);
        b.colorAttachment(unused);
    }, noop);
    graph.addPass("Side effect", RGQueue::Graphics, [&](RGBuilder& b) { b.sideEffect(); }, noop);
    graph.addPass("Consumer", RGQueue::Graphics, [&](RGBuilder& b) {
        b.read(used);
        b.colorAttachment(output);
    }, noop);
    graph.compile();

    const auto passes = graph.passes();
    REQUIRE(passes.size() == 4);
    CHECK_FALSE(passes[0].culled);
    CHECK(passes[1].culled);
    CHECK_FALSE(passes[2].culled);
    CHECK_FALSE(passes[3].culled);
    CHECK(graph.stats().culledPasses == 1);
    CHECK(resource(graph, unused).firstPass == ~0u); // never allocated
}

TEST_CASE("RenderGraph aliases transients whose lifetimes don't overlap")
{
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture output = graph.importTexture("Output", fakeTexture(0));
    RGTexture a, b, x;
    graph.addPass("Write A", RGQueue::Graphics, [&](RGBuilder& builder) {
        a = builder.createTexture("A", kBig);
        builder.colorAttachment(a);
    }, noop);
    graph.addPass("A -> X", RGQueue::Graphics, [&](RGBuilder& builder) {
        x = builder.createTexture("X", kSmall);
        builder.read(a);
        builder.colorAttachment(x);
    }, noop);
    graph.addPass("Write B", RGQueue::Graphics, [&](RGBuilder& builder) {
        b = builder.createTexture("B", kBig);
        builder.colorAttachment(b);
    }, noop);
    graph.addPass("B + X -> Output", RGQueue::Graphics, [&](RGBuilder& builder) {
        builder.read(b);
        builder.read(x);
        builder.colorAttachment(output);
    }, noop);
    graph.compile();

    const RGResourceInfo& ra = resource(graph, a);
    const RGResourceInfo& rb = resource(graph, b);
    const RGResourceInfo& rx = resource(graph, x);
    CHECK(ra.firstPass == 0);
    CHECK(ra.lastPass == 1);
    CHECK(rb.firstPass == 2);
    CHECK(rx.lastPass == 3);
    // A is dead before B is born: same memory. X overlaps both, so it gets its own.
    CHECK(ra.offset == rb.offset);
    CHECK((rx.offset >= ra.offset + ra.size || rx.offset + rx.size <= ra.offset));
    CHECK(graph.stats().transientBytesAliased == ra.size + rx.size);
    CHECK(graph.stats().transientBytes == ra.size + rb.size + rx.size);
}

TEST_CASE("RenderGraph doesn't alias resources used by async compute")
{
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture output = graph.importTexture("Output", fakeTexture(0));
    RGTexture a, b;
    graph.addPass("Write A", RGQueue::Graphics, [&](RGBuilder& builder) {
        a = builder.createTexture("A", kBig);
        builder.colorAttachment(a);
    }, noop);
    graph.addPass("A -> Output", RGQueue::Graphics, [&](RGBuilder& builder) {
        builder.read(a);
        builder.colorAttachment(output);
    }, noop);
    graph.addPass("Compute B", RGQueue::AsyncCompute, [&](RGBuilder& builder) {
        b = builder.createTexture("B", kBig);
        builder.write(b);
    }, noop);
    graph.addPass("B -> Output", RGQueue::Graphics, [&](RGBuilder& builder) {
        builder.read(b);
        builder.colorAttachment(output, LoadOp::Load);
    }, noop);
    graph.compile();

    const RGResourceInfo& ra = resource(graph, a);
    const RGResourceInfo& rb = resource(graph, b);
    CHECK(ra.aliasable);
    CHECK_FALSE(rb.aliasable);
    CHECK(ra.offset != rb.offset);
    CHECK(graph.stats().transientBytesAliased == ra.size + rb.size);
}

TEST_CASE("RenderGraph splits batches where queues wait on each other")
{
    // Shadow (graphics) || bake (compute) -> main pass (graphics) needs both.
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture backbuffer = graph.importTexture("Backbuffer", fakeTexture(0));
    const RGTexture ibl = graph.importTexture("IBL", fakeTexture(1));
    RGTexture shadow;
    graph.addPass("Shadow", RGQueue::Graphics, [&](RGBuilder& b) {
        shadow = b.createTexture("Shadow map", {.width = 512, .height = 512, .format = Format::D32Float});
        b.depthAttachment(shadow);
    }, noop);
    graph.addPass("Bake", RGQueue::AsyncCompute, [&](RGBuilder& b) { b.write(ibl); }, noop);
    graph.addPass("Main", RGQueue::Graphics, [&](RGBuilder& b) {
        b.read(shadow);
        b.read(ibl);
        b.colorAttachment(backbuffer);
    }, noop);
    graph.compile();

    const auto batches = graph.batches();
    REQUIRE(batches.size() == 3);
    CHECK(batches[0].queue == RGQueue::Graphics);
    CHECK(batches[0].waitBatches.empty()); // the shadow pass doesn't wait: it overlaps the bake
    CHECK_FALSE(batches[0].final);
    CHECK(batches[1].queue == RGQueue::AsyncCompute);
    CHECK(batches[1].signals);
    CHECK(batches[2].queue == RGQueue::Graphics);
    CHECK(batches[2].final);
    REQUIRE(batches[2].waitBatches.size() == 1);
    CHECK(batches[2].waitBatches[0] == 1);
}

TEST_CASE("RenderGraph makes compute wait for the graphics work it reads")
{
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture output = graph.importTexture("Output", fakeTexture(0));
    const RGTexture result = graph.importTexture("Result", fakeTexture(1));
    RGTexture t;
    graph.addPass("Draw", RGQueue::Graphics, [&](RGBuilder& b) {
        t = b.createTexture("T", kSmall);
        b.colorAttachment(t);
    }, noop);
    graph.addPass("Process", RGQueue::AsyncCompute, [&](RGBuilder& b) {
        b.read(t);
        b.write(result);
    }, noop);
    graph.addPass("Present", RGQueue::Graphics, [&](RGBuilder& b) { b.colorAttachment(output); }, noop);
    graph.compile();

    const auto batches = graph.batches();
    REQUIRE(batches.size() == 3);
    CHECK(batches[0].signals);       // "Draw" is waited on, so its batch was closed...
    CHECK_FALSE(batches[0].final);
    CHECK(batches[1].waitBatches == std::vector<u32>{0});
    CHECK(batches[2].final);         // ...and "Present" went into a new one, the frame's main list
    CHECK(graph.passes()[2].batch == 2);
}

TEST_CASE("RenderGraph keeps one batch for a single-queue frame")
{
    RenderGraph graph(nullptr);
    graph.reset();
    const RGTexture output = graph.importTexture("Output", fakeTexture(0));
    RGTexture t;
    graph.addPass("A", RGQueue::Graphics, [&](RGBuilder& b) {
        t = b.createTexture("T", kSmall);
        b.colorAttachment(t);
    }, noop);
    graph.addPass("B", RGQueue::Graphics, [&](RGBuilder& b) {
        b.read(t);
        b.colorAttachment(output);
    }, noop);
    graph.compile();
    REQUIRE(graph.batches().size() == 1);
    CHECK(graph.batches()[0].final);
    CHECK(graph.batches()[0].passes.size() == 2);
    CHECK(graph.toGraphviz().find("digraph") != std::string::npos);
}
