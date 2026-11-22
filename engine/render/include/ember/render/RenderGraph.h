#pragma once

// Render graph (a.k.a. frame graph): each frame, the renderer describes its passes and the resources
// they read and write, then the graph works out everything the GPU needs to run them correctly:
//
//   1. Culling: passes whose results nobody uses are dropped.
//   2. Barriers: each pass's resources are moved into the right state just before it runs.
//   3. Transient memory aliasing: textures that only live inside the frame are placed in one heap,
//      and resources whose lifetimes don't overlap share the same memory.
//   4. Queues: passes marked AsyncCompute run on the compute queue, overlapping graphics work.
//      The graph splits the frame into submissions and connects them with semaphores.
//
// Usage, every frame:
//
//   graph.reset();
//   RGTexture backbuffer = graph.importTexture("Backbuffer", device.backbuffer());
//   RGTexture hdr = ...;
//   graph.addPass("Tonemap", RGQueue::Graphics,
//       [&](RGBuilder& b) { b.read(hdr); b.colorAttachment(backbuffer, LoadOp::DontCare); },
//       [=](RGContext& ctx) { ... ctx.cmd.draw(3); });
//   graph.compile();
//   graph.execute(mainCommandList);
//
// The setup lambda runs immediately. The execute lambda runs inside execute(), so whatever it
// captures must stay alive until then. Captures are copied when the lambda is created, which is
// before setup runs: a handle that the pass's own execute needs must be created beforehand with
// RenderGraph::createTexture/createBuffer, not with RGBuilder inside setup. It's stored in per-frame scratch memory and never destroyed,
// so it must be trivially destructible: capture handles, pointers and references, not containers.
//
// References: O'Donnell, "FrameGraph: Extensible Rendering Architecture in Frostbite" (GDC 2017);
// Wihlidal, "Halcyon + Vulkan" (Munich Vulkan Meetup 2018); UE5's RDG (Render Dependency Graph).

#include "ember/core/Math.h"
#include "ember/core/Memory.h"
#include "ember/rhi/Device.h"

#include <array>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ember::render {

// A resource inside one frame's graph. Only valid until the next reset().
struct RGTexture {
    u32 index = ~0u;
    bool isValid() const { return index != ~0u; }
    friend bool operator==(RGTexture, RGTexture) = default;
};

struct RGBuffer {
    u32 index = ~0u;
    bool isValid() const { return index != ~0u; }
    friend bool operator==(RGBuffer, RGBuffer) = default;
};

enum class RGQueue : u8 { Graphics, AsyncCompute };

struct RGTextureDesc {
    u32 width = 1;
    u32 height = 1;
    u32 mipLevels = 1;
    rhi::TextureType type = rhi::TextureType::Texture2D;
    rhi::Format format = rhi::Format::RGBA8Unorm;
};

class RenderGraph;

// Handed to a pass's execute function: the command list and the GPU resources behind graph handles.
class RGContext {
public:
    rhi::CommandList& cmd;

    rhi::TextureHandle texture(RGTexture texture) const;
    rhi::BufferHandle buffer(RGBuffer buffer) const;
    u32 sampledIndex(RGTexture texture) const;               // bindless index for sampling
    u32 storageIndex(RGTexture texture, u32 mip = 0) const;  // bindless index for storage writes
    u64 address(RGBuffer buffer) const;                      // device address

private:
    friend class RenderGraph;
    RGContext(rhi::CommandList& list, const RenderGraph& graph)
        : cmd(list)
        , m_graph(graph)
    {
    }
    const RenderGraph& m_graph;
};

// Handed to a pass's setup function: declares what the pass creates, reads and writes.
// Every resource the execute function touches must be declared here, or it gets no barriers.
class RGBuilder {
public:
    RGTexture createTexture(const char* name, const RGTextureDesc& desc);
    RGBuffer createBuffer(const char* name, u64 size);

    // Shader access. The state also tells the graph which usage flags transient textures need.
    void read(RGTexture texture, rhi::ResourceState state = rhi::ResourceState::ShaderRead);
    void write(RGTexture texture, rhi::ResourceState state = rhi::ResourceState::ShaderReadWrite);
    void read(RGBuffer buffer, rhi::ResourceState state = rhi::ResourceState::ShaderRead);
    void write(RGBuffer buffer, rhi::ResourceState state = rhi::ResourceState::ShaderReadWrite);

    // Raster passes: the graph begins rendering with these attachments before execute and ends it after.
    void colorAttachment(RGTexture texture, rhi::LoadOp load = rhi::LoadOp::Clear, vec4 clear = vec4(0.0f));
    void depthAttachment(RGTexture texture, rhi::LoadOp load = rhi::LoadOp::Clear, f32 clear = 0.0f);

    // Keeps the pass even if nothing reads what it writes (e.g. it writes to the CPU).
    void sideEffect();

private:
    friend class RenderGraph;
    RGBuilder(RenderGraph& graph, u32 pass)
        : m_graph(graph)
        , m_pass(pass)
    {
    }
    RenderGraph& m_graph;
    u32 m_pass;
};

// --- What the graph compiled into (for the editor, Graphviz and tests) -------------------------

struct RGPassInfo {
    const char* name = "";
    RGQueue queue = RGQueue::Graphics;
    bool culled = false;
    u32 batch = ~0u; // which submission it ended up in
};

struct RGResourceInfo {
    const char* name = "";
    bool imported = false;
    bool buffer = false;
    RGTextureDesc textureDesc;
    u64 size = 0;    // bytes (transient resources only)
    u64 offset = 0;  // position in the transient heap
    u32 firstPass = ~0u; // lifetime, as pass indices; ~0u = unused this frame
    u32 lastPass = 0;
    bool aliasable = false; // may share memory (only used on the graphics queue)
};

struct RGBatchInfo {
    RGQueue queue = RGQueue::Graphics;
    std::vector<u32> passes;
    std::vector<u32> waitBatches; // batches of this frame it waits for (on the other queue)
    u32 externalWaits = 0;        // waits on earlier frames' work
    bool signals = false;         // another batch waits for it
    bool final = false;           // recorded into the frame's main command list
};

struct RGStats {
    u32 passes = 0;
    u32 culledPasses = 0;
    u32 batches = 0;
    u32 transientResources = 0;
    u64 transientBytes = 0;          // sum of all transient resource sizes
    u64 transientBytesAliased = 0;   // memory actually needed once aliased (heap high-water mark)
    u64 heapBytes = 0;               // size of the heap allocated for this frame slot
};

class RenderGraph {
public:
    explicit RenderGraph(rhi::Device* device); // nullptr: compile only, for tests
    ~RenderGraph();
    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    // --- Building (every frame) ----------------------------------------------------------------
    void reset();
    // A texture that lives outside the graph (persistent, or the backbuffer). Its writers are never culled.
    RGTexture importTexture(const char* name, rhi::TextureHandle texture);
    RGBuffer importBuffer(const char* name, rhi::BufferHandle buffer);
    // A transient resource, declared outside any pass (so execute lambdas can capture its handle).
    RGTexture createTexture(const char* name, const RGTextureDesc& desc);
    RGBuffer createBuffer(const char* name, u64 size);

    template <typename Setup, typename Execute>
    void addPass(const char* name, RGQueue queue, Setup&& setup, Execute&& execute)
    {
        using Fn = std::decay_t<Execute>;
        static_assert(std::is_trivially_destructible_v<Fn>,
                      "Pass execute functions are never destroyed: capture handles, pointers and references only");
        void* storage = m_passMemory.allocate(sizeof(Fn), alignof(Fn));
        EMBER_VERIFY(storage != nullptr);
        Fn* fn = new (storage) Fn(std::forward<Execute>(execute));
        RGBuilder builder(*this, beginPass(name, queue, fn, [](void* f, RGContext& ctx) { (*static_cast<Fn*>(f))(ctx); }));
        setup(builder);
    }

    // --- Compiling and running -----------------------------------------------------------------
    void compile(); // culling, lifetimes, memory aliasing, queue batches, physical resources
    // Records and submits every pass. The last graphics submission goes into `mainList` (the frame's
    // main list from Device::beginFrame), which endFrame submits. Call between beginFrame and endFrame.
    void execute(rhi::CommandList& mainList);

    // The GPU resource behind a handle (after compile).
    rhi::TextureHandle texture(RGTexture texture) const;
    rhi::BufferHandle buffer(RGBuffer buffer) const;

    // --- Inspection (valid after compile, until the next reset) -------------------------------
    std::span<const RGPassInfo> passes() const { return m_passInfo; }
    std::span<const RGResourceInfo> resources() const { return m_resourceInfo; }
    std::span<const RGBatchInfo> batches() const { return m_batchInfo; }
    const RGStats& stats() const { return m_stats; }
    std::string toGraphviz() const; // the graph in DOT format (render with Graphviz)

private:
    friend class RGBuilder;
    friend class RGContext;

    struct Access {
        u32 resource;
        rhi::ResourceState state;
        bool write;
    };
    struct Attachment {
        u32 resource = ~0u;
        rhi::LoadOp load = rhi::LoadOp::Clear;
        vec4 clear{0.0f};
    };
    struct Pass {
        const char* name;
        RGQueue queue;
        void* fn;
        void (*invoke)(void*, RGContext&);
        std::vector<Access> accesses; // attachments included
        std::array<Attachment, rhi::kMaxColorAttachments> colors;
        u32 colorCount = 0;
        Attachment depth;
        bool sideEffect = false;
        bool culled = false;
        u32 batch = ~0u;
    };
    struct Resource {
        const char* name;
        bool buffer = false;
        bool imported = false;
        RGTextureDesc textureDesc;
        u64 bufferSize = 0;
        rhi::TextureUsage textureUsage = rhi::TextureUsage::None;
        rhi::BufferUsage bufferUsage = rhi::BufferUsage::Storage;
        rhi::TextureHandle texture;
        rhi::BufferHandle bufferHandle;
        // Compiled:
        u32 firstPass = ~0u;
        u32 lastPass = 0;
        bool computeUse = false;
        bool aliasable = false;
        bool placed = false; // false for transient resources that didn't fit the heap's memory type
        u64 size = 0;
        u64 alignment = 1;
        u32 memoryTypeBits = ~0u;
        u64 offset = 0;
        rhi::ResourceState lastState = rhi::ResourceState::Undefined;
        std::vector<u32> aliasedBefore; // transient resources that used this memory earlier in the frame
        i32 lastWriter = -1;            // pass indices, for the next frame's cross-queue waits
        std::array<i32, 2> lastReaders{-1, -1};
    };
    // Work done on an imported resource in earlier frames (for cross-queue waits).
    struct ExternalUse {
        rhi::SyncPoint write;
        std::array<rhi::SyncPoint, 2> reads; // per RGQueue
        u64 lastFrame = 0;
    };
    struct Batch {
        RGQueue queue;
        std::vector<u32> passes;
        std::vector<u32> waitBatches;
        std::vector<rhi::SyncPoint> externalWaits;
        bool signals = false;
        bool final = false;
        rhi::CommandList* list = nullptr;
        rhi::SyncPoint signaled; // value kMainList for the final batch
    };
    // One cached physical resource in a frame slot's heap.
    struct CachedTexture {
        rhi::TextureDesc desc;
        u64 offset;
        bool placed;
        rhi::TextureHandle handle;
        bool used;
    };
    struct CachedBuffer {
        rhi::BufferDesc desc;
        u64 offset;
        bool placed;
        rhi::BufferHandle handle;
        bool used;
    };
    struct FrameMemory {
        rhi::HeapHandle heap;
        u64 size = 0;
        u32 memoryTypeBits = 0;
        std::vector<CachedTexture> textures;
        std::vector<CachedBuffer> buffers;
    };

    static constexpr u64 kMainList = ~0ull; // SyncPoint value: "the frame's main graphics list"

    u32 beginPass(const char* name, RGQueue queue, void* fn, void (*invoke)(void*, RGContext&));
    void addAccess(u32 pass, u32 resource, rhi::ResourceState state, bool write);
    u32 addResource(Resource resource);
    static u64 externalKey(const Resource& r);

    void cull();
    void computeLifetimes();
    void placeTransients();
    void buildBatches();
    void createPhysicalResources();
    void releaseFrameMemory(FrameMemory& memory);
    void fillInfo();
    void recordPass(u32 passIndex, rhi::CommandList& cmd);

    rhi::Device* m_device;
    LinearAllocator m_passMemory{256 * 1024, memory::Tag::Render};
    std::vector<Pass> m_passes;
    std::vector<Resource> m_resources;
    std::vector<Batch> m_batches;
    bool m_compiled = false;
    u64 m_heapSize = 0;           // transient memory this frame needs
    u32 m_heapTypeBits = ~0u;     // memory types every placed resource accepts
    u64 m_frame = 0;

    std::unordered_map<u64, ExternalUse> m_external;
    std::array<FrameMemory, rhi::kFramesInFlight> m_memory;

    std::vector<RGPassInfo> m_passInfo;
    std::vector<RGResourceInfo> m_resourceInfo;
    std::vector<RGBatchInfo> m_batchInfo;
    RGStats m_stats;
};

} // namespace ember::render
