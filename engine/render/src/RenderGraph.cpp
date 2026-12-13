#include "ember/render/RenderGraph.h"

#include "ember/core/Assert.h"
#include "ember/core/Log.h"
#include "ember/core/Profile.h"

#include <algorithm>
#include <format>

namespace ember::render {

using namespace rhi;

namespace {

constexpr u32 queueIndex(RGQueue queue)
{
    return static_cast<u32>(queue);
}

QueueType toQueueType(RGQueue queue)
{
    return queue == RGQueue::Graphics ? QueueType::Graphics : QueueType::Compute;
}

TextureUsage textureUsageFor(ResourceState state)
{
    switch (state) {
    case ResourceState::ShaderRead: return TextureUsage::Sampled;
    case ResourceState::ShaderReadWrite: return TextureUsage::Storage;
    case ResourceState::ColorAttachment: return TextureUsage::ColorAttachment;
    case ResourceState::DepthAttachment: return TextureUsage::DepthAttachment;
    case ResourceState::TransferSrc: return TextureUsage::TransferSrc;
    case ResourceState::TransferDst: return TextureUsage::TransferDst;
    default: return TextureUsage::None;
    }
}

BufferUsage bufferUsageFor(ResourceState state)
{
    switch (state) {
    case ResourceState::IndirectArgument: return BufferUsage::Indirect;
    case ResourceState::IndexBuffer: return BufferUsage::Index;
    case ResourceState::TransferSrc: return BufferUsage::TransferSrc;
    case ResourceState::TransferDst: return BufferUsage::TransferDst;
    default: return BufferUsage::Storage;
    }
}

u64 alignUp(u64 value, u64 alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

// Without a device (tests), sizes are estimated: tightly packed texels, 64 KiB alignment.
MemoryRequirements estimateRequirements(const TextureDesc& desc)
{
    u64 size = 0;
    for (u32 mip = 0; mip < desc.mipLevels; ++mip) {
        size += static_cast<u64>(std::max(1u, desc.width >> mip)) * std::max(1u, desc.height >> mip) *
                bytesPerPixel(desc.format);
    }
    if (desc.type == TextureType::TextureCube) {
        size *= 6;
    }
    return {alignUp(size, 64 * 1024), 64 * 1024, ~0u};
}

TextureDesc toTextureDesc(const RGTextureDesc& d, TextureUsage usage, const char* name)
{
    return {.width = d.width,
            .height = d.height,
            .mipLevels = d.mipLevels,
            .type = d.type,
            .format = d.format,
            .usage = usage,
            .debugName = name};
}

bool sameDesc(const TextureDesc& a, const TextureDesc& b)
{
    return a.width == b.width && a.height == b.height && a.mipLevels == b.mipLevels && a.type == b.type &&
           a.format == b.format && a.usage == b.usage && a.debugName == b.debugName;
}

bool sameDesc(const BufferDesc& a, const BufferDesc& b)
{
    return a.size == b.size && a.usage == b.usage && a.memory == b.memory && a.debugName == b.debugName;
}

const char* formatName(Format format)
{
    switch (format) {
    case Format::RGBA8Unorm: return "RGBA8";
    case Format::RGBA8Srgb: return "RGBA8 sRGB";
    case Format::BGRA8Unorm: return "BGRA8";
    case Format::BGRA8Srgb: return "BGRA8 sRGB";
    case Format::R8Unorm: return "R8";
    case Format::RG8Unorm: return "RG8";
    case Format::R16Float: return "R16F";
    case Format::RG16Float: return "RG16F";
    case Format::RGBA16Float: return "RGBA16F";
    case Format::R32Float: return "R32F";
    case Format::R32Uint: return "R32U";
    case Format::RG32Float: return "RG32F";
    case Format::RGBA32Float: return "RGBA32F";
    case Format::R11G11B10Float: return "R11G11B10F";
    case Format::D32Float: return "D32F";
    case Format::Unknown: return "?";
    }
    return "?";
}

} // namespace

// ---------------------------------------------------------------------------------------------
// RGContext / RGBuilder
// ---------------------------------------------------------------------------------------------

TextureHandle RGContext::texture(RGTexture texture) const
{
    return m_graph.texture(texture);
}

BufferHandle RGContext::buffer(RGBuffer buffer) const
{
    return m_graph.buffer(buffer);
}

u32 RGContext::sampledIndex(RGTexture texture) const
{
    return m_graph.m_device->bindlessIndex(m_graph.texture(texture));
}

u32 RGContext::storageIndex(RGTexture texture, u32 mip) const
{
    return m_graph.m_device->storageIndex(m_graph.texture(texture), mip);
}

u64 RGContext::address(RGBuffer buffer) const
{
    return m_graph.m_device->deviceAddress(m_graph.buffer(buffer));
}

RGTexture RGBuilder::createTexture(const char* name, const RGTextureDesc& desc)
{
    return m_graph.createTexture(name, desc);
}

RGBuffer RGBuilder::createBuffer(const char* name, u64 size)
{
    return m_graph.createBuffer(name, size);
}

RGTexture RenderGraph::createTexture(const char* name, const RGTextureDesc& desc)
{
    Resource r;
    r.name = name;
    r.textureDesc = desc;
    return {addResource(std::move(r))};
}

RGBuffer RenderGraph::createBuffer(const char* name, u64 size)
{
    Resource r;
    r.name = name;
    r.buffer = true;
    r.bufferSize = size;
    return {addResource(std::move(r))};
}

void RGBuilder::read(RGTexture texture, ResourceState state)
{
    EMBER_VERIFY(texture.isValid());
    m_graph.addAccess(m_pass, texture.index, state, false);
}

void RGBuilder::write(RGTexture texture, ResourceState state)
{
    EMBER_VERIFY(texture.isValid());
    m_graph.addAccess(m_pass, texture.index, state, true);
}

void RGBuilder::read(RGBuffer buffer, ResourceState state)
{
    EMBER_VERIFY(buffer.isValid());
    m_graph.addAccess(m_pass, buffer.index, state, false);
}

void RGBuilder::write(RGBuffer buffer, ResourceState state)
{
    EMBER_VERIFY(buffer.isValid());
    m_graph.addAccess(m_pass, buffer.index, state, true);
}

void RGBuilder::colorAttachment(RGTexture texture, LoadOp load, vec4 clear)
{
    EMBER_VERIFY(texture.isValid());
    RenderGraph::Pass& pass = m_graph.m_passes[m_pass];
    EMBER_VERIFY(pass.colorCount < kMaxColorAttachments && pass.queue == RGQueue::Graphics);
    pass.colors[pass.colorCount++] = {texture.index, load, clear};
    m_graph.addAccess(m_pass, texture.index, ResourceState::ColorAttachment, true);
}

void RGBuilder::depthAttachment(RGTexture texture, LoadOp load, f32 clear)
{
    EMBER_VERIFY(texture.isValid());
    RenderGraph::Pass& pass = m_graph.m_passes[m_pass];
    EMBER_VERIFY(pass.queue == RGQueue::Graphics);
    pass.depth = {texture.index, load, vec4(clear)};
    m_graph.addAccess(m_pass, texture.index, ResourceState::DepthAttachment, true);
}

void RGBuilder::sideEffect()
{
    m_graph.m_passes[m_pass].sideEffect = true;
}

// ---------------------------------------------------------------------------------------------
// Building
// ---------------------------------------------------------------------------------------------

RenderGraph::RenderGraph(Device* device)
    : m_device(device)
{
}

RenderGraph::~RenderGraph()
{
    if (m_device) {
        for (FrameMemory& memory : m_memory) {
            releaseFrameMemory(memory);
        }
    }
}

void RenderGraph::reset()
{
    m_passes.clear();
    m_resources.clear();
    m_batches.clear();
    m_passMemory.reset();
    m_passInfo.clear();
    m_resourceInfo.clear();
    m_batchInfo.clear();
    m_stats = {};
    m_compiled = false;
    m_heapSize = 0;
    m_heapTypeBits = ~0u;
    ++m_frame;
}

u32 RenderGraph::addResource(Resource resource)
{
    m_resources.push_back(std::move(resource));
    return static_cast<u32>(m_resources.size() - 1);
}

RGTexture RenderGraph::importTexture(const char* name, TextureHandle texture)
{
    EMBER_VERIFY(texture.isValid());
    Resource r;
    r.name = name;
    r.imported = true;
    r.texture = texture;
    if (m_device) {
        const TextureDesc& d = m_device->textureDesc(texture);
        r.textureDesc = {d.width, d.height, d.mipLevels, d.type, d.format};
    }
    return {addResource(std::move(r))};
}

RGBuffer RenderGraph::importBuffer(const char* name, BufferHandle buffer)
{
    EMBER_VERIFY(buffer.isValid());
    Resource r;
    r.name = name;
    r.buffer = true;
    r.imported = true;
    r.bufferHandle = buffer;
    if (m_device) {
        r.bufferSize = m_device->bufferSize(buffer);
    }
    return {addResource(std::move(r))};
}

u32 RenderGraph::beginPass(const char* name, RGQueue queue, void* fn, void (*invoke)(void*, RGContext&))
{
    EMBER_ASSERT(!m_compiled); // passes are added before compile()
    Pass pass;
    pass.name = name;
    pass.queue = queue;
    pass.fn = fn;
    pass.invoke = invoke;
    m_passes.push_back(std::move(pass));
    return static_cast<u32>(m_passes.size() - 1);
}

void RenderGraph::addAccess(u32 passIndex, u32 resource, ResourceState state, bool write)
{
    EMBER_VERIFY(resource < m_resources.size());
    Pass& pass = m_passes[passIndex];
    Resource& r = m_resources[resource];
    if (!r.imported) {
        if (r.buffer) {
            r.bufferUsage = r.bufferUsage | bufferUsageFor(state);
        } else {
            r.textureUsage = r.textureUsage | textureUsageFor(state);
        }
    }
    // One access per resource per pass: a write wins over a read (it implies the stronger barrier).
    for (Access& a : pass.accesses) {
        if (a.resource == resource) {
            if (write || !a.write) {
                a.state = state;
                a.write = a.write || write;
            }
            return;
        }
    }
    pass.accesses.push_back({resource, state, write});
}

u64 RenderGraph::externalKey(const Resource& r)
{
    const u32 index = r.buffer ? r.bufferHandle.index : r.texture.index;
    const u32 generation = r.buffer ? r.bufferHandle.generation : r.texture.generation;
    return (static_cast<u64>(r.buffer) << 63) | (static_cast<u64>(index) << 32) | generation;
}

TextureHandle RenderGraph::texture(RGTexture texture) const
{
    EMBER_VERIFY(texture.index < m_resources.size() && !m_resources[texture.index].buffer);
    return m_resources[texture.index].texture;
}

BufferHandle RenderGraph::buffer(RGBuffer buffer) const
{
    EMBER_VERIFY(buffer.index < m_resources.size() && m_resources[buffer.index].buffer);
    return m_resources[buffer.index].bufferHandle;
}

// ---------------------------------------------------------------------------------------------
// Compiling
// ---------------------------------------------------------------------------------------------

void RenderGraph::compile()
{
    EMBER_PROFILE_FUNCTION();
    EMBER_ASSERT(!m_compiled);
    cull();
    computeLifetimes();
    placeTransients();
    buildBatches();
    if (m_device) {
        createPhysicalResources();
    }
    fillInfo();
    m_compiled = true;
}

// Walks the passes backwards, keeping a pass only if something later needs what it writes.
// Writes to imported resources always count: they outlive the frame.
void RenderGraph::cull()
{
    std::vector<bool> needed(m_resources.size(), false);
    for (usize i = m_passes.size(); i-- > 0;) {
        Pass& pass = m_passes[i];
        bool alive = pass.sideEffect;
        for (const Access& a : pass.accesses) {
            if (a.write && (m_resources[a.resource].imported || needed[a.resource])) {
                alive = true;
            }
        }
        pass.culled = !alive;
        if (!alive) {
            continue;
        }
        for (const Access& a : pass.accesses) {
            // Read-write storage and attachments that load their old contents depend on earlier writers too.
            bool loads = a.state == ResourceState::ShaderReadWrite;
            for (u32 c = 0; c < pass.colorCount; ++c) {
                loads |= pass.colors[c].resource == a.resource && pass.colors[c].load == LoadOp::Load;
            }
            loads |= pass.depth.resource == a.resource && pass.depth.load == LoadOp::Load;
            if (!a.write || loads) {
                needed[a.resource] = true;
            }
        }
    }
}

void RenderGraph::computeLifetimes()
{
    for (u32 i = 0; i < m_passes.size(); ++i) {
        const Pass& pass = m_passes[i];
        if (pass.culled) {
            continue;
        }
        for (const Access& a : pass.accesses) {
            Resource& r = m_resources[a.resource];
            r.firstPass = std::min(r.firstPass, i);
            r.lastPass = std::max(r.lastPass, i);
            r.computeUse |= pass.queue == RGQueue::AsyncCompute;
            r.lastState = a.state;
        }
    }
}

// Gives every transient resource an offset in this frame's heap. Resources only used on the
// graphics queue are "aliasable": two of them may overlap in memory if their lifetimes don't.
// (Resources touched by async compute keep their own memory: sharing it across queues would need
// semaphores just for the memory hand-over.)
//
// Greedy placement, biggest first: each resource goes at the lowest offset that doesn't collide
// with an already-placed resource that is alive at the same time.
void RenderGraph::placeTransients()
{
    std::vector<u32> order;
    for (u32 i = 0; i < m_resources.size(); ++i) {
        Resource& r = m_resources[i];
        if (r.imported || r.firstPass == ~0u) {
            continue;
        }
        MemoryRequirements req;
        if (r.buffer) {
            const BufferDesc desc{.size = r.bufferSize, .usage = r.bufferUsage, .memory = MemoryType::GpuOnly, .debugName = r.name};
            req = m_device ? m_device->memoryRequirements(desc) : MemoryRequirements{alignUp(r.bufferSize, 256), 256, ~0u};
        } else {
            const TextureDesc desc = toTextureDesc(r.textureDesc, r.textureUsage, r.name);
            req = m_device ? m_device->memoryRequirements(desc) : estimateRequirements(desc);
        }
        r.size = req.size;
        r.alignment = std::max<u64>(req.alignment, 1);
        r.memoryTypeBits = req.memoryTypeBits;
        r.aliasable = !r.computeUse;
        m_stats.transientBytes += r.size;
        ++m_stats.transientResources;
        order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](u32 a, u32 b) { return m_resources[a].size > m_resources[b].size; });

    auto lifetimeOverlaps = [&](const Resource& a, const Resource& b) {
        if (!a.aliasable || !b.aliasable) {
            return true; // not aliasable = alive for the whole frame
        }
        return a.firstPass <= b.lastPass && b.firstPass <= a.lastPass;
    };

    std::vector<u32> placed;
    struct Range {
        u64 begin, end;
    };
    std::vector<Range> busy;
    for (u32 index : order) {
        Resource& r = m_resources[index];
        if ((m_heapTypeBits & r.memoryTypeBits) == 0) {
            r.placed = false; // can't share the heap's memory type; gets its own allocation
            continue;
        }
        m_heapTypeBits &= r.memoryTypeBits;

        busy.clear();
        for (u32 other : placed) {
            const Resource& o = m_resources[other];
            if (lifetimeOverlaps(r, o)) {
                busy.push_back({o.offset, o.offset + o.size});
            }
        }
        std::sort(busy.begin(), busy.end(), [](const Range& a, const Range& b) { return a.begin < b.begin; });
        u64 offset = 0;
        for (const Range& range : busy) {
            if (alignUp(offset, r.alignment) + r.size <= range.begin) {
                break; // fits in the gap before this range
            }
            offset = std::max(offset, range.end);
        }
        r.offset = alignUp(offset, r.alignment);
        r.placed = true;
        m_heapSize = std::max(m_heapSize, r.offset + r.size);

        // Record who used the memory before whom, for the aliasing barriers.
        for (u32 other : placed) {
            Resource& o = m_resources[other];
            const bool memoryOverlaps = r.offset < o.offset + o.size && o.offset < r.offset + r.size;
            if (!memoryOverlaps) {
                continue;
            }
            if (o.lastPass < r.firstPass) {
                r.aliasedBefore.push_back(other);
            } else {
                o.aliasedBefore.push_back(index);
            }
        }
        placed.push_back(index);
    }
    m_stats.transientBytesAliased = m_heapSize;
}

// Splits the passes into submissions ("batches") per queue. Within a queue, order and barriers
// keep things correct. Across queues, a pass that needs another queue's results waits on that
// batch's semaphore, and the waiting starts a new batch, so the passes before it don't wait too.
void RenderGraph::buildBatches()
{
    struct Track {
        i32 writer = -1;                    // last pass that wrote it this frame
        std::array<i32, 2> readers{-1, -1}; // last pass per queue that read it since
        SyncPoint externalWrite;            // the same, from earlier frames
        std::array<SyncPoint, 2> externalReads;
    };
    std::vector<Track> tracks(m_resources.size());

    // Earlier frames' work on imported resources. "Main list" values (the frame's last graphics
    // submission, whose number wasn't known yet) resolve to the latest graphics submission.
    const SyncPoint mainList = m_device ? m_device->lastSubmitted(QueueType::Graphics) : SyncPoint{};
    auto resolve = [&](SyncPoint p) { return p.value == kMainList ? mainList : p; };
    for (u32 i = 0; i < m_resources.size(); ++i) {
        const Resource& r = m_resources[i];
        if (!r.imported) {
            continue;
        }
        const auto it = m_external.find(externalKey(r));
        if (it != m_external.end()) {
            tracks[i].externalWrite = resolve(it->second.write);
            tracks[i].externalReads = {resolve(it->second.reads[0]), resolve(it->second.reads[1])};
        }
    }

    std::array<i32, 2> open{-1, -1}; // batch currently being filled, per queue
    std::vector<u32> waitBatches;
    std::vector<SyncPoint> externalWaits;
    for (u32 i = 0; i < m_passes.size(); ++i) {
        Pass& pass = m_passes[i];
        if (pass.culled) {
            continue;
        }
        const u32 q = queueIndex(pass.queue);
        const u32 other = 1 - q;
        const QueueType queueType = toQueueType(pass.queue);
        waitBatches.clear();
        externalWaits.clear();

        auto dependOn = [&](i32 producer) {
            const u32 batch = m_passes[static_cast<u32>(producer)].batch;
            if (m_batches[batch].queue == pass.queue) {
                return; // same queue: submission order + barriers take care of it
            }
            m_batches[batch].signals = true;
            if (open[other] == static_cast<i32>(batch)) {
                open[other] = -1; // closed: later passes on that queue go into a new batch
            }
            if (std::find(waitBatches.begin(), waitBatches.end(), batch) == waitBatches.end()) {
                waitBatches.push_back(batch);
            }
        };
        auto dependOnExternal = [&](SyncPoint p) {
            if (p.isValid() && p.queue != queueType) {
                externalWaits.push_back(p);
            }
        };

        for (const Access& a : pass.accesses) {
            const Track& t = tracks[a.resource];
            // Read-after-write and write-after-write: wait for the last writer.
            if (t.writer >= 0) {
                dependOn(t.writer);
            } else {
                dependOnExternal(t.externalWrite);
            }
            // Write-after-read: wait for readers on the other queue.
            if (a.write) {
                if (t.readers[other] >= 0) {
                    dependOn(t.readers[other]);
                } else {
                    dependOnExternal(t.externalReads[other]);
                }
            }
        }
        for (const Access& a : pass.accesses) {
            Track& t = tracks[a.resource];
            if (a.write) {
                t = Track{};
                t.writer = static_cast<i32>(i);
            } else {
                t.readers[q] = static_cast<i32>(i);
            }
        }

        // Join the open batch unless this pass needs a wait that batch doesn't already have.
        if (open[q] >= 0 && !waitBatches.empty()) {
            const std::vector<u32>& existing = m_batches[static_cast<u32>(open[q])].waitBatches;
            for (u32 b : waitBatches) {
                if (std::find(existing.begin(), existing.end(), b) == existing.end()) {
                    open[q] = -1;
                    break;
                }
            }
        }
        if (open[q] < 0) {
            Batch batch;
            batch.queue = pass.queue;
            m_batches.push_back(std::move(batch));
            open[q] = static_cast<i32>(m_batches.size() - 1);
        }
        Batch& batch = m_batches[static_cast<u32>(open[q])];
        for (u32 b : waitBatches) {
            if (std::find(batch.waitBatches.begin(), batch.waitBatches.end(), b) == batch.waitBatches.end()) {
                batch.waitBatches.push_back(b);
            }
        }
        batch.externalWaits.insert(batch.externalWaits.end(), externalWaits.begin(), externalWaits.end());
        batch.passes.push_back(i);
        pass.batch = static_cast<u32>(open[q]);
    }
    if (open[queueIndex(RGQueue::Graphics)] >= 0) {
        m_batches[static_cast<u32>(open[queueIndex(RGQueue::Graphics)])].final = true;
    }

    for (u32 i = 0; i < m_resources.size(); ++i) {
        m_resources[i].lastWriter = tracks[i].writer;
        m_resources[i].lastReaders = tracks[i].readers;
    }
}

void RenderGraph::releaseFrameMemory(FrameMemory& memory)
{
    for (CachedTexture& t : memory.textures) {
        m_device->destroyTexture(t.handle);
    }
    for (CachedBuffer& b : memory.buffers) {
        m_device->destroyBuffer(b.handle);
    }
    memory.textures.clear();
    memory.buffers.clear();
    m_device->destroyHeap(memory.heap);
    memory.heap = {};
    memory.size = 0;
    memory.memoryTypeBits = 0;
}

// Makes real GPU resources for the transient ones. Each frame-in-flight slot has its own heap (the
// previous frame may still be running on the GPU while this one is recorded), and the placed
// resources are cached: as long as the frame looks the same, nothing is created or destroyed.
void RenderGraph::createPhysicalResources()
{
    EMBER_PROFILE_FUNCTION();
    FrameMemory& memory = m_memory[m_device->frameIndex()];
    if (m_heapSize > memory.size || (m_heapSize > 0 && memory.memoryTypeBits != m_heapTypeBits)) {
        releaseFrameMemory(memory);
        constexpr u64 kMiB = 1024 * 1024;
        memory.size = alignUp(m_heapSize + m_heapSize / 4, kMiB); // headroom for small changes
        memory.memoryTypeBits = m_heapTypeBits;
        memory.heap = m_device->createHeap(memory.size, m_heapTypeBits, "Render graph transients");
        EMBER_LOG_INFO("Render graph: transient heap {:.1f} MiB (frame slot {})", static_cast<f64>(memory.size) / kMiB,
                       m_device->frameIndex());
    }
    for (CachedTexture& t : memory.textures) {
        t.used = false;
    }
    for (CachedBuffer& b : memory.buffers) {
        b.used = false;
    }

    for (Resource& r : m_resources) {
        if (r.imported || r.firstPass == ~0u) {
            continue;
        }
        const u64 offset = r.placed ? r.offset : 0;
        if (r.buffer) {
            const BufferDesc desc{.size = r.bufferSize, .usage = r.bufferUsage, .memory = MemoryType::GpuOnly, .debugName = r.name};
            auto it = std::find_if(memory.buffers.begin(), memory.buffers.end(), [&](const CachedBuffer& c) {
                return c.placed == r.placed && c.offset == offset && sameDesc(c.desc, desc);
            });
            if (it == memory.buffers.end()) {
                const BufferHandle handle =
                    r.placed ? m_device->createPlacedBuffer(desc, memory.heap, offset) : m_device->createBuffer(desc);
                memory.buffers.push_back({desc, offset, r.placed, handle, false});
                it = memory.buffers.end() - 1;
            }
            it->used = true;
            r.bufferHandle = it->handle;
        } else {
            const TextureDesc desc = toTextureDesc(r.textureDesc, r.textureUsage, r.name);
            auto it = std::find_if(memory.textures.begin(), memory.textures.end(), [&](const CachedTexture& c) {
                return c.placed == r.placed && c.offset == offset && sameDesc(c.desc, desc);
            });
            if (it == memory.textures.end()) {
                const TextureHandle handle =
                    r.placed ? m_device->createPlacedTexture(desc, memory.heap, offset) : m_device->createTexture(desc);
                memory.textures.push_back({desc, offset, r.placed, handle, false});
                it = memory.textures.end() - 1;
            }
            it->used = true;
            r.texture = it->handle;
        }
    }

    // Whatever this frame didn't need goes away (deferred until the GPU is done with it).
    std::erase_if(memory.textures, [&](const CachedTexture& t) {
        if (!t.used) {
            m_device->destroyTexture(t.handle);
        }
        return !t.used;
    });
    std::erase_if(memory.buffers, [&](const CachedBuffer& b) {
        if (!b.used) {
            m_device->destroyBuffer(b.handle);
        }
        return !b.used;
    });
    m_stats.heapBytes = memory.size;
}

void RenderGraph::fillInfo()
{
    for (const Pass& pass : m_passes) {
        m_passInfo.push_back({pass.name, pass.queue, pass.culled, pass.batch});
        ++m_stats.passes;
        m_stats.culledPasses += pass.culled ? 1 : 0;
    }
    for (const Resource& r : m_resources) {
        RGResourceInfo info;
        info.name = r.name;
        info.imported = r.imported;
        info.buffer = r.buffer;
        info.textureDesc = r.textureDesc;
        info.size = r.size;
        info.offset = r.offset;
        info.firstPass = r.firstPass;
        info.lastPass = r.lastPass;
        info.aliasable = r.aliasable;
        m_resourceInfo.push_back(info);
    }
    for (const Batch& b : m_batches) {
        m_batchInfo.push_back({b.queue, b.passes, b.waitBatches, static_cast<u32>(b.externalWaits.size()), b.signals, b.final});
    }
    m_stats.batches = static_cast<u32>(m_batches.size());
}

// ---------------------------------------------------------------------------------------------
// Executing
// ---------------------------------------------------------------------------------------------

void RenderGraph::recordPass(u32 passIndex, CommandList& cmd)
{
    const Pass& pass = m_passes[passIndex];
    ScopedLabel label(cmd, pass.name);
    cmd.beginTimer(pass.name); // per-pass GPU time (Device::gpuTimings)

    // Barriers. A transient texture's first use throws its old contents away and waits for the
    // resources that used the same memory before it.
    for (const Access& a : pass.accesses) {
        const Resource& r = m_resources[a.resource];
        if (r.buffer) {
            cmd.barrier(r.bufferHandle, a.state);
        } else if (!r.imported && r.firstPass == passIndex) {
            ResourceState aliased[16];
            u32 count = 0;
            for (u32 before : r.aliasedBefore) {
                if (count < std::size(aliased)) {
                    aliased[count++] = m_resources[before].lastState;
                }
            }
            cmd.discard(r.texture, a.state, std::span(aliased, count));
        } else {
            cmd.barrier(r.texture, a.state);
        }
    }

    const bool raster = pass.colorCount > 0 || pass.depth.resource != ~0u;
    if (raster) {
        RenderingDesc rendering;
        rendering.autoBarriers = false; // done above
        rendering.colorCount = pass.colorCount;
        for (u32 c = 0; c < pass.colorCount; ++c) {
            const Attachment& a = pass.colors[c];
            rendering.colors[c].texture = m_resources[a.resource].texture;
            rendering.colors[c].load = a.load;
            for (int k = 0; k < 4; ++k) {
                rendering.colors[c].clear[k] = a.clear[k];
            }
        }
        if (pass.depth.resource != ~0u) {
            rendering.depth = {m_resources[pass.depth.resource].texture, pass.depth.load, pass.depth.clear.x};
        }
        cmd.beginRendering(rendering);
    }
    RGContext context(cmd, *this);
    pass.invoke(pass.fn, context);
    if (raster) {
        cmd.endRendering();
    }
    cmd.endTimer();
}

void RenderGraph::execute(CommandList& mainList)
{
    EMBER_PROFILE_FUNCTION();
    EMBER_VERIFY(m_compiled && m_device);

    // Record every pass, in order, into its batch's command list.
    for (Batch& batch : m_batches) {
        batch.list = batch.final ? &mainList : nullptr;
    }
    for (u32 i = 0; i < m_passes.size(); ++i) {
        if (m_passes[i].culled) {
            continue;
        }
        Batch& batch = m_batches[m_passes[i].batch];
        if (!batch.list) {
            batch.list = m_device->acquireCommandList(toQueueType(batch.queue));
        }
        recordPass(i, *batch.list);
    }

    // Submit in creation order: every batch is created after the batches it waits for.
    std::vector<SyncPoint> waits;
    for (Batch& batch : m_batches) {
        if (batch.final) {
            continue;
        }
        waits.clear();
        for (u32 b : batch.waitBatches) {
            waits.push_back(m_batches[b].signaled);
        }
        waits.insert(waits.end(), batch.externalWaits.begin(), batch.externalWaits.end());
        batch.signaled = m_device->submit(batch.list, waits);
    }
    // The final batch is the frame's main list, submitted by Device::endFrame.
    for (Batch& batch : m_batches) {
        if (!batch.final) {
            continue;
        }
        for (u32 b : batch.waitBatches) {
            m_device->addFrameWait(m_batches[b].signaled);
        }
        for (const SyncPoint& p : batch.externalWaits) {
            m_device->addFrameWait(p);
        }
        batch.signaled = {QueueType::Graphics, kMainList};
    }

    // Remember who touched imported resources last, for the next frames' cross-queue waits.
    for (const Resource& r : m_resources) {
        if (!r.imported || r.firstPass == ~0u) {
            continue;
        }
        ExternalUse& use = m_external[externalKey(r)];
        use.lastFrame = m_frame;
        if (r.lastWriter >= 0) {
            use.write = m_batches[m_passes[static_cast<u32>(r.lastWriter)].batch].signaled;
            use.reads = {};
        }
        for (u32 q = 0; q < 2; ++q) {
            if (r.lastReaders[q] >= 0) {
                use.reads[q] = m_batches[m_passes[static_cast<u32>(r.lastReaders[q])].batch].signaled;
            }
        }
    }
    std::erase_if(m_external, [&](const auto& entry) { return entry.second.lastFrame + 8 < m_frame; });
}

// ---------------------------------------------------------------------------------------------
// Graphviz
// ---------------------------------------------------------------------------------------------

std::string RenderGraph::toGraphviz() const
{
    std::string dot = "digraph RenderGraph {\n"
                      "  rankdir=LR;\n"
                      "  node [fontname=\"Helvetica\", fontsize=10];\n"
                      "  edge [fontname=\"Helvetica\", fontsize=9];\n";
    for (u32 i = 0; i < m_passes.size(); ++i) {
        const Pass& p = m_passes[i];
        const char* color = p.culled ? "#dddddd" : p.queue == RGQueue::Graphics ? "#f4a261" : "#2a9d8f";
        dot += std::format("  p{} [shape=box, style=\"filled{}\", fillcolor=\"{}\", label=\"{}\\n{}{}\"];\n", i,
                           p.culled ? ",dashed" : "", color, p.name,
                           p.queue == RGQueue::Graphics ? "graphics" : "async compute",
                           p.culled ? " (culled)" : std::format(", batch {}", p.batch));
    }
    for (u32 i = 0; i < m_resources.size(); ++i) {
        const Resource& r = m_resources[i];
        std::string label = r.name;
        if (!r.buffer) {
            label += std::format("\\n{}x{} {}", r.textureDesc.width, r.textureDesc.height, formatName(r.textureDesc.format));
        }
        if (!r.imported && r.firstPass != ~0u) {
            label += std::format("\\n{:.1f} MiB @ {:.1f} MiB{}", static_cast<f64>(r.size) / (1024.0 * 1024.0),
                                 static_cast<f64>(r.offset) / (1024.0 * 1024.0), r.aliasable ? "" : " (not aliased)");
        }
        dot += std::format("  r{} [shape=ellipse, {}label=\"{}\"];\n", i, r.imported ? "peripheries=2, " : "", label);
    }
    for (u32 i = 0; i < m_passes.size(); ++i) {
        for (const Access& a : m_passes[i].accesses) {
            if (a.write) {
                dot += std::format("  p{} -> r{} [color=\"#c0392b\"];\n", i, a.resource);
            } else {
                dot += std::format("  r{} -> p{};\n", a.resource, i);
            }
        }
    }
    dot += "}\n";
    return dot;
}

} // namespace ember::render
