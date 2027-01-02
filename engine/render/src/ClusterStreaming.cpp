#include "ClusterStreaming.h"

#include "GpuTypes.h"

#include "ember/asset/Cooked.h"
#include "ember/core/Log.h"
#include "ember/core/Profile.h"

#include <algorithm>
#include <cstring>

namespace ember::render {

using namespace rhi;

// --- RangeAllocator ------------------------------------------------------------------------------

void RangeAllocator::reset(u64 capacity)
{
    m_free.clear();
    if (capacity > 0) {
        m_free[0] = capacity;
    }
    m_capacity = capacity;
    m_used = 0;
}

u64 RangeAllocator::allocate(u64 size)
{
    if (size == 0) {
        return kFailed;
    }
    for (auto it = m_free.begin(); it != m_free.end(); ++it) {
        if (it->second >= size) {
            const u64 offset = it->first;
            const u64 rest = it->second - size;
            m_free.erase(it);
            if (rest > 0) {
                m_free[offset + size] = rest;
            }
            m_used += size;
            return offset;
        }
    }
    return kFailed;
}

void RangeAllocator::free(u64 offset, u64 size)
{
    if (size == 0) {
        return;
    }
    m_used -= size;
    auto [it, inserted] = m_free.emplace(offset, size);
    EMBER_ASSERT(inserted);
    // Merge with the next range, then with the previous one.
    if (const auto next = std::next(it); next != m_free.end() && it->first + it->second == next->first) {
        it->second += next->second;
        m_free.erase(next);
    }
    if (it != m_free.begin()) {
        if (const auto prev = std::prev(it); prev->first + prev->second == it->first) {
            prev->second += it->second;
            m_free.erase(it);
        }
    }
}

// --- ClusterStreamer -----------------------------------------------------------------------------

namespace {

u32 unitsOf(u32 bytes)
{
    return (bytes + ClusterStreamer::kUnit - 1) / ClusterStreamer::kUnit;
}

} // namespace

ClusterStreamer::ClusterStreamer(Device& device, u64 poolBytes)
    : m_device(device)
{
    poolBytes = std::max<u64>(poolBytes / kUnit * kUnit, kUnit);
    m_pool = device.createBuffer(
        {.size = poolBytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = "Cluster page pool"});
    m_poolAllocator.reset(poolBytes / kUnit);
    m_groupIds.reset(u64(1) << 31);
    m_worker = std::thread([this] { workerLoop(); });
}

ClusterStreamer::~ClusterStreamer()
{
    {
        std::lock_guard lock(m_mutex);
        m_quit = true;
    }
    m_wake.notify_all();
    m_worker.join();
    m_device.destroyBuffer(m_pool);
    m_device.destroyBuffer(m_requests);
    m_device.destroyBuffer(m_frameWords);
    for (BufferHandle buffer : m_tables) {
        m_device.destroyBuffer(buffer);
    }
    for (BufferHandle buffer : m_readbacks) {
        m_device.destroyBuffer(buffer);
    }
}

u32 ClusterStreamer::addModel(const asset::Model& model)
{
    EMBER_PROFILE_FUNCTION();
    const u32 groupCount = static_cast<u32>(model.lodGroups.size());
    const u64 first = m_groupIds.allocate(groupCount);
    if (first == RangeAllocator::kFailed) {
        return kNotResident;
    }
    const u32 firstGroup = static_cast<u32>(first);
    if (m_groups.size() < first + groupCount) {
        m_groups.resize(first + groupCount);
        m_residency.resize(first + groupCount, kNotResident);
    }
    ModelEntry entry;
    entry.firstGroup = firstGroup;
    entry.groupCount = groupCount;
    entry.serial = ++m_serial;
    if (!model.pageData.empty()) {
        entry.pageData = model.pageData;
    } else {
        entry.pageFile = model.pageFile;
        entry.pageFileOffset = model.pageFileOffset;
    }
    u64 modelBytes = 0;
    std::vector<u32> roots;
    for (const asset::Primitive& p : model.primitives) {
        for (u32 g = p.firstGroup; g < p.firstGroup + p.groupCount; ++g) {
            const asset::LodGroup& source = model.lodGroups[g];
            Group& group = m_groups[firstGroup + g];
            group = {};
            group.pageOffset = source.pageOffset;
            group.pageSize = source.pageSize;
            group.model = firstGroup;
            group.root = source.root != 0;
            // Dependencies are primitive-relative.
            for (u32 d = 0; d < source.dependencyCount; ++d) {
                group.dependencies.push_back(firstGroup + p.firstGroup + model.groupDependencies[source.firstDependency + d]);
            }
            if (group.root) {
                roots.push_back(g);
            }
            modelBytes += source.pageSize;
        }
    }
    m_pageBytes += modelBytes;
    auto [it, inserted] = m_models.emplace(firstGroup, std::move(entry));
    EMBER_ASSERT(inserted);

    // Only the roots up front: they are what draws until the requests come back.
    if (!queueGroups(it->second, roots)) {
        EMBER_LOG_WARN("Cluster streaming: no room for the root pages of '{}'; it isn't streamed", model.name);
        removeModel(firstGroup);
        return kNotResident;
    }
    EMBER_LOG_INFO("Cluster streaming: '{}' has {} groups ({} roots), {:.1f} MiB of pages", model.name, groupCount,
                   roots.size(), static_cast<f64>(modelBytes) / (1024.0 * 1024.0));
    return firstGroup;
}

void ClusterStreamer::removeModel(u32 firstGroup)
{
    const auto it = m_models.find(firstGroup);
    if (it == m_models.end()) {
        return;
    }
    for (u32 id = firstGroup; id < firstGroup + it->second.groupCount; ++id) {
        Group& group = m_groups[id];
        // A loading group's range belongs to its job or load, which frees it when it ends.
        if (group.state == State::Resident) {
            m_pendingFrees.push_back({m_frame, group.poolOffset, unitsOf(group.pageSize)});
        }
        m_pageBytes -= group.pageSize;
        group = {};
        m_residency[id] = kNotResident;
    }
    m_groupIds.free(firstGroup, it->second.groupCount);
    m_models.erase(it);
}

bool ClusterStreamer::liveJob(u32 model, u64 serial) const
{
    const auto it = m_models.find(model);
    return it != m_models.end() && it->second.serial == serial;
}

bool ClusterStreamer::queueGroups(ModelEntry& model, const std::vector<u32>& ids)
{
    Job job;
    job.model = model.firstGroup;
    job.serial = model.serial;
    job.file = model.pageFile;
    bool ok = true;
    for (usize i = 0; i < ids.size(); ++i) {
        const u32 id = model.firstGroup + ids[i];
        Group& group = m_groups[id];
        if (group.state != State::NotResident) {
            continue;
        }
        const u32 units = unitsOf(group.pageSize);
        const u64 offset = m_poolAllocator.allocate(units);
        if (offset == RangeAllocator::kFailed) {
            // Make room for the rest of the batch. Evicted ranges are only reused a few frames
            // later, so the rest waits: its requests come again.
            u64 needed = 0;
            for (usize j = i; j < ids.size(); ++j) {
                needed += unitsOf(m_groups[model.firstGroup + ids[j]].pageSize);
            }
            evict(needed);
            ok = false;
            break;
        }
        group.state = State::Loading;
        group.poolOffset = static_cast<u32>(offset);
        for (u32 d : group.dependencies) {
            ++m_groups[d].holders;
        }
        job.groups.push_back({id, static_cast<u32>(offset), units, model.pageFileOffset + group.pageOffset, group.pageSize});
    }
    if (job.groups.empty()) {
        return ok;
    }
    if (!model.pageData.empty()) {
        upload(job); // in memory already
    } else {
        {
            std::lock_guard lock(m_mutex);
            m_jobs.push_back(std::move(job));
            ++m_jobsInFlight;
        }
        m_wake.notify_one();
    }
    return ok;
}

void ClusterStreamer::upload(Job& job)
{
    const ModelEntry& model = m_models.at(job.model);
    std::vector<BufferUpload> uploads;
    u64 cursor = 0;
    for (const LoadedGroup& g : job.groups) {
        const u8* data = job.data.empty() ? model.pageData.data() + m_groups[g.id].pageOffset : job.data.data() + cursor;
        cursor += g.size;
        uploads.push_back({m_pool, data, g.size, u64(g.offset) * kUnit});
        m_loadedBytes += g.size;
    }
    Load load;
    load.done = m_device.uploadAsync(uploads, {});
    load.model = job.model;
    load.serial = job.serial;
    load.groups = std::move(job.groups);
    m_loads.push_back(std::move(load));
}

void ClusterStreamer::dropGroup(u32 id)
{
    Group& group = m_groups[id];
    EMBER_ASSERT(group.state != State::NotResident);
    for (u32 d : group.dependencies) {
        EMBER_ASSERT(m_groups[d].holders > 0);
        --m_groups[d].holders;
    }
    group.state = State::NotResident;
    group.poolOffset = kNotResident;
    m_residency[id] = kNotResident;
}

bool ClusterStreamer::evict(u64 units)
{
    u64 freed = 0;
    while (freed < units) {
        // The groups that may go: resident, not roots, nothing resident depends on them, unused for a
        // while. Least recently used first.
        std::vector<u32> candidates;
        for (const auto& [first, model] : m_models) {
            for (u32 id = first; id < first + model.groupCount; ++id) {
                const Group& g = m_groups[id];
                if (g.state == State::Resident && !g.root && g.holders == 0 && g.lastUsed + kEvictAfterFrames < m_frame) {
                    candidates.push_back(id);
                }
            }
        }
        if (candidates.empty()) {
            break;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [&](u32 a, u32 b) { return m_groups[a].lastUsed < m_groups[b].lastUsed; });
        for (u32 id : candidates) {
            if (freed >= units) {
                break;
            }
            Group& g = m_groups[id];
            const u32 size = unitsOf(g.pageSize);
            m_pendingFrees.push_back({m_frame, g.poolOffset, size});
            dropGroup(id); // may free its dependencies for the next round
            freed += size;
            ++m_evictions;
        }
    }
    return freed >= units;
}

void ClusterStreamer::workerLoop()
{
    for (;;) {
        Job job;
        {
            std::unique_lock lock(m_mutex);
            m_wake.wait(lock, [this] { return m_quit || !m_jobs.empty(); });
            if (m_quit) {
                return;
            }
            job = std::move(m_jobs.front());
            m_jobs.pop_front();
        }
        u64 total = 0;
        for (const LoadedGroup& g : job.groups) {
            total += g.size;
        }
        job.data.resize(total);
        u64 cursor = 0;
        for (const LoadedGroup& g : job.groups) {
            if (!asset::readCookedPages(job.file, g.fileOffset, g.size, job.data.data() + cursor)) {
                job.ok = false;
                break;
            }
            cursor += g.size;
        }
        std::lock_guard lock(m_mutex);
        m_done.push_back(std::move(job));
    }
}

void ClusterStreamer::takeRequests()
{
    const u32 slot = m_device.frameIndex();
    m_lastRequests = 0;
    if (!m_readbackWritten[slot]) {
        return;
    }
    m_readbackWritten[slot] = false; // until this frame records the passes again
    const u32* list = static_cast<const u32*>(m_device.mappedData(m_readbacks[slot]));
    const u32 count = std::min(list[0], m_readbackCapacity[slot]);
    m_lastRequests = count;
    const u32* ids = list + gpu::kStreamRequestHeader / sizeof(u32);
    for (u32 i = 0; i < count; ++i) {
        const u32 id = ids[i];
        if (id >= m_groups.size() || m_groups[id].model == kNotResident) {
            continue; // a group of a model removed since
        }
        Group& group = m_groups[id];
        group.lastUsed = m_frame;
        if (group.state == State::NotResident) {
            m_wanted.push_back(id);
        }
    }
}

void ClusterStreamer::finishLoads()
{
    // Pages read by the worker go to the transfer queue, in order.
    std::deque<Job> done;
    {
        std::lock_guard lock(m_mutex);
        done.swap(m_done);
        m_jobsInFlight -= static_cast<u32>(done.size());
    }
    for (Job& job : done) {
        if (!liveJob(job.model, job.serial)) {
            for (const LoadedGroup& g : job.groups) {
                m_poolAllocator.free(g.offset, g.units); // never written: free right away
            }
            continue;
        }
        if (!job.ok) {
            EMBER_LOG_ERROR("Cluster streaming: can't read pages from {}", job.file.string());
            for (const LoadedGroup& g : job.groups) {
                m_poolAllocator.free(g.offset, g.units);
                dropGroup(g.id);
            }
            continue;
        }
        upload(job);
    }

    // Finished copies: the pages become resident from this frame on. The transfer queue finishes
    // in submission order, and a group is always submitted after (or with) its dependencies, so
    // the resident set stays closed.
    for (usize i = 0; i < m_loads.size();) {
        Load& load = m_loads[i];
        if (!m_device.isComplete(load.done)) {
            ++i;
            continue;
        }
        m_device.addFrameWait(load.done);
        const bool live = liveJob(load.model, load.serial);
        for (const LoadedGroup& g : load.groups) {
            if (!live) {
                m_pendingFrees.push_back({m_frame, g.offset, g.units}); // its model was removed meanwhile
                continue;
            }
            Group& group = m_groups[g.id];
            EMBER_ASSERT(group.state == State::Loading && group.poolOffset == g.offset);
            for ([[maybe_unused]] u32 d : group.dependencies) {
                EMBER_ASSERT(m_groups[d].state == State::Resident);
            }
            group.state = State::Resident;
            group.lastUsed = m_frame; // give it time to be drawn before it may be evicted
            m_residency[g.id] = g.offset;
        }
        m_loads.erase(m_loads.begin() + static_cast<std::ptrdiff_t>(i));
    }
}

void ClusterStreamer::startLoads()
{
    if (m_wanted.empty()) {
        return;
    }
    // Each wanted group with the dependencies it lacks, dependencies first (a depth-first post-order:
    // every prefix is closed, so stopping anywhere is safe), per model.
    std::map<u32, std::vector<u32>> batches; // model -> local ids
    std::vector<u32> marked;                 // groups already in a batch
    u64 bytes = 0;
    auto add = [&](auto&& self, u32 id) -> void {
        const Group& g = m_groups[id];
        if (g.state != State::NotResident || std::find(marked.begin(), marked.end(), id) != marked.end()) {
            return;
        }
        marked.push_back(id);
        for (u32 d : g.dependencies) {
            self(self, d);
        }
        batches[g.model].push_back(id - g.model);
        bytes += g.pageSize;
    };
    for (u32 id : m_wanted) {
        if (bytes >= kMaxLoadBytesPerFrame) {
            break;
        }
        add(add, id);
    }
    m_wanted.clear();
    for (auto& [first, ids] : batches) {
        if (!queueGroups(m_models.at(first), ids)) {
            break; // the pool is full: try again when evicted ranges come free
        }
    }
}

void ClusterStreamer::ensureRequestBuffers()
{
    // Each group is listed at most once a frame, so a list as long as the ids never overflows.
    const u32 needed = std::max<u32>(static_cast<u32>(m_groups.size()), 1024);
    if (needed > m_requestCapacity) {
        m_requestCapacity = needed + needed / 2;
        m_device.destroyBuffer(m_requests);
        m_device.destroyBuffer(m_frameWords);
        m_requests = m_device.createBuffer({.size = gpu::kStreamRequestHeader + u64(m_requestCapacity) * sizeof(u32),
                                            .usage = BufferUsage::Storage | BufferUsage::TransferSrc | BufferUsage::TransferDst,
                                            .debugName = "Cluster stream requests"});
        m_frameWords = m_device.createBuffer({.size = u64(m_requestCapacity) * sizeof(u32),
                                              .usage = BufferUsage::Storage | BufferUsage::TransferDst,
                                              .debugName = "Cluster stream request frames"});
        m_clearFrameWords = true;
    }
    const u32 slot = m_device.frameIndex();
    if (m_readbackCapacity[slot] < m_requestCapacity) {
        m_device.destroyBuffer(m_readbacks[slot]);
        m_readbacks[slot] = m_device.createBuffer({.size = gpu::kStreamRequestHeader + u64(m_requestCapacity) * sizeof(u32),
                                                   .usage = BufferUsage::TransferDst,
                                                   .memory = MemoryType::Readback,
                                                   .debugName = "Cluster stream requests (readback)"});
        m_readbackCapacity[slot] = m_requestCapacity;
        m_readbackWritten[slot] = false;
    }
}

void ClusterStreamer::requestsRecorded()
{
    m_readbackWritten[m_device.frameIndex()] = true;
    m_clearFrameWords = false;
}

BufferHandle ClusterStreamer::readbackBuffer() const
{
    return m_readbacks[m_device.frameIndex()];
}

void ClusterStreamer::beginFrame()
{
    EMBER_PROFILE_FUNCTION();
    ++m_frame;
    takeRequests(); // from this slot's last frame, before its readback buffer may be replaced
    finishLoads();
    // Pool ranges evicted kFramesInFlight frames ago: no frame in flight reads them any more.
    for (usize i = 0; i < m_pendingFrees.size();) {
        const PendingFree& f = m_pendingFrees[i];
        if (f.frame + kFramesInFlight < m_frame) {
            m_poolAllocator.free(f.offset, f.size);
            m_pendingFrees.erase(m_pendingFrees.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
    startLoads();
    ensureRequestBuffers();

    // This frame slot's copy of the table.
    const u32 slot = m_device.frameIndex();
    const u64 bytes = std::max<u64>(m_residency.size() * sizeof(u32), 16);
    if (bytes > m_tableCapacity[slot] || !m_tables[slot].isValid()) {
        m_device.destroyBuffer(m_tables[slot]);
        m_tableCapacity[slot] = bytes + bytes / 2;
        m_tables[slot] = m_device.createBuffer({.size = m_tableCapacity[slot],
                                                .usage = BufferUsage::Storage,
                                                .memory = MemoryType::Upload,
                                                .debugName = "Cluster residency"});
    }
    if (!m_residency.empty()) {
        std::memcpy(m_device.mappedData(m_tables[slot]), m_residency.data(), m_residency.size() * sizeof(u32));
    }
}

u64 ClusterStreamer::residencyAddress() const
{
    const BufferHandle table = m_tables[m_device.frameIndex()];
    return table.isValid() ? m_device.deviceAddress(table) : 0;
}

u64 ClusterStreamer::poolAddress() const
{
    return m_device.deviceAddress(m_pool);
}

ClusterStreamer::Stats ClusterStreamer::stats() const
{
    Stats s;
    s.poolBytes = m_poolAllocator.capacity() * kUnit;
    s.poolUsed = m_poolAllocator.used() * kUnit;
    s.models = static_cast<u32>(m_models.size());
    s.pageBytes = m_pageBytes;
    s.requests = m_lastRequests;
    s.loadedBytes = m_loadedBytes;
    s.evictions = m_evictions;
    for (const auto& [first, model] : m_models) {
        s.groups += model.groupCount;
        for (u32 id = first; id < first + model.groupCount; ++id) {
            s.residentGroups += m_groups[id].state == State::Resident ? 1 : 0;
            s.loading += m_groups[id].state == State::Loading ? 1 : 0;
        }
    }
    return s;
}

} // namespace ember::render
