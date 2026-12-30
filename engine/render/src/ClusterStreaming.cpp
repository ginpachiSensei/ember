#include "ClusterStreaming.h"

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

ClusterStreamer::ClusterStreamer(Device& device, u64 poolBytes)
    : m_device(device)
{
    poolBytes = std::max<u64>(poolBytes / kUnit * kUnit, kUnit);
    m_pool = device.createBuffer(
        {.size = poolBytes, .usage = BufferUsage::Storage | BufferUsage::TransferDst, .debugName = "Cluster page pool"});
    m_poolAllocator.reset(poolBytes / kUnit);
    m_groupIds.reset(u64(1) << 31);
}

ClusterStreamer::~ClusterStreamer()
{
    m_device.destroyBuffer(m_pool);
    for (BufferHandle table : m_tables) {
        m_device.destroyBuffer(table);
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
    if (!model.pageData.empty()) {
        entry.pageData = model.pageData;
    } else {
        entry.pageFile = model.pageFile;
        entry.pageFileOffset = model.pageFileOffset;
    }
    u64 modelBytes = 0;
    for (u32 g = 0; g < groupCount; ++g) {
        const asset::LodGroup& source = model.lodGroups[g];
        modelBytes += source.pageSize;
        Group& group = m_groups[firstGroup + g];
        group = {};
        group.pageOffset = source.pageOffset;
        group.pageSize = source.pageSize;
        group.root = source.root != 0;
        m_pageBytes += source.pageSize;
    }

    // Everything that fits, coarse to fine: groups are numbered level by level within a primitive,
    // so a group's dependencies come after it, and loading from the back keeps the resident set
    // closed under dependencies. Root groups first of all: without them nothing draws.
    std::vector<u32> order;
    std::vector<bool> chosen(groupCount, false);
    for (u32 g = 0; g < groupCount; ++g) {
        if (model.lodGroups[g].root) {
            order.push_back(g);
            chosen[g] = true;
        }
    }
    const u32 roots = static_cast<u32>(order.size());
    u64 budget = (m_poolAllocator.capacity() - m_poolAllocator.used()) * kUnit;
    for (u32 g : order) {
        budget -= std::min<u64>(budget, model.lodGroups[g].pageSize);
    }
    for (u32 g = groupCount; g-- > 0;) {
        const asset::LodGroup& group = model.lodGroups[g];
        if (chosen[g] || group.pageSize > budget) {
            continue;
        }
        // Dependencies are primitive-relative; find the primitive's first group.
        u32 primitiveFirst = 0;
        for (const asset::Primitive& p : model.primitives) {
            if (g >= p.firstGroup && g < p.firstGroup + p.groupCount) {
                primitiveFirst = p.firstGroup;
            }
        }
        bool ready = true;
        for (u32 d = 0; d < group.dependencyCount && ready; ++d) {
            ready = chosen[primitiveFirst + model.groupDependencies[group.firstDependency + d]];
        }
        if (ready) {
            order.push_back(g);
            chosen[g] = true;
            budget -= group.pageSize;
        }
    }
    auto [it, inserted] = m_models.emplace(firstGroup, std::move(entry));
    if (!loadGroups(it->second, order)) {
        EMBER_LOG_WARN("Cluster streaming: no room for the root pages of '{}'", model.name);
    }
    EMBER_LOG_INFO("Cluster streaming: '{}' has {} groups ({} roots), {:.1f} MiB of pages; {} groups loading", model.name,
                   groupCount, roots, static_cast<f64>(modelBytes) / (1024.0 * 1024.0), order.size());
    return firstGroup;
}

bool ClusterStreamer::loadGroups(ModelEntry& model, const std::vector<u32>& groups)
{
    if (groups.empty()) {
        return true;
    }
    Load load;
    std::vector<std::vector<u8>> fileData; // pages read from disk, alive until uploadAsync returns
    std::vector<BufferUpload> uploads;
    bool ok = true;
    for (u32 local : groups) {
        const u32 id = model.firstGroup + local;
        Group& group = m_groups[id];
        const u64 offset = m_poolAllocator.allocate(group.pageSize / kUnit);
        if (offset == RangeAllocator::kFailed) {
            ok = false;
            continue;
        }
        const void* data = nullptr;
        if (!model.pageData.empty()) {
            data = model.pageData.data() + group.pageOffset;
        } else {
            std::vector<u8>& bytes = fileData.emplace_back(group.pageSize);
            if (!asset::readCookedPages(model.pageFile, model.pageFileOffset + group.pageOffset, group.pageSize, bytes.data())) {
                EMBER_LOG_ERROR("Cluster streaming: can't read a page from {}", model.pageFile.string());
                m_poolAllocator.free(offset, group.pageSize / kUnit);
                ok = false;
                continue;
            }
            data = bytes.data();
        }
        uploads.push_back({m_pool, data, group.pageSize, offset * kUnit});
        load.groups.push_back({id, static_cast<u32>(offset), group.pageSize / kUnit});
    }
    if (!uploads.empty()) {
        load.done = m_device.uploadAsync(uploads, {});
        m_loads.push_back(std::move(load));
    }
    return ok;
}

void ClusterStreamer::removeModel(u32 firstGroup)
{
    const auto it = m_models.find(firstGroup);
    if (it == m_models.end()) {
        return;
    }
    for (u32 g = firstGroup; g < firstGroup + it->second.groupCount; ++g) {
        Group& group = m_groups[g];
        if (group.poolOffset != kNotResident) {
            m_pendingFrees.push_back({m_frame, group.poolOffset, group.pageSize / kUnit});
        }
        m_pageBytes -= group.pageSize;
        group = {};
        m_residency[g] = kNotResident;
    }
    // Loads still copying into this model's pages: their ranges are freed when they finish.
    for (Load& load : m_loads) {
        for (LoadedGroup& g : load.groups) {
            if (g.id >= firstGroup && g.id < firstGroup + it->second.groupCount) {
                g.id = kNotResident;
            }
        }
    }
    m_groupIds.free(firstGroup, it->second.groupCount);
    m_models.erase(it);
}

void ClusterStreamer::beginFrame()
{
    ++m_frame;
    // Finished copies: the pages become resident from this frame on.
    for (usize i = 0; i < m_loads.size();) {
        Load& load = m_loads[i];
        if (!m_device.isComplete(load.done)) {
            ++i;
            continue;
        }
        m_device.addFrameWait(load.done);
        for (const LoadedGroup& g : load.groups) {
            if (g.id == kNotResident) {
                m_pendingFrees.push_back({m_frame, g.offset, g.units}); // its model was removed meanwhile
                continue;
            }
            m_groups[g.id].poolOffset = g.offset;
            m_residency[g.id] = g.offset;
        }
        m_loads.erase(m_loads.begin() + static_cast<std::ptrdiff_t>(i));
    }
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
    for (const auto& [first, model] : m_models) {
        s.groups += model.groupCount;
        for (u32 g = first; g < first + model.groupCount; ++g) {
            s.residentGroups += m_residency[g] != kNotResident ? 1 : 0;
        }
    }
    for (const Load& load : m_loads) {
        s.loading += static_cast<u32>(load.groups.size());
    }
    return s;
}

} // namespace ember::render
