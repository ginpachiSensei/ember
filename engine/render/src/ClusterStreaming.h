#pragma once

// Cluster page streaming (docs/design/cluster-streaming.md): which DAG groups of the streamed models
// are in GPU memory, and where.
//
// Pages live in one pool buffer, sub-allocated in 32-byte units (one asset::Vertex). The residency
// table has one u32 per group of every streamed model: the page's pool offset in those units (so
// also its first vertex's index), or kNotResident. The CPU owns the table and copies it into this
// frame slot's buffer every frame, so every pass of a frame sees one consistent set; shaders read
// it through gpu::Draw::groupResidency.

#include "ember/asset/Model.h"
#include "ember/core/Types.h"
#include "ember/rhi/Device.h"

#include <array>
#include <map>
#include <vector>

namespace ember::render {

// First-fit allocator of [0, capacity) in arbitrary units, merging neighbors on free.
class RangeAllocator {
public:
    static constexpr u64 kFailed = ~0ull;

    void reset(u64 capacity);
    u64 allocate(u64 size); // kFailed if no free range is big enough
    void free(u64 offset, u64 size);
    u64 capacity() const { return m_capacity; }
    u64 used() const { return m_used; }

private:
    std::map<u64, u64> m_free; // offset -> size
    u64 m_capacity = 0;
    u64 m_used = 0;
};

class ClusterStreamer {
public:
    static constexpr u32 kNotResident = 0xffffffffu;
    static constexpr u32 kUnit = asset::kPageAlignment;

    struct Stats {
        u64 poolBytes = 0;
        u64 poolUsed = 0;
        u32 groups = 0;         // of every streamed model
        u32 residentGroups = 0;
        u32 loading = 0;        // pages being copied to the pool
        u64 pageBytes = 0;      // all pages of every streamed model
        u32 models = 0;
    };

    ClusterStreamer(rhi::Device& device, u64 poolBytes);
    ~ClusterStreamer();
    ClusterStreamer(const ClusterStreamer&) = delete;
    ClusterStreamer& operator=(const ClusterStreamer&) = delete;

    // Registers a model's groups (asset::Model::lodGroups) and starts loading its pages. Returns its
    // first global group id, or kNotResident if the pool can't hold its root groups.
    u32 addModel(const asset::Model& model);
    void removeModel(u32 firstGroup);

    // Once per frame, before draws are written: finishes loads (the frame waits for their copies),
    // and fills this frame slot's residency table.
    void beginFrame();
    u64 residencyAddress() const;  // this frame slot's table
    u64 poolAddress() const;       // the pool, as a Vertex* (and as the triangle bytes' u32*)
    Stats stats() const;

private:
    struct Group {
        u64 pageOffset = 0; // in the model's page data / file
        u32 pageSize = 0;
        u32 poolOffset = kNotResident; // in units
        bool root = false;
    };
    struct ModelEntry {
        u32 firstGroup = 0;
        u32 groupCount = 0;
        asset::AssetVector<u8> pageData; // models built at runtime: their pages
        std::filesystem::path pageFile;  // cooked models: read from here
        u64 pageFileOffset = 0;
    };
    struct LoadedGroup {
        u32 id;     // global group; kNotResident: its model was removed while it loaded
        u32 offset; // in the pool, units
        u32 units;
    };
    struct Load {
        rhi::SyncPoint done;
        std::vector<LoadedGroup> groups;
    };
    struct PendingFree {
        u64 frame;
        u64 offset;
        u64 size;
    };

    bool loadGroups(ModelEntry& model, const std::vector<u32>& groups); // local group ids

    rhi::Device& m_device;
    rhi::BufferHandle m_pool;
    RangeAllocator m_poolAllocator;
    RangeAllocator m_groupIds;
    std::vector<Group> m_groups;      // by global id
    std::vector<u32> m_residency;     // the table's CPU copy, by global id
    std::map<u32, ModelEntry> m_models; // by first group
    std::vector<Load> m_loads;
    std::vector<PendingFree> m_pendingFrees; // pool ranges older frames may still read
    std::array<rhi::BufferHandle, rhi::kFramesInFlight> m_tables;
    std::array<u64, rhi::kFramesInFlight> m_tableCapacity{};
    u64 m_frame = 0;
    u64 m_pageBytes = 0;
};

} // namespace ember::render
