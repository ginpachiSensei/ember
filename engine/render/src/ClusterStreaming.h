#pragma once

// Cluster page streaming (docs/design/cluster-streaming.md): which DAG groups of the streamed models
// are in GPU memory, and where.
//
// Pages live in one pool buffer, sub-allocated in 32-byte units (one asset::Vertex). The residency
// table has one u32 per group of every streamed model: the page's pool offset in those units (so
// also its first vertex's index), or kNotResident. The CPU owns the table and copies it into this
// frame slot's buffer every frame, so every pass of a frame sees one consistent set; shaders read
// it through gpu::Draw::groupResidency.
//
// The loop: the camera passes' task shaders list the groups their cut draws or wants (finer groups
// that are missing; see streamRequest in core/Common.slang). The list comes back a few frames
// later. Wanted groups are loaded together with any missing dependencies, coarse first, so the
// resident set stays closed under dependencies: the cut then never has holes or overlaps. Pages of
// cooked models are read on a worker thread. When the pool is full, groups no cut has used for a
// while are evicted, finest first (a group stays while a resident group depends on it), and their
// pool ranges are reused once no frame in flight can read them.

#include "ember/asset/Model.h"
#include "ember/core/Types.h"
#include "ember/rhi/Device.h"

#include <array>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <span>
#include <thread>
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
    // A group the cuts haven't used for this many frames may be evicted (requests arrive a few
    // frames late, so anything shorter could evict what is on screen).
    static constexpr u64 kEvictAfterFrames = 16;
    // Page bytes started loading per frame at most, so a big camera move doesn't stall a frame.
    static constexpr u64 kMaxLoadBytesPerFrame = 16ull << 20;

    struct Stats {
        u64 poolBytes = 0;
        u64 poolUsed = 0;
        u32 groups = 0;         // of every streamed model
        u32 residentGroups = 0;
        u32 loading = 0;        // groups being read or copied to the pool
        u64 pageBytes = 0;      // all pages of every streamed model
        u32 models = 0;
        u32 requests = 0;       // in the list read this frame
        u64 loadedBytes = 0;    // since startup
        u64 evictions = 0;      // since startup
    };

    ClusterStreamer(rhi::Device& device, u64 poolBytes);
    ~ClusterStreamer();
    ClusterStreamer(const ClusterStreamer&) = delete;
    ClusterStreamer& operator=(const ClusterStreamer&) = delete;

    // Registers a model's groups (asset::Model::lodGroups) and starts loading its root pages; the
    // rest stream in on request. Returns its first global group id, or kNotResident if the pool
    // can't hold the roots.
    u32 addModel(const asset::Model& model);
    void removeModel(u32 firstGroup);

    // Once per frame, before draws are written, with this frame slot's earlier GPU work finished:
    // takes in that frame's requests, finishes loads (the frame waits for their copies), starts new
    // ones, evicts, and fills this frame slot's residency table.
    void beginFrame();
    u64 residencyAddress() const; // this frame slot's table
    u64 poolAddress() const;      // the pool, as a Vertex* (and as the triangle bytes' u32*)
    Stats stats() const;

    // GPU request list (gpu::kStreamRequestHeader bytes, then requestCapacity() ids) and the
    // per-group words that dedupe it (gpu::FrameData::streamFrames). The frame's passes: clear the
    // list's count (and the words, when clearFrameWords()), let the camera passes append, copy the
    // list to readbackBuffer().
    rhi::BufferHandle requestBuffer() const { return m_requests; }
    rhi::BufferHandle frameWordBuffer() const { return m_frameWords; }
    rhi::BufferHandle readbackBuffer() const; // this frame slot's
    u32 requestCapacity() const { return m_requestCapacity; }
    u32 streamFrame() const { return static_cast<u32>(m_frame); } // never 0
    bool clearFrameWords() const { return m_clearFrameWords; }
    void requestsRecorded(); // the frame's graph has the passes above

private:
    enum class State : u8 { NotResident, Loading, Resident };
    struct Group {
        u64 pageOffset = 0; // in the model's page data / file
        u32 pageSize = 0;
        u32 poolOffset = kNotResident; // in units, while Loading or Resident
        u64 lastUsed = 0;              // frame the cut last drew it
        u32 model = kNotResident;      // first group of its model; kNotResident: a free id
        u32 holders = 0;               // finer groups depending on it that are Loading or Resident
        State state = State::NotResident;
        bool root = false;
        std::vector<u32> dependencies; // global ids
    };
    struct ModelEntry {
        u32 firstGroup = 0;
        u32 groupCount = 0;
        u64 serial = 0;                  // tells a removed model's late loads from a new one's
        asset::AssetVector<u8> pageData; // models built at runtime: their pages
        std::filesystem::path pageFile;  // cooked models: read from here
        u64 pageFileOffset = 0;
    };
    struct LoadedGroup {
        u32 id;     // global group
        u32 offset; // in the pool, units
        u32 units;
        u64 fileOffset; // read jobs: absolute
        u32 size;
    };
    // Pages of one model on their way: read (worker), then copied (transfer queue).
    struct Job {
        u32 model = 0;
        u64 serial = 0;
        std::filesystem::path file;
        std::vector<LoadedGroup> groups;
        std::vector<u8> data; // the pages, back to back
        bool ok = true;
    };
    struct Load {
        rhi::SyncPoint done;
        u32 model = 0;
        u64 serial = 0;
        std::vector<LoadedGroup> groups;
    };
    struct PendingFree {
        u64 frame;
        u64 offset;
        u64 size;
    };

    bool liveJob(u32 model, u64 serial) const;
    void takeRequests();
    void finishLoads();
    void startLoads();
    // Reserves pool ranges for `ids` (local order: coarse first) and hands them to the loader.
    bool queueGroups(ModelEntry& model, const std::vector<u32>& ids);
    void upload(Job& job);
    void dropGroup(u32 id); // Loading or Resident -> NotResident, releasing what it holds
    bool evict(u64 units);  // queues frees of at least `units`; false if nothing may go
    void workerLoop();
    void ensureRequestBuffers();

    rhi::Device& m_device;
    rhi::BufferHandle m_pool;
    RangeAllocator m_poolAllocator;
    RangeAllocator m_groupIds;
    std::vector<Group> m_groups;        // by global id
    std::vector<u32> m_residency;       // the table's CPU copy, by global id
    std::map<u32, ModelEntry> m_models; // by first group
    std::vector<Load> m_loads;
    std::vector<PendingFree> m_pendingFrees; // pool ranges older frames may still read
    std::vector<u32> m_wanted;               // requested this frame, not resident
    std::array<rhi::BufferHandle, rhi::kFramesInFlight> m_tables;
    std::array<u64, rhi::kFramesInFlight> m_tableCapacity{};
    u64 m_frame = 0;
    u64 m_pageBytes = 0;
    u64 m_serial = 0;
    u32 m_lastRequests = 0;
    u64 m_loadedBytes = 0;
    u64 m_evictions = 0;

    // Requests
    rhi::BufferHandle m_requests;
    rhi::BufferHandle m_frameWords;
    std::array<rhi::BufferHandle, rhi::kFramesInFlight> m_readbacks;
    std::array<u32, rhi::kFramesInFlight> m_readbackCapacity{};
    std::array<bool, rhi::kFramesInFlight> m_readbackWritten{};
    u32 m_requestCapacity = 0;
    bool m_clearFrameWords = false;

    // Loader thread: jobs in, finished jobs out (both in order).
    std::thread m_worker;
    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::deque<Job> m_jobs;
    std::deque<Job> m_done;
    u32 m_jobsInFlight = 0; // queued or being read
    bool m_quit = false;
};

} // namespace ember::render
