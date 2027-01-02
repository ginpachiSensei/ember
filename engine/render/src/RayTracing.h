#pragma once

// The ray tracing scene (docs/design/ddgi.md), traced with ray queries (core/RayTracing.slang).
//
// Each model gets a fixed-detail proxy of its geometry: one cut of its cluster LOD DAG
// (asset::buildRayTracingProxy), so streamed models are covered too, without their pages. Each mesh
// of the proxy becomes a bottom-level structure (BLAS) with one geometry per primitive, built once
// when the model's upload has landed. Every frame the scene's instances go into this frame slot's
// top-level structure (TLAS), with an RtInstance per instance that tells shaders what they hit.
// Alpha-blended primitives and skinned nodes are left out; alpha-masked primitives are non-opaque,
// so the ray query loop runs their alpha test.

#include "GpuTypes.h"

#include "ember/asset/Model.h"
#include "ember/core/Types.h"
#include "ember/rhi/CommandList.h"
#include "ember/rhi/Device.h"

#include <array>
#include <span>
#include <vector>

namespace ember::render {

// The proxy's detail: DAG error up to this fraction of each primitive's bounding radius.
inline constexpr f32 kRtProxyError = 0.005f;

// A model's ray tracing geometry.
struct RtModel {
    rhi::BufferHandle vertices;   // the proxy's asset::Vertex array
    rhi::BufferHandle indices;    // u32
    rhi::BufferHandle geometries; // gpu::RtGeometry per traced primitive, mesh by mesh
    rhi::BufferHandle structures; // every BLAS, at 256-byte aligned offsets
    rhi::BufferHandle scratch;    // build scratch, until the builds are recorded
    std::vector<rhi::AccelerationStructureHandle> blas; // per mesh; invalid: nothing to trace
    std::vector<u32> firstGeometry;                     // per mesh, into geometries
    std::vector<std::vector<rhi::BlasTriangles>> builds; // per mesh, until built
    std::vector<u64> scratchOffsets;                     // per mesh
    u64 triangles = 0;
    bool built = false;
};

// What createRtModel's uploads point into: keep it alive until Device::uploadAsync.
struct RtModelData {
    asset::RayTracingProxy proxy;
    std::vector<gpu::RtGeometry> geometries;
};

// Builds the proxy, creates its buffers and the (empty) structures, and appends the proxy's copies to
// `uploads`. `materialFlags` are the model's gpu::Material flags. Returns an RtModel with no
// structures when the model has nothing to trace.
RtModel createRtModel(rhi::Device& device, const asset::Model& model, std::span<const u32> materialFlags,
                      RtModelData& data, std::vector<rhi::BufferUpload>& uploads);
void destroyRtModel(rhi::Device& device, RtModel& model);
// Records the model's BLAS builds (once its upload is visible to this command list), then frees the
// scratch. Needs an accelerationStructureBarrier before anything uses them.
void recordBlasBuilds(rhi::Device& device, rhi::CommandList& cmd, RtModel& model);

// The per-frame top level.
class RtScene {
public:
    explicit RtScene(rhi::Device& device);
    ~RtScene();
    RtScene(const RtScene&) = delete;
    RtScene& operator=(const RtScene&) = delete;

    // This frame's instances: clear, add each, then prepare (writes them into the frame slot's buffers).
    void clear();
    void add(const RtModel& model, u32 mesh, const mat4& world, u64 materials);
    void prepare();
    // Records the TLAS build of the prepared slot (then an accelerationStructureBarrier).
    void record(rhi::CommandList& cmd) const;

    u32 instanceCount() const { return static_cast<u32>(m_instances.size()); }
    u32 sceneIndex() const;       // the prepared TLAS in gScenes
    u64 instancesAddress() const; // its RtInstance array
    rhi::BufferHandle structureBuffer() const { return m_slots[m_slot].structure; }

private:
    struct Slot {
        rhi::BufferHandle instances;   // rhi::AccelerationStructureInstance, CPU written
        rhi::BufferHandle rtInstances; // gpu::RtInstance, CPU written
        rhi::BufferHandle structure;
        rhi::BufferHandle scratch;
        rhi::AccelerationStructureHandle tlas;
        u32 capacity = 0;
        u64 scratchAddress = 0; // aligned
    };
    void destroySlot(Slot& slot);

    rhi::Device& m_device;
    std::array<Slot, rhi::kFramesInFlight> m_slots;
    u32 m_slot = 0;
    std::vector<rhi::AccelerationStructureInstance> m_instances;
    std::vector<gpu::RtInstance> m_rtInstances;
};

} // namespace ember::render
