#pragma once

#include "ember/rhi/Types.h"

namespace ember::rhi {

class Device;

// Records GPU commands for one queue: the frame's main graphics list (Device::beginFrame), an extra
// list for any queue (Device::acquireCommandList), or an immediate submission. Never create one yourself.
//
// Binding model (see shaders/core/Bindless.slang):
// - Every pipeline shares one layout: a global bindless table of textures/samplers/storage images,
//   plus up to 128 bytes of push constants.
// - Shaders reach buffers through 64-bit device addresses passed in push constants or other buffers.
// So there are no per-draw descriptor sets: bind a pipeline, push constants, draw.
class CommandList {
public:
    void beginRendering(const RenderingDesc& desc); // also sets viewport + scissor to the full target
    void endRendering();
    void setViewport(f32 x, f32 y, f32 width, f32 height); // y-up: (0,0) is the top-left of the target
    void setScissor(i32 x, i32 y, u32 width, u32 height);

    void bindPipeline(PipelineHandle pipeline);
    void pushConstants(const void* data, u32 size);
    template <typename T>
    void pushConstants(const T& data)
    {
        static_assert(sizeof(T) <= kMaxPushConstantSize, "push constants are limited to 128 bytes");
        pushConstants(&data, sizeof(T));
    }

    void bindIndexBuffer(BufferHandle buffer, u64 offset = 0); // 32-bit indices
    void draw(u32 vertexCount, u32 instanceCount = 1, u32 firstVertex = 0, u32 firstInstance = 0);
    void drawIndexed(u32 indexCount, u32 instanceCount = 1, u32 firstIndex = 0, i32 vertexOffset = 0,
                     u32 firstInstance = 0);
    void dispatch(u32 groupsX, u32 groupsY = 1, u32 groupsZ = 1);
    // Group counts from a buffer the GPU wrote (state IndirectArgument): a DispatchIndirectCommand at `offset`.
    void dispatchIndirect(BufferHandle args, u64 offset = 0);

    // GPU-driven draws: the arguments come from buffers the GPU wrote (state IndirectArgument).
    // Up to maxDraws DrawIndirectCommands, `stride` bytes apart from `offset`; how many is read from
    // `count` at countOffset (a u32).
    void drawIndirectCount(BufferHandle args, u64 offset, BufferHandle count, u64 countOffset, u32 maxDraws,
                           u32 stride = sizeof(DrawIndirectCommand));
    // Mesh shading: launches task shader workgroups (or mesh shader ones, without a task shader).
    void drawMeshTasks(u32 groupsX, u32 groupsY = 1, u32 groupsZ = 1);
    // One DrawMeshTasksIndirectCommand at `offset`.
    void drawMeshTasksIndirect(BufferHandle args, u64 offset);

    // Barriers are collected and recorded together just before the next command that needs them.
    //
    // Moves a texture to a new state (layout + memory dependency). No-op if it's already in a read-only
    // state; a write state (e.g. ShaderReadWrite -> ShaderReadWrite) still waits for earlier writes.
    // Work done in that state on *another* queue must be waited for with a semaphore (SyncPoint):
    // a barrier only orders work on its own queue.
    void barrier(TextureHandle texture, ResourceState newState);
    void barrier(BufferHandle buffer, ResourceState newState); // same rules; buffers have no layout
    // Moves a texture to newState and throws away its contents (cheaper than keeping them).
    // `aliased` lists the last states of resources that used the same memory before (render graph
    // aliasing): their work has to finish before this texture overwrites the memory.
    void discard(TextureHandle texture, ResourceState newState, std::span<const ResourceState> aliased = {});
    // Makes all earlier writes visible to all later commands. Heavy-handed; prefer precise barriers.
    void globalBarrier();

    void copyBuffer(BufferHandle src, u64 srcOffset, BufferHandle dst, u64 dstOffset, u64 size);
    // Sets `size` bytes (a multiple of 4) from `offset` (also) to `value`, repeated. TransferDst.
    void fillBuffer(BufferHandle buffer, u64 offset, u64 size, u32 value);

    // Acceleration structure builds (Device::Features::rayQuery). `scratch`: the device address of
    // AccelerationStructureSizes::scratch bytes of a Storage buffer (aligned to 256), not shared with
    // another build before an accelerationStructureBarrier. `instances`: AccelerationStructureInstance
    // array by device address (16-byte aligned).
    void buildBlas(AccelerationStructureHandle blas, std::span<const BlasTriangles> geometries, u64 scratch);
    void buildTlas(AccelerationStructureHandle tlas, u64 instances, u32 instanceCount, u64 scratch);
    // Makes builds before it visible to later builds and to every shader (ray queries).
    void accelerationStructureBarrier();
    void copyBufferToTexture(BufferHandle src, u64 srcOffset, TextureHandle dst, u32 mip = 0, u32 layer = 0);
    // Copies mip 0 / layer 0, tightly packed. The texture must be in TransferSrc.
    void copyTextureToBuffer(TextureHandle src, BufferHandle dst, u64 dstOffset = 0);

    // Named regions shown in RenderDoc / Nsight captures.
    void beginLabel(const char* name);
    void endLabel();

    // Measures the GPU time of the commands between the two calls (they nest). Only frame lists
    // are timed (beginFrame / acquireCommandList); elsewhere the calls do nothing. The results
    // come back a few frames later through Device::gpuTimings.
    void beginTimer(const char* name);
    void endTimer();

    QueueType queue() const; // which queue this list will be submitted to

    struct Impl;
    CommandList() = default; // an empty list; only the Device hands out usable ones

private:
    friend class Device;
    Impl* m_impl = nullptr;
};

// RAII helper for CommandList::beginLabel / endLabel.
class ScopedLabel {
public:
    ScopedLabel(CommandList& cmd, const char* name)
        : m_cmd(cmd)
    {
        m_cmd.beginLabel(name);
    }
    ~ScopedLabel() { m_cmd.endLabel(); }
    ScopedLabel(const ScopedLabel&) = delete;
    ScopedLabel& operator=(const ScopedLabel&) = delete;

private:
    CommandList& m_cmd;
};

} // namespace ember::rhi
