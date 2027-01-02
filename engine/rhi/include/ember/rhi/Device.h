#pragma once

#include "ember/core/Types.h"
#include "ember/platform/Window.h"
#include "ember/rhi/CommandList.h"
#include "ember/rhi/Types.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ember::rhi {

struct DeviceDesc {
    platform::NativeWindowHandle window;
    u32 width = 0;
    u32 height = 0;
    bool enableValidation = false;
    bool vsync = true;
};

// The GPU: owns the Vulkan instance, device, swapchain, frame synchronization,
// the bindless descriptor table and every resource created through it.
// No Vulkan types appear in this header, so the rest of the engine stays API-agnostic.
//
// Resources are referenced by handles. Destroying a resource is deferred until the GPU
// has finished every frame that might still use it, so it's safe to destroy at any time.
//
// Queues: work can be submitted to the graphics, compute and transfer queues (see QueueType).
// Each queue has a timeline semaphore; every submission returns the SyncPoint it signals, and
// other submissions (or the CPU) can wait for it. Resources are shared between the queues, so no
// ownership transfers are needed, but work on different queues must be ordered with SyncPoints.
class Device {
public:
    static std::unique_ptr<Device> create(const DeviceDesc& desc);
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // --- Frame ---------------------------------------------------------------------------------
    // Returns the frame's main graphics command list, or nullptr when this frame should be skipped
    // (e.g. window minimized or swapchain rebuilt). The main list is submitted last, by endFrame(),
    // after any lists submitted with submit() during the frame.
    CommandList* beginFrame();
    void endFrame(); // moves the backbuffer to Present, submits the main list and presents
    TextureHandle backbuffer() const; // the swapchain image for the current frame
    Format backbufferFormat() const;
    u32 backbufferWidth() const;
    u32 backbufferHeight() const;
    bool isBackbufferSrgb() const; // true: write linear colors, the hardware converts to sRGB
    u32 frameIndex() const;        // 0 .. kFramesInFlight-1, for per-frame resources

    void resize(u32 width, u32 height);
    void waitIdle();

    // Records commands, submits them and waits for the GPU. For loading and one-off setup work.
    void immediateSubmit(const std::function<void(CommandList&)>& record);

    // --- Queues and submissions -----------------------------------------------------------------
    // An extra command list for this frame (between beginFrame and endFrame), on any queue.
    CommandList* acquireCommandList(QueueType queue);
    // Submits a list from acquireCommandList. It starts once every `waits` point is reached.
    SyncPoint submit(CommandList* list, std::span<const SyncPoint> waits = {});
    // Makes every graphics submission of the current frame wait for `point` (free if it's already done).
    // For data produced elsewhere (e.g. an upload) that this frame's rendering reads.
    void addFrameWait(SyncPoint point);
    bool isComplete(SyncPoint point) const; // non-blocking
    SyncPoint lastSubmitted(QueueType queue) const;

    struct QueueInfo {
        u32 family = 0;
        u32 index = 0;
        bool dedicated = false; // false: shares the graphics queue (no overlap)
    };
    QueueInfo queueInfo(QueueType queue) const;

    // Copies data into buffers and textures on the transfer queue without blocking. Buffers need
    // TransferDst usage; textures need TransferDst and end up in ShaderRead. Wait for the returned
    // point (isComplete, then addFrameWait) before rendering with the resources.
    SyncPoint uploadAsync(std::span<const BufferUpload> buffers, std::span<const TextureUpload> textures);

    // --- Buffers -------------------------------------------------------------------------------
    // GpuOnly buffers with initialData are filled through a staging copy (blocking).
    BufferHandle createBuffer(const BufferDesc& desc, const void* initialData = nullptr);
    // A GpuOnly buffer in caller-provided memory (see createHeap). Destroying it leaves the memory alone.
    BufferHandle createPlacedBuffer(const BufferDesc& desc, HeapHandle heap, u64 offset);
    void destroyBuffer(BufferHandle buffer);
    void* mappedData(BufferHandle buffer); // Upload/Readback memory only; stays mapped for its lifetime
    u64 deviceAddress(BufferHandle buffer); // the 64-bit pointer shaders use to read it
    u64 bufferSize(BufferHandle buffer) const;

    // --- Textures ------------------------------------------------------------------------------
    TextureHandle createTexture(const TextureDesc& desc);
    // A texture in caller-provided memory. Several placed resources may overlap (aliasing),
    // as long as only one of them is in use at a time; see CommandList::discard.
    TextureHandle createPlacedTexture(const TextureDesc& desc, HeapHandle heap, u64 offset);
    void destroyTexture(TextureHandle texture);
    const TextureDesc& textureDesc(TextureHandle texture) const;
    // Blocking upload of one mip of one layer (cube face). Leaves the texture in ShaderRead.
    void uploadTexture(TextureHandle texture, const void* data, u64 size, u32 mip = 0, u32 layer = 0);
    // Fills mips 1.. from mip 0 with linear downsampling (blocking). Needs TransferSrc|TransferDst usage.
    void generateMips(TextureHandle texture);

    u32 bindlessIndex(TextureHandle texture) const;              // index into the sampled-texture table
    u32 storageIndex(TextureHandle texture, u32 mip = 0) const;  // index into the storage-image table

    SamplerHandle createSampler(const SamplerDesc& desc);
    u32 bindlessIndex(SamplerHandle sampler) const;

    // --- Memory heaps (for placed resources) ---------------------------------------------------
    MemoryRequirements memoryRequirements(const TextureDesc& desc) const;
    MemoryRequirements memoryRequirements(const BufferDesc& desc) const;
    // GPU-local memory. memoryTypeBits: the AND of the requirements of what will be placed in it.
    HeapHandle createHeap(u64 size, u32 memoryTypeBits, const char* debugName = nullptr);
    void destroyHeap(HeapHandle heap); // destroy the resources placed in it first

    // --- Ray tracing (Features::rayQuery) -------------------------------------------------------
    // An acceleration structure lives in a range of a buffer with AccelerationStructure usage;
    // sizes come from the *Sizes functions. Build it with CommandList::buildBlas / buildTlas.
    // Top-level ones get a slot in the bindless table (gScenes in core/Bindless.slang).
    AccelerationStructureSizes blasSizes(std::span<const BlasTriangles> geometries) const;
    AccelerationStructureSizes tlasSizes(u32 instanceCount) const;
    AccelerationStructureHandle createAccelerationStructure(bool topLevel, BufferHandle buffer, u64 offset, u64 size,
                                                            const char* debugName = nullptr);
    void destroyAccelerationStructure(AccelerationStructureHandle structure);
    u64 accelerationStructureAddress(AccelerationStructureHandle structure) const; // for instances
    u32 bindlessIndex(AccelerationStructureHandle topLevel) const;

    // --- Pipelines -----------------------------------------------------------------------------
    PipelineHandle createGraphicsPipeline(const GraphicsPipelineDesc& desc); // invalid handle on failure
    PipelineHandle createComputePipeline(const ComputePipelineDesc& desc);
    void destroyPipeline(PipelineHandle pipeline);

    // --- Dear ImGui (renderer side) ------------------------------------------------------------
    // Needs an ImGui context to exist; shut down before destroying it.
    void initImGui();
    void shutdownImGui();
    void beginImGuiFrame();
    void renderImGui(CommandList& cmd); // draws ImGui::GetDrawData() on top of the backbuffer

    const char* gpuName() const;

    // Optional GPU features, enabled when the GPU has them.
    struct Features {
        bool meshShaders = false; // VK_EXT_mesh_shader: task + mesh shader pipelines
        bool bufferInt64Atomics = false; // 64-bit atomic min/max on storage buffers (software rasterizer)
        bool fragmentStores = false;     // fragment shaders may write storage buffers (software raster merge)
        bool rayQuery = false;           // VK_KHR_ray_query + acceleration structures (DDGI)
    };
    const Features& features() const;

    struct MemoryUsage {
        u64 usedBytes = 0;   // allocated by this process in GPU-local memory
        u64 budgetBytes = 0; // what the OS says this process can use before things slow down
    };
    MemoryUsage gpuMemory() const;

    struct FrameStats {
        u32 barriers = 0;    // image + buffer barriers recorded
        u32 submissions = 0; // queue submissions (all queues)
    };
    FrameStats lastFrameStats() const; // of the last finished frame

    // GPU time of each CommandList::beginTimer/endTimer pair of the newest frame the GPU finished
    // (kFramesInFlight frames old), in recording order. Queues that can't write timestamps are left out.
    struct GpuTiming {
        std::string name;
        QueueType queue = QueueType::Graphics;
        u32 depth = 0; // nesting level
        f32 ms = 0.0f;
    };
    const std::vector<GpuTiming>& gpuTimings() const;

    struct Impl;

private:
    explicit Device(std::unique_ptr<Impl> impl);
    static void attach(CommandList& list, CommandList::Impl* impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace ember::rhi
