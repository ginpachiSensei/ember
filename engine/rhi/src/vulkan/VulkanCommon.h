#pragma once

// Internal to the Vulkan backend: the real definitions behind Device::Impl and CommandList::Impl.

#include "ember/core/Assert.h"
#include "ember/core/Log.h"
#include "ember/core/SlotMap.h"
#include "ember/rhi/Device.h"

#include "VmaUsage.h"

#include <array>
#include <cstdlib>
#include <deque>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ember::rhi {

const char* vkResultName(VkResult result);

// Any failure here is a bug or a broken driver, so we stop immediately with a clear message.
#define EMBER_VK_CHECK(expr)                                                                       \
    do {                                                                                           \
        const VkResult result_ = (expr);                                                           \
        if (result_ != VK_SUCCESS) {                                                               \
            EMBER_LOG_FATAL("{} failed: {} ({}:{})", #expr, ::ember::rhi::vkResultName(result_),   \
                            __FILE__, __LINE__);                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

// Sizes of the bindless tables (descriptor set 0). Must match shaders/core/Bindless.slang.
inline constexpr u32 kMaxSampledTextures = 16384;
inline constexpr u32 kMaxSamplers = 128;
inline constexpr u32 kMaxStorageImages = 4096;
inline constexpr u32 kBindingSampled = 0;
inline constexpr u32 kBindingSamplers = 1;
inline constexpr u32 kBindingStorage = 2;
inline constexpr u32 kBindingScenes = 3; // top-level acceleration structures (only with ray queries)
inline constexpr u32 kMaxScenes = 64;
inline constexpr u32 kInvalidIndex = ~0u;

VkFormat toVk(Format format);

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE; // the heap's allocation for placed buffers
    bool ownsMemory = true;                    // false: placed in a heap
    void* mapped = nullptr;
    VkDeviceAddress address = 0;
    ResourceState state = ResourceState::Undefined;
    BufferDesc desc;
};

struct VulkanTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE; // null for swapchain images; the heap's for placed textures
    bool ownsMemory = true;                    // false: placed in a heap
    bool swapchainImage = false;               // owned by the swapchain
    VkImageView view = VK_NULL_HANDLE;         // full view, used for sampling and attachments
    std::vector<VkImageView> mipViews;         // per-mip storage views
    std::vector<u32> storageIndices;           // per-mip bindless storage indices
    u32 sampledIndex = kInvalidIndex;
    ResourceState state = ResourceState::Undefined;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    TextureDesc desc;
};

struct VulkanSampler {
    VkSampler sampler = VK_NULL_HANDLE;
    u32 index = kInvalidIndex;
};

struct VulkanPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
};

struct VulkanAccelerationStructure {
    VkAccelerationStructureKHR structure = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    bool topLevel = false;
    u32 index = kInvalidIndex; // bindless slot (top level)
};

struct VulkanHeap {
    VmaAllocation allocation = VK_NULL_HANDLE;
    u64 size = 0;
};

// One of the logical queues (QueueType). Several may share one VkQueue when the GPU has fewer queues.
struct Queue {
    VkQueue queue = VK_NULL_HANDLE;
    u32 family = 0;
    u32 index = 0;
    bool dedicated = false;    // has its own VkQueue, separate from graphics
    bool graphics = false;     // the family supports graphics (and so every stage)
    VkPipelineStageFlags2 stages = 0;       // pipeline stages its family supports
    VkPipelineStageFlags2 primaryStage = 0; // stand-in when a barrier's stages all belong to other queues
    VkSemaphore timeline = VK_NULL_HANDLE;  // signaled with `submitted` by each submission
    u64 submitted = 0;
    mutable u64 completed = 0; // cached; refreshed by Device::Impl::completedValue
};

// Hands out indices into a bindless table and recycles freed ones.
class IndexAllocator {
public:
    explicit IndexAllocator(u32 capacity)
        : m_capacity(capacity)
    {
    }
    u32 allocate()
    {
        if (!m_free.empty()) {
            const u32 index = m_free.back();
            m_free.pop_back();
            return index;
        }
        EMBER_VERIFY(m_next < m_capacity);
        return m_next++;
    }
    void release(u32 index) { m_free.push_back(index); }

private:
    u32 m_capacity;
    u32 m_next = 0;
    std::vector<u32> m_free;
};

struct CommandList::Impl {
    Device::Impl* device = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    QueueType queue = QueueType::Graphics;
    // Barriers waiting to be recorded together in one vkCmdPipelineBarrier2 call.
    std::vector<VkImageMemoryBarrier2> imageBarriers;
    std::vector<VkBufferMemoryBarrier2> bufferBarriers;
    bool frameList = false;      // from beginList: may write timestamps
    std::vector<u32> openTimers; // FrameData::timers indices (~0u: not timed)

    void flushBarriers();
};

// The command lists one queue used in one frame slot. Reset when the slot comes around again.
struct QueueFrame {
    VkCommandPool pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> buffers;
    u32 used = 0;
    std::deque<CommandList::Impl> impls; // deque: CommandList keeps a pointer, so addresses must not move
    std::deque<CommandList> lists;
};

// Only graphics and compute record per-frame lists. Transfers are tracked on their own, so a big
// upload never holds up the frame loop.
inline constexpr u32 kFrameQueues = 2;

// GPU timers: two timestamps each, in the frame slot's query pool.
inline constexpr u32 kMaxTimestamps = 512;

struct GpuTimer {
    std::string name;
    QueueType queue;
    u32 depth;
    u32 query; // start; the end is query + 1
};

struct FrameData {
    std::array<QueueFrame, kFrameQueues> queues;
    VkQueryPool timestamps = VK_NULL_HANDLE;
    u32 queriesUsed = 0;
    std::vector<GpuTimer> timers;
    VkSemaphore imageAvailable = VK_NULL_HANDLE; // signaled when the swapchain image can be drawn to
    u64 frameNumber = 0;                         // which frame last used this slot
    std::array<u64, kFrameQueues> timelineValues{}; // reached once the GPU finished that frame
};

struct Device::Impl {
    DeviceDesc desc;

    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    bool debugUtils = false;
    VkSurfaceKHR surface = VK_NULL_HANDLE;

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties gpuProperties{};
    u32 graphicsFamily = 0;
    Device::Features features;
    // Every shader stage the device has enabled (task/mesh only with mesh shaders): what barriers
    // for "shader read/write" wait on.
    VkPipelineStageFlags2 shaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    std::array<Queue, kQueueCount> queues;
    std::vector<u32> sharingFamilies; // distinct queue families; resources are CONCURRENT across them
    VmaAllocator allocator = VK_NULL_HANDLE;

    // Bindless table + the one pipeline layout every pipeline uses.
    VkDescriptorSetLayout bindlessLayout = VK_NULL_HANDLE;
    VkDescriptorPool bindlessPool = VK_NULL_HANDLE;
    VkDescriptorSet bindlessSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    IndexAllocator sampledIndices{kMaxSampledTextures};
    IndexAllocator samplerIndices{kMaxSamplers};
    IndexAllocator storageIndices{kMaxStorageImages};
    IndexAllocator sceneIndices{kMaxScenes};

    SlotMap<VulkanBuffer, BufferTag> buffers;
    SlotMap<VulkanTexture, TextureTag> textures;
    SlotMap<VulkanSampler, SamplerTag> samplers;
    SlotMap<VulkanPipeline, PipelineTag> pipelines;
    SlotMap<VulkanHeap, HeapTag> heaps;
    SlotMap<VulkanAccelerationStructure, AccelerationStructureTag> accelerationStructures;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchainFormat = VK_FORMAT_UNDEFINED;
    Format swapchainRhiFormat = Format::Unknown;
    VkExtent2D swapchainExtent{};
    u32 swapchainMinImageCount = 0;
    std::vector<TextureHandle> swapchainTextures;
    std::vector<VkSemaphore> renderFinished; // one per swapchain image, waited on by present

    std::array<FrameData, kFramesInFlight> frames{};
    u32 frameIndex = 0;
    u32 imageIndex = 0;
    u64 frameNumber = 1;      // the frame being recorded (or about to be)
    u64 completedFrame = 0;   // every frame up to this one has finished on the GPU
    bool frameActive = false;
    CommandList* frameCommandList = nullptr; // the main graphics list of the current frame
    std::vector<SyncPoint> frameWaits;       // every graphics submission this frame waits for these

    Device::FrameStats stats;     // being counted for the current frame
    Device::FrameStats lastStats; // of the previous frame

    f32 timestampPeriodNs = 0.0f;                  // 0: timestamps unsupported
    std::array<u64, kFrameQueues> timestampMask{}; // valid bits per queue (0: that queue can't time)
    std::vector<Device::GpuTiming> timings;        // of the newest finished frame
    void collectTimings(FrameData& frame);

    // Destruction waits until the GPU finished the frame that might still use the resource,
    // and any transfer submitted before the destroy call.
    struct PendingDelete {
        u64 frame;
        u64 transferValue;
        std::function<void()> destroy;
    };
    std::vector<PendingDelete> pendingDeletes;

    VkCommandPool immediatePool = VK_NULL_HANDLE;
    VkFence immediateFence = VK_NULL_HANDLE;

    // Async uploads: their command buffers are freed once the transfer timeline passes them.
    struct PendingTransfer {
        VkCommandBuffer cmd;
        u64 value;
    };
    VkCommandPool transferPool = VK_NULL_HANDLE;
    std::vector<PendingTransfer> pendingTransfers;

    bool swapchainDirty = false;
    u32 pendingWidth = 0;
    u32 pendingHeight = 0;

    bool imguiEnabled = false;

    bool init();
    void shutdown();

    bool createInstance();
    bool createSurface();
    bool pickGpu();
    void selectQueues();
    std::vector<u32> queueCounts; // queues created per family
    bool createDevice();
    void createBindless();
    void createFrames();
    bool createSwapchain(u32 width, u32 height);
    void destroySwapchainObjects();
    bool recreateSwapchain();

    void deferDelete(std::function<void()> fn)
    {
        pendingDeletes.push_back({frameNumber, queue(QueueType::Transfer).submitted, std::move(fn)});
    }
    void runPendingDeletes(bool all);
    void recycleTransfers(); // frees command buffers of finished uploads
    void destroyTextureNow(VulkanTexture& texture);
    void setDebugName(VkObjectType type, u64 object, const char* name);

    Queue& queue(QueueType type) { return queues[static_cast<u32>(type)]; }
    const Queue& queue(QueueType type) const { return queues[static_cast<u32>(type)]; }
    u64 completedValue(QueueType type) const;
    // Submits one command buffer: waits for `waits`, then signals the queue's next timeline value
    // (returned). The binary semaphores are for the swapchain (acquire / present).
    SyncPoint submitCommandBuffer(QueueType type, VkCommandBuffer cmd, std::span<const SyncPoint> waits,
                                  VkSemaphore binaryWait = VK_NULL_HANDLE, VkSemaphore binarySignal = VK_NULL_HANDLE);
    CommandList* beginList(QueueType type);
    void bindBindless(VkCommandBuffer cmd, QueueType type);
    // Fills in the sharing mode of a buffer or image create info.
    template <typename CreateInfo>
    void setSharing(CreateInfo& info) const
    {
        if (sharingFamilies.size() > 1) {
            info.sharingMode = VK_SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = static_cast<u32>(sharingFamilies.size());
            info.pQueueFamilyIndices = sharingFamilies.data();
        } else {
            info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }
    }

    VulkanBuffer& buffer(BufferHandle handle)
    {
        VulkanBuffer* b = buffers.get(handle);
        EMBER_VERIFY(b != nullptr);
        return *b;
    }
    VulkanTexture& texture(TextureHandle handle)
    {
        VulkanTexture* t = textures.get(handle);
        EMBER_VERIFY(t != nullptr);
        return *t;
    }
};

} // namespace ember::rhi
