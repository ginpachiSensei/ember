#include "VulkanCommon.h"
#include <algorithm>

namespace ember::rhi {

namespace {

struct StateInfo {
    VkImageLayout layout;
    VkPipelineStageFlags2 stages;
    VkAccessFlags2 access;
};

// Layout (textures only), stages and memory accesses of a resource in a state.
// storage: the texture has storage usage, so it stays in GENERAL whenever shaders touch it.
// shaderStages: every shader stage the device has (Device::Impl::shaderStages).
StateInfo stateInfo(VkPipelineStageFlags2 shaderStages, ResourceState state, bool storage, bool buffer)
{
    const VkAccessFlags2 shaderRead =
        buffer ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    switch (state) {
    case ResourceState::Undefined:
        return {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    case ResourceState::ShaderRead:
        return {storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, shaderStages, shaderRead};
    case ResourceState::ShaderReadWrite:
        return {VK_IMAGE_LAYOUT_GENERAL, shaderStages, shaderRead | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    case ResourceState::ColorAttachment:
        return {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
    case ResourceState::DepthAttachment:
        return {VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case ResourceState::TransferSrc:
        return {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
    case ResourceState::TransferDst:
        return {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
    case ResourceState::Present:
        return {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    case ResourceState::IndirectArgument:
        return {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
    case ResourceState::IndexBuffer:
        return {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT};
    }
    return {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT};
}

bool isReadOnly(ResourceState state)
{
    return state == ResourceState::ShaderRead || state == ResourceState::TransferSrc ||
           state == ResourceState::Present || state == ResourceState::IndirectArgument ||
           state == ResourceState::IndexBuffer;
}

// A barrier may only name stages its queue supports (a compute queue has no fragment shaders).
// Stages of other queues are dropped: that work is ordered by the semaphore the submission waits on,
// not by this barrier. If nothing is left, the source becomes the queue's own main stage, which
// still chains after the semaphore wait (that's what makes a layout transition happen after it).
void fitSourceToQueue(const Queue& queue, VkPipelineStageFlags2& stages, VkAccessFlags2& access)
{
    if (stages == VK_PIPELINE_STAGE_2_NONE || queue.graphics) {
        return;
    }
    const VkPipelineStageFlags2 kept = stages & queue.stages;
    if (kept == 0) {
        stages = queue.primaryStage;
        access = VK_ACCESS_2_NONE;
    } else {
        stages = kept;
    }
}

void fitDestinationToQueue(const Queue& queue, VkPipelineStageFlags2& stages, VkAccessFlags2& access)
{
    if (queue.graphics) {
        return;
    }
    stages &= queue.stages;
    if (stages == 0) {
        access = VK_ACCESS_2_NONE; // the reader is on another queue and waits with a semaphore
    }
}

VkAttachmentLoadOp toVk(LoadOp op)
{
    switch (op) {
    case LoadOp::Load: return VK_ATTACHMENT_LOAD_OP_LOAD;
    case LoadOp::Clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadOp::DontCare: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

} // namespace

void CommandList::Impl::flushBarriers()
{
    if (imageBarriers.empty() && bufferBarriers.empty()) {
        return;
    }
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = static_cast<u32>(imageBarriers.size());
    dependency.pImageMemoryBarriers = imageBarriers.data();
    dependency.bufferMemoryBarrierCount = static_cast<u32>(bufferBarriers.size());
    dependency.pBufferMemoryBarriers = bufferBarriers.data();
    vkCmdPipelineBarrier2(cmd, &dependency);
    device->stats.barriers += static_cast<u32>(imageBarriers.size() + bufferBarriers.size());
    imageBarriers.clear();
    bufferBarriers.clear();
}

namespace {

void addImageBarrier(CommandList::Impl& list, VulkanTexture& t, StateInfo from, ResourceState fromState,
                     ResourceState newState)
{
    const bool storage = has(t.desc.usage, TextureUsage::Storage);
    const StateInfo to = stateInfo(list.device->shaderStages, newState, storage, false);
    const Queue& queue = list.device->queue(list.queue);

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = from.stages;
    barrier.srcAccessMask = isReadOnly(fromState) ? VK_ACCESS_2_NONE : from.access; // reads need no flush
    barrier.dstStageMask = to.stages;
    barrier.dstAccessMask = to.access;
    fitSourceToQueue(queue, barrier.srcStageMask, barrier.srcAccessMask);
    fitDestinationToQueue(queue, barrier.dstStageMask, barrier.dstAccessMask);
    barrier.oldLayout = from.layout;
    barrier.newLayout = to.layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = t.image;
    barrier.subresourceRange = {t.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};

    const bool nothingToDo = barrier.oldLayout == barrier.newLayout && barrier.srcStageMask == VK_PIPELINE_STAGE_2_NONE &&
                             barrier.srcAccessMask == VK_ACCESS_2_NONE;
    if (!nothingToDo) {
        list.imageBarriers.push_back(barrier);
    }
    t.state = newState;
}

} // namespace

void CommandList::barrier(TextureHandle handle, ResourceState newState)
{
    VulkanTexture& t = m_impl->device->texture(handle);
    if (t.state == newState && isReadOnly(newState)) {
        return;
    }
    // Write-after-write in the same state still needs a dependency (e.g. two compute passes on one image).
    const StateInfo from = stateInfo(m_impl->device->shaderStages, t.state, has(t.desc.usage, TextureUsage::Storage), false);
    addImageBarrier(*m_impl, t, from, t.state, newState);
}

void CommandList::discard(TextureHandle handle, ResourceState newState, std::span<const ResourceState> aliased)
{
    VulkanTexture& t = m_impl->device->texture(handle);
    // Wait for whatever used the memory before, then transition from UNDEFINED (contents dropped).
    StateInfo from{VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    bool anyWrite = false;
    for (ResourceState previous : aliased) {
        const StateInfo info = stateInfo(m_impl->device->shaderStages, previous, true, false);
        from.stages |= info.stages;
        if (!isReadOnly(previous)) {
            from.access |= info.access;
            anyWrite = true;
        }
    }
    addImageBarrier(*m_impl, t, from, anyWrite ? ResourceState::ShaderReadWrite : ResourceState::ShaderRead, newState);
}

void CommandList::barrier(BufferHandle handle, ResourceState newState)
{
    VulkanBuffer& b = m_impl->device->buffer(handle);
    if (b.state == newState && isReadOnly(newState)) {
        return;
    }
    const StateInfo from = stateInfo(m_impl->device->shaderStages, b.state, false, true);
    const StateInfo to = stateInfo(m_impl->device->shaderStages, newState, false, true);
    const Queue& queue = m_impl->device->queue(m_impl->queue);

    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcStageMask = from.stages;
    barrier.srcAccessMask = isReadOnly(b.state) ? VK_ACCESS_2_NONE : from.access;
    barrier.dstStageMask = to.stages;
    barrier.dstAccessMask = to.access;
    fitSourceToQueue(queue, barrier.srcStageMask, barrier.srcAccessMask);
    fitDestinationToQueue(queue, barrier.dstStageMask, barrier.dstAccessMask);
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = b.buffer;
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
    // Nothing earlier to wait for (first use): no barrier needed, buffers have no layout.
    if (barrier.srcStageMask != VK_PIPELINE_STAGE_2_NONE) {
        m_impl->bufferBarriers.push_back(barrier);
    }
    b.state = newState;
}

void CommandList::globalBarrier()
{
    m_impl->flushBarriers();
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(m_impl->cmd, &dependency);
    ++m_impl->device->stats.barriers;
}

void CommandList::beginRendering(const RenderingDesc& desc)
{
    Device::Impl& d = *m_impl->device;
    EMBER_ASSERT(m_impl->queue == QueueType::Graphics);

    // Attachments are moved into the right state first (barriers can't go inside a render pass).
    if (desc.autoBarriers) {
        for (u32 i = 0; i < desc.colorCount; ++i) {
            barrier(desc.colors[i].texture, ResourceState::ColorAttachment);
        }
        if (desc.depth.texture.isValid()) {
            barrier(desc.depth.texture, ResourceState::DepthAttachment);
        }
    }
    m_impl->flushBarriers();

    VkRenderingAttachmentInfo colors[kMaxColorAttachments] = {};
    VkExtent2D extent{};
    for (u32 i = 0; i < desc.colorCount; ++i) {
        const VulkanTexture& t = d.texture(desc.colors[i].texture);
        VkRenderingAttachmentInfo& a = colors[i];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = t.view;
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = toVk(desc.colors[i].load);
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int c = 0; c < 4; ++c) {
            a.clearValue.color.float32[c] = desc.colors[i].clear[c];
        }
        extent = {t.desc.width, t.desc.height};
    }

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    if (desc.depth.texture.isValid()) {
        const VulkanTexture& t = d.texture(desc.depth.texture);
        depth.imageView = t.view;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp = toVk(desc.depth.load);
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil.depth = desc.depth.clear;
        extent = {t.desc.width, t.desc.height};
    }

    VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
    info.renderArea = {{0, 0}, extent};
    info.layerCount = 1;
    info.colorAttachmentCount = desc.colorCount;
    info.pColorAttachments = colors;
    info.pDepthAttachment = desc.depth.texture.isValid() ? &depth : nullptr;
    vkCmdBeginRendering(m_impl->cmd, &info);

    setViewport(0.0f, 0.0f, static_cast<f32>(extent.width), static_cast<f32>(extent.height));
    setScissor(0, 0, extent.width, extent.height);
}

void CommandList::endRendering()
{
    vkCmdEndRendering(m_impl->cmd);
}

void CommandList::setViewport(f32 x, f32 y, f32 width, f32 height)
{
    // Negative height flips Y so clip space is y-up, like D3D and most math references.
    VkViewport viewport{x, y + height, width, -height, 0.0f, 1.0f};
    vkCmdSetViewport(m_impl->cmd, 0, 1, &viewport);
}

void CommandList::setScissor(i32 x, i32 y, u32 width, u32 height)
{
    VkRect2D scissor{{x, y}, {width, height}};
    vkCmdSetScissor(m_impl->cmd, 0, 1, &scissor);
}

void CommandList::bindPipeline(PipelineHandle handle)
{
    const VulkanPipeline* pipeline = m_impl->device->pipelines.get(handle);
    EMBER_VERIFY(pipeline != nullptr);
    vkCmdBindPipeline(m_impl->cmd, pipeline->bindPoint, pipeline->pipeline);
}

void CommandList::pushConstants(const void* data, u32 size)
{
    EMBER_ASSERT(size <= kMaxPushConstantSize);
    vkCmdPushConstants(m_impl->cmd, m_impl->device->pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

void CommandList::bindIndexBuffer(BufferHandle buffer, u64 offset)
{
    vkCmdBindIndexBuffer(m_impl->cmd, m_impl->device->buffer(buffer).buffer, offset, VK_INDEX_TYPE_UINT32);
}

void CommandList::draw(u32 vertexCount, u32 instanceCount, u32 firstVertex, u32 firstInstance)
{
    EMBER_ASSERT(m_impl->imageBarriers.empty() && m_impl->bufferBarriers.empty()); // not allowed inside rendering
    vkCmdDraw(m_impl->cmd, vertexCount, instanceCount, firstVertex, firstInstance);
}

void CommandList::drawIndexed(u32 indexCount, u32 instanceCount, u32 firstIndex, i32 vertexOffset, u32 firstInstance)
{
    EMBER_ASSERT(m_impl->imageBarriers.empty() && m_impl->bufferBarriers.empty());
    vkCmdDrawIndexed(m_impl->cmd, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

void CommandList::dispatch(u32 groupsX, u32 groupsY, u32 groupsZ)
{
    m_impl->flushBarriers();
    vkCmdDispatch(m_impl->cmd, groupsX, groupsY, groupsZ);
}

void CommandList::dispatchIndirect(BufferHandle args, u64 offset)
{
    m_impl->flushBarriers();
    vkCmdDispatchIndirect(m_impl->cmd, m_impl->device->buffer(args).buffer, offset);
}

void CommandList::drawIndirectCount(BufferHandle args, u64 offset, BufferHandle count, u64 countOffset, u32 maxDraws,
                                    u32 stride)
{
    EMBER_ASSERT(m_impl->imageBarriers.empty() && m_impl->bufferBarriers.empty());
    Device::Impl& d = *m_impl->device;
    vkCmdDrawIndirectCount(m_impl->cmd, d.buffer(args).buffer, offset, d.buffer(count).buffer, countOffset, maxDraws,
                           stride);
}

void CommandList::drawMeshTasks(u32 groupsX, u32 groupsY, u32 groupsZ)
{
    EMBER_ASSERT(m_impl->device->features.meshShaders);
    EMBER_ASSERT(m_impl->imageBarriers.empty() && m_impl->bufferBarriers.empty());
    vkCmdDrawMeshTasksEXT(m_impl->cmd, groupsX, groupsY, groupsZ);
}

void CommandList::drawMeshTasksIndirect(BufferHandle args, u64 offset)
{
    EMBER_ASSERT(m_impl->device->features.meshShaders);
    EMBER_ASSERT(m_impl->imageBarriers.empty() && m_impl->bufferBarriers.empty());
    vkCmdDrawMeshTasksIndirectEXT(m_impl->cmd, m_impl->device->buffer(args).buffer, offset, 1,
                                  sizeof(DrawMeshTasksIndirectCommand));
}

void CommandList::copyBuffer(BufferHandle src, u64 srcOffset, BufferHandle dst, u64 dstOffset, u64 size)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    VkBufferCopy region{srcOffset, dstOffset, size};
    vkCmdCopyBuffer(m_impl->cmd, d.buffer(src).buffer, d.buffer(dst).buffer, 1, &region);
}

void CommandList::fillBuffer(BufferHandle buffer, u64 offset, u64 size, u32 value)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    vkCmdFillBuffer(m_impl->cmd, d.buffer(buffer).buffer, offset, size, value);
}

void CommandList::copyBufferToTexture(BufferHandle src, u64 srcOffset, TextureHandle dst, u32 mip, u32 layer)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    const VulkanTexture& t = d.texture(dst);
    EMBER_ASSERT(t.state == ResourceState::TransferDst);

    VkBufferImageCopy region{};
    region.bufferOffset = srcOffset;
    region.imageSubresource = {t.aspect, mip, layer, 1};
    region.imageExtent = {std::max(1u, t.desc.width >> mip), std::max(1u, t.desc.height >> mip), 1};
    vkCmdCopyBufferToImage(m_impl->cmd, d.buffer(src).buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &region);
}

void CommandList::copyTextureToBuffer(TextureHandle src, BufferHandle dst, u64 dstOffset)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    const VulkanTexture& t = d.texture(src);
    EMBER_ASSERT(t.state == ResourceState::TransferSrc);

    VkBufferImageCopy region{};
    region.bufferOffset = dstOffset;
    region.imageSubresource = {t.aspect, 0, 0, 1};
    region.imageExtent = {t.desc.width, t.desc.height, 1};
    vkCmdCopyImageToBuffer(m_impl->cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.buffer(dst).buffer, 1,
                           &region);
}

void CommandList::beginLabel(const char* name)
{
    if (m_impl->device->debugUtils) {
        VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name;
        vkCmdBeginDebugUtilsLabelEXT(m_impl->cmd, &label);
    }
}

void CommandList::endLabel()
{
    if (m_impl->device->debugUtils) {
        vkCmdEndDebugUtilsLabelEXT(m_impl->cmd);
    }
}

void CommandList::beginTimer(const char* name)
{
    Device::Impl& d = *m_impl->device;
    FrameData& frame = d.frames[d.frameIndex];
    const u32 queue = static_cast<u32>(m_impl->queue);
    const bool timed = m_impl->frameList && d.timestampPeriodNs > 0.0f && queue < kFrameQueues &&
                       d.timestampMask[queue] != 0 && frame.queriesUsed + 2 <= kMaxTimestamps;
    if (!timed) {
        m_impl->openTimers.push_back(~0u);
        return;
    }
    const u32 query = frame.queriesUsed;
    frame.queriesUsed += 2;
    m_impl->openTimers.push_back(static_cast<u32>(frame.timers.size()));
    frame.timers.push_back({name, m_impl->queue, static_cast<u32>(m_impl->openTimers.size() - 1), query});
    // ALL_COMMANDS: the stamp is written once everything recorded before it has finished.
    vkCmdWriteTimestamp2(m_impl->cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, frame.timestamps, query);
}

void CommandList::endTimer()
{
    EMBER_ASSERT(!m_impl->openTimers.empty());
    const u32 timer = m_impl->openTimers.back();
    m_impl->openTimers.pop_back();
    if (timer == ~0u) {
        return;
    }
    Device::Impl& d = *m_impl->device;
    FrameData& frame = d.frames[d.frameIndex];
    m_impl->flushBarriers(); // pending barriers belong to the timed work
    vkCmdWriteTimestamp2(m_impl->cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, frame.timestamps, frame.timers[timer].query + 1);
}

QueueType CommandList::queue() const
{
    return m_impl->queue;
}

} // namespace ember::rhi
