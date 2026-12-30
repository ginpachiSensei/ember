// Acceleration structures and their builds (VK_KHR_acceleration_structure), for ray queries.

#include "VulkanCommon.h"

#include <vector>

namespace ember::rhi {

namespace {

VkAccelerationStructureGeometryKHR triangleGeometry(const BlasTriangles& t)
{
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geometry.flags = t.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
    VkAccelerationStructureGeometryTrianglesDataKHR& data = geometry.geometry.triangles;
    data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    data.vertexData.deviceAddress = t.vertices;
    data.vertexStride = t.vertexStride;
    data.maxVertex = t.vertexCount > 0 ? t.vertexCount - 1 : 0;
    data.indexType = VK_INDEX_TYPE_UINT32;
    data.indexData.deviceAddress = t.indices;
    return geometry;
}

VkAccelerationStructureGeometryKHR instanceGeometry(u64 instances)
{
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress = instances;
    return geometry;
}

// Static scenes are built once and traced many times: favor trace speed.
constexpr VkBuildAccelerationStructureFlagsKHR kBlasFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
// The top level is rebuilt every frame.
constexpr VkBuildAccelerationStructureFlagsKHR kTlasFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

AccelerationStructureSizes querySizes(VkDevice device, VkAccelerationStructureTypeKHR type,
                                      VkBuildAccelerationStructureFlagsKHR flags,
                                      std::span<const VkAccelerationStructureGeometryKHR> geometries,
                                      const u32* primitiveCounts)
{
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    info.type = type;
    info.flags = flags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = static_cast<u32>(geometries.size());
    info.pGeometries = geometries.data();
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                            primitiveCounts, &sizes);
    // Scratch addresses must be aligned (minAccelerationStructureScratchOffsetAlignment, at most 256
    // in practice): callers place scratch ranges at multiples of 256, so pad every size to that.
    return {sizes.accelerationStructureSize, (sizes.buildScratchSize + 255) & ~255ull};
}

} // namespace

AccelerationStructureSizes Device::blasSizes(std::span<const BlasTriangles> geometries) const
{
    std::vector<VkAccelerationStructureGeometryKHR> vk;
    std::vector<u32> counts;
    for (const BlasTriangles& t : geometries) {
        vk.push_back(triangleGeometry(t));
        counts.push_back(t.triangleCount);
    }
    return querySizes(m_impl->device, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, kBlasFlags, vk, counts.data());
}

AccelerationStructureSizes Device::tlasSizes(u32 instanceCount) const
{
    const VkAccelerationStructureGeometryKHR geometry = instanceGeometry(0);
    return querySizes(m_impl->device, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, kTlasFlags, {&geometry, 1},
                      &instanceCount);
}

AccelerationStructureHandle Device::createAccelerationStructure(bool topLevel, BufferHandle buffer, u64 offset, u64 size,
                                                                const char* debugName)
{
    Impl& d = *m_impl;
    EMBER_VERIFY(d.features.rayQuery);
    VkAccelerationStructureCreateInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    info.buffer = d.buffer(buffer).buffer;
    info.offset = offset;
    info.size = size;
    info.type = topLevel ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VulkanAccelerationStructure as;
    as.topLevel = topLevel;
    EMBER_VK_CHECK(vkCreateAccelerationStructureKHR(d.device, &info, nullptr, &as.structure));
    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addressInfo.accelerationStructure = as.structure;
    as.address = vkGetAccelerationStructureDeviceAddressKHR(d.device, &addressInfo);
    if (debugName) {
        d.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, reinterpret_cast<u64>(as.structure), debugName);
    }

    if (topLevel) {
        as.index = d.sceneIndices.allocate();
        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &as.structure;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.pNext = &asWrite;
        write.dstSet = d.bindlessSet;
        write.dstBinding = kBindingScenes;
        write.dstArrayElement = as.index;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        vkUpdateDescriptorSets(d.device, 1, &write, 0, nullptr);
    }
    return d.accelerationStructures.emplace(as);
}

void Device::destroyAccelerationStructure(AccelerationStructureHandle handle)
{
    Impl& d = *m_impl;
    VulkanAccelerationStructure* as = d.accelerationStructures.get(handle);
    if (!as) {
        return;
    }
    const VkAccelerationStructureKHR structure = as->structure;
    const u32 index = as->index;
    d.accelerationStructures.remove(handle);
    d.deferDelete([&d, structure, index] {
        vkDestroyAccelerationStructureKHR(d.device, structure, nullptr);
        if (index != kInvalidIndex) {
            d.sceneIndices.release(index); // only once no frame can still read the slot
        }
    });
}

u64 Device::accelerationStructureAddress(AccelerationStructureHandle handle) const
{
    return m_impl->accelerationStructures.get(handle)->address;
}

u32 Device::bindlessIndex(AccelerationStructureHandle topLevel) const
{
    return m_impl->accelerationStructures.get(topLevel)->index;
}

void CommandList::buildBlas(AccelerationStructureHandle blas, std::span<const BlasTriangles> geometries, u64 scratch)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    std::vector<VkAccelerationStructureGeometryKHR> vk;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    for (const BlasTriangles& t : geometries) {
        vk.push_back(triangleGeometry(t));
        ranges.push_back({t.triangleCount, 0, 0, 0});
    }
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = kBlasFlags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.dstAccelerationStructure = d.accelerationStructures.get(blas)->structure;
    info.geometryCount = static_cast<u32>(vk.size());
    info.pGeometries = vk.data();
    info.scratchData.deviceAddress = scratch;
    const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = ranges.data();
    vkCmdBuildAccelerationStructuresKHR(m_impl->cmd, 1, &info, &rangePointer);
}

void CommandList::buildTlas(AccelerationStructureHandle tlas, u64 instances, u32 instanceCount, u64 scratch)
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    const VkAccelerationStructureGeometryKHR geometry = instanceGeometry(instances);
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = kTlasFlags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.dstAccelerationStructure = d.accelerationStructures.get(tlas)->structure;
    info.geometryCount = 1;
    info.pGeometries = &geometry;
    info.scratchData.deviceAddress = scratch;
    const VkAccelerationStructureBuildRangeInfoKHR range{instanceCount, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = &range;
    vkCmdBuildAccelerationStructuresKHR(m_impl->cmd, 1, &info, &rangePointer);
}

void CommandList::accelerationStructureBarrier()
{
    m_impl->flushBarriers();
    Device::Impl& d = *m_impl->device;
    // Only stages this queue has (graphics queues: everything; compute queues also build structures).
    const VkPipelineStageFlags2 queueStages = d.queue(m_impl->queue).stages;
    VkPipelineStageFlags2 dstStages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | d.shaderStages;
    if (queueStages != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
        dstStages &= queueStages | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    }
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = dstStages;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(m_impl->cmd, &dependency);
}

} // namespace ember::rhi
