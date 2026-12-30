#include "RayTracing.h"

#include "ember/core/Profile.h"

#include <algorithm>
#include <cstring>

namespace ember::render {

using namespace rhi;

namespace {

constexpr u64 kAlignment = 256; // structure offsets and scratch addresses

u64 alignUp(u64 value, u64 alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace

RtModel createRtModel(Device& device, const asset::Model& model, std::span<const u32> materialFlags, RtModelData& data,
                      std::vector<BufferUpload>& uploads)
{
    EMBER_PROFILE_FUNCTION();
    RtModel rt;
    data.proxy = asset::buildRayTracingProxy(model, kRtProxyError);
    if (data.proxy.indices.empty()) {
        return rt;
    }
    auto flags = [&](u32 material) { return material < materialFlags.size() ? materialFlags[material] : 0u; };

    const u64 vertexBytes = data.proxy.vertices.size() * sizeof(asset::Vertex);
    const u64 indexBytes = data.proxy.indices.size() * sizeof(u32);
    const BufferUsage inputUsage = BufferUsage::Storage | BufferUsage::AccelerationStructureInput | BufferUsage::TransferDst;
    rt.vertices = device.createBuffer({.size = vertexBytes, .usage = inputUsage, .debugName = "Ray tracing vertices"});
    rt.indices = device.createBuffer({.size = indexBytes, .usage = inputUsage, .debugName = "Ray tracing indices"});
    const u64 vertexAddress = device.deviceAddress(rt.vertices);
    const u64 indexAddress = device.deviceAddress(rt.indices);

    // One geometry per traced primitive of each mesh; the hit's geometry index finds it again.
    std::vector<AccelerationStructureSizes> sizes;
    for (const asset::Mesh& mesh : model.meshes) {
        rt.firstGeometry.push_back(static_cast<u32>(data.geometries.size()));
        std::vector<BlasTriangles> geometries;
        for (u32 p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p) {
            const asset::RayTracingProxy::Range& range = data.proxy.primitives[p];
            const u32 material = model.primitives[p].material;
            if (range.triangleCount == 0 || (flags(material) & gpu::kMaterialBlend) != 0) {
                continue;
            }
            geometries.push_back({.vertices = vertexAddress,
                                  .vertexStride = sizeof(asset::Vertex),
                                  .vertexCount = static_cast<u32>(data.proxy.vertices.size()),
                                  .indices = indexAddress + u64(range.firstIndex) * sizeof(u32),
                                  .triangleCount = range.triangleCount,
                                  .opaque = (flags(material) & gpu::kMaterialAlphaMask) == 0});
            data.geometries.push_back({range.firstIndex, material});
            rt.triangles += range.triangleCount;
        }
        sizes.push_back(geometries.empty() ? AccelerationStructureSizes{} : device.blasSizes(geometries));
        rt.builds.push_back(std::move(geometries));
    }
    if (data.geometries.empty()) {
        device.destroyBuffer(rt.vertices);
        device.destroyBuffer(rt.indices);
        return {};
    }
    const u64 geometryBytes = data.geometries.size() * sizeof(gpu::RtGeometry);
    rt.geometries = device.createBuffer({.size = geometryBytes,
                                         .usage = BufferUsage::Storage | BufferUsage::TransferDst,
                                         .debugName = "Ray tracing geometries"});
    uploads.push_back({rt.vertices, data.proxy.vertices.data(), vertexBytes});
    uploads.push_back({rt.indices, data.proxy.indices.data(), indexBytes});
    uploads.push_back({rt.geometries, data.geometries.data(), geometryBytes});

    // Every BLAS in one buffer; the builds share one scratch buffer at separate offsets, so they can
    // all be recorded back to back without barriers between them.
    u64 structureBytes = 0;
    u64 scratchBytes = 0;
    std::vector<u64> offsets;
    for (const AccelerationStructureSizes& s : sizes) {
        offsets.push_back(structureBytes);
        rt.scratchOffsets.push_back(scratchBytes);
        structureBytes += alignUp(s.structure, kAlignment);
        scratchBytes += alignUp(s.scratch, kAlignment);
    }
    rt.structures = device.createBuffer(
        {.size = structureBytes, .usage = BufferUsage::AccelerationStructure, .debugName = "Ray tracing BLAS"});
    rt.scratch = device.createBuffer(
        {.size = scratchBytes + kAlignment, .usage = BufferUsage::Storage, .debugName = "Ray tracing BLAS scratch"});
    for (usize m = 0; m < sizes.size(); ++m) {
        rt.blas.push_back(sizes[m].structure == 0 ? AccelerationStructureHandle{}
                                                  : device.createAccelerationStructure(false, rt.structures, offsets[m],
                                                                                       sizes[m].structure, "Mesh BLAS"));
    }
    return rt;
}

void destroyRtModel(Device& device, RtModel& model)
{
    for (AccelerationStructureHandle blas : model.blas) {
        device.destroyAccelerationStructure(blas);
    }
    for (BufferHandle buffer : {model.vertices, model.indices, model.geometries, model.structures, model.scratch}) {
        device.destroyBuffer(buffer);
    }
    model = {};
}

void recordBlasBuilds(Device& device, CommandList& cmd, RtModel& model)
{
    if (model.built || !model.scratch.isValid()) {
        return;
    }
    const u64 scratch = alignUp(device.deviceAddress(model.scratch), kAlignment);
    for (usize m = 0; m < model.blas.size(); ++m) {
        if (model.blas[m].isValid()) {
            cmd.buildBlas(model.blas[m], model.builds[m], scratch + model.scratchOffsets[m]);
        }
    }
    device.destroyBuffer(model.scratch); // deferred until the frame's work is done
    model.scratch = {};
    model.builds.clear();
    model.scratchOffsets.clear();
    model.built = true;
}

RtScene::RtScene(Device& device)
    : m_device(device)
{
}

RtScene::~RtScene()
{
    for (Slot& slot : m_slots) {
        destroySlot(slot);
    }
}

void RtScene::destroySlot(Slot& slot)
{
    m_device.destroyAccelerationStructure(slot.tlas);
    for (BufferHandle buffer : {slot.instances, slot.rtInstances, slot.structure, slot.scratch}) {
        m_device.destroyBuffer(buffer);
    }
    slot = {};
}

void RtScene::clear()
{
    m_instances.clear();
    m_rtInstances.clear();
}

void RtScene::add(const RtModel& model, u32 mesh, const mat4& world, u64 materials)
{
    if (!model.built || mesh >= model.blas.size() || !model.blas[mesh].isValid()) {
        return;
    }
    AccelerationStructureInstance instance{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 4; ++column) {
            instance.transform[row][column] = world[column][row]; // glm is column major
        }
    }
    instance.customIndex = static_cast<u32>(m_instances.size());
    instance.mask = 0xff;
    instance.shaderBindingTableOffset = 0;
    instance.flags = kInstanceDisableCulling; // rays see back faces too (DDGI uses them to find walls)
    instance.blas = m_device.accelerationStructureAddress(model.blas[mesh]);
    m_instances.push_back(instance);
    m_rtInstances.push_back({m_device.deviceAddress(model.vertices), m_device.deviceAddress(model.indices),
                             m_device.deviceAddress(model.geometries) +
                                 u64(model.firstGeometry[mesh]) * sizeof(gpu::RtGeometry),
                             materials});
}

void RtScene::prepare()
{
    EMBER_PROFILE_FUNCTION();
    m_slot = m_device.frameIndex();
    Slot& slot = m_slots[m_slot];
    const u32 count = instanceCount();
    if (count > slot.capacity || !slot.tlas.isValid()) {
        destroySlot(slot);
        slot.capacity = std::max(64u, count + count / 2);
        slot.instances = m_device.createBuffer({.size = u64(slot.capacity) * sizeof(AccelerationStructureInstance),
                                                .usage = BufferUsage::AccelerationStructureInput,
                                                .memory = MemoryType::Upload,
                                                .debugName = "TLAS instances"});
        slot.rtInstances = m_device.createBuffer({.size = u64(slot.capacity) * sizeof(gpu::RtInstance),
                                                  .usage = BufferUsage::Storage,
                                                  .memory = MemoryType::Upload,
                                                  .debugName = "Ray tracing instances"});
        const AccelerationStructureSizes sizes = m_device.tlasSizes(slot.capacity);
        slot.structure =
            m_device.createBuffer({.size = sizes.structure, .usage = BufferUsage::AccelerationStructure, .debugName = "TLAS"});
        slot.scratch = m_device.createBuffer(
            {.size = sizes.scratch + kAlignment, .usage = BufferUsage::Storage, .debugName = "TLAS scratch"});
        slot.scratchAddress = alignUp(m_device.deviceAddress(slot.scratch), kAlignment);
        slot.tlas = m_device.createAccelerationStructure(true, slot.structure, 0, sizes.structure, "TLAS");
    }
    std::memcpy(m_device.mappedData(slot.instances), m_instances.data(), m_instances.size() * sizeof(m_instances[0]));
    std::memcpy(m_device.mappedData(slot.rtInstances), m_rtInstances.data(),
                m_rtInstances.size() * sizeof(m_rtInstances[0]));
}

void RtScene::record(CommandList& cmd) const
{
    const Slot& slot = m_slots[m_slot];
    cmd.buildTlas(slot.tlas, m_device.deviceAddress(slot.instances), instanceCount(), slot.scratchAddress);
    cmd.accelerationStructureBarrier();
}

u32 RtScene::sceneIndex() const
{
    return m_device.bindlessIndex(m_slots[m_slot].tlas);
}

u64 RtScene::instancesAddress() const
{
    return m_device.deviceAddress(m_slots[m_slot].rtInstances);
}

} // namespace ember::render
