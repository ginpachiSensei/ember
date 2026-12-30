#pragma once

// Plain descriptions of GPU resources. No Vulkan types, so the rest of the engine stays API-agnostic.

#include "ember/core/SlotMap.h"
#include "ember/core/Types.h"

#include <span>

namespace ember::rhi {

inline constexpr u32 kFramesInFlight = 2;
inline constexpr u32 kMaxColorAttachments = 4;
inline constexpr u32 kMaxPushConstantSize = 128; // guaranteed minimum on every Vulkan device

struct BufferTag;
struct TextureTag;
struct SamplerTag;
struct PipelineTag;
struct HeapTag;
struct AccelerationStructureTag;
using BufferHandle = Handle<BufferTag>;
using TextureHandle = Handle<TextureTag>;
using SamplerHandle = Handle<SamplerTag>;
using PipelineHandle = Handle<PipelineTag>;
using HeapHandle = Handle<HeapTag>; // a block of GPU memory that placed resources live in
using AccelerationStructureHandle = Handle<AccelerationStructureTag>; // ray tracing (see Device)

// ---------------------------------------------------------------------------------------------
// Queues
// ---------------------------------------------------------------------------------------------

// The GPU runs work from several queues at once. Graphics can do everything; compute and transfer
// queues let compute work and uploads overlap with rendering. If the GPU has no separate queue
// of a kind, that type maps to the graphics queue and everything still works (just without overlap).
enum class QueueType : u8 { Graphics, Compute, Transfer, Count };
inline constexpr u32 kQueueCount = static_cast<u32>(QueueType::Count);

// A point on a queue's timeline: "everything submitted to `queue` up to `value`".
// Waiting for a sync point is how one queue (or the CPU) waits for another's work.
struct SyncPoint {
    QueueType queue = QueueType::Graphics;
    u64 value = 0; // 0 = nothing to wait for

    bool isValid() const { return value != 0; }
};

// Placed resources: the caller picks the memory (a heap + offset), so resources whose lifetimes
// don't overlap can share it (render graph aliasing).
struct MemoryRequirements {
    u64 size = 0;
    u64 alignment = 1;
    u32 memoryTypeBits = 0;
};

// Lets enum classes be used as bit flags: `Usage::A | Usage::B`, `has(flags, Usage::A)`.
#define EMBER_ENUM_FLAGS(E)                                                                                     \
    constexpr E operator|(E a, E b) { return static_cast<E>(static_cast<u32>(a) | static_cast<u32>(b)); }      \
    constexpr E operator&(E a, E b) { return static_cast<E>(static_cast<u32>(a) & static_cast<u32>(b)); }      \
    constexpr bool has(E flags, E bit) { return (static_cast<u32>(flags) & static_cast<u32>(bit)) != 0; }

enum class Format : u8 {
    Unknown,
    RGBA8Unorm,
    RGBA8Srgb,
    BGRA8Unorm,
    BGRA8Srgb,
    R8Unorm,
    RG8Unorm,
    R16Float,
    RG16Float,
    RGBA16Float,
    R32Float,
    R32Uint, // integer (e.g. the visibility buffer): shaders Load it, there is no filtering
    RG32Float,
    RGBA32Float,
    R11G11B10Float,
    D32Float,
};

bool isDepthFormat(Format format);
u32 bytesPerPixel(Format format);

// ---------------------------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------------------------

enum class BufferUsage : u32 {
    None = 0,
    Index = 1 << 0,
    Storage = 1 << 1,  // read/written by shaders through a device address (see Device::deviceAddress)
    Indirect = 1 << 2, // arguments for indirect draws/dispatches
    TransferSrc = 1 << 3,
    TransferDst = 1 << 4,
    AccelerationStructure = 1 << 5,      // holds acceleration structures (Device::createAccelerationStructure)
    AccelerationStructureInput = 1 << 6, // read by acceleration structure builds (vertices, indices, instances)
};
EMBER_ENUM_FLAGS(BufferUsage)

enum class MemoryType : u8 {
    GpuOnly,  // fastest for the GPU; filled with an upload or by shaders
    Upload,   // CPU writes through mappedData(), the GPU reads (per-frame constants, staging)
    Readback, // GPU writes, the CPU reads
};

struct BufferDesc {
    u64 size = 0;
    BufferUsage usage = BufferUsage::Storage;
    MemoryType memory = MemoryType::GpuOnly;
    const char* debugName = nullptr;
};

// ---------------------------------------------------------------------------------------------
// Textures and samplers
// ---------------------------------------------------------------------------------------------

enum class TextureUsage : u32 {
    None = 0,
    Sampled = 1 << 0,         // read in shaders through the bindless table
    Storage = 1 << 1,         // written by compute shaders (one bindless index per mip)
    ColorAttachment = 1 << 2, // render target
    DepthAttachment = 1 << 3,
    TransferSrc = 1 << 4,
    TransferDst = 1 << 5,
};
EMBER_ENUM_FLAGS(TextureUsage)

enum class TextureType : u8 { Texture2D, TextureCube };

struct TextureDesc {
    u32 width = 1;
    u32 height = 1;
    u32 mipLevels = 1;
    TextureType type = TextureType::Texture2D;
    Format format = Format::RGBA8Unorm;
    TextureUsage usage = TextureUsage::Sampled;
    const char* debugName = nullptr;
};

inline u32 mipCount(u32 width, u32 height)
{
    u32 levels = 1;
    while ((width | height) >> levels) {
        ++levels;
    }
    return levels;
}

enum class Filter : u8 { Nearest, Linear };
enum class AddressMode : u8 { Repeat, ClampToEdge, MirroredRepeat };
enum class CompareOp : u8 { Never, Less, LessEqual, Greater, GreaterEqual, Equal, Always };
// How a filtered sample combines the texels it covers: a weighted average (normal filtering), or
// their minimum / maximum (e.g. building a depth pyramid in one sample per 2x2 block).
enum class SamplerReduction : u8 { WeightedAverage, Min, Max };

struct SamplerDesc {
    Filter filter = Filter::Linear; // min, mag and mip filter
    AddressMode address = AddressMode::Repeat;
    f32 maxAnisotropy = 0.0f; // 0 = off
    bool compare = false;     // depth comparison sampler (hardware PCF for shadow maps)
    CompareOp compareOp = CompareOp::Less;
    SamplerReduction reduction = SamplerReduction::WeightedAverage;
};

// What a resource is used for next. Barriers move a resource between states;
// the RHI tracks the current state and works out the layouts and sync stages.
enum class ResourceState : u8 {
    Undefined,
    ShaderRead,      // sampled / read in any shader stage
    ShaderReadWrite, // storage image or buffer written by shaders
    ColorAttachment,
    DepthAttachment, // depth test (and write)
    TransferSrc,
    TransferDst,
    Present,
    IndirectArgument, // buffers: arguments of indirect draws/dispatches
    IndexBuffer,      // buffers
};

// ---------------------------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------------------------

// A compiled SPIR-V module. One module may hold several entry points (vertex + fragment).
struct ShaderModuleDesc {
    std::span<const u32> spirv;
    const char* entryPoint = "main";
};

enum class CullMode : u8 { None, Back, Front };
enum class Topology : u8 { TriangleList, LineList };
enum class BlendMode : u8 { Opaque, Alpha, Additive };

// Either a vertex shader, or mesh shading: an optional task shader (decides which meshlets to draw)
// and a mesh shader (outputs their vertices and triangles). Mesh shading needs
// Device::features().meshShaders.
struct GraphicsPipelineDesc {
    ShaderModuleDesc vertex;
    ShaderModuleDesc task;
    ShaderModuleDesc mesh;     // set = mesh shading pipeline (vertex is ignored)
    ShaderModuleDesc fragment; // empty spirv = depth-only pipeline
    Format colorFormats[kMaxColorAttachments] = {};
    u32 colorCount = 0;
    Format depthFormat = Format::Unknown;
    Topology topology = Topology::TriangleList;
    CullMode cull = CullMode::Back;
    BlendMode blend = BlendMode::Opaque;
    bool depthTest = false;
    bool depthWrite = false;
    CompareOp depthCompare = CompareOp::Greater; // reverse-Z
    bool depthClamp = false;                     // keeps shadow casters behind the light's near plane
    f32 depthBiasConstant = 0.0f;
    f32 depthBiasSlope = 0.0f;
    const char* debugName = nullptr;
};

struct ComputePipelineDesc {
    ShaderModuleDesc shader;
    const char* debugName = nullptr;
};

// ---------------------------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------------------------

enum class LoadOp : u8 { Load, Clear, DontCare };

struct ColorAttachment {
    TextureHandle texture;
    LoadOp load = LoadOp::Clear;
    f32 clear[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct DepthAttachment {
    TextureHandle texture;
    LoadOp load = LoadOp::Clear;
    f32 clear = 0.0f; // reverse-Z: 0 is the far plane
};

struct RenderingDesc {
    ColorAttachment colors[kMaxColorAttachments];
    u32 colorCount = 0;
    DepthAttachment depth; // invalid texture = no depth
    // Move the attachments into attachment state first. The render graph does its own barriers.
    bool autoBarriers = true;
};

// ---------------------------------------------------------------------------------------------
// Indirect arguments (written into buffers by the GPU, e.g. by a culling shader)
// ---------------------------------------------------------------------------------------------

struct DrawIndirectCommand {
    u32 vertexCount;
    u32 instanceCount;
    u32 firstVertex;
    u32 firstInstance;
};

struct DrawMeshTasksIndirectCommand {
    u32 groupCountX;
    u32 groupCountY;
    u32 groupCountZ;
};

// ---------------------------------------------------------------------------------------------
// Ray tracing (ray queries from any shader; Device::Features::rayQuery)
// ---------------------------------------------------------------------------------------------

// Triangles for a bottom-level structure: float3 positions (at the start of each vertex) and u32
// indices, both by device address in AccelerationStructureInput buffers.
struct BlasTriangles {
    u64 vertices = 0;
    u32 vertexStride = 0;
    u32 vertexCount = 0;
    u64 indices = 0;
    u32 triangleCount = 0;
    bool opaque = true; // false: any-hit candidates (alpha tests) come back to the ray query
};

struct AccelerationStructureSizes {
    u64 structure = 0; // bytes of the structure (a range of an AccelerationStructure buffer)
    u64 scratch = 0;   // bytes of scratch memory a build needs (Storage buffer)
};

// One instance of a top-level structure, laid out as the GPU reads it (64 bytes). Shaders get
// customIndex back from the ray query (CommittedInstanceID).
struct AccelerationStructureInstance {
    f32 transform[3][4]; // object -> world, row major (3x4)
    u32 customIndex : 24;
    u32 mask : 8;
    u32 shaderBindingTableOffset : 24;
    u32 flags : 8; // kInstance*
    u64 blas;      // Device::accelerationStructureAddress of a bottom-level structure
};
static_assert(sizeof(AccelerationStructureInstance) == 64);
inline constexpr u32 kInstanceDisableCulling = 0x1; // triangles hit from both sides
inline constexpr u32 kInstanceForceOpaque = 0x4;

// ---------------------------------------------------------------------------------------------
// Uploads
// ---------------------------------------------------------------------------------------------

// One copy into a GPU resource for Device::uploadAsync. The data only has to stay alive during the call.
struct BufferUpload {
    BufferHandle buffer;
    const void* data = nullptr;
    u64 size = 0;
    u64 offset = 0;
};

struct TextureUpload {
    TextureHandle texture;
    const void* data = nullptr;
    u64 size = 0; // tightly packed texels of one mip of one layer
    u32 mip = 0;
    u32 layer = 0;
};

} // namespace ember::rhi
