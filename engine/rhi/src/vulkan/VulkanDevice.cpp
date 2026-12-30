#include "VulkanCommon.h"

#include "ember/core/Profile.h"

#if defined(_WIN32)
#include <vulkan/vulkan_win32.h>
#endif

#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>

namespace ember::rhi {

const char* vkResultName(VkResult result)
{
    switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    default: return "unknown VkResult";
    }
}

namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
{
    // The loader reports harmless setup details (like registry lookups) as warnings; skip those.
    if (data->pMessageIdName && std::strcmp(data->pMessageIdName, "Loader Message") == 0 &&
        !(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)) {
        return VK_FALSE;
    }
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        EMBER_LOG_ERROR("[vulkan] {}", data->pMessage);
    } else {
        EMBER_LOG_WARN("[vulkan] {}", data->pMessage);
    }
    return VK_FALSE;
}

VkDebugUtilsMessengerCreateInfoEXT makeDebugMessengerInfo()
{
    VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    info.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugCallback;
    return info;
}

bool hasInstanceLayer(const char* name)
{
    u32 count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    return std::any_of(layers.begin(), layers.end(),
                       [&](const VkLayerProperties& l) { return std::strcmp(l.layerName, name) == 0; });
}

bool hasInstanceExtension(const char* name)
{
    u32 count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data());
    return std::any_of(extensions.begin(), extensions.end(),
                       [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

bool hasDeviceExtension(VkPhysicalDevice gpu, const char* name)
{
    u32 count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, extensions.data());
    return std::any_of(extensions.begin(), extensions.end(),
                       [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

// Features every Ember pipeline relies on. Checked when picking the GPU and enabled on the device.
struct FeatureChain {
    VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};

    FeatureChain()
    {
        core.pNext = &v11;
        v11.pNext = &v12;
        v12.pNext = &v13;
    }
    FeatureChain(const FeatureChain&) = delete;
    FeatureChain& operator=(const FeatureChain&) = delete;

    // Fills in what Ember needs.
    void request()
    {
        core.features.samplerAnisotropy = VK_TRUE;
        core.features.depthClamp = VK_TRUE;
        core.features.shaderInt64 = VK_TRUE;      // 64-bit buffer pointers
        core.features.shaderInt16 = VK_TRUE;
        core.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        core.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
        core.features.multiDrawIndirect = VK_TRUE;
        core.features.drawIndirectFirstInstance = VK_TRUE;
        core.features.fillModeNonSolid = VK_TRUE;
        v11.shaderDrawParameters = VK_TRUE;
        v12.bufferDeviceAddress = VK_TRUE;
        v12.scalarBlockLayout = VK_TRUE; // C++ structs and shader structs share the same tight layout
        v12.timelineSemaphore = VK_TRUE;
        v12.descriptorIndexing = VK_TRUE;
        v12.runtimeDescriptorArray = VK_TRUE;
        v12.descriptorBindingPartiallyBound = VK_TRUE;
        v12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        v12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
        v12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
        v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        v12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
        v12.samplerFilterMinmax = VK_TRUE; // min-reduction for the Hi-Z pyramid (phase 5)
        v12.drawIndirectCount = VK_TRUE;
        v12.shaderFloat16 = VK_TRUE;
        v12.storageBuffer8BitAccess = VK_TRUE;
        v12.vulkanMemoryModel = VK_TRUE;
        v12.vulkanMemoryModelDeviceScope = VK_TRUE;
        v12.hostQueryReset = VK_TRUE; // GPU timer queries are reset from the CPU
        v13.dynamicRendering = VK_TRUE;
        v13.synchronization2 = VK_TRUE;
        v13.maintenance4 = VK_TRUE;
        v13.shaderDemoteToHelperInvocation = VK_TRUE; // what `discard` compiles to in SPIR-V 1.6
    }

    // Returns the name of the first requested feature `supported` lacks, or nullptr.
    const char* firstMissing(const FeatureChain& supported) const
    {
#define EMBER_CHECK_FEATURE(field)                       \
    if (field && !supported.field) {                     \
        return #field;                                   \
    }
        EMBER_CHECK_FEATURE(core.features.samplerAnisotropy)
        EMBER_CHECK_FEATURE(core.features.depthClamp)
        EMBER_CHECK_FEATURE(core.features.shaderInt64)
        EMBER_CHECK_FEATURE(core.features.shaderInt16)
        EMBER_CHECK_FEATURE(core.features.shaderStorageImageWriteWithoutFormat)
        EMBER_CHECK_FEATURE(core.features.shaderStorageImageReadWithoutFormat)
        EMBER_CHECK_FEATURE(core.features.multiDrawIndirect)
        EMBER_CHECK_FEATURE(core.features.drawIndirectFirstInstance)
        EMBER_CHECK_FEATURE(core.features.fillModeNonSolid)
        EMBER_CHECK_FEATURE(v11.shaderDrawParameters)
        EMBER_CHECK_FEATURE(v12.bufferDeviceAddress)
        EMBER_CHECK_FEATURE(v12.scalarBlockLayout)
        EMBER_CHECK_FEATURE(v12.timelineSemaphore)
        EMBER_CHECK_FEATURE(v12.descriptorIndexing)
        EMBER_CHECK_FEATURE(v12.runtimeDescriptorArray)
        EMBER_CHECK_FEATURE(v12.descriptorBindingPartiallyBound)
        EMBER_CHECK_FEATURE(v12.descriptorBindingSampledImageUpdateAfterBind)
        EMBER_CHECK_FEATURE(v12.descriptorBindingStorageImageUpdateAfterBind)
        EMBER_CHECK_FEATURE(v12.descriptorBindingUpdateUnusedWhilePending)
        EMBER_CHECK_FEATURE(v12.shaderSampledImageArrayNonUniformIndexing)
        EMBER_CHECK_FEATURE(v12.shaderStorageImageArrayNonUniformIndexing)
        EMBER_CHECK_FEATURE(v12.samplerFilterMinmax)
        EMBER_CHECK_FEATURE(v12.drawIndirectCount)
        EMBER_CHECK_FEATURE(v12.shaderFloat16)
        EMBER_CHECK_FEATURE(v12.storageBuffer8BitAccess)
        EMBER_CHECK_FEATURE(v12.hostQueryReset)
        EMBER_CHECK_FEATURE(v12.vulkanMemoryModel)
        EMBER_CHECK_FEATURE(v12.vulkanMemoryModelDeviceScope)
        EMBER_CHECK_FEATURE(v13.dynamicRendering)
        EMBER_CHECK_FEATURE(v13.synchronization2)
        EMBER_CHECK_FEATURE(v13.maintenance4)
        EMBER_CHECK_FEATURE(v13.shaderDemoteToHelperInvocation)
#undef EMBER_CHECK_FEATURE
        return nullptr;
    }
};

Format fromVk(VkFormat format)
{
    switch (format) {
    case VK_FORMAT_B8G8R8A8_SRGB: return Format::BGRA8Srgb;
    case VK_FORMAT_R8G8B8A8_SRGB: return Format::RGBA8Srgb;
    case VK_FORMAT_B8G8R8A8_UNORM: return Format::BGRA8Unorm;
    case VK_FORMAT_R8G8B8A8_UNORM: return Format::RGBA8Unorm;
    default: return Format::Unknown;
    }
}

} // namespace

bool Device::Impl::init()
{
    pendingWidth = desc.width;
    pendingHeight = desc.height;

    if (!createInstance() || !createSurface() || !pickGpu() || !createDevice()) {
        return false;
    }
    createBindless();
    createFrames();
    if (!createSwapchain(desc.width, desc.height)) {
        swapchainDirty = true; // e.g. started minimized; retry on the next frame
    }
    return true;
}

bool Device::Impl::createInstance()
{
#if defined(EMBER_VK_LAYER_PATH) && defined(_WIN32)
    // The validation layer comes from vcpkg instead of the Vulkan SDK; tell the loader where it is.
    char* existing = nullptr;
    usize existingLength = 0;
    _dupenv_s(&existing, &existingLength, "VK_ADD_LAYER_PATH");
    if (desc.enableValidation && !existing) {
        _putenv_s("VK_ADD_LAYER_PATH", EMBER_VK_LAYER_PATH);
    }
    std::free(existing);
#endif

    if (volkInitialize() != VK_SUCCESS) {
        EMBER_LOG_ERROR("Vulkan loader not found. Is a GPU driver with Vulkan support installed?");
        return false;
    }

    u32 loaderVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) {
        vkEnumerateInstanceVersion(&loaderVersion);
    }
    if (loaderVersion < VK_API_VERSION_1_3) {
        EMBER_LOG_ERROR("Vulkan 1.3 is required, but the loader only supports {}.{}",
                        VK_API_VERSION_MAJOR(loaderVersion), VK_API_VERSION_MINOR(loaderVersion));
        return false;
    }

    std::vector<const char*> extensions = {VK_KHR_SURFACE_EXTENSION_NAME};
#if defined(_WIN32)
    extensions.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#endif

    // Debug utils also gives object names and command labels in RenderDoc / Nsight, so use it when present.
    if (hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debugUtils = true;
    }

    std::vector<const char*> layers;
    if (desc.enableValidation) {
        if (hasInstanceLayer("VK_LAYER_KHRONOS_validation")) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
        } else {
            EMBER_LOG_WARN("Validation layer not found (expected from vcpkg's vulkan-validationlayers).");
        }
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "Ember";
    appInfo.pEngineName = "Ember";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    // Chaining the messenger info also reports problems inside vkCreateInstance itself.
    VkDebugUtilsMessengerCreateInfoEXT debugInfo = makeDebugMessengerInfo();
    const bool useMessenger = debugUtils && !layers.empty();

    VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    createInfo.pNext = useMessenger ? &debugInfo : nullptr;
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledLayerCount = static_cast<u32>(layers.size());
    createInfo.ppEnabledLayerNames = layers.data();
    createInfo.enabledExtensionCount = static_cast<u32>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

    const VkResult result = vkCreateInstance(&createInfo, nullptr, &instance);
    if (result != VK_SUCCESS) {
        EMBER_LOG_ERROR("vkCreateInstance failed: {}", vkResultName(result));
        return false;
    }
    volkLoadInstance(instance);

    if (useMessenger) {
        EMBER_VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &debugInfo, nullptr, &debugMessenger));
    }
    EMBER_LOG_INFO("Vulkan instance created (validation {})", layers.empty() ? "off" : "on");
    return true;
}

bool Device::Impl::createSurface()
{
#if defined(_WIN32)
    // Loaded by hand so we don't depend on how volk was compiled.
    const auto createWin32Surface = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        vkGetInstanceProcAddr(instance, "vkCreateWin32SurfaceKHR"));
    if (!createWin32Surface) {
        EMBER_LOG_ERROR("vkCreateWin32SurfaceKHR is not available");
        return false;
    }

    VkWin32SurfaceCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    createInfo.hwnd = static_cast<HWND>(desc.window.hwnd);
    createInfo.hinstance = desc.window.hinstance ? static_cast<HINSTANCE>(desc.window.hinstance)
                                                 : GetModuleHandleW(nullptr);

    const VkResult result = createWin32Surface(instance, &createInfo, nullptr, &surface);
    if (result != VK_SUCCESS) {
        EMBER_LOG_ERROR("Failed to create window surface: {}", vkResultName(result));
        return false;
    }
    return true;
#else
    EMBER_LOG_ERROR("Surface creation is only implemented for Windows");
    return false;
#endif
}

bool Device::Impl::pickGpu()
{
    u32 count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> candidates(count);
    vkEnumeratePhysicalDevices(instance, &count, candidates.data());

    FeatureChain required;
    required.request();

    int bestScore = -1;
    for (VkPhysicalDevice candidate : candidates) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            continue;
        }

        FeatureChain supported;
        vkGetPhysicalDeviceFeatures2(candidate, &supported.core);
        if (const char* missing = required.firstMissing(supported)) {
            EMBER_LOG_INFO("Skipping GPU {}: missing feature {}", props.deviceName, missing);
            continue;
        }
        if (!hasDeviceExtension(candidate, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            continue;
        }

        // One queue family that can draw, compute and present keeps things simple for now.
        u32 familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());

        std::optional<u32> family;
        for (u32 i = 0; i < familyCount; ++i) {
            VkBool32 canPresent = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface, &canPresent);
            const VkQueueFlags needed = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            if ((families[i].queueFlags & needed) == needed && canPresent) {
                family = i;
                break;
            }
        }
        if (!family) {
            continue;
        }

        const int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 1000
                          : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 100
                                                                                        : 10;
        if (score > bestScore) {
            bestScore = score;
            gpu = candidate;
            gpuProperties = props;
            graphicsFamily = *family;
        }
    }

    if (gpu == VK_NULL_HANDLE) {
        EMBER_LOG_ERROR("No GPU supports Vulkan 1.3 with the features Ember needs");
        return false;
    }

    EMBER_LOG_INFO("GPU: {} (Vulkan {}.{}.{})", gpuProperties.deviceName,
                   VK_API_VERSION_MAJOR(gpuProperties.apiVersion), VK_API_VERSION_MINOR(gpuProperties.apiVersion),
                   VK_API_VERSION_PATCH(gpuProperties.apiVersion));
    selectQueues();
    return true;
}

// Finds a queue for each QueueType. Separate queue families are preferred: on most discrete GPUs a
// compute-only family runs alongside graphics (async compute), and a transfer-only family is the
// copy engine (DMA), which moves data without using shader cores at all.
void Device::Impl::selectQueues()
{
    u32 familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, families.data());

    auto findFamily = [&](VkQueueFlags want, VkQueueFlags avoid) -> std::optional<u32> {
        for (u32 i = 0; i < familyCount; ++i) {
            const VkQueueFlags flags = families[i].queueFlags;
            if ((flags & want) == want && (flags & avoid) == 0 && families[i].queueCount > 0) {
                // Copies of small mips need a transfer granularity of one texel.
                const VkExtent3D g = families[i].minImageTransferGranularity;
                if (g.width == 1 && g.height == 1 && g.depth == 1) {
                    return i;
                }
            }
        }
        return std::nullopt;
    };

    std::vector<u32> used(familyCount, 0); // queues taken from each family so far
    auto assign = [&](QueueType type, u32 family) {
        Queue& q = queue(type);
        q.family = family;
        if (used[family] < families[family].queueCount) {
            q.index = used[family]++;
        } else {
            q.index = used[family] - 1; // share the family's last queue
        }
        const VkQueueFlags flags = families[family].queueFlags;
        q.graphics = (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
        if (q.graphics) {
            q.stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            q.primaryStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        } else if (flags & VK_QUEUE_COMPUTE_BIT) {
            q.stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            q.primaryStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        } else {
            q.stages = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            q.primaryStage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        }
    };

    assign(QueueType::Graphics, graphicsFamily);
    const std::optional<u32> computeFamily = findFamily(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT);
    assign(QueueType::Compute, computeFamily.value_or(graphicsFamily));
    const std::optional<u32> transferFamily =
        findFamily(VK_QUEUE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
    assign(QueueType::Transfer, transferFamily.value_or(queue(QueueType::Compute).family));

    const Queue& g = queue(QueueType::Graphics);
    sharingFamilies.clear();
    for (Queue& q : queues) {
        q.dedicated = &q == &g || q.family != g.family || q.index != g.index;
        if (std::find(sharingFamilies.begin(), sharingFamilies.end(), q.family) == sharingFamilies.end()) {
            sharingFamilies.push_back(q.family);
        }
    }
    queueCounts = used;

    auto describe = [&](QueueType type) {
        const Queue& q = queue(type);
        return std::string(q.dedicated ? "own queue" : "shares graphics") + ", family " + std::to_string(q.family);
    };
    EMBER_LOG_INFO("Queues: graphics family {}; compute: {}; transfer: {}", g.family, describe(QueueType::Compute),
                   describe(QueueType::Transfer));
}

bool Device::Impl::createDevice()
{
    const f32 priorities[16] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    for (u32 family = 0; family < queueCounts.size(); ++family) {
        if (queueCounts[family] == 0) {
            continue;
        }
        VkDeviceQueueCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        info.queueFamilyIndex = family;
        info.queueCount = std::min(queueCounts[family], 16u);
        info.pQueuePriorities = priorities;
        queueInfos.push_back(info);
    }

    FeatureChain chain;
    chain.request();

    std::vector<const char*> extensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    void** tail = &chain.v13.pNext; // where the next optional feature struct goes

    // Optional: mesh shaders (task + mesh stages). Without them the renderer uses indirect draws.
    // They come with geometryShader: the visibility buffer's mesh shader writes each triangle's id as
    // gl_PrimitiveID, and SPIR-V only allows reading that in a fragment shader under the Geometry
    // capability. Every desktop GPU with mesh shaders has it.
    VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    if (hasDeviceExtension(gpu, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
        VkPhysicalDeviceMeshShaderFeaturesEXT supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &supported;
        vkGetPhysicalDeviceFeatures2(gpu, &query);
        if (supported.taskShader && supported.meshShader && query.features.geometryShader) {
            chain.core.features.geometryShader = VK_TRUE;
            meshFeatures.taskShader = VK_TRUE;
            meshFeatures.meshShader = VK_TRUE;
            *tail = &meshFeatures;
            tail = &meshFeatures.pNext;
            extensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
            features.meshShaders = true;
            shaderStages |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
        }
    }
    EMBER_LOG_INFO("Mesh shaders: {}", features.meshShaders ? "yes" : "no (indirect draws instead)");

    // Optional: 64-bit atomics on buffers (Vulkan 1.2 feature). The software rasterizer packs depth and
    // a triangle id into one u64 per pixel and keeps the nearest with an atomic max; its merge pass, a
    // fragment shader, clears the pixels it read (fragmentStoresAndAtomics).
    {
        VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &supported12;
        vkGetPhysicalDeviceFeatures2(gpu, &query);
        if (supported12.shaderBufferInt64Atomics) {
            chain.v12.shaderBufferInt64Atomics = VK_TRUE;
            features.bufferInt64Atomics = true;
        }
        if (query.features.fragmentStoresAndAtomics) {
            chain.core.features.fragmentStoresAndAtomics = VK_TRUE;
            features.fragmentStores = true;
        }
    }
    EMBER_LOG_INFO("64-bit buffer atomics: {}, fragment stores: {}", features.bufferInt64Atomics ? "yes" : "no",
                   features.fragmentStores ? "yes" : "no");

    // Optional: ray queries (any shader may trace rays through acceleration structures). DDGI's
    // probes trace with them. Top-level structures go in the bindless table, updated after bind.
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    if (hasDeviceExtension(gpu, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        hasDeviceExtension(gpu, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
        hasDeviceExtension(gpu, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
        VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAs{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR supportedRq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        supportedAs.pNext = &supportedRq;
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        query.pNext = &supportedAs;
        vkGetPhysicalDeviceFeatures2(gpu, &query);
        if (supportedAs.accelerationStructure && supportedAs.descriptorBindingAccelerationStructureUpdateAfterBind &&
            supportedRq.rayQuery) {
            asFeatures.accelerationStructure = VK_TRUE;
            asFeatures.descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE;
            rayQueryFeatures.rayQuery = VK_TRUE;
            *tail = &asFeatures;
            asFeatures.pNext = &rayQueryFeatures;
            tail = &rayQueryFeatures.pNext;
            extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
            extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
            features.rayQuery = true;
            shaderStages |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        }
    }
    EMBER_LOG_INFO("Ray queries: {}", features.rayQuery ? "yes" : "no");

    VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    createInfo.pNext = &chain.core;
    createInfo.queueCreateInfoCount = static_cast<u32>(queueInfos.size());
    createInfo.pQueueCreateInfos = queueInfos.data();
    createInfo.enabledExtensionCount = static_cast<u32>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

    const VkResult result = vkCreateDevice(gpu, &createInfo, nullptr, &device);
    if (result != VK_SUCCESS) {
        EMBER_LOG_ERROR("vkCreateDevice failed: {}", vkResultName(result));
        return false;
    }
    volkLoadDevice(device);
    for (Queue& q : queues) {
        vkGetDeviceQueue(device, q.family, q.index, &q.queue);
    }
    graphicsQueue = queue(QueueType::Graphics).queue;

    VmaVulkanFunctions vmaFunctions{};
    vmaFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    allocatorInfo.physicalDevice = gpu;
    allocatorInfo.device = device;
    allocatorInfo.instance = instance;
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    allocatorInfo.pVulkanFunctions = &vmaFunctions;
    EMBER_VK_CHECK(vmaCreateAllocator(&allocatorInfo, &allocator));
    return true;
}

void Device::Impl::createBindless()
{
    // One big table for the whole engine. Shaders index it with plain integers (see Bindless.slang).
    const VkDescriptorSetLayoutBinding bindings[] = {
        {kBindingSampled, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSampledTextures, VK_SHADER_STAGE_ALL, nullptr},
        {kBindingSamplers, VK_DESCRIPTOR_TYPE_SAMPLER, kMaxSamplers, VK_SHADER_STAGE_ALL, nullptr},
        {kBindingStorage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxStorageImages, VK_SHADER_STAGE_ALL, nullptr},
        {kBindingScenes, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kMaxScenes, VK_SHADER_STAGE_ALL, nullptr},
    };
    const u32 bindingCount = features.rayQuery ? 4u : 3u; // acceleration structures need the extension
    // Partially bound: unused slots may stay empty. Update-after-bind: new textures can be added
    // while earlier frames that use the table are still running on the GPU.
    const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    const VkDescriptorBindingFlags bindingFlags[] = {flags, flags, flags, flags};

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = bindingCount;
    flagsInfo.pBindingFlags = bindingFlags;

    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = bindingCount;
    layoutInfo.pBindings = bindings;
    EMBER_VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &bindlessLayout));

    const VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxSampledTextures},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kMaxSamplers},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxStorageImages},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kMaxScenes},
    };
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = bindingCount;
    poolInfo.pPoolSizes = poolSizes;
    EMBER_VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &bindlessPool));

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = bindlessPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &bindlessLayout;
    EMBER_VK_CHECK(vkAllocateDescriptorSets(device, &allocInfo, &bindlessSet));

    VkPushConstantRange pushRange{VK_SHADER_STAGE_ALL, 0, kMaxPushConstantSize};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &bindlessLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    EMBER_VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout));
}

void Device::Impl::createFrames()
{
    // One timeline semaphore per queue: its value counts that queue's finished submissions.
    for (Queue& q : queues) {
        VkSemaphoreTypeCreateInfo typeInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue = 0;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        info.pNext = &typeInfo;
        EMBER_VK_CHECK(vkCreateSemaphore(device, &info, nullptr, &q.timeline));
    }
    setDebugName(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<u64>(queue(QueueType::Graphics).timeline), "Graphics timeline");
    setDebugName(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<u64>(queue(QueueType::Compute).timeline), "Compute timeline");
    setDebugName(VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<u64>(queue(QueueType::Transfer).timeline), "Transfer timeline");

    for (FrameData& frame : frames) {
        for (u32 q = 0; q < kFrameQueues; ++q) {
            VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            poolInfo.queueFamilyIndex = queues[q].family;
            EMBER_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &frame.queues[q].pool));
        }
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        EMBER_VK_CHECK(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &frame.imageAvailable));

        VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = kMaxTimestamps;
        EMBER_VK_CHECK(vkCreateQueryPool(device, &queryInfo, nullptr, &frame.timestamps));
        vkResetQueryPool(device, frame.timestamps, 0, kMaxTimestamps);
    }

    // Timestamps: ticks * period = nanoseconds; each queue family has its own number of valid bits.
    timestampPeriodNs = gpuProperties.limits.timestampPeriod;
    u32 familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &familyCount, families.data());
    for (u32 q = 0; q < kFrameQueues; ++q) {
        const u32 bits = families[queues[q].family].timestampValidBits;
        timestampMask[q] = bits == 0 ? 0 : bits >= 64 ? ~u64(0) : (u64(1) << bits) - 1;
    }

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = graphicsFamily;
    EMBER_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &immediatePool));
    poolInfo.queueFamilyIndex = queue(QueueType::Transfer).family;
    EMBER_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &transferPool));
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    EMBER_VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &immediateFence));
}

u64 Device::Impl::completedValue(QueueType type) const
{
    const Queue& q = queue(type);
    if (q.completed < q.submitted) {
        EMBER_VK_CHECK(vkGetSemaphoreCounterValue(device, q.timeline, &q.completed));
    }
    return q.completed;
}

void Device::Impl::bindBindless(VkCommandBuffer cmd, QueueType type)
{
    if (queue(type).graphics) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &bindlessSet, 0, nullptr);
    }
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &bindlessSet, 0, nullptr);
}

CommandList* Device::Impl::beginList(QueueType type)
{
    EMBER_VERIFY(static_cast<u32>(type) < kFrameQueues); // transfers go through uploadAsync
    QueueFrame& qf = frames[frameIndex].queues[static_cast<u32>(type)];
    if (qf.used == qf.buffers.size()) {
        VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocInfo.commandPool = qf.pool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer buffer = VK_NULL_HANDLE;
        EMBER_VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &buffer));
        qf.buffers.push_back(buffer);
        qf.impls.emplace_back();
        qf.lists.emplace_back();
        Device::attach(qf.lists.back(), &qf.impls.back());
    }
    CommandList::Impl& impl = qf.impls[qf.used];
    impl.device = this;
    impl.cmd = qf.buffers[qf.used];
    impl.queue = type;
    impl.imageBarriers.clear();
    impl.bufferBarriers.clear();
    impl.frameList = true;
    impl.openTimers.clear();

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    EMBER_VK_CHECK(vkBeginCommandBuffer(impl.cmd, &beginInfo));
    bindBindless(impl.cmd, type);
    return &qf.lists[qf.used++];
}

SyncPoint Device::Impl::submitCommandBuffer(QueueType type, VkCommandBuffer cmd, std::span<const SyncPoint> waits,
                                            VkSemaphore binaryWait, VkSemaphore binarySignal)
{
    Queue& q = queue(type);

    // One wait per queue is enough: the latest value covers the earlier ones.
    std::array<u64, kQueueCount> waitValues{};
    for (const SyncPoint& w : waits) {
        u64& v = waitValues[static_cast<u32>(w.queue)];
        v = std::max(v, w.value);
    }
    std::array<VkSemaphoreSubmitInfo, kQueueCount + 1> waitInfos{};
    u32 waitCount = 0;
    for (u32 i = 0; i < kQueueCount; ++i) {
        if (waitValues[i] == 0 || i == static_cast<u32>(type)) {
            continue; // nothing to wait for, or the same queue (already in submission order)
        }
        VkSemaphoreSubmitInfo& info = waitInfos[waitCount++];
        info = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        info.semaphore = queues[i].timeline;
        info.value = waitValues[i];
        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    if (binaryWait) {
        VkSemaphoreSubmitInfo& info = waitInfos[waitCount++];
        info = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        info.semaphore = binaryWait;
        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }

    VkSemaphoreSubmitInfo signals[2] = {};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signals[0].semaphore = q.timeline;
    signals[0].value = q.submitted + 1;
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    if (binarySignal) {
        signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signals[1].semaphore = binarySignal;
        signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }

    VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandInfo.commandBuffer = cmd;

    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = waitCount;
    submit.pWaitSemaphoreInfos = waitInfos.data();
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    submit.signalSemaphoreInfoCount = binarySignal ? 2 : 1;
    submit.pSignalSemaphoreInfos = signals;
    EMBER_VK_CHECK(vkQueueSubmit2(q.queue, 1, &submit, VK_NULL_HANDLE));
    ++q.submitted;
    ++stats.submissions;
    return {type, q.submitted};
}

bool Device::Impl::createSwapchain(u32 width, u32 height)
{
    VkSurfaceCapabilitiesKHR caps;
    EMBER_VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &caps));

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) { // the window lets us pick the size
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        return false; // minimized
    }

    u32 formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &formatCount, formats.data());

    // Prefer an sRGB format so the hardware converts our linear colors on write.
    VkSurfaceFormatKHR format = formats[0];
    for (const VkSurfaceFormatKHR& candidate : formats) {
        if ((candidate.format == VK_FORMAT_B8G8R8A8_SRGB || candidate.format == VK_FORMAT_R8G8B8A8_SRGB) &&
            candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            format = candidate;
            break;
        }
    }

    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR; // vsync; always supported
    if (!desc.vsync) {
        u32 modeCount = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(gpu, surface, &modeCount, nullptr);
        std::vector<VkPresentModeKHR> modes(modeCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(gpu, surface, &modeCount, modes.data());
        for (VkPresentModeKHR preferred : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR}) {
            if (std::find(modes.begin(), modes.end(), preferred) != modes.end()) {
                presentMode = preferred;
                break;
            }
        }
    }

    u32 imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) {
        imageCount = std::min(imageCount, caps.maxImageCount);
    }

    VkSwapchainCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = format.format;
    createInfo.imageColorSpace = format.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;
    // TRANSFER_SRC lets screenshots copy the image back to the CPU.
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            (caps.supportedUsageFlags & (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.preTransform = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = swapchain;

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    EMBER_VK_CHECK(vkCreateSwapchainKHR(device, &createInfo, nullptr, &newSwapchain));

    // The caller made sure the GPU is idle, so the old objects can go now.
    destroySwapchainObjects();
    if (swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, swapchain, nullptr);
    }
    swapchain = newSwapchain;
    swapchainFormat = format.format;
    swapchainRhiFormat = fromVk(format.format);
    swapchainExtent = extent;
    swapchainMinImageCount = imageCount;

    u32 actualCount = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &actualCount, nullptr);
    std::vector<VkImage> images(actualCount);
    vkGetSwapchainImagesKHR(device, swapchain, &actualCount, images.data());

    // Swapchain images are registered as ordinary textures, so render passes can target them like any other.
    renderFinished.resize(actualCount);
    for (u32 i = 0; i < actualCount; ++i) {
        VulkanTexture texture;
        texture.image = images[i];
        texture.swapchainImage = true;
        texture.ownsMemory = false;
        texture.desc.width = extent.width;
        texture.desc.height = extent.height;
        texture.desc.format = swapchainRhiFormat;
        texture.desc.usage = TextureUsage::ColorAttachment | TextureUsage::TransferDst | TextureUsage::TransferSrc;
        texture.desc.debugName = "Backbuffer";

        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = images[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = swapchainFormat;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        EMBER_VK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &texture.view));
        swapchainTextures.push_back(textures.emplace(std::move(texture)));

        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        EMBER_VK_CHECK(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderFinished[i]));
    }

    EMBER_LOG_INFO("Swapchain: {}x{}, {} images, {}", extent.width, extent.height, actualCount,
                   presentMode == VK_PRESENT_MODE_FIFO_KHR ? "vsync" : "no vsync");
    return true;
}

void Device::Impl::destroySwapchainObjects()
{
    for (TextureHandle handle : swapchainTextures) {
        vkDestroyImageView(device, texture(handle).view, nullptr);
        textures.remove(handle);
    }
    for (VkSemaphore semaphore : renderFinished) {
        vkDestroySemaphore(device, semaphore, nullptr);
    }
    swapchainTextures.clear();
    renderFinished.clear();
}

bool Device::Impl::recreateSwapchain()
{
    EMBER_PROFILE_FUNCTION();
    vkDeviceWaitIdle(device);
    if (!createSwapchain(pendingWidth, pendingHeight)) {
        return false; // still minimized; stay dirty and try again next frame
    }
    if (imguiEnabled) {
        ImGui_ImplVulkan_SetMinImageCount(std::max(2u, swapchainMinImageCount));
    }
    swapchainDirty = false;
    return true;
}

void Device::Impl::runPendingDeletes(bool all)
{
    auto it = pendingDeletes.begin();
    while (it != pendingDeletes.end()) {
        if (all || (it->frame <= completedFrame && it->transferValue <= completedValue(QueueType::Transfer))) {
            it->destroy();
            it = pendingDeletes.erase(it);
        } else {
            ++it;
        }
    }
}

void Device::Impl::setDebugName(VkObjectType type, u64 object, const char* name)
{
    if (!debugUtils || !name) {
        return;
    }
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = object;
    info.pObjectName = name;
    vkSetDebugUtilsObjectNameEXT(device, &info);
}

void Device::Impl::shutdown()
{
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (imguiEnabled) {
            ImGui_ImplVulkan_Shutdown();
            imguiEnabled = false;
        }
        runPendingDeletes(true);
        for (FrameData& frame : frames) {
            vkDestroySemaphore(device, frame.imageAvailable, nullptr);
            vkDestroyQueryPool(device, frame.timestamps, nullptr);
            for (QueueFrame& qf : frame.queues) {
                vkDestroyCommandPool(device, qf.pool, nullptr); // also frees its command buffers
            }
        }
        for (Queue& q : queues) {
            vkDestroySemaphore(device, q.timeline, nullptr);
        }
        vkDestroyCommandPool(device, immediatePool, nullptr);
        vkDestroyCommandPool(device, transferPool, nullptr);
        vkDestroyFence(device, immediateFence, nullptr);
        destroySwapchainObjects();
        if (swapchain != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device, swapchain, nullptr);
        }
        if (textures.size() || buffers.size() || pipelines.size() || heaps.size()) {
            EMBER_LOG_WARN("RHI shutdown with live resources: {} textures, {} buffers, {} pipelines, {} heaps",
                           textures.size(), buffers.size(), pipelines.size(), heaps.size());
        }
        // Samplers are owned by the device for its whole life.
        samplers.forEach([&](VulkanSampler& s) { vkDestroySampler(device, s.sampler, nullptr); });
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorPool(device, bindlessPool, nullptr);
        vkDestroyDescriptorSetLayout(device, bindlessLayout, nullptr);
        vmaDestroyAllocator(allocator);
        vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
        if (surface != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(instance, surface, nullptr);
        }
        if (debugMessenger != VK_NULL_HANDLE) {
            vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
        }
        vkDestroyInstance(instance, nullptr);
    }
    instance = VK_NULL_HANDLE;
    device = VK_NULL_HANDLE;
}

// ---------------------------------------------------------------------------------------------
// Public API: lifetime and frames
// ---------------------------------------------------------------------------------------------

std::unique_ptr<Device> Device::create(const DeviceDesc& desc)
{
    auto impl = std::make_unique<Impl>();
    impl->desc = desc;
    if (!impl->init()) {
        impl->shutdown();
        return nullptr;
    }
    return std::unique_ptr<Device>(new Device(std::move(impl)));
}

Device::Device(std::unique_ptr<Impl> impl)
    : m_impl(std::move(impl))
{
}

Device::~Device()
{
    m_impl->shutdown();
}

void Device::attach(CommandList& list, CommandList::Impl* impl)
{
    list.m_impl = impl;
}

CommandList* Device::beginFrame()
{
    Impl& d = *m_impl;
    EMBER_ASSERT(!d.frameActive);

    if (d.swapchainDirty && !d.recreateSwapchain()) {
        return nullptr;
    }

    FrameData& frame = d.frames[d.frameIndex];

    // Wait until the GPU is done with the last use of this frame slot (graphics and compute work).
    {
        EMBER_PROFILE_SCOPE("Wait for GPU (frame slot)");
        VkSemaphore semaphores[kFrameQueues];
        u64 values[kFrameQueues];
        u32 count = 0;
        for (u32 q = 0; q < kFrameQueues; ++q) {
            if (frame.timelineValues[q] > 0) {
                semaphores[count] = d.queues[q].timeline;
                values[count] = frame.timelineValues[q];
                ++count;
            }
        }
        if (count > 0) {
            VkSemaphoreWaitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            waitInfo.semaphoreCount = count;
            waitInfo.pSemaphores = semaphores;
            waitInfo.pValues = values;
            EMBER_VK_CHECK(vkWaitSemaphores(d.device, &waitInfo, UINT64_MAX));
        }
    }
    d.completedFrame = std::max(d.completedFrame, frame.frameNumber);
    d.collectTimings(frame);
    d.runPendingDeletes(false);
    d.recycleTransfers();

    VkResult acquire = VK_SUCCESS;
    {
        EMBER_PROFILE_SCOPE("Acquire swapchain image");
        acquire = vkAcquireNextImageKHR(d.device, d.swapchain, UINT64_MAX, frame.imageAvailable, VK_NULL_HANDLE,
                                        &d.imageIndex);
    }
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        d.swapchainDirty = true;
        return nullptr; // nothing was signaled, so it's safe to skip
    }
    if (acquire == VK_SUBOPTIMAL_KHR) {
        d.swapchainDirty = true; // still usable; rebuild after this frame
    } else if (acquire != VK_SUCCESS) {
        EMBER_VK_CHECK(acquire);
    }

    for (QueueFrame& qf : frame.queues) {
        EMBER_VK_CHECK(vkResetCommandPool(d.device, qf.pool, 0));
        qf.used = 0;
    }
    frame.frameNumber = d.frameNumber;

    // The previous contents of the swapchain image are irrelevant.
    d.texture(d.swapchainTextures[d.imageIndex]).state = ResourceState::Undefined;

    d.frameActive = true;
    d.frameCommandList = d.beginList(QueueType::Graphics);
    return d.frameCommandList;
}

void Device::endFrame()
{
    Impl& d = *m_impl;
    EMBER_ASSERT(d.frameActive);
    FrameData& frame = d.frames[d.frameIndex];

    CommandList& cmd = *d.frameCommandList;
    cmd.barrier(d.swapchainTextures[d.imageIndex], ResourceState::Present);
    cmd.m_impl->flushBarriers();
    EMBER_VK_CHECK(vkEndCommandBuffer(cmd.m_impl->cmd));

    d.submitCommandBuffer(QueueType::Graphics, cmd.m_impl->cmd, d.frameWaits, frame.imageAvailable,
                          d.renderFinished[d.imageIndex]);
    for (u32 q = 0; q < kFrameQueues; ++q) {
        frame.timelineValues[q] = d.queues[q].submitted;
    }

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &d.renderFinished[d.imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &d.swapchain;
    present.pImageIndices = &d.imageIndex;

    VkResult result = VK_SUCCESS;
    {
        EMBER_PROFILE_SCOPE("Present");
        result = vkQueuePresentKHR(d.graphicsQueue, &present);
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
        d.swapchainDirty = true;
    } else if (result != VK_SUCCESS) {
        EMBER_VK_CHECK(result);
    }

    d.frameWaits.clear();
    d.lastStats = d.stats;
    d.stats = {};
    d.frameCommandList = nullptr;
    d.frameIndex = (d.frameIndex + 1) % kFramesInFlight;
    ++d.frameNumber;
    d.frameActive = false;
}

CommandList* Device::acquireCommandList(QueueType queue)
{
    EMBER_ASSERT(m_impl->frameActive);
    return m_impl->beginList(queue);
}

SyncPoint Device::submit(CommandList* list, std::span<const SyncPoint> waits)
{
    Impl& d = *m_impl;
    EMBER_ASSERT(list && list != d.frameCommandList); // the main list is submitted by endFrame
    list->m_impl->flushBarriers();
    EMBER_VK_CHECK(vkEndCommandBuffer(list->m_impl->cmd));
    const QueueType type = list->m_impl->queue;
    if (type == QueueType::Graphics && !d.frameWaits.empty()) {
        std::vector<SyncPoint> all(waits.begin(), waits.end());
        all.insert(all.end(), d.frameWaits.begin(), d.frameWaits.end());
        return d.submitCommandBuffer(type, list->m_impl->cmd, all);
    }
    return d.submitCommandBuffer(type, list->m_impl->cmd, waits);
}

void Device::addFrameWait(SyncPoint point)
{
    if (point.isValid()) {
        m_impl->frameWaits.push_back(point);
    }
}

bool Device::isComplete(SyncPoint point) const
{
    return point.value <= m_impl->completedValue(point.queue);
}

SyncPoint Device::lastSubmitted(QueueType queue) const
{
    return {queue, m_impl->queue(queue).submitted};
}

Device::QueueInfo Device::queueInfo(QueueType queue) const
{
    const Queue& q = m_impl->queue(queue);
    return {q.family, q.index, queue != QueueType::Graphics && q.dedicated};
}

Device::FrameStats Device::lastFrameStats() const
{
    return m_impl->lastStats;
}

const std::vector<Device::GpuTiming>& Device::gpuTimings() const
{
    return m_impl->timings;
}

// Called once the GPU finished the frame slot: every query written in it is available.
void Device::Impl::collectTimings(FrameData& frame)
{
    if (frame.queriesUsed == 0) {
        return;
    }
    u64 stamps[kMaxTimestamps];
    const VkResult result = vkGetQueryPoolResults(device, frame.timestamps, 0, frame.queriesUsed, sizeof(stamps), stamps,
                                                  sizeof(u64), VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS) {
        timings.clear();
        for (const GpuTimer& t : frame.timers) {
            const u64 ticks = (stamps[t.query + 1] - stamps[t.query]) & timestampMask[static_cast<u32>(t.queue)];
            timings.push_back({t.name, t.queue, t.depth, static_cast<f32>(static_cast<f64>(ticks) * timestampPeriodNs * 1e-6)});
        }
    }
    vkResetQueryPool(device, frame.timestamps, 0, frame.queriesUsed);
    frame.queriesUsed = 0;
    frame.timers.clear();
}

void Device::immediateSubmit(const std::function<void(CommandList&)>& record)
{
    EMBER_PROFILE_FUNCTION();
    Impl& d = *m_impl;

    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.commandPool = d.immediatePool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    EMBER_VK_CHECK(vkAllocateCommandBuffers(d.device, &allocInfo, &cmd));

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    EMBER_VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    d.bindBindless(cmd, QueueType::Graphics);

    CommandList::Impl listImpl;
    listImpl.device = &d;
    listImpl.cmd = cmd;
    listImpl.queue = QueueType::Graphics;
    CommandList list;
    list.m_impl = &listImpl;
    record(list);
    listImpl.flushBarriers();

    EMBER_VK_CHECK(vkEndCommandBuffer(cmd));
    VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandInfo.commandBuffer = cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    EMBER_VK_CHECK(vkQueueSubmit2(d.graphicsQueue, 1, &submit, d.immediateFence));
    EMBER_VK_CHECK(vkWaitForFences(d.device, 1, &d.immediateFence, VK_TRUE, UINT64_MAX));
    EMBER_VK_CHECK(vkResetFences(d.device, 1, &d.immediateFence));
    vkFreeCommandBuffers(d.device, d.immediatePool, 1, &cmd);
}

TextureHandle Device::backbuffer() const
{
    EMBER_ASSERT(m_impl->frameActive);
    return m_impl->swapchainTextures[m_impl->imageIndex];
}

Format Device::backbufferFormat() const
{
    return m_impl->swapchainRhiFormat;
}

void Device::resize(u32 width, u32 height)
{
    m_impl->pendingWidth = width;
    m_impl->pendingHeight = height;
    m_impl->swapchainDirty = true;
}

void Device::waitIdle()
{
    vkDeviceWaitIdle(m_impl->device);
}

const char* Device::gpuName() const
{
    return m_impl->gpuProperties.deviceName;
}

const Device::Features& Device::features() const
{
    return m_impl->features;
}

Device::MemoryUsage Device::gpuMemory() const
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(m_impl->allocator, &props);
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(m_impl->allocator, budgets);
    MemoryUsage usage;
    for (u32 heap = 0; heap < props->memoryHeapCount; ++heap) {
        if (props->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            usage.usedBytes += budgets[heap].usage;
            usage.budgetBytes += budgets[heap].budget;
        }
    }
    return usage;
}

u32 Device::backbufferWidth() const
{
    return m_impl->swapchainExtent.width;
}

u32 Device::backbufferHeight() const
{
    return m_impl->swapchainExtent.height;
}

bool Device::isBackbufferSrgb() const
{
    const VkFormat format = m_impl->swapchainFormat;
    return format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_R8G8B8A8_SRGB;
}

u32 Device::frameIndex() const
{
    return m_impl->frameIndex;
}

// ---------------------------------------------------------------------------------------------
// Dear ImGui
// ---------------------------------------------------------------------------------------------

namespace {

void checkImGuiVkResult(VkResult result)
{
    if (result < 0) { // negative values are errors; positive ones are status codes
        EMBER_LOG_FATAL("ImGui Vulkan backend error: {}", vkResultName(result));
        std::abort();
    }
}

} // namespace

void Device::initImGui()
{
    Impl& d = *m_impl;
    if (d.imguiEnabled) {
        return;
    }
    EMBER_VERIFY(d.swapchainFormat != VK_FORMAT_UNDEFINED);

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = d.instance;
    info.PhysicalDevice = d.gpu;
    info.Device = d.device;
    info.QueueFamily = d.graphicsFamily;
    info.Queue = d.graphicsQueue;
    info.DescriptorPoolSize = 64; // let the backend create its own small descriptor pool
    info.MinImageCount = std::max(2u, d.swapchainMinImageCount);
    info.ImageCount = std::max(info.MinImageCount, static_cast<u32>(d.swapchainTextures.size()));
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &d.swapchainFormat;
    info.MinAllocationSize = 1024 * 1024;
    info.CheckVkResultFn = checkImGuiVkResult;
    EMBER_VERIFY(ImGui_ImplVulkan_Init(&info));
    d.imguiEnabled = true;
}

void Device::shutdownImGui()
{
    Impl& d = *m_impl;
    if (d.imguiEnabled) {
        vkDeviceWaitIdle(d.device);
        ImGui_ImplVulkan_Shutdown();
        d.imguiEnabled = false;
    }
}

void Device::beginImGuiFrame()
{
    ImGui_ImplVulkan_NewFrame();
}

void Device::renderImGui(CommandList& cmd)
{
    EMBER_PROFILE_FUNCTION();
    Impl& d = *m_impl;
    EMBER_ASSERT(d.frameActive && d.imguiEnabled);

    ImDrawData* drawData = ImGui::GetDrawData();
    if (!drawData) {
        return;
    }
    EMBER_ASSERT(cmd.queue() == QueueType::Graphics);

    ScopedLabel label(cmd, "ImGui");
    RenderingDesc rendering;
    rendering.colorCount = 1;
    rendering.colors[0].texture = backbuffer();
    rendering.colors[0].load = LoadOp::Load; // draw on top of what's already there
    cmd.beginRendering(rendering);
    ImGui_ImplVulkan_RenderDrawData(drawData, cmd.m_impl->cmd);
    cmd.endRendering();
    // ImGui binds its own descriptor set; put the bindless table back for anything recorded later.
    d.bindBindless(cmd.m_impl->cmd, QueueType::Graphics);
}

} // namespace ember::rhi
