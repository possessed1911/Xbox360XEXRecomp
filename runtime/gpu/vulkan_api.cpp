#include "gpu/vulkan_api.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

#include "app/app.h"
#include "core/diag.h"

namespace gpu {

#define VK_DEFINE_FUNCTION(name) PFN_##name name = nullptr;
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
VK_GLOBAL_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_INSTANCE_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_DEVICE_FUNCTIONS(VK_DEFINE_FUNCTION)
VK_OPTIONAL_DEVICE_FUNCTIONS(VK_DEFINE_FUNCTION)
#undef VK_DEFINE_FUNCTION

namespace {

// descriptor limits the renderer's tables need
constexpr uint32_t kMinSampledImages = 48;  // the title's 32 textures a stage and a renderer's own past them
constexpr uint32_t kMinSamplers = 32;
constexpr uint32_t kMinDynamicBuffers = 7;  // the draw's constant buffers
constexpr uint32_t kMinColorAttachments = 8;
constexpr uint32_t kMinStageComponents = 128;  // 16 interpolators and a renderer's own past them

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    auto named = [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; };
    return std::any_of(list.begin(), list.end(), named);
}

}  // namespace

bool LoadVulkan() {
    // kept to the exit: a renderer swapped in later loads it again
    static HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
    if (!dll) return false;
    auto proc = reinterpret_cast<void*>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(proc);
    if (!vkGetInstanceProcAddr) return false;
#define VK_LOAD_GLOBAL(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    VK_GLOBAL_FUNCTIONS(VK_LOAD_GLOBAL)
#undef VK_LOAD_GLOBAL
    return vkCreateInstance && vkEnumerateInstanceExtensionProperties && vkEnumerateInstanceVersion;
}

VkInstance CreateVulkanInstance() {
    uint32_t version = 0;
    vkEnumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_3) return VK_NULL_HANDLE;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = app::kGame.log;
    ai.apiVersion = VK_API_VERSION_1_3;
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> have(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, have.data());
    std::vector<const char*> names = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    // HDR10's colour space, where the loader has it
    if (HasExtension(have, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
        names.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    }
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = uint32_t(names.size());
    ci.ppEnabledExtensionNames = names.data();
    // the Khronos validation layer, where the Vulkan SDK installed it
    const char* validation = "VK_LAYER_KHRONOS_validation";
    if (diag::kDebug && std::getenv("XEX_VULKAN_DEBUG")) {
        ci.enabledLayerCount = 1;
        ci.ppEnabledLayerNames = &validation;
    }
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, nullptr, &instance);
    if (r == VK_ERROR_LAYER_NOT_PRESENT) {
        ci.enabledLayerCount = 0;
        r = vkCreateInstance(&ci, nullptr, &instance);
    }
    if (r != VK_SUCCESS) return VK_NULL_HANDLE;
    LoadInstanceFunctions(instance);
    return instance;
}

void LoadInstanceFunctions(VkInstance instance) {
#define VK_LOAD_INSTANCE(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));
    VK_INSTANCE_FUNCTIONS(VK_LOAD_INSTANCE)
#undef VK_LOAD_INSTANCE
}

const char* LoadDeviceFunctions(VkDevice device) {
    const char* missing = nullptr;
#define VK_LOAD_DEVICE(name)                                                  \
    name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name)); \
    if (!name && !missing) missing = #name;
    VK_DEVICE_FUNCTIONS(VK_LOAD_DEVICE)
#undef VK_LOAD_DEVICE
#define VK_LOAD_OPTIONAL(name) name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));
    VK_OPTIONAL_DEVICE_FUNCTIONS(VK_LOAD_OPTIONAL)
#undef VK_LOAD_OPTIONAL
    return missing;
}

bool VulkanUsable(VkPhysicalDevice pd, std::string& missing) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.apiVersion < VK_API_VERSION_1_3) {
        missing = "Vulkan 1.3";
        return false;
    }
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
    for (const char* name : {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME}) {
        if (HasExtension(ext, name)) continue;
        missing = name;
        return false;
    }
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(pd, &f);
    const VkPhysicalDeviceFeatures& c = f.features;
    bool features = c.textureCompressionBC && c.independentBlend && c.shaderClipDistance && f12.timelineSemaphore &&
                    f13.dynamicRendering && f13.synchronization2;
    if (!features) {
        missing = "BC textures, independent blending, clip distances or Vulkan 1.3 features";
        return false;
    }
    constexpr VkFormatFeatureFlags depth_need =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(pd, kVulkanDepthFormat, &fp);
    if ((fp.optimalTilingFeatures & depth_need) != depth_need) {
        missing = "a sampled D32 S8 depth";
        return false;
    }
    const VkPhysicalDeviceLimits& l = p.limits;
    bool limits = l.maxPerStageDescriptorSampledImages >= kMinSampledImages &&
                  l.maxPerStageDescriptorSamplers >= kMinSamplers &&
                  l.maxDescriptorSetUniformBuffersDynamic >= kMinDynamicBuffers &&
                  l.maxColorAttachments >= kMinColorAttachments && l.maxVertexOutputComponents >= kMinStageComponents &&
                  l.maxFragmentInputComponents >= kMinStageComponents;
    if (!limits) {
        missing = "descriptor, attachment or interpolator limits";
        return false;
    }
    return true;
}

int VulkanDeviceRank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
        default: return 0;
    }
}

}  // namespace gpu
