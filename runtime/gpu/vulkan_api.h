#pragma once
// Vulkan through vulkan-1.dll, loaded at run time: a PC without it still starts on Direct3D
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_win32.h>

#include <string>

namespace gpu {

#define VK_GLOBAL_FUNCTIONS(X)                \
    X(vkCreateInstance)                       \
    X(vkEnumerateInstanceExtensionProperties) \
    X(vkEnumerateInstanceVersion)

#define VK_INSTANCE_FUNCTIONS(X)                       \
    X(vkDestroyInstance)                               \
    X(vkEnumeratePhysicalDevices)                      \
    X(vkGetPhysicalDeviceProperties)                   \
    X(vkGetPhysicalDeviceProperties2)                  \
    X(vkGetPhysicalDeviceFeatures2)                    \
    X(vkGetPhysicalDeviceQueueFamilyProperties)        \
    X(vkGetPhysicalDeviceMemoryProperties)             \
    X(vkGetPhysicalDeviceFormatProperties)             \
    X(vkGetPhysicalDeviceImageFormatProperties)        \
    X(vkEnumerateDeviceExtensionProperties)            \
    X(vkCreateDevice)                                  \
    X(vkGetDeviceProcAddr)                             \
    X(vkCreateWin32SurfaceKHR)                         \
    X(vkDestroySurfaceKHR)                             \
    X(vkGetPhysicalDeviceSurfaceSupportKHR)            \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)       \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR)            \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR)

#define VK_DEVICE_FUNCTIONS(X)          \
    X(vkDestroyDevice)                  \
    X(vkGetDeviceQueue)                 \
    X(vkDeviceWaitIdle)                 \
    X(vkQueueSubmit2)                   \
    X(vkQueuePresentKHR)                \
    X(vkCreateSwapchainKHR)             \
    X(vkDestroySwapchainKHR)            \
    X(vkGetSwapchainImagesKHR)          \
    X(vkAcquireNextImageKHR)            \
    X(vkCreateCommandPool)              \
    X(vkDestroyCommandPool)             \
    X(vkResetCommandPool)               \
    X(vkAllocateCommandBuffers)         \
    X(vkBeginCommandBuffer)             \
    X(vkEndCommandBuffer)               \
    X(vkCreateSemaphore)                \
    X(vkDestroySemaphore)               \
    X(vkWaitSemaphores)                 \
    X(vkGetSemaphoreCounterValue)       \
    X(vkAllocateMemory)                 \
    X(vkFreeMemory)                     \
    X(vkMapMemory)                      \
    X(vkCreateBuffer)                   \
    X(vkDestroyBuffer)                  \
    X(vkGetBufferMemoryRequirements)    \
    X(vkBindBufferMemory)               \
    X(vkCreateImage)                    \
    X(vkDestroyImage)                   \
    X(vkGetImageMemoryRequirements)     \
    X(vkBindImageMemory)                \
    X(vkCreateImageView)                \
    X(vkDestroyImageView)               \
    X(vkCreateSampler)                  \
    X(vkDestroySampler)                 \
    X(vkCreateShaderModule)             \
    X(vkDestroyShaderModule)            \
    X(vkCreateDescriptorSetLayout)      \
    X(vkDestroyDescriptorSetLayout)     \
    X(vkCreatePipelineLayout)           \
    X(vkDestroyPipelineLayout)          \
    X(vkCreatePipelineCache)            \
    X(vkDestroyPipelineCache)           \
    X(vkGetPipelineCacheData)           \
    X(vkCreateGraphicsPipelines)        \
    X(vkCreateComputePipelines)         \
    X(vkDestroyPipeline)                \
    X(vkCreateDescriptorPool)           \
    X(vkDestroyDescriptorPool)          \
    X(vkResetDescriptorPool)            \
    X(vkAllocateDescriptorSets)         \
    X(vkUpdateDescriptorSets)           \
    X(vkCmdPipelineBarrier2)            \
    X(vkCmdBeginRendering)              \
    X(vkCmdEndRendering)                \
    X(vkCmdExecuteCommands)             \
    X(vkCmdBindPipeline)                \
    X(vkCmdBindDescriptorSets)          \
    X(vkCmdPushDescriptorSetKHR)        \
    X(vkCmdSetViewport)                 \
    X(vkCmdSetScissor)                  \
    X(vkCmdSetBlendConstants)           \
    X(vkCmdSetStencilReference)         \
    X(vkCmdSetStencilCompareMask)       \
    X(vkCmdSetStencilWriteMask)         \
    X(vkCmdSetPrimitiveTopology)        \
    X(vkCmdSetPrimitiveRestartEnable)   \
    X(vkCmdSetCullMode)                 \
    X(vkCmdSetFrontFace)                \
    X(vkCmdSetDepthTestEnable)          \
    X(vkCmdSetDepthWriteEnable)         \
    X(vkCmdSetDepthCompareOp)           \
    X(vkCmdSetStencilTestEnable)        \
    X(vkCmdSetStencilOp)                \
    X(vkCmdSetDepthBiasEnable)          \
    X(vkCmdSetDepthBias)                \
    X(vkCmdBindIndexBuffer)             \
    X(vkCmdDraw)                        \
    X(vkCmdDrawIndexed)                 \
    X(vkCmdDispatch)                    \
    X(vkCmdClearAttachments)            \
    X(vkCmdClearColorImage)             \
    X(vkCmdClearDepthStencilImage)      \
    X(vkCmdCopyImage)                   \
    X(vkCmdCopyBuffer)                  \
    X(vkCmdCopyBufferToImage)           \
    X(vkCmdCopyImageToBuffer)           \
    X(vkCreateQueryPool)                \
    X(vkDestroyQueryPool)               \
    X(vkGetQueryPoolResults)            \
    X(vkCmdResetQueryPool)              \
    X(vkCmdWriteTimestamp)              \
    X(vkCmdBeginQuery)                  \
    X(vkCmdEndQuery)                    \
    X(vkQueueSubmit)                    \
    X(vkQueueWaitIdle)                  \
    X(vkFreeCommandBuffers)             \
    X(vkResetCommandBuffer)             \
    X(vkFreeDescriptorSets)             \
    X(vkCreateRenderPass)               \
    X(vkDestroyRenderPass)              \
    X(vkCreateFramebuffer)              \
    X(vkDestroyFramebuffer)             \
    X(vkCmdPipelineBarrier)             \
    X(vkCmdBeginRenderPass)             \
    X(vkCmdEndRenderPass)               \
    X(vkCmdResolveImage)                \
    X(vkGetBufferDeviceAddress)

// what some drivers lack, null then: HDR metadata, ray tracing's structures and transform feedback
#define VK_OPTIONAL_DEVICE_FUNCTIONS(X)            \
    X(vkSetHdrMetadataEXT)                         \
    X(vkCreateAccelerationStructureKHR)            \
    X(vkDestroyAccelerationStructureKHR)           \
    X(vkGetAccelerationStructureBuildSizesKHR)     \
    X(vkGetAccelerationStructureDeviceAddressKHR)  \
    X(vkCmdBuildAccelerationStructuresKHR)         \
    X(vkCmdBindTransformFeedbackBuffersEXT)        \
    X(vkCmdBeginTransformFeedbackEXT)              \
    X(vkCmdEndTransformFeedbackEXT)

#define VK_DECLARE_FUNCTION(name) extern PFN_##name name;
extern PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
VK_GLOBAL_FUNCTIONS(VK_DECLARE_FUNCTION)
VK_INSTANCE_FUNCTIONS(VK_DECLARE_FUNCTION)
VK_DEVICE_FUNCTIONS(VK_DECLARE_FUNCTION)
VK_OPTIONAL_DEVICE_FUNCTIONS(VK_DECLARE_FUNCTION)
#undef VK_DECLARE_FUNCTION

// vulkan-1.dll and the functions before an instance; false when the PC has no Vulkan
bool LoadVulkan();
// a Vulkan 1.3 instance that draws to windows, null without one
VkInstance CreateVulkanInstance();
void LoadInstanceFunctions(VkInstance instance);
// the name of the first function the driver lacks, null when it has them all
const char* LoadDeviceFunctions(VkDevice device);

constexpr VkFormat kVulkanDepthFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;  // the title's depth targets
// what a renderer cannot draw without: Vulkan 1.3's dynamic rendering, synchronization 2 and timeline semaphores, a
// swap chain, push descriptors for its passes, BC textures, independent blending, clip distances, a stencilled float
// depth to draw and sample, and descriptor limits past the title's 32 textures a stage; why not in missing
bool VulkanUsable(VkPhysicalDevice pd, std::string& missing);
// the dedicated GPU first on hybrid laptops, as Direct3D asks for the high performance one
int VulkanDeviceRank(VkPhysicalDeviceType t);

}  // namespace gpu
