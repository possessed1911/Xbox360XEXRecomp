// The native Vulkan renderer. The title's draws record into a frame's command buffer, uploads into one run before it;
// its shaders are translated for DXC's SPIR-V; the vertex shader decodes the title's raw vertex bytes from a storage
// buffer; constants go up through chunks of host memory bound by dynamic offset, so a draw writes no descriptors
// unless its textures changed.
#include "gpu/backend.h"
#include "gpu/backend_common.h"
#include "gpu/compiler.h"
#include "gpu/ext.h"
#include "gpu/fsr1.h"
#include "gpu/gpu_segments.h"
#include "gpu/latency.h"
#include "gpu/postprocess.h"
#include "gpu/shaders.h"
#include "gpu/texturedumper.h"
#include "gpu/vulkan_api.h"
#include "gpu/xenos_format.h"

#include <dxgi1_6.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_vulkan.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

constexpr int kFrames = 3;  // frames in flight, as the Direct3D renderers keep
constexpr VkDeviceSize kDataChunk = 32ull << 20;   // indices and vertex bytes, a chunk at a time
constexpr VkDeviceSize kPersistentData = 64ull << 20;  // cross-frame double-buffered vertex/index ring (128 MB total)
constexpr VkDeviceSize kConstChunk = 8ull << 20;   // constant buffers
constexpr VkDeviceSize kStageChunk = 16ull << 20;  // texture uploads; a bigger one takes a buffer of its own
constexpr uint32_t kLanes = 7;                     // the render thread's and six that record batches of draws
constexpr size_t kLaneDraws = 48;                  // fewest draws a lane takes; smaller batches stay on render thread
constexpr VkDeviceSize kLaneDataChunk = 32ull << 20;
constexpr VkDeviceSize kLaneConstChunk = 4ull << 20;
constexpr uint32_t kDrawData = 16u << 20;          // a draw's indices and vertices, at most
constexpr uint32_t kDrawConsts = 64u << 10;        // a draw's constant buffers, at most
constexpr VkDeviceSize kBlockBytes = 64ull << 20;  // device memory taken at a time
constexpr uint32_t kTitleTargets = 4;  // the title's colour targets
constexpr uint32_t kColorSlots = kTitleTargets;  // the colour attachments a draw binds
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;  // samples per EDRAM tile column
constexpr uint32_t kSetsPerPool = 1024;
constexpr uint32_t kPassBuffers = 2;  // a pass's b0 and b1
constexpr uint32_t kPassViews = 9;    // t0 to t8
constexpr uint32_t kPassSamplers = 2;  // s0 and s1
constexpr uint32_t kQueries = 16384;  // per draw occlusion queries in flight, several frames of counted draws
constexpr VkFormat kSwapFormat = VK_FORMAT_B8G8R8A8_UNORM;
constexpr VkFormat kDepthFormat = kVulkanDepthFormat;
constexpr VkImageLayout kAttachment = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout kReadOnly = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
constexpr VkImageLayout kCopySource = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr VkImageLayout kCopyDest = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr VkMemoryPropertyFlags kHostWrite = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kHostRead = kHostWrite | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkBufferUsageFlags kChunkUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
constexpr VkImageUsageFlags kTextureUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kTargetUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkColorComponentFlags kAllChannels =
    VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
constexpr VkPipelineStageFlags2 kShaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr uint32_t kIdentitySwizzle = 0 | 1 << 3 | 2 << 6 | 3 << 9;
constexpr uint32_t kRedBlueSwizzle = 2 | 1 << 3 | 0 << 6 | 3 << 9;

// the draw's constant buffers in set 0, by b register: the vertex stage's floats, flow, draw, vertex fetch, two a
// renderer may add, then the pixel stage's floats (kSpirvPixelFloats)
constexpr uint32_t kDrawBuffers = 7;
constexpr uint32_t kCbFloats = 0;
constexpr uint32_t kCbFlow = 1;
constexpr uint32_t kCbDraw = 2;
constexpr uint32_t kCbFetch = 3;
constexpr uint32_t kCbPsFloats = kSpirvPixelFloats;
// the bytes each binding reads from its dynamic offset
constexpr VkDeviceSize kCbRange[kDrawBuffers] = {kConstBytes, 256, 512, 512, kConstBytes, 256, kConstBytes};
static_assert(sizeof(FlowConstants) <= 256 && sizeof(DrawConstants) <= 512 && 32 * sizeof(VertexFetchConstant) <= 512);

VkFormat Vk(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return VK_FORMAT_R8G8B8A8_SRGB;
        case DXGI_FORMAT_R8G8B8A8_SNORM: return VK_FORMAT_R8G8B8A8_SNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_R8_SNORM: return VK_FORMAT_R8_SNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8G8_SNORM: return VK_FORMAT_R8G8_SNORM;
        case DXGI_FORMAT_R16_UNORM: return VK_FORMAT_R16_UNORM;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16_FLOAT: return VK_FORMAT_R16_SFLOAT;
        case DXGI_FORMAT_R16G16_UNORM: return VK_FORMAT_R16G16_UNORM;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
        case DXGI_FORMAT_R16G16B16A16_UNORM: return VK_FORMAT_R16G16B16A16_UNORM;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32G32_UINT: return VK_FORMAT_R32G32_UINT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_UINT: return VK_FORMAT_R32G32B32A32_UINT;
        case DXGI_FORMAT_BC1_UNORM: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DXGI_FORMAT_BC2_UNORM: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DXGI_FORMAT_BC3_UNORM: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DXGI_FORMAT_BC4_UNORM: return VK_FORMAT_BC4_UNORM_BLOCK;
        case DXGI_FORMAT_BC4_SNORM: return VK_FORMAT_BC4_SNORM_BLOCK;
        case DXGI_FORMAT_BC5_UNORM: return VK_FORMAT_BC5_UNORM_BLOCK;
        case DXGI_FORMAT_BC5_SNORM: return VK_FORMAT_BC5_SNORM_BLOCK;
        case DXGI_FORMAT_BC7_UNORM: return VK_FORMAT_BC7_UNORM_BLOCK;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// bytes of a texel, or of a 4x4 block for the compressed formats
uint32_t TexelBytes(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM: return 1;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_SFLOAT: return 2;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK: return 8;
        case VK_FORMAT_R32G32B32_SFLOAT: return 12;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: return 16;
        default: return 4;
    }
}

bool BlockFormat(VkFormat f) { return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK; }

// the console's compare functions are Vulkan's; depth is stored reversed
VkCompareOp Compare(uint32_t f) { return VkCompareOp(f & 7); }
VkCompareOp ReversedCompare(uint32_t f) {
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

VkBlendFactor BlendFactor(uint32_t f) {
    switch (f) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 4: return VK_BLEND_FACTOR_SRC_COLOR;
        case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 6: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 7: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 8: return VK_BLEND_FACTOR_DST_COLOR;
        case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 10: return VK_BLEND_FACTOR_DST_ALPHA;
        case 11: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 12: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 13: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 14: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 15: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        case 16: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t f) {
    switch (f) {
        case 1: return VK_BLEND_OP_SUBTRACT;
        case 2: return VK_BLEND_OP_MIN;
        case 3: return VK_BLEND_OP_MAX;
        case 4: return VK_BLEND_OP_REVERSE_SUBTRACT;
        default: return VK_BLEND_OP_ADD;
    }
}

// the console's stencil ops are Vulkan's
VkStencilOp StencilOp(uint32_t f) { return VkStencilOp(f & 7); }

VkSamplerAddressMode AddressMode(uint32_t clamp, bool mirror_once) {
    switch (clamp) {
        case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3:
        case 5:
        case 7:
            if (mirror_once) return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 6: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

// the fetch constant's swizzle: 0 to 3 a component, 4 zero, 5 one
VkComponentSwizzle Component(uint8_t s) {
    switch (s) {
        case 0: return VK_COMPONENT_SWIZZLE_R;
        case 1: return VK_COMPONENT_SWIZZLE_G;
        case 2: return VK_COMPONENT_SWIZZLE_B;
        case 3: return VK_COMPONENT_SWIZZLE_A;
        case 4: return VK_COMPONENT_SWIZZLE_ZERO;
        default: return VK_COMPONENT_SWIZZLE_ONE;
    }
}

// as kPassHlsl's Swizzle reads it: 3 bits a component
uint32_t Swizzle(const xenos::TextureFetch& t) {
    uint8_t s[4] = {t.swizzle[0], t.swizzle[1], t.swizzle[2], t.swizzle[3]};
    if (t.format == xenos::TexFormat::k_DXT5A || t.format == xenos::TexFormat::k_DXT3A) {
        for (uint8_t& c : s) {
            if (c < 4) c = 0;
        }
    }
    return uint32_t(s[0]) | uint32_t(s[1]) << 3 | uint32_t(s[2]) << 6 | uint32_t(s[3]) << 9;
}

VkComponentMapping Mapping(uint32_t swizzle) {
    return {Component(uint8_t(swizzle & 7)), Component(uint8_t(swizzle >> 3 & 7)), Component(uint8_t(swizzle >> 6 & 7)),
            Component(uint8_t(swizzle >> 9 & 7))};
}

VkRect2D Rect2D(const RECT& r) {
    int32_t x = std::max<int32_t>(r.left, 0);
    int32_t y = std::max<int32_t>(r.top, 0);
    uint32_t w = uint32_t(std::max<int32_t>(r.right - x, 0));
    uint32_t h = uint32_t(std::max<int32_t>(r.bottom - y, 0));
    return {{x, y}, {w, h}};
}

VkSampleCountFlagBits SampleBits(uint32_t samples) { return VkSampleCountFlagBits(std::max(samples, 1u)); }

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    auto named = [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; };
    return std::any_of(list.begin(), list.end(), named);
}

// a piece of a block of device memory, and where the CPU sees it when the block is mapped
struct Allocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint8_t* map = nullptr;
    int block = -1;
};

// device memory in kBlockBytes blocks handed out first fit, buffers and images in blocks of their own kind (their
// granularity); a resource over half a block takes a block of its own
class Memory {
public:
    void Init(VkPhysicalDevice pd, VkDevice dev) {
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
        dev_ = dev;
    }
    bool Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out);
    void Free(Allocation& a);
    void Release();

private:
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        uint32_t type = 0;
        bool linear = false;
        bool own = false;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset to size
    };
    int Type(uint32_t bits, VkMemoryPropertyFlags want) const;
    int NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own);
    static bool Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at);

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
    std::mutex lock_;
};

int Memory::Type(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < props_.memoryTypeCount; i++) {
        if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
    }
    return -1;
}

// an empty slot is used again
int Memory::NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    Block b;
    if (vkAllocateMemory(dev_, &ai, nullptr, &b.memory) != VK_SUCCESS) return -1;
    if (props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* p = nullptr;
        vkMapMemory(dev_, b.memory, 0, VK_WHOLE_SIZE, 0, &p);
        b.map = static_cast<uint8_t*>(p);
    }
    b.type = type;
    b.linear = linear;
    b.own = own;
    if (!own) b.free[0] = size;
    auto empty = std::find_if(blocks_.begin(), blocks_.end(), [](const Block& o) { return !o.memory; });
    if (empty != blocks_.end()) {
        *empty = std::move(b);
        return int(empty - blocks_.begin());
    }
    blocks_.push_back(std::move(b));
    return int(blocks_.size() - 1);
}

// first fit of r in b's free ranges, the rest of the range kept free
bool Memory::Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        VkDeviceSize first = it->first;
        VkDeviceSize end = first + it->second;
        VkDeviceSize start = (first + r.alignment - 1) & ~(r.alignment - 1);
        if (start + r.size > end) continue;
        b.free.erase(it);
        if (start > first) b.free[first] = start - first;
        if (start + r.size < end) b.free[start + r.size] = end - start - r.size;
        at = start;
        return true;
    }
    return false;
}

bool Memory::Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out) {
    std::lock_guard lock(lock_);
    int type = Type(r.memoryTypeBits, want);
    if (type < 0) return false;
    bool own = r.size > kBlockBytes / 2;
    VkDeviceSize at = 0;
    int index = -1;
    for (size_t i = 0; !own && i < blocks_.size(); i++) {
        Block& b = blocks_[i];
        bool fits = b.memory && !b.own && b.type == uint32_t(type) && b.linear == linear;
        if (fits && Carve(b, r, at)) {
            index = int(i);
            break;
        }
    }
    if (index < 0) {
        index = NewBlock(uint32_t(type), own ? r.size : kBlockBytes, linear, own);
        if (index < 0) return false;
        if (!own && !Carve(blocks_[size_t(index)], r, at)) return false;
    }
    Block& b = blocks_[size_t(index)];
    out = {b.memory, at, r.size, b.map ? b.map + at : nullptr, index};
    return true;
}

// the range goes back, joined to its free neighbours; a block of its own goes whole
void Memory::Free(Allocation& a) {
    if (a.block < 0) return;
    std::lock_guard lock(lock_);
    Block& b = blocks_[size_t(a.block)];
    if (b.own) {
        vkFreeMemory(dev_, b.memory, nullptr);
        b = Block{};
        a = {};
        return;
    }
    VkDeviceSize start = a.offset;
    VkDeviceSize size = a.size;
    auto next = b.free.lower_bound(start);
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start) {
            start = prev->first;
            size += prev->second;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && start + size == next->first) {
        size += next->second;
        b.free.erase(next);
    }
    b.free[start] = size;
    a = {};
}

void Memory::Release() {
    std::lock_guard lock(lock_);
    for (Block& b : blocks_) {
        if (b.memory) vkFreeMemory(dev_, b.memory, nullptr);
    }
    blocks_.clear();
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    Allocation mem;
    VkDeviceSize size = 0;
};

// what CreateImage makes: 3D with depth over 1, layers faces or slices, a cube with six
struct ImageDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t w = 1;
    uint32_t h = 1;
    VkImageUsageFlags usage = kTextureUsage;
    uint32_t depth = 1;
    uint32_t levels = 1;
    uint32_t layers = 1;
    bool cube = false;
    uint32_t samples = 1;
    bool mutable_format = false;  // views of its sRGB or UNORM pair
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // what shaders read: the colour, or a depth image's depth, every layer
    VkImageView attach = VK_NULL_HANDLE;  // layer 0 as an attachment, a depth image's depth and stencil
    std::vector<VkImageView> layers;      // each layer of an image with several as an attachment
    Allocation mem;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t depth = 1;
    uint32_t levels = 1;
    uint32_t layer_count = 1;
    uint32_t samples = 1;
    // views of other swizzles or kinds, made as fetches ask
    std::unordered_map<uint64_t, VkImageView> swizzled;
};

// what a frame lets go of once the GPU is past it
struct Garbage {
    std::vector<Image> images;
    std::vector<Buffer> buffers;
    std::vector<VkImageView> views;
};

// a piece of a frame's chunks of host memory
struct Alloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    uint8_t* cpu = nullptr;
};

// where the title's Direct3D put a render target in EDRAM
struct Edram {
    uint32_t base = 0;    // EDRAM tile
    uint32_t format = 0;  // RB_COLOR_INFO or RB_DEPTH_INFO format
    uint32_t samples = 1;
    uint32_t pitch = 0;  // title pixels
};

// a console render target as this renderer holds it
struct Target {
    Image img;
    VkFormat read = VK_FORMAT_UNDEFINED;  // the view shaders read a colour target through
    VkImageView read_view = VK_NULL_HANDLE;
    bool depth = false;
    Edram surface;
    uint32_t samples = 1;  // host samples: the title's, or the MSAA setting's on a multisampled target
    uint32_t width = 0;    // title pixels
    uint32_t height = 0;
    uint32_t w = 0;  // host pixels
    uint32_t h = 0;
    float scale = 1;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;  // a colour target's attachment format
};

// what a texture fetch constant points at, uploaded once per change of its guest bytes
struct Texture {
    Image img;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    bool cube = false;
    bool volume = false;
    uint64_t hash = 0;
    uint64_t checked = ~0ull;  // present it was last hashed in
    // the guest bytes it covers, hashed ahead for the present in hashed_for
    xenos::TextureFetch guest;
    std::vector<xenos::Level> guest_levels;
    uint64_t next_hash = 0;
    uint64_t hashed_for = ~0ull;
    std::atomic<uint32_t> next_state = 0;  // HashState of next_hash
    // checks the bytes held; once watched, the write counts of its pages then and the write count it last saw
    uint32_t stable = 0;
    bool watched = false;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    // the key the texture pack and the dumps know the bytes by, the texturedumper::Generation it was taken at, and
    // the pack image drawn in place of the guest's
    uint64_t pack_key = 0;
    uint32_t pack_gen = 0;
    Texture* swap = nullptr;
};

// who hashes a texture ahead: a pool thread or, when it is wanted first, the render thread
enum HashState : uint32_t { kHashWaiting, kHashTaken, kHashDone };

// a resolve's copy, read in place of the guest texture at its address
struct Resolved {
    Image img;  // 2D, or a cube of its six faces
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;  // title texels
    uint32_t height = 0;
    float scale = 1;  // host texels per title texel
    uint32_t faces = 1;
    bool cube = false;
    bool depth = false;
    int32_t copied = -1;  // the guest format a D3DX copy wrote, which block compressed fetches may read
};

// resolved texture slots bound on a stage and the texel shift from scaling them
struct ResolveShift {
    uint32_t slots = 0;
    uint32_t point = 0;
    float shift = 0;
};

constexpr uint32_t kReadSlots = 4;  // copies of one texture on their way back: frames in flight plus one

// a texture the title's CPU reads: each resolve to it copied back and written to guest memory once the GPU finished
// it, as the console's resolve lands in RAM
struct CpuRead {
    uint32_t fetch[6] = {};  // from its lock, host order
    Buffer staging[kReadSlots];
    uint64_t value[kReadSlots] = {};  // the submit that copies it, 0 for none
    float scale[kReadSlots] = {};     // host texels per title texel in the copy
    uint32_t row[kReadSlots] = {};    // bytes per row
    uint32_t next = 0;
};

// a translation of the title's microcode for one set of options
struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> spirv;
    std::atomic<bool> building{false};  // compiling on a build thread; spirv is read once it is done
    VkShaderModule module = VK_NULL_HANDLE;  // made on the render thread
};

// the variants this renderer built for a shader
struct SpirvShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

SpirvShader& Host(const Shader* s) { return static_cast<SpirvShader&>(*s->host[size_t(ShaderTarget::Spirv)]); }

// on a build thread when async
void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.spirv, ShaderTarget::Spirv)) v.spirv.clear();
    v.building.store(false, std::memory_order_release);
}

// the fixed function state a draw takes beyond its shaders
struct StateKey {
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;
    uint32_t stencil = 0;  // read and write masks
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
    uint32_t depth_float24 = 0;
};

// what a draw's pipeline is made of past the dynamic state: its shaders, blend, targets and topology class
struct PipelineKey {
    const Variant* vs = nullptr;
    const Variant* ps = nullptr;
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t alpha_to_coverage = 0;
    VkFormat colors[kColorSlots] = {};
    VkFormat depth = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    uint32_t topology = 0;  // VkPrimitiveTopology of the class
    uint32_t wireframe = 0;
};

// a frame's chunks of host memory of one kind, handed out in order and used again once the frame is done
struct ChunkRing {
    VkDeviceSize size = 0;
    std::vector<Buffer> chunks;
    size_t at = 0;  // the chunk in use
    VkDeviceSize used = 0;
};

// Fenced draws read guest memory the title leaves alone until a fence past them passes, so what a fenced draw
// uploaded is used again by later ones until a fence passes or the data moves to another chunk (an epoch)
constexpr size_t kKeptUploads = 16384;  // a power of two

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint32_t offset = 0;  // in the data chunk
    uint64_t data_epoch = 0;
    bool watched = false;
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint32_t rewrites = 0;
};

struct KeptIndices {
    const uint8_t* data = nullptr;
    uint32_t count = 0;
    uint32_t format = 0;  // index32, then the endian from bit 1
    uint64_t epoch = 0;
    uint32_t offset = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    uint64_t data_epoch = 0;
    bool watched = false;
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint32_t rewrites = 0;
};

size_t KeptSlot(const void* data, uint64_t a, uint64_t b) {
    uint64_t h = (uint64_t(reinterpret_cast<uintptr_t>(data)) + a * 31 + b) * 0x9E3779B97F4A7C15ull;
    return size_t(h >> 50) & (kKeptUploads - 1);
}

// the passes: a strip of four over the viewport, p in b0, t0 and s0. resolve copies a target's rect, by sample when
// multisampled, a depth reversed back; blit samples with taps per axis, gamma encoding when asked
const char* kPassHlsl = R"(
cbuffer P : register(b0) { float4 rect; float4 opts; uint4 swz; float4 colour; };
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = rect.xy + t * rect.zw;
    return o;
}
float4 Swizzle(float4 v) {
    float c[6] = {v.x, v.y, v.z, v.w, 0, 1};
    uint m = swz.x;
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
#if MS
Texture2DMS<float4> img : register(t0);
#else
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
#endif
float4 resolve(O i) : SV_Target {
    int2 at = int2(i.uv);
#if MS
    float4 c = 0;
    if (opts.y != 0) {
        c = img.Load(at, 0);
    } else {
        for (uint s = 0; s < uint(opts.x); s++) c += img.Load(at, s);
        c /= opts.x;
    }
#elif FILTER
    float2 size;
    img.GetDimensions(size.x, size.y);
    float4 c = img.SampleLevel(ls, i.uv / size, 0);
#else
    float4 c = img.Load(int3(at, 0));
#endif
    // depth is held reversed
    c = opts.y != 0 ? 1 - c.xxxx : c;
    c.rgb *= opts.z != 0 ? opts.z : 1;
    c *= opts.w != 0 ? opts.w : 1;
    return Swizzle(c);
}
#if !MS
float4 blit(O i) : SV_Target {
    int n = max(int(opts.z), 1);
    float2 px = fwidth(i.uv);
    float4 c = 0;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    float3 l = saturate(c.rgb);
    if (opts.x > 0) c.rgb = lerp(1.055 * pow(l, 1 / 2.4) - 0.055, l * 12.92, step(l, 0.0031308));
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
#endif
)";

// b0 of kPassHlsl
struct PassConstants {
    float rect[4] = {};
    float opts[4] = {};
    uint32_t swizzle[4] = {kIdentitySwizzle};
    float colour[4] = {};
};

const char* kHdrPresentHlsl = R"(
cbuffer P : register(b0) { float4 game_rect; float4 uv_scale; float4 opts; uint4 swz; };
Texture2D<float4> game_tex : register(t0);
Texture2D<float4> ui_tex : register(t1);
SamplerState ls : register(s0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = t;
    return o;
}
float4 SwizzleHdr(float4 v) {
    float c[6] = {v.x, v.y, v.z, v.w, 0.0, 1.0};
    uint m = swz.x;
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
float4 hdr_present(O i) : SV_Target {
    static const float3x3 kRec709ToRec2020 = float3x3(
        0.6274039, 0.3292830, 0.0433131,
        0.0690973, 0.9195404, 0.0113623,
        0.0163914, 0.0880133, 0.8955953
    );
    float paper = max(opts.x, 80.0);
    float peak = max(opts.y, paper);
    float max_rel = max(peak / paper, 1.0);
    float2 guv = (i.uv - game_rect.xy) / game_rect.zw;
    float3 lin2020 = 0;
    if (guv.x >= 0.0 && guv.x <= 1.0 && guv.y >= 0.0 && guv.y <= 1.0) {
        float3 g = max(SwizzleHdr(game_tex.SampleLevel(ls, guv * uv_scale.xy, 0)).rgb, 0.0);
        float3 lin709 = pow(g, 2.2);
        float mx = max(lin709.r, max(lin709.g, lin709.b));
        float knee = max_rel * 0.8;
        if (mx > knee && max_rel > knee) {
            float headroom = max_rel - knee;
            float comp = knee + headroom * (1.0 - exp(-(mx - knee) / headroom));
            lin709 *= comp / mx;
        }
        lin2020 = max(mul(kRec709ToRec2020, lin709), 0.0);
    }
    if (opts.z > 0.5) {
        float4 ui = ui_tex.SampleLevel(ls, i.uv, 0);
        if (ui.a > 1e-4) {
            float3 ui_straight = saturate(ui.rgb / ui.a);
            float3 ui_lin2020 = max(mul(kRec709ToRec2020, pow(ui_straight, 2.2)), 0.0);
            lin2020 = lerp(lin2020, ui_lin2020, saturate(ui.a));
        }
    }
    float3 n = clamp(lin2020 * (paper / 10000.0), 0.0, 1.0);
    static const float m1 = 0.1593017578125;
    static const float m2 = 78.84375;
    static const float c1 = 0.8359375;
    static const float c2 = 18.8515625;
    static const float c3 = 18.6875;
    float3 nm1 = pow(n, m1);
    float3 pq = pow(max((c1 + c2 * nm1) / (1.0 + c3 * nm1), 0.0), m2);
    return float4(pq, 1.0);
}
)";

enum class Pass : uint32_t { Resolve, ResolveMs, ResolveFilter, Blit, Count };

bool PerfActive() { return diag::Perf() || g_perf_overlay.load(std::memory_order_relaxed); }

struct ScopedTimer {
    uint64_t& dst;
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit ScopedTimer(uint64_t& d, bool active = PerfActive())
        : dst(d),
          on(active),
          t0(active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~ScopedTimer() {
        if (on) {
            dst += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        }
    }
};

// XEX_PERF or live overlay: what one second of frames cost, logged once a second
struct Perf {
    uint32_t frames = 0;
    uint32_t draws = 0;
    uint32_t batch_draws = 0;
    uint32_t clears = 0;
    uint32_t resolves = 0;
    uint32_t queries = 0;
    uint32_t fences = 0;
    uint32_t chunks = 0;
    uint32_t tex_uploads = 0;
    uint64_t tex_bytes = 0;
    uint64_t upload_bytes = 0;
    uint64_t vtx_bytes = 0;
    uint64_t idx_bytes = 0;
    uint32_t vtx_hits = 0;
    uint32_t vtx_misses = 0;
    uint32_t idx_hits = 0;
    uint32_t idx_misses = 0;
    uint64_t gpu_wait_ns = 0;
    uint64_t present_ns = 0;
    uint64_t flip_ns = 0;
    uint64_t draw_ns = 0;
    uint64_t idx_ns = 0;
    uint64_t vtx_ns = 0;
    uint64_t tex_ns = 0;
    uint64_t const_ns = 0;
    uint64_t prepare_ns = 0;
    uint64_t resolve_ns = 0;
    uint64_t post_present_ns = 0;
    uint32_t shaders = 0;
    uint32_t pipelines = 0;
    uint32_t sets = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
Perf g_perf;

void LogPerf(std::string* logged = nullptr) {
    Perf& p = g_perf;
    p.frames++;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.start).count();
    if (secs < 1) return;
    double n = p.frames;
    constexpr double kMb = 1048576.0;
    constexpr double kMs = 1e6;
    uint64_t title_wait_ns = g_perf_title_wait_ns.exchange(0, std::memory_order_relaxed);
    uint64_t title_d3d_ns = g_perf_title_d3d_ns.exchange(0, std::memory_order_relaxed);
    uint64_t render_idle_ns = g_perf_render_idle_ns.exchange(0, std::memory_order_relaxed);
    uint64_t apply_ns = g_perf_apply_ns.exchange(0, std::memory_order_relaxed);
    uint64_t max_draw_run_sum = g_perf_max_draw_run_sum.exchange(0, std::memory_order_relaxed);

    PerfStats s;
    s.fps = n / secs;
    s.frame_ms = secs * 1000.0 / n;
    s.title_wait_ms = title_wait_ns / kMs / n;
    s.title_d3d_ms = title_d3d_ns / kMs / n;
    s.render_idle_ms = render_idle_ns / kMs / n;
    s.gpu_wait_ms = p.gpu_wait_ns / kMs / n;
    s.present_ms = p.present_ns / kMs / n;
    s.flip_ms = p.flip_ns / kMs / n;
    s.draw_ms = p.draw_ns / kMs / n;
    s.idx_ms = p.idx_ns / kMs / n;
    s.vtx_ms = p.vtx_ns / kMs / n;
    s.tex_ms = p.tex_ns / kMs / n;
    s.const_ms = p.const_ns / kMs / n;
    s.prepare_ms = p.prepare_ns / kMs / n;
    s.resolve_ms = p.resolve_ns / kMs / n;
    s.post_present_ms = p.post_present_ns / kMs / n;
    s.apply_ms = apply_ns / kMs / n;
    s.draws = p.draws / n;
    s.batch_draws = p.batch_draws / n;
    s.queries = p.queries / n;
    s.max_draw_run = max_draw_run_sum / n;
    s.fences = p.fences / n;
    s.chunks = p.chunks / n;
    s.upload_mb = p.upload_bytes / kMb / n;
    s.vtx_mb = p.vtx_bytes / kMb / n;
    s.idx_mb = p.idx_bytes / kMb / n;
    s.vtx_hits = p.vtx_hits / n;
    s.vtx_misses = p.vtx_misses / n;
    s.idx_hits = p.idx_hits / n;
    s.idx_misses = p.idx_misses / n;
    s.tex_uploads = p.tex_uploads / n;
    s.tex_mb = p.tex_bytes / kMb / n;
    PublishPerfStats(s);

    LOGR("perf: %.1f fps (%.2f ms) | title_wait %.2f ms, title_d3d %.2f ms, render_idle %.2f ms, gpu_wait %.2f ms, "
         "present %.2f ms (flip %.2f) | draw %.2f ms (prep %.2f, idx %.2f, vtx %.2f, tex %.2f, const %.2f) | "
         "apply %.2f, res %.2f, post %.2f",
         s.fps, s.frame_ms, s.title_wait_ms, s.title_d3d_ms, s.render_idle_ms, s.gpu_wait_ms, s.present_ms, s.flip_ms,
         s.draw_ms, s.prepare_ms, s.idx_ms, s.vtx_ms, s.tex_ms, s.const_ms, s.apply_ms, s.resolve_ms,
         s.post_present_ms);
    LOGR("perf: %.0f draws (batch %.0f, max_run %.0f), %.1f res, %.1f clr, %.1f fences, %.1f chunks, %.0f sets | "
         "upload %.1f MB (vtx %.1f MB %.0f/%.0f, idx %.1f MB %.0f/%.0f, tex %.1f MB) | %u sh, %u pso",
         s.draws, s.batch_draws, s.max_draw_run, p.resolves / n, p.clears / n, s.fences, s.chunks, p.sets / n,
         s.upload_mb, s.vtx_mb, s.vtx_hits, s.vtx_hits + s.vtx_misses, s.idx_mb, s.idx_hits,
         s.idx_hits + s.idx_misses, s.tex_mb, p.shaders, p.pipelines);
    p = Perf{};
    if (logged) *logged = "1";
}

// the device and its timeline as anti latency's thread waits on them: the renderer may go meanwhile
struct Timeline {
    std::shared_mutex lock;
    VkDevice device = VK_NULL_HANDLE;  // null once the renderer went
    VkSemaphore semaphore = VK_NULL_HANDLE;
};

class TimelineFence final : public latency::FrameFence {
public:
    explicit TimelineFence(std::shared_ptr<Timeline> t) : t_(std::move(t)) {}
    // in short waits, so a renderer going waits at most one of them
    void Wait(uint64_t value) override {
        constexpr uint64_t kSlice = 2'000'000;  // nanoseconds
        for (;;) {
            std::shared_lock lock(t_->lock);
            if (!t_->device) return;
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &t_->semaphore;
            wi.pValues = &value;
            if (vkWaitSemaphores(t_->device, &wi, kSlice) != VK_TIMEOUT) return;
        }
    }

private:
    std::shared_ptr<Timeline> t_;
};

// the stages and accesses an image's layout stands for, on either side of a barrier
struct Use {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

Use UseOf(VkImageLayout l, bool depth) {
    switch (l) {
        case kAttachment:
            if (depth) {
                return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            }
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case kReadOnly: return {kShaderStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case kCopySource: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case kCopyDest: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        // undefined and present: a swap chain image's acquire semaphore is waited at colour output
        default: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE};
    }
}

void TakeHash(Texture& tex);

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
    size_t DrawBatchLanes(size_t count) const override;
    void DrawBatchRun(size_t count, size_t lanes, const std::function<const State*(size_t)>& prepare_state,
                      const std::function<void(size_t, size_t, size_t)>& record_lane) override;
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override;
    void Resolve(const State& s, const ResolveArgs& r) override;
    void Copy(const CopyArgs& c) override;
    void Present(const uint32_t front[6]) override;
    void BeginQuery(uint32_t query) override;
    void EndQuery(uint32_t query) override;
    bool QueryResult(uint32_t query, uint32_t& samples) override;
    bool Lost() override { return lost_.load(std::memory_order_relaxed); }

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> buffers;  // upload and draw pairs, one pair a submit
        size_t used = 0;
        VkCommandBuffer upload = VK_NULL_HANDLE;  // texture uploads, run before cmd
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t value = 0;  // the timeline value its last submit signals
        VkSemaphore acquired = VK_NULL_HANDLE;
        ChunkRing data;
        ChunkRing consts;
        ChunkRing stage;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;
        Garbage garbage;
    };

    // Init, in order
    bool CreateInstance();
    bool PickDevice();
    bool CreateDevice();
    bool CreateLayouts();
    bool CreateFrames();
    bool CreateSwapChain();
    void CreateDummies();
    void CreateSamplers();
    bool InitUi();
    static PFN_vkVoidFunction UiFunction(const char* name, void* self);
    void LoadPipelineCache();
    void SavePipelineCache(bool wait);

    // resources
    bool CreateImage(const ImageDesc& d, Image& out);
    void DestroyImage(Image& i);
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Buffer& out);
    void DestroyBuffer(Buffer& b);
    void Retire(Image& i);
    void Retire(Buffer& b);
    void DestroyGarbage(Garbage& g);
    Alloc Take(ChunkRing& ring, VkDeviceSize size, VkDeviceSize align, VkDeviceSize reach = 0);
    Alloc TakeData(VkDeviceSize size, VkDeviceSize align);
    void ReserveData(VkDeviceSize size);
    VkImageView View(Image& img, VkImageViewType type, uint32_t swizzle, VkFormat format = VK_FORMAT_UNDEFINED);

    // recording
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cmd() { return OnRenderThread() ? CurrentFrame().cmd : L().frames[frame_ % kFrames].cmd; }
    VkCommandBuffer UploadCmd() { return CurrentFrame().upload; }
    ChunkRing& DataRing() { return OnRenderThread() ? CurrentFrame().data : L().frames[frame_ % kFrames].data; }
    ChunkRing& ConstsRing() { return OnRenderThread() ? CurrentFrame().consts : L().frames[frame_ % kFrames].consts; }
    void Begin();
    struct Presenting {
        VkSemaphore acquired;
        VkSemaphore rendered;
    };
    void Submit(bool wait, const Presenting* p = nullptr);
    void RecycleFrame(Frame& f);
    uint64_t Completed();
    void WaitValue(uint64_t v);
    void Transition(Image& img, VkImageLayout to);
    void UploadTransition(Image& img, VkImageLayout to);
    void BeginRendering(Image* const colors[kColorSlots], const VkImageView views[kColorSlots], Image* depth);
    void BeginRendering(Image& color, VkImageView view);
    void EndRendering();
    void HostBarrier();
    void SetViewport(float x, float y, float w, float h);
    VkDescriptorSet NewSet(VkDescriptorSetLayout layout);

    // targets
    Target* EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height);
    // scale, less where w x h title pixels would pass the largest image edge
    float EdgeScale(float scale, uint32_t w, uint32_t h) const {
        return std::min(scale, float(max_size_) / float(std::max(w, h)));
    }
    bool MakeTargetImage(Target& t, DXGI_FORMAT override_fmt = DXGI_FORMAT_UNKNOWN);
    VkImageView TargetView(Target& t);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height);
    Target* DepthTarget(const State& s, uint32_t height);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const RECT* rect);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    // shaders and pipelines
    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    VkShaderModule Module(Variant& v);
    VkShaderModule Module(const std::vector<uint8_t>& spirv);
    bool Async() const { return app::Get().async_shaders && !cap_; }
    VkPipeline EnsurePipeline(const PipelineKey& k);
    VkPipeline MakePipeline(const PipelineKey& k);
    VkPipeline EnsurePass(Pass p, VkFormat format, uint32_t samples = 1);

    // textures
    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b);
    VkImageView TextureView(const TextureBinding& b, const uint32_t fetch[6], float* shift = nullptr);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    bool MakeTexture(Texture& tex, const xenos::TextureFetch& t);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void UploadLevel(Image& img, uint32_t layer, uint32_t level, const uint8_t* px, uint32_t pitch, size_t bytes,
                     uint32_t slices);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    VkSampler Sampler(const TextureBinding& b, const uint32_t fetch[6], bool* point = nullptr);
    void TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]);
    VkDescriptorSet BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);

    // draws
    struct Bound {
        uint32_t w = 0;  // title pixels
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;  // the first colour target
        Target* ds = nullptr;
        VkFormat colors[kColorSlots] = {};
        uint32_t samples = 1;
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, Bound& b);
    void FillKeyStates(const State& s, float scale, StateKey& k) const;
    bool UploadIndices(const DrawArgs& a, VkPrimitiveTopology& topo, uint32_t& count, uint32_t& min, uint32_t& max);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max);
    void UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, const DrawConstants& c);
    void BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]);
    void BindBuffer(uint32_t slot, const void* data, uint32_t size);
    VkDescriptorSet DrawSet();
    void SetDynamicState(const State& s, const StateKey& k, const Bound& b, VkPrimitiveTopology topo);
    void Unbind();

    // resolves, copies and present
    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                             uint32_t faces = 1, bool cube = false);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    void DropResolvedImage(Resolved& r);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    void LandCpuReads();
    void RunPass(Pass p, Image& dst, VkImageView dst_view, VkFormat dst_format, VkImageView src,
                 const PassConstants& c, const VkViewport& vp, const RECT& scissor, uint32_t samples = 1);
    bool ResizeSwap();
    bool Acquire(uint32_t& index);
    bool QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits);
    void UpdateHdrMetadata(bool force);
    bool EnsureUiTarget();
    bool EnsureHdrPass();
    bool EnsureFsrTargets(uint32_t w, uint32_t h, VkFormat fmt, bool need_second);
    bool EnsureFsrPass(VkFormat inter_fmt, VkFormat out_fmt, bool hdr);
    bool RunFsr1(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w, uint32_t h,
                 uint32_t out_w, uint32_t out_h, bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y, Image& rcas_dst,
                 VkImageView rcas_view, uint32_t rcas_sc_w, uint32_t rcas_sc_h);
    bool EnsurePostPass(VkFormat out_fmt, bool msaa_ds);
    void RunPreHudPostProcess(Target* rt);
    void BlitToSwap(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w, uint32_t h,
                    uint32_t index);
    void BlitToSwapHdr(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w, uint32_t h,
                       bool has_ui, uint32_t index);
    void ClearSwapImage(Image& bb);
    void RenderUi(uint32_t index);
    void ShowFrame(const xenos::TextureFetch& t);
    void ApplySettings();
    VkPresentModeKHR PresentMode(bool vsync) const;
    void DestroySwapImages();

    class ExtContext final : public Context {
    public:
        explicit ExtContext(VulkanBackend& b) : b_(b) {}
        ID3D12Device* Device() override { return nullptr; }
        ID3D12GraphicsCommandList* List() override { return nullptr; }
        void Transition(ID3D12Resource*, D3D12_RESOURCE_STATES&, D3D12_RESOURCE_STATES) override {}
        void Release(Microsoft::WRL::ComPtr<ID3D12Resource>) override {}
        D3D12_CPU_DESCRIPTOR_HANDLE View(const gpu::Target&) override { return {}; }
        void Unbind() override { b_.Unbind(); }
        ID3D12Resource* Feedback(gpu::Target&) override { return nullptr; }
        void Blit(ID3D12Resource*, DXGI_FORMAT, const float[4], bool, bool, uint32_t, float, DXGI_FORMAT) override {}
        void Pass(const char*, const char*, DXGI_FORMAT, D3D12_CPU_DESCRIPTOR_HANDLE, uint32_t, uint32_t,
                  ID3D12Resource* const[3], const DXGI_FORMAT[3], const float[8], float) override {}
        void Capture(gpu::Target&, const char*, float) override {}
        float Scale() const override { return b_.scale_; }
        void GuestSize(uint32_t& w, uint32_t& h) const override {
            w = b_.guest_w_;
            h = b_.guest_h_;
        }
        uint64_t Presents() const override { return b_.presents_; }

    private:
        VulkanBackend& b_;
    };

    // queries: each draw while the title counts gets a query of its own, summed into the title's open ones
    uint32_t BeginCountedDraw();
    void EndCountedDraw(uint32_t q);

    // F3 capture under XEX_CAPTURE_DIR, else captures beside the exe: the next frame's draws listed, each target
    // saved as the frame leaves it
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    bool CapStep(Target* rt);
    void CapSave(Image& src, VkImageView view, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                 const std::string& name);
    void CapSave(Target& t, const std::string& name);
    void CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v);
    FILE* cap_ = nullptr;
    std::unordered_set<const Variant*> cap_shaders_;  // variants whose HLSL this capture wrote
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    Target* cap_rt_ = nullptr;

    Extension* ext_ = nullptr;
    ExtContext ext_ctx_{*this};
    bool hdr_display_ = false;
    float hdr_display_max_nits_ = 0.0f;
    bool hdr_active_ = false;
    bool hdr_setting_ = false;
    bool hdr_surface_ = false;
    uint64_t hdr_check_ms_ = 0;
    uint32_t hdr_meta_peak_ = 0;
    uint32_t hdr_meta_paper_ = 0;
    Image ui_rt_;
    VkPipeline hdr_pipeline_ = VK_NULL_HANDLE;
    VkShaderModule hdr_vs_ = VK_NULL_HANDLE;
    VkShaderModule hdr_ps_ = VK_NULL_HANDLE;
    Image fsr_rt_[2];
    VkPipeline fsr_easu_pipeline_[2] = {};
    VkPipeline fsr_rcas_pipeline_[2] = {};
    VkFormat fsr_rcas_sdr_fmt_ = VK_FORMAT_UNDEFINED;
    VkShaderModule fsr_vs_ = VK_NULL_HANDLE;
    VkShaderModule fsr_easu_ps_ = VK_NULL_HANDLE;
    VkShaderModule fsr_rcas_ps_ = VK_NULL_HANDLE;
    std::atomic<Target*> last_scene_ds_{nullptr};
    std::atomic<Resolved*> last_resolved_depth_{nullptr};
    std::mutex post_lock_;
    Image post_rt_;
    VkPipeline post_pipeline_[2] = {};
    VkFormat post_pipeline_fmt_[2] = {VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkShaderModule post_vs_ = VK_NULL_HANDLE;
    VkShaderModule post_ps_[2] = {};
    float cam_vel_x_ = 0.0f, cam_vel_y_ = 0.0f;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    uint32_t family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    bool device_ready_ = false;  // every device function loaded
    VkQueue queue_ = VK_NULL_HANDLE;
    Memory memory_;
    // optional features the device has
    bool aniso_ = false;
    bool wireframe_ = false;
    bool mirror_once_ = false;
    bool custom_border_ = false;
    bool precise_ = false;  // occlusion queries count samples, not just whether any passed
    bool robust_ = false;   // reads past a buffer's end read zero, as Direct3D's do
    VkDeviceSize ubo_align_ = 256;
    VkDeviceSize ssbo_align_ = 16;
    uint32_t max_size_ = 16384;

    VkDescriptorSetLayout draw_layouts_[3] = {};  // the draw's constants, the vertex stage's, the pixel stage's
    VkPipelineLayout draw_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pass_set_ = VK_NULL_HANDLE;  // pushed
    VkPipelineLayout pass_layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;

    Frame frames_[kFrames];
    Buffer persistent_data_[2];      // cross-frame vertex/index ring buffers (double-buffered for stall-free wrap)
    VkDeviceSize data_used_ = 0;
    uint32_t data_cur_ = 0;
    uint64_t data_epoch_ = 1;
    uint64_t data_frame_[2] = {~0ull, ~0ull};
    uint64_t data_done_[2] = {};
    uint64_t frame_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::shared_ptr<Timeline> timeline_owner_;
    std::shared_ptr<latency::FrameFence> latency_fence_;
    uint64_t value_ = 0;  // the last value a submit signals
    std::atomic<bool> lost_{false};
    bool started_ = false;  // Init went through

    // the open render pass instance (per lane in L())
    struct Binds {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkViewport viewport{};
        VkRect2D scissor{};
        float blend_factor[4] = {};
        uint32_t stencil[3] = {};  // reference, compare and write masks
        uint32_t depth[4] = {};    // test, write, compare, stencil test
        uint32_t stencil_ops[2][4] = {};
        uint32_t raster[2] = {};  // cull mode, front face
        float bias[3] = {};       // enable, constant, slope
        uint32_t topology[2] = {};  // topology, restart
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VkDeviceSize index_offset = ~0ull;
        VkDescriptorSet sets[3] = {};
        uint32_t offsets[kDrawBuffers] = {};
        bool valid = false;
    };
    struct LastVariant {
        Shader* shader = nullptr;
        ShaderOptions opt;
        Variant* variant = nullptr;
    };
    struct StageSet {
        VkImageView views[kPsTextures] = {};
        VkSampler samplers[kPsTextures] = {};
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t frame = ~0ull;
        uint64_t epoch = 0;
        uint32_t used = 0;
    };
    struct FetchStageSet {
        const ShaderInfo* info = nullptr;
        uint32_t aniso = 0;
        uint64_t frame = ~0ull;
        uint64_t epoch = 0;
        uint32_t used = 0;
        uint32_t fetch[kPsTextures][6] = {};
        VkDescriptorSet set = VK_NULL_HANDLE;
        ResolveShift resolves;
    };
    struct Held {
        std::vector<uint8_t> bytes;
        uint32_t offset = 0;
        uint64_t epoch = 0;
    };
    struct FrameLane {
        VkCommandPool pool = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> buffers;
        size_t used = 0;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        ChunkRing data;
        ChunkRing consts;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;
    };
    struct Lane {
        FrameLane frames[kFrames];
        bool rendering = false;
        Image* open[kColorSlots + 1] = {};
        VkImageView open_views[kColorSlots] = {};
        uint32_t open_w = 0;
        uint32_t open_h = 0;
        bool attachments_written = false;
        LastVariant last_variants[2];
        PipelineKey last_key;
        VkPipeline last_pipeline = VK_NULL_HANDLE;
        Binds binds;
        StageSet last_stage_set[2];
        std::unordered_map<uint64_t, StageSet> stage_sets[2];
        FetchStageSet last_fetch_set[2];
        std::unordered_map<uint64_t, FetchStageSet> fetch_sets[2];
        VkDescriptorSet empty_stage_set[2] = {};
        uint64_t empty_stage_frame[2] = {~0ull, ~0ull};
        ResolveShift draw_resolves[2];
        VkDescriptorSet draw_set = VK_NULL_HANDLE;
        VkBuffer draw_set_buffers[2] = {};
        uint8_t const_last[2][kConstBytes] = {};
        uint32_t const_offset[2] = {};
        bool const_valid[2] = {};
        uint64_t const_held[2][2] = {};
        uint64_t const_epoch[2] = {};
        uint64_t const_epoch_now = 1;
        Held held[kDrawBuffers];
        uint32_t offsets[kDrawBuffers] = {};
        std::vector<uint32_t> index_src;
        std::vector<uint32_t> index_out;
        std::vector<VertexFetchConstant> stream_consts;
        std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies;
        std::vector<KeptVertices> kept_vertices = std::vector<KeptVertices>(kKeptUploads);
        std::vector<KeptIndices> kept_indices = std::vector<KeptIndices>(kKeptUploads);
        uint64_t draw_fences = 0;
        uint64_t upload_epoch = 1;
        VkBuffer index_buffer = VK_NULL_HANDLE;
        VkDeviceSize index_offset = 0;
        uint32_t draws = 0;
        uint32_t fences = 0;
        uint32_t chunks = 0;
        uint64_t upload_bytes = 0;
        uint64_t vtx_bytes = 0;
        uint64_t idx_bytes = 0;
        uint32_t vtx_hits = 0;
        uint32_t vtx_misses = 0;
        uint32_t idx_hits = 0;
        uint32_t idx_misses = 0;
        uint32_t sets = 0;
    };
    static thread_local Lane* t_lane_;
    static std::vector<std::unique_ptr<Lane>> MakeLanes() {
        std::vector<std::unique_ptr<Lane>> lanes;
        for (uint32_t i = 0; i < kLanes; i++) lanes.push_back(std::make_unique<Lane>());
        return lanes;
    }
    std::vector<std::unique_ptr<Lane>> lanes_ = MakeLanes();
    std::shared_mutex shared_lock_;
    std::mutex garbage_lock_;
    WorkPool lane_pool_;
    uint64_t stage_epoch_ = 1;
    Lane& L() const { return t_lane_ ? *t_lane_ : *lanes_[0]; }
    bool OnRenderThread() const { return !t_lane_; }

    struct PrepareTargetCache {
        bool valid = false;
        uint32_t surface_info = 0;
        uint32_t color_info[4] = {};
        uint32_t depth_info = 0;
        uint32_t color_mask = 0;
        uint32_t depth_control = 0;
        uint32_t window_scissor = 0;
        uint32_t tiled_w = 0;
        uint32_t tiled_h = 0;
        uint32_t ps_exports = 0;
    } prepare_target_;
    struct PreparedSlot {
        const TextureBinding* binding = nullptr;
        uint32_t fetch[6] = {};
        Image* img = nullptr;
    } prepared_[2][kPsTextures];
    struct PreparedBatchEntry {
        uint64_t epoch = 0;
        uint32_t fetch[6] = {};
        uint8_t dim = 0;
        uint8_t mag = 0;
        uint8_t min = 0;
        uint8_t mip = 0;
        uint8_t aniso = 0;
    } prepared_batch_[512];
    uint64_t prepare_epoch_ = 0;
    void Prepare(const State& s);
    void PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);

    // true where now differs from what the last draw set, which keeps it
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = L().binds.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<Image> swap_images_;
    std::vector<VkSemaphore> rendered_;  // per swap chain image, waited by its present
    VkFormat swap_format_ = kSwapFormat;
    VkColorSpaceKHR swap_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    uint32_t swap_w_ = 0;
    uint32_t swap_h_ = 0;
    bool vsync_ = true;
    bool swap_stale_ = false;  // out of date or suboptimal: made again at the next present
    bool present_failed_ = false;  // logged once
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ready_ = false;

    // a stage without a texture reads zero from one of its kind: 2D, 3D, cube, 2D array
    Image dummy_[4];
    VkSampler linear_ = VK_NULL_HANDLE;
    VkSampler point_ = VK_NULL_HANDLE;

    uint64_t presents_ = 0;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;      // host samples of the title's multisampled targets
    uint32_t msaa_set_ = 0;  // app::Settings::msaa they came from

    std::unordered_map<uint64_t, Target> targets_;
    // a clear of a target's EDRAM range, held until the target is next drawn to, read or cleared
    struct SpanClear {
        uint32_t flags = 0;
        float color[4] = {};
        float z = 0;
        uint8_t stencil = 0;
    };
    std::unordered_map<const Target*, SpanClear> span_clears_;
    std::unordered_map<uint64_t, Texture> textures_;
    std::unordered_map<uint64_t, Texture> pack_textures_;  // by pack key, shared by the textures drawing them
    struct FetchHash {
        size_t operator()(const std::array<uint32_t, 6>& f) const { return size_t(Hash64(f.data(), sizeof(f))); }
    };
    std::unordered_map<std::array<uint32_t, 6>, Texture*, FetchHash> frame_textures_;  // by fetch constant, this frame
    std::vector<Texture*> hash_ahead_;
    std::function<void(size_t)> hash_job_ = [this](size_t i) { TakeHash(*hash_ahead_[i]); };
    WorkPool pool_;  // after what its jobs use, so it stops first
    std::unordered_map<uint64_t, Resolved> resolved_;  // by ResolvedKey
    std::unordered_multimap<uint64_t, Resolved> spare_resolved_;  // earlier formats or sizes of a key
    std::unordered_map<uint32_t, CpuRead> cpu_reads_;  // by address
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
    std::vector<Variant*> moduled_;  // variants holding this device's modules
    uint64_t pipelines_made_ = 0;
    uint64_t pipelines_saved_ = 0;  // pipelines_made_ at the last cache write
    std::chrono::steady_clock::time_point cache_saved_ = std::chrono::steady_clock::now();
    std::unordered_map<uint64_t, VkPipeline> pass_pipelines_;  // null when a pass's shaders failed
    std::unordered_map<uint64_t, VkShaderModule> pass_modules_;
    std::unordered_map<uint64_t, VkSampler> samplers_;

    // occlusion: a query per counted draw from the pool, each title query the draws it was open for
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    // per-pass GPU time: a timestamp where each pass starts, read back once the frame's submit is past
    static constexpr uint32_t kStampStride = 256;
    VkQueryPool ts_pool_ = VK_NULL_HANDLE;
    double ts_ms_ = 0;
    bool ts_on_ = false;
    bool ts_valid_[kFrames] = {};
    GpuSegments gpu_seg_;
    void GpuPassMark(GpuPass p, uint64_t target, uint32_t w, uint32_t h) {
        if (!ts_on_ || !OnRenderThread()) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Mark(slot, p, target, w, h);
        if (i != GpuSegments::kNone) {
            vkCmdWriteTimestamp(CurrentFrame().cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ts_pool_, slot * kStampStride + i);
        }
    }
    void GpuPassEnd() {
        if (!ts_on_) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Close(slot);
        if (i == GpuSegments::kNone) return;
        vkCmdWriteTimestamp(CurrentFrame().cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ts_pool_, slot * kStampStride + i);
        ts_valid_[slot] = true;
    }
    // the slot's frame is past its submit: its passes into the averages
    void GpuFrameCollect() {
        uint32_t slot = uint32_t(frame_ % kFrames);
        if (!ts_valid_[slot] || !ts_pool_) return;
        ts_valid_[slot] = false;
        uint64_t ticks[GpuSegments::kStamps];
        uint32_t n = gpu_seg_.Stamps(slot);
        if (!n) return;
        VkResult r = vkGetQueryPoolResults(device_, ts_pool_, slot * kStampStride, n, sizeof(ticks[0]) * n, ticks,
                                           sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) gpu_seg_.Collect(slot, ticks, ts_ms_);
    }
    // the new frame's slot: reset on the frame's own commands, which Begin just opened
    void GpuFrameBegin() {
        uint32_t slot = uint32_t(frame_ % kFrames);
        ts_on_ = ts_pool_ && PerfActive();
        if (!ts_on_) return;
        vkCmdResetQueryPool(CurrentFrame().cmd, ts_pool_, slot * kStampStride, kStampStride);
        gpu_seg_.BeginFrame(slot);
    }
    std::vector<uint64_t> query_value_ = std::vector<uint64_t>(kQueries);  // the submit that last ran each
    uint32_t query_next_ = 0;
    struct TitleQuery {
        bool open = false;
        std::vector<uint32_t> draws;
        uint64_t value = 0;  // the submit the last draw went in
    };
    std::vector<TitleQuery> title_queries_ = std::vector<TitleQuery>(kQuerySlots);
    std::vector<uint32_t> open_queries_;

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;
};

thread_local VulkanBackend::Lane* VulkanBackend::t_lane_ = nullptr;

// another renderer may take the window next: the GPU finishes, the swap chain and the surface go
VulkanBackend::~VulkanBackend() {
    if (device_ && device_ready_) {
        vkDeviceWaitIdle(device_);
        if (timeline_owner_) {
            std::unique_lock lock(timeline_owner_->lock);
            timeline_owner_->device = VK_NULL_HANDLE;
        }
        if (ui_ready_) {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplVulkan_Shutdown();
        }
        SavePipelineCache(true);
        pool_.Wait();
        lane_pool_.Wait();
        DestroySwapImages();
        if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        for (auto& [key, t] : targets_) DestroyImage(t.img);
        for (auto& [key, t] : textures_) DestroyImage(t.img);
        for (auto& [key, t] : pack_textures_) DestroyImage(t.img);
        for (auto& [key, r] : resolved_) DestroyImage(r.img);
        for (auto& [key, r] : spare_resolved_) DestroyImage(r.img);
        for (auto& [base, read] : cpu_reads_) {
            for (Buffer& b : read.staging) DestroyBuffer(b);
        }
        for (Frame& f : frames_) {
            DestroyGarbage(f.garbage);
            for (ChunkRing* ring : {&f.data, &f.consts, &f.stage}) {
                for (Buffer& b : ring->chunks) DestroyBuffer(b);
            }
            for (VkDescriptorPool p : f.pools) vkDestroyDescriptorPool(device_, p, nullptr);
            vkDestroyCommandPool(device_, f.pool, nullptr);
            vkDestroySemaphore(device_, f.acquired, nullptr);
        }
        for (Buffer& b : persistent_data_) DestroyBuffer(b);
        for (size_t li = 1; li < lanes_.size(); li++) {
            for (FrameLane& fl : lanes_[li]->frames) {
                for (ChunkRing* ring : {&fl.data, &fl.consts}) {
                    for (Buffer& b : ring->chunks) DestroyBuffer(b);
                }
                for (VkDescriptorPool p : fl.pools) vkDestroyDescriptorPool(device_, p, nullptr);
                if (fl.pool) vkDestroyCommandPool(device_, fl.pool, nullptr);
            }
        }
        for (Variant* v : moduled_) {
            vkDestroyShaderModule(device_, v->module, nullptr);
            v->module = VK_NULL_HANDLE;
        }
        for (auto& [key, p] : pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [key, p] : pass_pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [key, m] : pass_modules_) vkDestroyShaderModule(device_, m, nullptr);
        if (hdr_pipeline_) vkDestroyPipeline(device_, hdr_pipeline_, nullptr);
        if (hdr_vs_) vkDestroyShaderModule(device_, hdr_vs_, nullptr);
        if (hdr_ps_) vkDestroyShaderModule(device_, hdr_ps_, nullptr);
        for (int i = 0; i < 2; i++) {
            if (fsr_easu_pipeline_[i]) vkDestroyPipeline(device_, fsr_easu_pipeline_[i], nullptr);
            if (fsr_rcas_pipeline_[i]) vkDestroyPipeline(device_, fsr_rcas_pipeline_[i], nullptr);
            DestroyImage(fsr_rt_[i]);
        }
        if (fsr_vs_) vkDestroyShaderModule(device_, fsr_vs_, nullptr);
        if (fsr_easu_ps_) vkDestroyShaderModule(device_, fsr_easu_ps_, nullptr);
        if (fsr_rcas_ps_) vkDestroyShaderModule(device_, fsr_rcas_ps_, nullptr);
        for (int i = 0; i < 2; i++) {
            if (post_pipeline_[i]) vkDestroyPipeline(device_, post_pipeline_[i], nullptr);
            if (post_ps_[i]) vkDestroyShaderModule(device_, post_ps_[i], nullptr);
        }
        if (post_vs_) vkDestroyShaderModule(device_, post_vs_, nullptr);
        DestroyImage(post_rt_);
        DestroyImage(ui_rt_);
        for (auto& [key, s] : samplers_) vkDestroySampler(device_, s, nullptr);
        vkDestroySampler(device_, linear_, nullptr);
        vkDestroySampler(device_, point_, nullptr);
        for (Image& d : dummy_) DestroyImage(d);
        vkDestroySemaphore(device_, timeline_, nullptr);
        vkDestroyQueryPool(device_, query_pool_, nullptr);
        vkDestroyPipelineCache(device_, cache_, nullptr);
        vkDestroyDescriptorPool(device_, ui_pool_, nullptr);
        vkDestroyPipelineLayout(device_, draw_layout_, nullptr);
        vkDestroyPipelineLayout(device_, pass_layout_, nullptr);
        for (VkDescriptorSetLayout l : draw_layouts_) vkDestroyDescriptorSetLayout(device_, l, nullptr);
        vkDestroyDescriptorSetLayout(device_, pass_set_, nullptr);
        memory_.Release();
    }
    if (device_ && vkDestroyDevice) vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    if (!LoadVulkan()) {
        LOGE("Vulkan: vulkan-1.dll not found");
        return false;
    }
    if (!CreateInstance() || !PickDevice() || !CreateDevice()) return false;
    memory_.Init(physical_, device_);
    if (!CreateLayouts() || !CreateFrames() || !CreateSwapChain()) return false;
    LoadPipelineCache();
    Begin();
    CreateDummies();
    CreateSamplers();
    if (!EnsurePass(Pass::Resolve, VK_FORMAT_R8G8B8A8_UNORM) || !InitUi()) return false;
    scale_ = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    ext_ = g_extension.get();
    if (ext_) {
        ext_->Settings();
        ext_->Reset(ext_ctx_);
    }
    Unbind();
    LOGR("Vulkan: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    return true;
}

bool VulkanBackend::CreateInstance() {
    instance_ = CreateVulkanInstance();
    if (!instance_) {
        LOGE("Vulkan: no Vulkan 1.3 instance");
        return false;
    }
    VkWin32SurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    si.hinstance = GetModuleHandleW(nullptr);
    si.hwnd = static_cast<HWND>(app::Window());
    if (vkCreateWin32SurfaceKHR(instance_, &si, nullptr, &surface_) != VK_SUCCESS) {
        surface_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no surface for the window");
        return false;
    }
    return true;
}

// a graphics queue family that presents to the surface, -1 without one
int PresentingFamily(VkPhysicalDevice pd, VkSurfaceKHR surface) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, families.data());
    for (uint32_t i = 0; i < n; i++) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) return int(i);
    }
    return -1;
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance_, &n, devices.data());
    int best = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        std::string missing;
        int family = PresentingFamily(pd, surface_);
        bool usable = family >= 0 && VulkanUsable(pd, missing);
        LOGR("Vulkan device: %s, Vulkan %u.%u%s%s", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), usable ? "" : ", lacks ", usable ? "" : missing.c_str());
        if (!usable || VulkanDeviceRank(p.deviceType) <= best) continue;
        best = VulkanDeviceRank(p.deviceType);
        physical_ = pd;
        props_ = p;
        family_ = uint32_t(family);
    }
    if (!physical_) {
        LOGE("Vulkan: no device has what the renderer needs");
        return false;
    }
    ubo_align_ = std::max<VkDeviceSize>(props_.limits.minUniformBufferOffsetAlignment, 16);
    ssbo_align_ = std::max<VkDeviceSize>(props_.limits.minStorageBufferOffsetAlignment, 16);
    max_size_ = props_.limits.maxImageDimension2D;
    LOGR("Vulkan adapter: %s, driver %08X", props_.deviceName, props_.driverVersion);
    return true;
}

bool VulkanBackend::CreateDevice() {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, ext.data());
    // the console's YCbCr border blacks are no built in colour: the extension where the device has it
    bool has_border = HasExtension(ext, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features has12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    if (has_border) has12.pNext = &border;
    VkPhysicalDeviceFeatures2 has{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &has12};
    vkGetPhysicalDeviceFeatures2(physical_, &has);
    custom_border_ = has_border && border.customBorderColors && border.customBorderColorWithoutFormat;
    aniso_ = has.features.samplerAnisotropy;
    wireframe_ = has.features.fillModeNonSolid;
    precise_ = has.features.occlusionQueryPrecise;
    robust_ = has.features.robustBufferAccess;
    mirror_once_ = has12.samplerMirrorClampToEdge;

    std::vector<const char*> names = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (custom_border_) names.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    if (HasExtension(ext, VK_EXT_HDR_METADATA_EXTENSION_NAME)) names.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT want_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    want_border.customBorderColors = want_border.customBorderColorWithoutFormat = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = f13.synchronization2 = VK_TRUE;
    if (custom_border_) f13.pNext = &want_border;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.timelineSemaphore = VK_TRUE;
    f12.samplerMirrorClampToEdge = mirror_once_;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    VkPhysicalDeviceFeatures& f = want.features;
    f.textureCompressionBC = VK_TRUE;
    f.independentBlend = VK_TRUE;
    f.shaderClipDistance = VK_TRUE;
    f.samplerAnisotropy = aniso_;
    f.fillModeNonSolid = wireframe_;
    f.occlusionQueryPrecise = precise_;
    f.robustBufferAccess = robust_;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &want};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = uint32_t(names.size());
    di.ppEnabledExtensionNames = names.data();
    if (vkCreateDevice(physical_, &di, nullptr, &device_) != VK_SUCCESS) {
        device_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no device");
        return false;
    }
    if (const char* missing = LoadDeviceFunctions(device_)) {
        LOGE("Vulkan: the driver lacks %s", missing);
        return false;
    }
    device_ready_ = true;
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    LOGR("Vulkan features: anisotropy %d, wireframe %d, mirror once %d, border colours %d, precise queries %d, "
         "robust buffers %d", aniso_, wireframe_, mirror_once_, custom_border_, precise_, robust_);
    return true;
}

// draws: set 0 the constant buffers by dynamic offset and the vertex bytes, sets 1 and 2 each stage's textures and
// samplers; passes: one pushed set of their constants, views and samplers at the SPIR-V shifts
bool VulkanBackend::CreateLayouts() {
    constexpr VkShaderStageFlags graphics = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    std::vector<VkDescriptorSetLayoutBinding> b;
    for (uint32_t i = 0; i < kDrawBuffers; i++) {
        b.push_back({i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, graphics, nullptr});
    }
    b.push_back({kSpirvVertexBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    auto make = [&](VkDescriptorSetLayout& out) {
        si.bindingCount = uint32_t(b.size());
        si.pBindings = b.data();
        return vkCreateDescriptorSetLayout(device_, &si, nullptr, &out) == VK_SUCCESS;
    };
    if (!make(draw_layouts_[0])) return false;
    for (uint32_t stage = 0; stage < 2; stage++) {
        uint32_t slots = stage == 0 ? kVsTextures : kPsTextures;
        VkShaderStageFlags flag = stage == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
        b.clear();
        for (uint32_t i = 0; i < slots; i++) {
            b.push_back({i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, flag, nullptr});
            b.push_back({kSpirvSamplerBinding + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, flag, nullptr});
        }
        if (!make(draw_layouts_[1 + stage])) return false;
    }
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 3;
    li.pSetLayouts = draw_layouts_;
    if (vkCreatePipelineLayout(device_, &li, nullptr, &draw_layout_) != VK_SUCCESS) return false;
    b.clear();
    for (uint32_t i = 0; i < kPassBuffers; i++) {
        b.push_back({i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, graphics, nullptr});
    }
    for (uint32_t i = 0; i < kPassViews; i++) {
        b.push_back({kSpirvPassTexture + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, graphics, nullptr});
    }
    for (uint32_t i = 0; i < kPassSamplers; i++) {
        b.push_back({kSpirvPassSampler + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, graphics, nullptr});
    }
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    if (!make(pass_set_)) return false;
    li.setLayoutCount = 1;
    li.pSetLayouts = &pass_set_;
    return vkCreatePipelineLayout(device_, &li, nullptr, &pass_layout_) == VK_SUCCESS;
}

bool VulkanBackend::CreateFrames() {
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family_;
        if (vkCreateCommandPool(device_, &pi, nullptr, &f.pool) != VK_SUCCESS) return false;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &si, nullptr, &f.acquired) != VK_SUCCESS) return false;
        f.data.size = kDataChunk;
        f.consts.size = kConstChunk;
        f.stage.size = kStageChunk;
    }
    for (size_t li = 1; li < lanes_.size(); li++) {
        for (FrameLane& fl : lanes_[li]->frames) {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.queueFamilyIndex = family_;
            if (vkCreateCommandPool(device_, &pi, nullptr, &fl.pool) != VK_SUCCESS) return false;
            fl.data.size = kLaneDataChunk;
            fl.consts.size = kLaneConstChunk;
        }
    }
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (vkCreateSemaphore(device_, &si, nullptr, &timeline_) != VK_SUCCESS) return false;
    timeline_owner_ = std::make_shared<Timeline>();
    timeline_owner_->device = device_;
    timeline_owner_->semaphore = timeline_;
    latency_fence_ = std::make_shared<TimelineFence>(timeline_owner_);
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_OCCLUSION;
    qi.queryCount = kQueries;
    if (vkCreateQueryPool(device_, &qi, nullptr, &query_pool_) != VK_SUCCESS) {
        query_pool_ = VK_NULL_HANDLE;
        LOGE("Vulkan: no occlusion queries, the title's stay pending");
    }
    if (props_.limits.timestampPeriod > 0) {
        VkQueryPoolCreateInfo ti2{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        ti2.queryType = VK_QUERY_TYPE_TIMESTAMP;
        ti2.queryCount = kStampStride * kFrames;
        if (vkCreateQueryPool(device_, &ti2, nullptr, &ts_pool_) == VK_SUCCESS) {
            ts_ms_ = double(props_.limits.timestampPeriod) * 1e-6;
        } else {
            ts_pool_ = VK_NULL_HANDLE;
        }
    }
    return true;
}

// the swap chain's present mode: FIFO waits for the vertical blank, else the first that does not
VkPresentModeKHR VulkanBackend::PresentMode(bool vsync) const {
    if (vsync) return VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, modes.data());
    for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
        if (std::find(modes.begin(), modes.end(), m) != modes.end()) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

void VulkanBackend::DestroySwapImages() {
    for (Image& i : swap_images_) {
        if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    }
    swap_images_.clear();
    for (VkSemaphore s : rendered_) vkDestroySemaphore(device_, s, nullptr);
    rendered_.clear();
}

bool VulkanBackend::QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits) {
    hdr_capable = false;
    max_nits = 0.0f;
    ComPtr<IDXGIFactory2> factory;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) && factory) {
        HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY);
        ComPtr<IDXGIOutput> output;
        ComPtr<IDXGIAdapter1> adapter;
        for (UINT ai = 0; factory->EnumAdapters1(ai, &adapter) != DXGI_ERROR_NOT_FOUND; ai++) {
            ComPtr<IDXGIOutput> out;
            for (UINT oi = 0; adapter->EnumOutputs(oi, &out) != DXGI_ERROR_NOT_FOUND; oi++) {
                DXGI_OUTPUT_DESC od{};
                if (SUCCEEDED(out->GetDesc(&od)) && od.Monitor == mon) {
                    output = out;
                    break;
                }
                out.Reset();
            }
            adapter.Reset();
            if (output) break;
        }
        if (output) {
            ComPtr<IDXGIOutput6> out6;
            if (SUCCEEDED(output.As(&out6))) {
                DXGI_OUTPUT_DESC1 d1{};
                if (SUCCEEDED(out6->GetDesc1(&d1))) {
                    hdr_capable = (d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
                    max_nits = d1.MaxLuminance;
                }
            }
        }
    }
    app::SetHdrInfo({hdr_active_, hdr_capable, max_nits});
    return hdr_capable;
}

void VulkanBackend::UpdateHdrMetadata(bool force) {
    if (!hdr_active_ || !swapchain_ || !vkSetHdrMetadataEXT) return;
    uint32_t peak = std::clamp(app::Get().hdr_peak_nits, 300u, 4000u);
    uint32_t paper = std::clamp(app::Get().hdr_paper_white, 80u, 500u);
    if (!force && peak == hdr_meta_peak_ && paper == hdr_meta_paper_) return;
    VkHdrMetadataEXT meta{VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
    meta.displayPrimaryRed = {0.708f, 0.292f};
    meta.displayPrimaryGreen = {0.170f, 0.797f};
    meta.displayPrimaryBlue = {0.131f, 0.046f};
    meta.whitePoint = {0.3127f, 0.3290f};
    meta.maxLuminance = float(peak);
    meta.minLuminance = 0.001f;
    meta.maxContentLightLevel = float(peak);
    meta.maxFrameAverageLightLevel = float(paper);
    vkSetHdrMetadataEXT(device_, 1, &swapchain_, &meta);
    hdr_meta_peak_ = peak;
    hdr_meta_paper_ = paper;
}

// at the window's client size; a minimized window gets its swap chain once it is back
bool VulkanBackend::CreateSwapChain() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 1));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 1));
    if (caps.currentExtent.width != UINT32_MAX) {
        w = caps.currentExtent.width;
        h = caps.currentExtent.height;
    }
    if (!w || !h) return true;
    uint32_t sf_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &sf_count, nullptr);
    std::vector<VkSurfaceFormatKHR> sfs(sf_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &sf_count, sfs.data());
    hdr_surface_ = std::any_of(sfs.begin(), sfs.end(), [](const VkSurfaceFormatKHR& f) {
        return f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    });
    QueryDisplayHdr(hwnd, hdr_display_, hdr_display_max_nits_);
    hdr_check_ms_ = GetTickCount64() + 1000;
    hdr_setting_ = app::Get().hdr;
    bool want_hdr = hdr_setting_ && hdr_display_ && hdr_surface_;
    swap_format_ = want_hdr ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : kSwapFormat;
    swap_space_ = want_hdr ? VK_COLOR_SPACE_HDR10_ST2084_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    vsync_ = app::Get().vsync;
    VkSwapchainKHR old = swapchain_;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = std::max<uint32_t>(caps.minImageCount, kFrames);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = swap_format_;
    ci.imageColorSpace = swap_space_;
    ci.imageExtent = {w, h};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = PresentMode(vsync_);
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = old;
    // a renderer swapped out may hold the window a moment longer
    constexpr int kTries = 40;
    VkResult r = VK_ERROR_NATIVE_WINDOW_IN_USE_KHR;
    for (int i = 0; i < kTries && r == VK_ERROR_NATIVE_WINDOW_IN_USE_KHR; i++) {
        if (i) Sleep(25);
        r = vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_);
    }
    if (r != VK_SUCCESS && want_hdr) {
        want_hdr = false;
        swap_format_ = kSwapFormat;
        swap_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        ci.imageFormat = swap_format_;
        ci.imageColorSpace = swap_space_;
        r = vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_);
    }
    if (r != VK_SUCCESS) {
        swapchain_ = old;
        LOGE("Vulkan: no swap chain (%d)", int(r));
        return false;
    }
    bool was_hdr = hdr_active_;
    hdr_active_ = want_hdr;
    if (hdr_active_) {
        UpdateHdrMetadata(true);
        if (!was_hdr) {
            LOGR("Vulkan: HDR10 enabled (A2B10G10R10 PQ BT.2020, display max %.0f nits)", hdr_display_max_nits_);
        }
    } else if (was_hdr) {
        LOGR("Vulkan: switched to SDR (B8G8R8A8)");
    }
    app::SetHdrInfo({hdr_active_, hdr_display_, hdr_display_max_nits_});
    DestroySwapImages();
    if (old) vkDestroySwapchainKHR(device_, old, nullptr);
    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr);
    std::vector<VkImage> images(count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, images.data());
    for (VkImage image : images) {
        Image i;
        i.image = image;
        i.format = swap_format_;
        i.w = w;
        i.h = h;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = swap_format_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &vi, nullptr, &i.attach);
        swap_images_.push_back(i);
        VkSemaphore s = VK_NULL_HANDLE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device_, &si, nullptr, &s);
        rendered_.push_back(s);
    }
    swap_w_ = w;
    swap_h_ = h;
    swap_stale_ = false;
    return true;
}

// zero filled stand ins a stage reads where it has no texture of the kind it declares
void VulkanBackend::CreateDummies() {
    ImageDesc d2{VK_FORMAT_R8G8B8A8_UNORM, 1, 1, kTextureUsage};
    ImageDesc d3 = d2;
    d3.depth = 2;
    ImageDesc cube = d2;
    cube.layers = 6;
    cube.cube = true;
    ImageDesc arr = d2;
    arr.layers = 2;
    CreateImage(d2, dummy_[0]);
    CreateImage(d3, dummy_[1]);
    CreateImage(cube, dummy_[2]);
    CreateImage(arr, dummy_[3]);
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    for (Image& img : dummy_) {
        if (!img.image) continue;
        UploadTransition(img, kCopyDest);
        vkCmdClearColorImage(UploadCmd(), img.image, kCopyDest, &zero, 1, &all);
        UploadTransition(img, kReadOnly);
    }
}

// the passes' clamp samplers: linear, then point
void VulkanBackend::CreateSamplers() {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(device_, &si, nullptr, &linear_);
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    vkCreateSampler(device_, &si, nullptr, &point_);
}

// Vulkan 1.3 names the KHR dynamic rendering functions ImGui asks for without their suffix
PFN_vkVoidFunction VulkanBackend::UiFunction(const char* name, void* self) {
    auto* b = static_cast<VulkanBackend*>(self);
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(b->device_, name);
    if (!f) f = vkGetInstanceProcAddr(b->instance_, name);
    std::string_view n(name);
    if (!f && n.ends_with("KHR")) f = vkGetDeviceProcAddr(b->device_, std::string(n.substr(0, n.size() - 3)).c_str());
    return f;
}

bool VulkanBackend::InitUi() {
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 8;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device_, &pi, nullptr, &ui_pool_) != VK_SUCCESS) return false;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = instance_;
    ii.PhysicalDevice = physical_;
    ii.Device = device_;
    ii.QueueFamily = family_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.MinImageCount = 2;
    ii.ImageCount = kFrames;
    ii.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    ii.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    // the overlay draws into kSwapFormat whatever the swap chain's
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &kSwapFormat;
    std::lock_guard lock(app::UiLock());
    if (!ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_3, UiFunction, this) || !ImGui_ImplVulkan_Init(&ii)) {
        LOGE("Vulkan: the overlay could not be set up");
        return false;
    }
    ui_ready_ = true;
    return true;
}

// cache\pipelines_vulkan.bin: the driver's own header names the device and driver it is for, a stale one it ignores
void VulkanBackend::LoadPipelineCache() {
    std::vector<char> data;
    std::filesystem::path path = app::ExeDir() / "cache" / "pipelines_vulkan.bin";
    if (std::ifstream in{path, std::ios::binary}) data.assign(std::istreambuf_iterator<char>(in), {});
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(device_, &ci, nullptr, &cache_) == VK_SUCCESS) {
        LOGR("pipeline cache pipelines_vulkan.bin: %.1f MB", data.size() / 1048576.0);
        return;
    }
    ci.initialDataSize = 0;
    ci.pInitialData = nullptr;
    if (vkCreatePipelineCache(device_, &ci, nullptr, &cache_) != VK_SUCCESS) cache_ = VK_NULL_HANDLE;
}

// written whole through a temporary file, so a crash mid write keeps the last one; on a build thread unless waited
// for, one write at a time as the build threads may hold two
void VulkanBackend::SavePipelineCache(bool wait) {
    size_t size = 0;
    if (!cache_ || vkGetPipelineCacheData(device_, cache_, &size, nullptr) != VK_SUCCESS || !size) return;
    auto data = std::make_shared<std::vector<char>>(size);
    if (vkGetPipelineCacheData(device_, cache_, &size, data->data()) != VK_SUCCESS) return;
    pipelines_saved_ = pipelines_made_;
    cache_saved_ = std::chrono::steady_clock::now();
    auto write = [data, size] {
        static std::mutex writing;
        std::lock_guard lock(writing);
        std::filesystem::path dir = app::ExeDir() / "cache";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        std::filesystem::path tmp = dir / "pipelines_vulkan.tmp";
        {
            std::ofstream out{tmp, std::ios::binary};
            out.write(data->data(), std::streamsize(size));
            if (!out) return;
        }
        std::filesystem::rename(tmp, dir / "pipelines_vulkan.bin", ec);
    };
    if (wait) {
        write();
    } else {
        Post(write);
    }
}

// Resources

bool VulkanBackend::CreateImage(const ImageDesc& d, Image& out) {
    out = {};
    bool depth = d.format == kDepthFormat;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = d.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    if (d.mutable_format) ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ci.imageType = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = d.format;
    ci.extent = {std::max(d.w, 1u), std::max(d.h, 1u), std::max(d.depth, 1u)};
    ci.mipLevels = d.levels;
    ci.arrayLayers = d.layers;
    ci.samples = SampleBits(d.samples);
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = d.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ci, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, out.image, &req);
    bool bound = memory_.Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, out.mem) &&
                 vkBindImageMemory(device_, out.image, out.mem.memory, out.mem.offset) == VK_SUCCESS;
    out.format = d.format;
    out.aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    out.w = ci.extent.width;
    out.h = ci.extent.height;
    out.depth = ci.extent.depth;
    out.levels = d.levels;
    out.layer_count = d.layers;
    out.samples = d.samples;
    out.view_type = d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (d.cube && d.layers == 6) out.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
    else if (d.layers > 1) out.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = out.view_type;
    vi.format = d.format;
    VkImageAspectFlags read = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {read, 0, d.levels, 0, d.layers};
    bool viewed = bound && vkCreateImageView(device_, &vi, nullptr, &out.view) == VK_SUCCESS;
    bool attachment = d.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (viewed && attachment) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {out.aspect, 0, 1, 0, 1};
        viewed = vkCreateImageView(device_, &vi, nullptr, &out.attach) == VK_SUCCESS;
        for (uint32_t layer = 1; viewed && layer < d.layers; layer++) {
            if (out.layers.empty()) out.layers.push_back(out.attach);
            VkImageView v = VK_NULL_HANDLE;
            vi.subresourceRange.baseArrayLayer = layer;
            viewed = vkCreateImageView(device_, &vi, nullptr, &v) == VK_SUCCESS;
            out.layers.push_back(v);
        }
    }
    if (!viewed) {
        DestroyImage(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyImage(Image& i) {
    for (auto& [key, v] : i.swizzled) vkDestroyImageView(device_, v, nullptr);
    for (size_t l = 1; l < i.layers.size(); l++) vkDestroyImageView(device_, i.layers[l], nullptr);
    if (i.view) vkDestroyImageView(device_, i.view, nullptr);
    if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    if (i.image) vkDestroyImage(device_, i.image, nullptr);
    memory_.Free(i.mem);
    i = {};
}

// a view of every level and layer as type reads it, swizzled; format another of a mutable image's pair
VkImageView VulkanBackend::View(Image& img, VkImageViewType type, uint32_t swizzle, VkFormat format) {
    if (format == VK_FORMAT_UNDEFINED) format = img.format;
    if (type == img.view_type && swizzle == kIdentitySwizzle && format == img.format) return img.view;
    uint64_t key = uint64_t(type) | uint64_t(swizzle) << 8 | uint64_t(format) << 24;
    {
        std::shared_lock lock(shared_lock_);
        auto it = img.swizzled.find(key);
        if (it != img.swizzled.end()) return it->second;
    }
    std::unique_lock lock(shared_lock_);
    auto [it, added] = img.swizzled.try_emplace(key, VK_NULL_HANDLE);
    if (!added) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = type;
    vi.format = format;
    vi.components = Mapping(swizzle);
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    uint32_t layers = type == VK_IMAGE_VIEW_TYPE_2D || type == VK_IMAGE_VIEW_TYPE_3D ? 1 : img.layer_count;
    VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {aspect, 0, img.levels, 0, layers};
    if (vkCreateImageView(device_, &vi, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
    return it->second;
}

// host memory that reads back prefers the CPU's cache
bool VulkanBackend::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
                                 Buffer& out) {
    out = {};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 4);
    bi.usage = usage;
    if (vkCreateBuffer(device_, &bi, nullptr, &out.buffer) != VK_SUCCESS) {
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags device_host = kHostWrite | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    bool allocated = false;
    // Prefer ReBAR / BAR VRAM for GPU-read host-written buffers (vertices, indices, UBOs), falling back to system RAM
    if (want == kHostWrite) allocated = memory_.Allocate(req, device_host, true, out.mem);
    if (!allocated) {
        allocated = memory_.Allocate(req, want, true, out.mem) ||
                    ((want & cached) && memory_.Allocate(req, want & ~cached, true, out.mem));
    }
    if (!allocated || vkBindBufferMemory(device_, out.buffer, out.mem.memory, out.mem.offset) != VK_SUCCESS) {
        DestroyBuffer(out);
        return false;
    }
    out.size = bi.size;
    return true;
}

void VulkanBackend::DestroyBuffer(Buffer& b) {
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    memory_.Free(b.mem);
    b = {};
}

// freed once the GPU is past the frame that may still use it; an instance drawing to it ends first
void VulkanBackend::Retire(Image& i) {
    for (Image* open : L().open) {
        if (open == &i) EndRendering();
    }
    if (i.image) CurrentFrame().garbage.images.push_back(std::move(i));
    i = {};
}

void VulkanBackend::Retire(Buffer& b) {
    if (b.buffer) CurrentFrame().garbage.buffers.push_back(b);
    b = {};
}

void VulkanBackend::DestroyGarbage(Garbage& g) {
    for (Image& i : g.images) DestroyImage(i);
    for (Buffer& b : g.buffers) DestroyBuffer(b);
    for (VkImageView v : g.views) vkDestroyImageView(device_, v, nullptr);
    g = {};
}

// size bytes of ring's chunk in use, align apart, with reach bytes from the start inside it; the next chunk when they
// no longer fit, a buffer of its own for what no chunk holds
Alloc VulkanBackend::Take(ChunkRing& ring, VkDeviceSize size, VkDeviceSize align, VkDeviceSize reach) {
    Lane& l = L();
    reach = std::max(reach, size);
    if (OnRenderThread()) g_perf.upload_bytes += size;
    else l.upload_bytes += size;
    if (reach > ring.size) {
        Buffer b;
        if (!CreateBuffer(reach, kChunkUsage, kHostWrite, b)) return {};
        std::lock_guard gl(garbage_lock_);
        CurrentFrame().garbage.buffers.push_back(b);
        return {b.buffer, 0, b.mem.map};
    }
    VkDeviceSize at = (ring.used + align - 1) & ~(align - 1);
    if (ring.chunks.empty() || at + reach > ring.size) {
        if (!ring.chunks.empty()) ring.at++;
        if (ring.at >= ring.chunks.size()) {
            Buffer b;
            if (!CreateBuffer(ring.size, kChunkUsage, kHostWrite, b)) return {};
            ring.chunks.push_back(b);
            ring.at = ring.chunks.size() - 1;
        }
        at = 0;
        if (&ring == &DataRing()) l.upload_epoch++;
        if (&ring == &ConstsRing()) l.const_epoch_now++;
        l.draw_set = VK_NULL_HANDLE;
        if (OnRenderThread()) g_perf.chunks++;
        else l.chunks++;
    }
    ring.used = at + size;
    Buffer& b = ring.chunks[ring.at];
    return {b.buffer, at, b.mem.map + at};
}

// the draw's indices and vertices fit in the data chunk they start in
void VulkanBackend::ReserveData(VkDeviceSize size) {
    if (!OnRenderThread()) {
        ChunkRing& ring = DataRing();
        if (!ring.chunks.empty() && ring.used + size <= ring.size) return;
        Take(ring, 0, 1, size);
        return;
    }
    if (!persistent_data_[data_cur_].buffer) {
        if (!CreateBuffer(kPersistentData, kChunkUsage, kHostWrite, persistent_data_[data_cur_])) return;
        data_used_ = 0;
        data_epoch_++;
        lanes_[0]->upload_epoch++;
        lanes_[0]->draw_set = VK_NULL_HANDLE;
        g_perf.chunks++;
    }
    if (data_used_ + size <= persistent_data_[data_cur_].size) {
        data_frame_[data_cur_] = frame_;
        return;
    }
    uint32_t next = 1 - data_cur_;
    if (data_frame_[next] == frame_) {
        Submit(true);
        Begin();
    } else if (data_done_[next] > 0) {
        ScopedTimer gpu_timer(g_perf.gpu_wait_ns);
        WaitValue(data_done_[next]);
    }
    data_cur_ = next;
    if (!persistent_data_[data_cur_].buffer) {
        CreateBuffer(kPersistentData, kChunkUsage, kHostWrite, persistent_data_[data_cur_]);
    }
    data_used_ = 0;
    data_epoch_++;
    data_frame_[data_cur_] = frame_;
    lanes_[0]->upload_epoch++;
    lanes_[0]->draw_set = VK_NULL_HANDLE;
    g_perf.chunks++;
}

Alloc VulkanBackend::TakeData(VkDeviceSize size, VkDeviceSize align) {
    if (!OnRenderThread()) return Take(DataRing(), size, align);
    g_perf.upload_bytes += size;
    VkDeviceSize at = (data_used_ + align - 1) & ~(align - 1);
    Buffer& b = persistent_data_[data_cur_];
    if (!b.buffer || at + size > b.size) return {};
    data_used_ = at + size;
    data_frame_[data_cur_] = frame_;
    return {b.buffer, at, b.mem.map + at};
}

// Recording

void VulkanBackend::Begin() {
    Frame& f = CurrentFrame();
    if (f.used + 2 > f.buffers.size()) {
        VkCommandBuffer cbs[2];
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        vkAllocateCommandBuffers(device_, &ai, cbs);
        f.buffers.insert(f.buffers.end(), std::begin(cbs), std::end(cbs));
    }
    f.upload = f.buffers[f.used];
    f.cmd = f.buffers[f.used + 1];
    f.used += 2;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(f.upload, &bi);
    vkBeginCommandBuffer(f.cmd, &bi);
    Unbind();
}

// the uploads, then the frame's commands; p: the frame goes to the swap chain image it acquired. Recording goes on
// only after Begin
void VulkanBackend::Submit(bool wait, const Presenting* p) {
    EndRendering();
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.upload);
    vkEndCommandBuffer(f.cmd);
    VkCommandBufferSubmitInfo cbs[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.upload, 0},
                                        {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.cmd, 0}};
    VkSemaphoreSubmitInfo signals[2] = {};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, ++value_,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo acquired{};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 2;
    si.pCommandBufferInfos = cbs;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = signals;
    if (p) {
        acquired = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->acquired, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
        signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->rendered, 0,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &acquired;
        si.signalSemaphoreInfoCount = 2;
    }
    latency::Executed();
    VkResult r = vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && !lost_.exchange(true)) LOGE("Vulkan: submit failed (%d), the GPU is lost", int(r));
    f.value = value_;
    for (int i = 0; i < 2; i++) {
        if (data_frame_[i] == frame_) data_done_[i] = value_;
    }
    for (uint32_t q : open_queries_) title_queries_[q].value = value_;
    if (wait) WaitValue(value_);
}

// the frame's slot used again once the GPU is past it
void VulkanBackend::RecycleFrame(Frame& f) {
    {
        ScopedTimer gpu_timer(g_perf.gpu_wait_ns);
        WaitValue(f.value);
    }
    vkResetCommandPool(device_, f.pool, 0);
    f.used = 0;
    DestroyGarbage(f.garbage);
    for (ChunkRing* ring : {&f.data, &f.consts, &f.stage}) {
        ring->at = 0;
        ring->used = 0;
    }
    for (VkDescriptorPool p : f.pools) vkResetDescriptorPool(device_, p, 0);
    f.pool_at = 0;
    lanes_[0]->draw_set = VK_NULL_HANDLE;
    lanes_[0]->const_epoch_now++;
    for (int i = 0; i < 2; i++) {
        lanes_[0]->stage_sets[i].clear();
        lanes_[0]->fetch_sets[i].clear();
    }
    uint32_t fi = uint32_t(&f - frames_);
    for (size_t li = 1; li < lanes_.size(); li++) {
        Lane& lane = *lanes_[li];
        FrameLane& fl = lane.frames[fi];
        vkResetCommandPool(device_, fl.pool, 0);
        fl.used = 0;
        for (ChunkRing* ring : {&fl.data, &fl.consts}) {
            ring->at = 0;
            ring->used = 0;
        }
        for (VkDescriptorPool p : fl.pools) vkResetDescriptorPool(device_, p, 0);
        fl.pool_at = 0;
        lane.draw_set = VK_NULL_HANDLE;
        lane.upload_epoch++;
        lane.const_epoch_now++;
    }
}

uint64_t VulkanBackend::Completed() {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &v);
    return v;
}

// after a lost GPU nothing it was given finishes
void VulkanBackend::WaitValue(uint64_t v) {
    if (lost_ || v <= Completed()) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) {
        LOGE("Vulkan: the GPU is lost");
    }
}

// barriers stop the open render pass instance
void VulkanBackend::Transition(Image& img, VkImageLayout to) {
    if (!OnRenderThread() || img.layout == to || !img.image) return;
    EndRendering();
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    Use src = UseOf(img.layout, depth);
    Use dst = UseOf(to, depth);
    // presenting waits on the submit's semaphore, nothing in the queue after it
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) dst = {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(Cmd(), &di);
    img.layout = to;
}

// on the upload commands, which run before the frame's: only images the frame reads, which end up readable
void VulkanBackend::UploadTransition(Image& img, VkImageLayout to) {
    Use src = UseOf(img.layout, false);
    Use dst = UseOf(to, false);
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(UploadCmd(), &di);
    img.layout = to;
}

// the instance stays open while the draws keep these targets; a new one waits for the attachment writes before it
void VulkanBackend::BeginRendering(Image* const colors[kColorSlots], const VkImageView views[kColorSlots],
                                   Image* depth) {
    Lane& l = L();
    bool same = l.rendering && l.open[kColorSlots] == depth;
    for (uint32_t i = 0; i < kColorSlots && same; i++) same = l.open[i] == colors[i] && l.open_views[i] == views[i];
    if (same) return;
    EndRendering();
    for (uint32_t i = 0; i < kColorSlots; i++) {
        if (colors[i]) Transition(*colors[i], kAttachment);
    }
    if (depth) Transition(*depth, kAttachment);
    if (l.attachments_written) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(Cmd(), &di);
        l.attachments_written = false;
    }
    VkRenderingAttachmentInfo ca[kColorSlots] = {};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    uint32_t count = 0;
    uint32_t w = UINT32_MAX;
    uint32_t h = UINT32_MAX;
    for (uint32_t i = 0; i < kColorSlots; i++) {
        ca[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca[i].imageLayout = kAttachment;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (!colors[i]) continue;
        ca[i].imageView = views[i];
        count = i + 1;
        w = std::min(w, colors[i]->w);
        h = std::min(h, colors[i]->h);
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (depth) {
        da.imageView = depth->attach;
        da.imageLayout = kAttachment;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &da;
        w = std::min(w, depth->w);
        h = std::min(h, depth->h);
    }
    ri.renderArea = {{0, 0}, {w, h}};
    l.open_w = w;
    l.open_h = h;
    ri.layerCount = 1;
    ri.colorAttachmentCount = count;
    ri.pColorAttachments = ca;
    vkCmdBeginRendering(Cmd(), &ri);
    l.rendering = true;
    std::copy(colors, colors + kColorSlots, l.open);
    std::copy(views, views + kColorSlots, l.open_views);
    l.open[kColorSlots] = depth;
}

// one colour attachment alone, as the passes draw
void VulkanBackend::BeginRendering(Image& color, VkImageView view) {
    Image* colors[kColorSlots] = {&color};
    VkImageView views[kColorSlots] = {view};
    BeginRendering(colors, views, nullptr);
}

void VulkanBackend::EndRendering() {
    Lane& l = L();
    if (!l.rendering) return;
    vkCmdEndRendering(Cmd());
    l.rendering = false;
    std::fill(std::begin(l.open), std::end(l.open), nullptr);
    std::fill(std::begin(l.open_views), std::end(l.open_views), VK_NULL_HANDLE);
    l.attachments_written = true;
}

// the copies before reach the CPU once their submit is done
void VulkanBackend::HostBarrier() {
    EndRendering();
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(Cmd(), &di);
}

// y flipped: Vulkan's clip space points down, Direct3D's up
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cmd(), 0, 1, &vp);
}

// from the frame's pools, another made when they are full
VkDescriptorSet VulkanBackend::NewSet(VkDescriptorSetLayout layout) {
    std::vector<VkDescriptorPool>& pools =
        OnRenderThread() ? CurrentFrame().pools : L().frames[frame_ % kFrames].pools;
    size_t& pool_at = OnRenderThread() ? CurrentFrame().pool_at : L().frames[frame_ % kFrames].pool_at;
    if (OnRenderThread()) g_perf.sets++;
    else L().sets++;
    for (;; pool_at++) {
        if (pool_at == pools.size()) {
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kSetsPerPool},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool},
                                            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSetsPerPool * kPsTextures},
                                            {VK_DESCRIPTOR_TYPE_SAMPLER, kSetsPerPool * kPsTextures}};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = kSetsPerPool;
            pi.poolSizeCount = uint32_t(std::size(sizes));
            pi.pPoolSizes = sizes;
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(device_, &pi, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
            pools.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pools[pool_at];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device_, &ai, &set) == VK_SUCCESS) return set;
    }
}

// Targets

Target* VulkanBackend::EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height) {
    if (width == 0) return nullptr;
    uint64_t map_key = TargetMapKey(sf.base, sf.format, sf.samples, depth, width, 0);
    if (!OnRenderThread()) {
        auto it = targets_.find(map_key);
        return it != targets_.end() && it->second.img.image ? &it->second : nullptr;
    }
    Target& t = targets_[map_key];
    if (t.img.image && t.height >= height) return &t;
    Target old = std::move(t);
    t = {};
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = EdgeScale(scale_, t.width, t.height);
    DXGI_FORMAT default_fmt = depth ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : ColorFormat(sf.format);
    DXGI_FORMAT ext_fmt = default_fmt;
    if (ext_) {
        Surface ext_sf{sf.base, sf.format, sf.samples, sf.pitch};
        ext_->MakeTarget(ext_sf, depth, t.width, t.height, t.scale, ext_fmt);
        t.scale = EdgeScale(t.scale, t.width, t.height);
    }
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    if (!MakeTargetImage(t, ext_fmt != default_fmt ? ext_fmt : DXGI_FORMAT_UNKNOWN)) {
        LOGE("Vulkan: target %ux%u format %u failed", t.w, t.h, sf.format);
        if (old.img.image) Retire(old.img);
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    // a grown target keeps what was drawn
    if (old.img.image && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        Transition(old.img, kCopySource);
        Transition(t.img, kCopyDest);
        VkImageCopy region{};
        region.srcSubresource = {depth ? old.img.aspect : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
        region.dstSubresource = region.srcSubresource;
        region.extent = {old.w, old.h, 1};
        vkCmdCopyImage(Cmd(), old.img.image, kCopySource, t.img.image, kCopyDest, 1, &region);
    }
    if (old.img.image) Retire(old.img);
    if (cap_rt_ == &t) cap_rt_ = nullptr;
    return &t;
}

// the image at its host size and samples, cleared as a new Direct3D target starts: depth to the far plane, colour to
// transparent black
bool VulkanBackend::MakeTargetImage(Target& t, DXGI_FORMAT override_fmt) {
    ImageDesc d;
    d.w = std::max(t.w, 1u);
    d.h = std::max(t.h, 1u);
    d.samples = t.samples;
    if (t.depth) {
        d.format = kDepthFormat;
        d.usage = kTargetUsage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        t.fmt = kDepthFormat;
    } else {
        d.format = override_fmt != DXGI_FORMAT_UNKNOWN ? Vk(override_fmt) : Vk(ColorResourceFormat(t.surface.format));
        d.usage = kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        d.mutable_format = override_fmt == DXGI_FORMAT_UNKNOWN && t.surface.format <= 1;
        t.fmt = override_fmt != DXGI_FORMAT_UNKNOWN ? d.format : Vk(ColorFormat(t.surface.format));
    }
    if (!CreateImage(d, t.img)) return false;
    t.read = d.format;
    t.read_view = t.img.view;
    Transition(t.img, kCopyDest);
    VkImageSubresourceRange all{t.img.aspect, 0, 1, 0, 1};
    if (t.depth) {
        VkClearDepthStencilValue far_plane{0, 0};
        vkCmdClearDepthStencilImage(Cmd(), t.img.image, kCopyDest, &far_plane, 1, &all);
    } else {
        VkClearColorValue black{};
        vkCmdClearColorImage(Cmd(), t.img.image, kCopyDest, &black, 1, &all);
    }
    return true;
}

// a colour target's attachment, in its own format where that is the sRGB one of its pair
VkImageView VulkanBackend::TargetView(Target& t) {
    if (t.depth || t.fmt == t.img.format) return t.img.attach;
    return View(t.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle, t.fmt);
}

// want samples, fewer until the GPU has them for every target format; 0 is 1
uint32_t VulkanBackend::Samples(uint32_t want) {
    static constexpr VkFormat kFormats[] = {
        VK_FORMAT_R8G8B8A8_UNORM,        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT,   VK_FORMAT_R32_SFLOAT,               VK_FORMAT_R32G32_SFLOAT,
        kDepthFormat,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](VkFormat f) {
        VkImageUsageFlags usage = kTargetUsage | (f == kDepthFormat ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                                     : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        VkImageFormatProperties p{};
        VkResult r = vkGetPhysicalDeviceImageFormatProperties(physical_, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                              usage, 0, &p);
        return r == VK_SUCCESS && (p.sampleCounts & n);
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("Vulkan: MSAA %ux (asked %u)", n, want);
    return n;
}

void VulkanBackend::DropTargets() {
    EndRendering();
    for (auto& [key, t] : targets_) Retire(t.img);
    targets_.clear();
    span_clears_.clear();
    cap_rt_ = nullptr;
    last_scene_ds_.store(nullptr, std::memory_order_release);
    Unbind();
}

Target* VulkanBackend::ColorTarget(const State& s, uint32_t i, uint32_t height) {
    uint32_t info = ColorInfo(s, i);
    Edram sf{Bits(info, 0, 12), EdramColorFormat(Bits(info, 16, 4)), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, false, TargetWidth(s), height);
}

Target* VulkanBackend::DepthTarget(const State& s, uint32_t height) {
    uint32_t info = s.Reg(kRbDepthInfo);
    Edram sf{Bits(info, 0, 12), Bits(info, 16, 1), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, true, TargetWidth(s), height);
}

// EDRAM tiles hold 80 x 16 samples of 32 bits, 40 x 16 of 64
uint32_t VulkanBackend::SpanTiles(const Target& t) const {
    const Edram& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

// a target the open instance draws to is cleared there; a rect of another opens one for it, a whole one is cleared
// as a copy destination
void VulkanBackend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
                                const RECT* rect) {
    // a whole clear replaces the held span clear where it reaches, a rect clear lands on it
    if (auto held = span_clears_.find(&t); held != span_clears_.end()) {
        if (rect) {
            ApplySpanClear(t);
        } else {
            uint32_t colors = flags & kClearColors ? kClearColors : 0;
            held->second.flags &= ~(t.depth ? flags & (kClearZ | kClearStencil) : colors);
            if (!held->second.flags) span_clears_.erase(held);
        }
    }
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkClearValue value{};
    if (t.depth) {
        aspect = ((flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                 ((flags & kClearStencil) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        if (!aspect) return;
        // depth is held reversed
        value.depthStencil = {1 - z, stencil};
    } else {
        if (!(flags & kClearColors)) return;
        std::copy_n(color, 4, value.color.float32);
    }
    int open = -1;
    Lane& l = L();
    for (uint32_t i = 0; i <= kColorSlots && l.rendering; i++) {
        if (l.open[i] == &t.img) open = int(i);
    }
    if (open < 0 && !rect) {
        EndRendering();
        Transition(t.img, kAttachment);
        if (l.attachments_written) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(Cmd(), &di);
            l.attachments_written = false;
        }
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo sa{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {t.img.w, t.img.h}};
        ri.layerCount = 1;
        if (t.depth) {
            da.imageView = t.img.attach;
            da.imageLayout = kAttachment;
            da.loadOp = (flags & kClearZ) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue = value;
            sa.imageView = t.img.attach;
            sa.imageLayout = kAttachment;
            sa.loadOp = (flags & kClearStencil) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            sa.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            sa.clearValue = value;
            ri.pDepthAttachment = &da;
            ri.pStencilAttachment = &sa;
        } else {
            ca.imageView = TargetView(t);
            ca.imageLayout = kAttachment;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue = value;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
        }
        vkCmdBeginRendering(Cmd(), &ri);
        vkCmdEndRendering(Cmd());
        l.attachments_written = true;
        return;
    }
    if (open < 0) {
        Image* colors[kColorSlots] = {};
        VkImageView views[kColorSlots] = {};
        if (!t.depth) {
            colors[0] = &t.img;
            views[0] = TargetView(t);
        }
        BeginRendering(colors, views, t.depth ? &t.img : nullptr);
        open = t.depth ? int(kColorSlots) : 0;
    }
    RECT area{0, 0, LONG(l.open_w), LONG(l.open_h)};
    RECT r = rect ? *rect : area;
    r = {std::max(r.left, 0L), std::max(r.top, 0L), std::min(r.right, area.right), std::min(r.bottom, area.bottom)};
    VkClearAttachment a{aspect, open < int(kColorSlots) ? uint32_t(open) : 0, value};
    VkClearRect cr{Rect2D(r), 0, 1};
    if (cr.rect.extent.width && cr.rect.extent.height) vkCmdClearAttachments(Cmd(), 1, &a, 1, &cr);
}

// the console clears EDRAM: every target the cleared range holds is cleared with it
void VulkanBackend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
    uint32_t first = cleared.surface.base;
    uint32_t last = std::min(first + SpanTiles(cleared), kEdramTiles);
    for (auto& [key, t] : targets_) {
        uint32_t base = t.surface.base;
        if (&t == &cleared || t.depth != cleared.depth || base < first || base >= last) continue;
        SpanClear& held = span_clears_[&t];
        held.flags |= flags;
        if (flags & kClearColors) std::copy_n(color, 4, held.color);
        if (flags & kClearZ) held.z = z;
        if (flags & kClearStencil) held.stencil = stencil;
    }
}

void VulkanBackend::ApplySpanClear(Target& t) {
    if (!OnRenderThread() || span_clears_.empty()) return;
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr);
}

// Shaders and pipelines

// a shader drawn again after a renderer swap keeps the variants built before it
void VulkanBackend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Spirv)];
    if (!host) host = std::make_unique<SpirvShader>();
}

Variant* VulkanBackend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    LastVariant& last = L().last_variants[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        last.variant = FindVariant(s, opt);
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) return nullptr;
    return last.variant->spirv.empty() ? nullptr : last.variant;
}

Variant* VulkanBackend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& variants = Host(s).variants;
    {
        std::shared_lock lock(shared_lock_);
        auto it = variants.find(key);
        if (it != variants.end() && it->second) return it->second.get();
    }
    std::unique_lock lock(shared_lock_);
    auto& v = variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info, ShaderTarget::Spirv);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_6_0" : L"ps_6_0";
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v->spirv, ShaderTarget::Spirv)) return v.get();
    if (Async()) {
        v->building = true;
        Post([variant = v.get(), hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); });
    } else {
        BuildVariant(*v, hlsl, profile);
    }
    return v.get();
}

VkShaderModule VulkanBackend::Module(const std::vector<uint8_t>& spirv) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spirv.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(spirv.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) LOGE("Vulkan: a shader module failed");
    return m;
}

// the device's own: dropped with it, as the variant outlives this renderer
VkShaderModule VulkanBackend::Module(Variant& v) {
    if (v.module) return v.module;
    v.module = Module(v.spirv);
    if (v.module) moduled_.push_back(&v);
    return v.module;
}

// a draw's pipeline, made once; null when the driver refuses it
VkPipeline VulkanBackend::EnsurePipeline(const PipelineKey& k) {
    Lane& l = L();
    if (l.last_pipeline && std::memcmp(&l.last_key, &k, sizeof(k)) == 0) return l.last_pipeline;
    uint64_t key = Hash64(&k, sizeof(k));
    VkPipeline out = VK_NULL_HANDLE;
    {
        std::shared_lock lock(shared_lock_);
        auto it = pipelines_.find(key);
        if (it != pipelines_.end()) out = it->second;
    }
    if (!out) {
        std::unique_lock lock(shared_lock_);
        auto [it, added] = pipelines_.try_emplace(key, VK_NULL_HANDLE);
        if (added) it->second = MakePipeline(k);
        out = it->second;
    }
    l.last_key = k;
    l.last_pipeline = out;
    return out;
}

// the state draws change without a new pipeline
constexpr VkDynamicState kDrawDynamic[] = {
    VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS,   VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
    VK_DYNAMIC_STATE_DEPTH_BIAS,        VK_DYNAMIC_STATE_CULL_MODE,
    VK_DYNAMIC_STATE_FRONT_FACE,        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
    VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
};

VkPipeline VulkanBackend::MakePipeline(const PipelineKey& k) {
    VkPipelineShaderStageCreateInfo stages[2] = {};
    uint32_t n = 0;
    auto stage = [&](VkShaderStageFlagBits bit, VkShaderModule m) {
        stages[n++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, bit, m, "main"};
    };
    stage(VK_SHADER_STAGE_VERTEX_BIT, Module(*const_cast<Variant*>(k.vs)));
    if (k.ps) stage(VK_SHADER_STAGE_FRAGMENT_BIT, Module(*const_cast<Variant*>(k.ps)));
    for (uint32_t i = 0; i < n; i++) {
        if (!stages[i].module) return VK_NULL_HANDLE;
    }
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VkPrimitiveTopology(k.topology);
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = k.wireframe ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = SampleBits(k.samples);
    ms.alphaToCoverageEnable = k.alpha_to_coverage;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend[kColorSlots] = {};
    uint32_t colors = 0;
    for (uint32_t i = 0; i < kColorSlots; i++) {
        if (k.colors[i] != VK_FORMAT_UNDEFINED) colors = i + 1;
    }
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        uint32_t b = k.blend[i];
        VkPipelineColorBlendAttachmentState& a = blend[i];
        a.srcColorBlendFactor = BlendFactor(Bits(b, 0, 5));
        a.colorBlendOp = BlendOp(Bits(b, 5, 3));
        a.dstColorBlendFactor = BlendFactor(Bits(b, 8, 5));
        a.srcAlphaBlendFactor = BlendFactor(Bits(b, 16, 5));
        a.alphaBlendOp = BlendOp(Bits(b, 21, 3));
        a.dstAlphaBlendFactor = BlendFactor(Bits(b, 24, 5));
        // one, zero, add on both is no blending; a slot without a target writes nothing
        bool target = k.colors[i] != VK_FORMAT_UNDEFINED;
        a.blendEnable = target && (b & 0x1FFF1FFF) != 0x00010001;
        a.colorWriteMask = target ? Bits(k.color_mask, 4 * i, 4) : 0;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = colors;
    cb.pAttachments = blend;
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(kDrawDynamic));
    dy.pDynamicStates = kDrawDynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = colors;
    ri.pColorAttachmentFormats = k.colors;
    ri.depthAttachmentFormat = ri.stencilAttachmentFormat = k.depth;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = n;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = draw_layout_;
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &out) != VK_SUCCESS) {
        LOGE("Vulkan: pipeline %016llx failed", static_cast<unsigned long long>(Hash64(&k, sizeof(k))));
        out = VK_NULL_HANDLE;
    }
    g_perf.pipelines++;
    pipelines_made_++;
    return out;
}

// kPassHlsl's vertex shader and the pass's pixel shader into format, made once; null when they can't be
VkPipeline VulkanBackend::EnsurePass(Pass p, VkFormat format, uint32_t samples) {
    uint64_t key = uint64_t(p) | uint64_t(format) << 8 | uint64_t(samples) << 40;
    auto [it, added] = pass_pipelines_.try_emplace(key, VK_NULL_HANDLE);
    if (!added) return it->second;
    static const char* const kEntries[] = {"resolve", "resolve", "resolve", "blit"};
    std::string defs = std::string("#define MS ") + (p == Pass::ResolveMs ? "1" : "0") + "\n#define FILTER " +
                       (p == Pass::ResolveFilter ? "1" : "0") + "\n";
    auto module = [&](const std::string& src, const wchar_t* profile) {
        uint64_t hash = Hash64(src.data(), src.size(), uint64_t(profile[0]));
        VkShaderModule& m = pass_modules_[hash];
        std::vector<uint8_t> code;
        if (!m && CompileHlsl(src, profile, code, ShaderTarget::Spirv)) m = Module(code);
        return m;
    };
    VkShaderModule vs = module(defs + "#define vs main\n" + kPassHlsl, L"vs_6_0");
    VkShaderModule ps = module(defs + "#define " + kEntries[size_t(p)] + " main\n" + kPassHlsl, L"ps_6_0");
    if (!vs || !ps) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main"}};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = SampleBits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = kAllChannels;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;
    constexpr VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(dynamic));
    dy.pDynamicStates = dynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &format;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = pass_layout_;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &it->second) != VK_SUCCESS) {
        LOGE("Vulkan: the %s pass's pipeline failed", kEntries[size_t(p)]);
        it->second = VK_NULL_HANDLE;
    }
    return it->second;
}

// src, readable, over vp into dst's view; c in b0, the linear sampler at s0
void VulkanBackend::RunPass(Pass p, Image& dst, VkImageView dst_view, VkFormat dst_format, VkImageView src,
                            const PassConstants& c, const VkViewport& vp, const RECT& scissor, uint32_t samples) {
    VkPipeline pipeline = EnsurePass(p, dst_format, samples);
    Alloc cb = Take(CurrentFrame().consts, sizeof(c), ubo_align_);
    if (!pipeline || !cb.cpu) return;
    std::memcpy(cb.cpu, &c, sizeof(c));
    BeginRendering(dst, dst_view);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetViewport(vp.x, vp.y, vp.width, vp.height);
    VkRect2D sc = Rect2D(scissor);
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, sizeof(c)};
    VkDescriptorImageInfo view{VK_NULL_HANDLE, src, kReadOnly};
    VkDescriptorImageInfo sampler{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet w[3] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.descriptorCount = 1;
    }
    w[0].dstBinding = 0;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].pBufferInfo = &buffer;
    w[1].dstBinding = kSpirvPassTexture;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[1].pImageInfo = &view;
    w[2].dstBinding = kSpirvPassSampler;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[2].pImageInfo = &sampler;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, w);
    vkCmdDraw(Cmd(), 4, 1, 0, 0);
    Unbind();
}

// Textures

// the resolve a fetch reads in place of guest memory, null for none
Resolved* VulkanBackend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b) {
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
    if (resolved == resolved_.end() || !resolved->second.img.image) return nullptr;
    // a block compressed fetch never reads a resolve: the address was reused since
    bool blocks = xenos::Info(t.format).block > 1 && resolved->second.copied != int32_t(t.format);
    bool cube = b.dimension == uint8_t(xenos::Dimension::Cube);
    bool stacked = StackedFetch(b, t);
    bool fits = resolved->second.cube ? cube
              : resolved->second.faces > 1 ? (stacked || b.dimension <= 1)
                                           : (b.dimension <= 1 || FlatFetch(b, t));
    return fits && !blocks ? &resolved->second : nullptr;
}

// the view a fetch reads with the fetch's swizzle, readable; null where the host holds no texture or not of the
// dimension the fetch reads, which reads zero
VkImageView VulkanBackend::TextureView(const TextureBinding& b, const uint32_t fetch[6], float* shift) {
    if (shift) *shift = 0;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t swizzle = Swizzle(t);
    if (Resolved* r = FindResolved(t, b)) {
        Transition(r->img, kReadOnly);
        VkImageViewType type = r->cube ? VK_IMAGE_VIEW_TYPE_CUBE
                             : (r->faces > 1 && StackedFetch(b, t) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                   : VK_IMAGE_VIEW_TYPE_2D);
        // host texel i holds title position i / s, the console's texel i title position i;
        // depth resolves (shadow maps, scene depth) stay at full host resolution for PCF and depth reads
        if (shift) *shift = (r->faces > 1 || r->depth) ? 0 : (r->scale - 1) / 2;
        return View(r->img, type, swizzle);
    }
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    if (!tex || !tex->img.image) return VK_NULL_HANDLE;
    bool flat = FlatFetch(b, t);
    bool stacked = StackedFetch(b, t);
    uint32_t dim = flat ? uint32_t(xenos::Dimension::D2) : b.dimension;
    bool fits = (dim != 3 || tex->cube) && (dim != 2 || tex->volume || flat || stacked);
    if (!fits) return VK_NULL_HANDLE;
    VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;
    if (stacked) type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    else if (dim == 3) type = VK_IMAGE_VIEW_TYPE_CUBE;
    else if (dim == 2 && tex->volume) type = VK_IMAGE_VIEW_TYPE_3D;
    if (type == VK_IMAGE_VIEW_TYPE_2D && tex->volume) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("Vulkan: a volume read as 2D reads zero");
        return VK_NULL_HANDLE;
    }
    return View(tex->img, type, swizzle);
}

Texture* VulkanBackend::EnsureTexture(const xenos::TextureFetch& t) {
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty() || Vk(HostTextureFormat(t)) == VK_FORMAT_UNDEFINED) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.img.image) {
        tex.levels = uint32_t(levels.size());
        if (!MakeTexture(tex, t)) {
            textures_.erase(key);
            return nullptr;
        }
        tex.checked = ~0ull;
        tex.guest = t;
        tex.guest_levels = levels;
    }
    if (tex.checked != presents_) {
        tex.checked = presents_;
        if (!Unwritten(tex)) CheckBytes(tex, t, levels);
    }
    if (tex.pack_gen != texturedumper::Generation()) LatchPackKey(tex, t);
    if (tex.pack_key) LatchPackImage(tex);
    return &tex;
}

// block compressed textures are whole blocks on the host; cubes and stacks are layers, volumes a 3D image
bool VulkanBackend::MakeTexture(Texture& tex, const xenos::TextureFetch& t) {
    tex.format = HostTextureFormat(t);
    tex.cube = t.dimension == xenos::Dimension::Cube;
    tex.volume = t.dimension == xenos::Dimension::D3;
    uint32_t block = xenos::Info(t.format).host_block;
    ImageDesc d;
    d.format = Vk(tex.format);
    d.w = (t.width + block - 1) / block * block;
    d.h = (t.height + block - 1) / block * block;
    d.levels = tex.levels;
    if (tex.volume) {
        d.depth = std::max(t.depth, 2u);
    } else {
        d.layers = std::max(t.depth, 1u);
        d.cube = tex.cube && d.layers == 6;
    }
    return CreateImage(d, tex.img);
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void VulkanBackend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
    tex.pack_gen = texturedumper::Generation();
    tex.swap = nullptr;
    tex.pack_key = 0;
    if (!texturedumper::Covers(t, tex.format)) return;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    texturedumper::Image img{tex.format, t.width, t.height, std::vector<texturedumper::Level>(1)};
    xenos::LoadLevel(Guest(0), t, levels[0], 0, img.levels[0].px, img.levels[0].pitch);
    uint64_t key = texturedumper::Key(t, img.levels[0]);
    if (texturedumper::WantsDump(key)) {
        img.levels.resize(levels.size());
        for (size_t l = 1; l < levels.size(); l++) {
            xenos::LoadLevel(Guest(0), t, levels[l], 0, img.levels[l].px, img.levels[l].pitch);
        }
        texturedumper::Dump(key, std::move(img));
    }
    // dumping alone keys the bytes too: the pack image is not drawn then
    if (texturedumper::Replacing()) tex.pack_key = key;
}

// the pack image for the texture's bytes once it has loaded; textures with the same bytes share its GPU copy
void VulkanBackend::LatchPackImage(Texture& tex) {
    auto it = pack_textures_.find(tex.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tex.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tex.pack_key = 0;
            return;
        }
        it = pack_textures_.try_emplace(tex.pack_key).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.img.image) tex.swap = &it->second;
    tex.pack_key = 0;
}

void VulkanBackend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    ImageDesc d;
    d.format = Vk(img.format);
    d.w = img.width;
    d.h = img.height;
    d.levels = r.levels;
    if (d.format == VK_FORMAT_UNDEFINED || !CreateImage(d, r.img)) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    UploadTransition(r.img, kCopyDest);
    for (uint32_t l = 0; l < r.levels; l++) {
        const texturedumper::Level& level = img.levels[l];
        UploadLevel(r.img, 0, l, level.px.data(), level.pitch, level.px.size(), 1);
    }
    UploadTransition(r.img, kReadOnly);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets go
// of its old copy before it draws
void VulkanBackend::ReleasePackTextures() {
    for (auto& [key, t] : pack_textures_) Retire(t.img);
    pack_textures_.clear();
    stage_epoch_++;
    Unbind();
}

// the bytes hashed again and uploaded when they changed; bytes that held long enough get their pages watched first, so
// the hash after it sees every write before it
void VulkanBackend::CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
    bool watching = false;
    if (tex.stable >= kWatchAfter) {
        watching = WatchPages(tex);
        if (!watching) tex.stable = 0;
    }
    uint64_t h = !watching && tex.hashed_for == presents_ ? NextHash(tex) : GuestHash(t, levels);
    if (h == tex.hash) {
        tex.stable++;
        return;
    }
    tex.hash = h;
    tex.stable = 0;
    UploadTexture(tex, t);
    tex.pack_gen = 0;
}

// a texture's hash ahead, unless another thread took it
void TakeHash(Texture& tex) {
    uint32_t waiting = kHashWaiting;
    if (!tex.next_state.compare_exchange_strong(waiting, kHashTaken)) return;
    tex.next_hash = GuestHash(tex.guest, tex.guest_levels);
    tex.next_state.store(kHashDone, std::memory_order_release);
}

// the hash ahead of a texture the render thread wants now: hashed here, or waited for if a pool thread is on it
uint64_t VulkanBackend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// the textures this frame bound are hashed for the next on the pool threads while the render thread goes on, as
// most are bound again
void VulkanBackend::HashAhead() {
    pool_.Wait();
    hash_ahead_.clear();
    for (auto& [fetch, tex] : frame_textures_) {
        if (!tex || tex->hashed_for == presents_ || Unwritten(*tex)) continue;
        tex->hashed_for = presents_;
        tex->next_state.store(kHashWaiting, std::memory_order_relaxed);
        hash_ahead_.push_back(tex);
    }
    pool_.Start(hash_ahead_.size(), hash_job_);
}

// EnsureTexture once per fetch constant and frame
Texture* VulkanBackend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    if (!OnRenderThread()) {
        auto it = frame_textures_.find(key);
        return it != frame_textures_.end() ? it->second : nullptr;
    }
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

// each level of each face or slice copied from the stage chunk on the upload commands, which run before the frame's
void VulkanBackend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = tex.volume;
    uint32_t faces = volume ? 1 : std::max(t.depth, 1u);
    std::vector<uint8_t> rows;
    std::vector<uint8_t> planes;
    g_perf.tex_uploads++;
    const uint8_t* memory = Guest(0);
    UploadTransition(tex.img, kCopyDest);
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size() && l < tex.levels; l++) {
            uint32_t pitch = 0;
            if (!volume) {
                xenos::LoadLevel(memory, t, levels[l], face, rows, pitch);
                UploadLevel(tex.img, face, l, rows.data(), pitch, rows.size(), 1);
                continue;
            }
            uint32_t depth = std::max(tex.img.depth >> l, 1u);
            planes.clear();
            for (uint32_t z = 0; z < depth && z < t.depth; z++) {
                xenos::LoadLevel(memory, t, levels[l], z, rows, pitch);
                planes.insert(planes.end(), rows.begin(), rows.end());
            }
            UploadLevel(tex.img, 0, l, planes.data(), pitch, planes.size(), depth);
        }
    }
    UploadTransition(tex.img, kReadOnly);
}

// rows of pitch bytes, slices of them stacked, into a level of a layer of img, a copy destination
void VulkanBackend::UploadLevel(Image& img, uint32_t layer, uint32_t level, const uint8_t* px, uint32_t pitch,
                                size_t bytes, uint32_t slices) {
    uint32_t block = BlockFormat(img.format) ? 4 : 1;
    uint32_t texel = TexelBytes(img.format);
    uint32_t w = std::max(img.w >> level, 1u);
    uint32_t h = std::max(img.h >> level, 1u);
    if (!pitch || !bytes || !slices) return;
    uint32_t rows = uint32_t(bytes / slices / pitch);
    uint32_t row_texels = pitch / texel * block;
    if (row_texels < w || rows * block < h) return;
    Alloc stage = Take(CurrentFrame().stage, bytes, 16);
    if (!stage.cpu) return;
    std::memcpy(stage.cpu, px, bytes);
    g_perf.tex_bytes += bytes;
    VkBufferImageCopy c{};
    c.bufferOffset = stage.offset;
    c.bufferRowLength = row_texels;
    c.bufferImageHeight = rows * block;
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    c.imageExtent = {w, h, std::min(slices, std::max(img.depth >> level, 1u))};
    vkCmdCopyBufferToImage(UploadCmd(), stage.buffer, img.image, kCopyDest, 1, &c);
}

// the fetch constant's filters, overridden by the instruction's where it sets them
VkSampler VulkanBackend::Sampler(const TextureBinding& b, const uint32_t fetch[6], bool* point) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    uint32_t mip = b.mip != kFilterFromFetch ? b.mip : t.mip_filter;
    // the setting, on linear mipped textures only: depth maps and resolves keep their own filter
    bool mipped = t.mip_base && t.mip_max && mip != 2;
    // 0 off, else 2 to 16 as a level of 2 to 5
    uint32_t level = std::min<uint32_t>(std::bit_width(std::max(app::Get().aniso, 1u)), 5);
    uint32_t aniso = (min & 1) && mipped && aniso_ ? level : 0;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = mag & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.minFilter = min & 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = mip == 1 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (aniso > 1) {
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = std::min(float(1u << (aniso - 1)), props_.limits.maxSamplerAnisotropy);
    }
    if (point) *point = si.minFilter == VK_FILTER_NEAREST && si.magFilter == VK_FILTER_NEAREST;
    si.addressModeU = AddressMode(t.clamp[0], mirror_once_);
    si.addressModeV = AddressMode(t.clamp[1], mirror_once_);
    si.addressModeW = AddressMode(t.clamp[2], mirror_once_);
    float bias = std::clamp(t.lod_bias / 32.0f, -props_.limits.maxSamplerLodBias, props_.limits.maxSamplerLodBias);
    si.mipLodBias = bias;
    si.minLod = float(t.mip_min);
    // the base map filter samples level mip_min alone
    si.maxLod = mip == 2 ? float(t.mip_min) + 0.25f : float(t.mip_max);
    // fetch dword 5 bits 0 and 1: black, white, then the two YCbCr blacks, which need a colour of their own
    static constexpr float kBorders[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0.5f, 0, 0.5f, 0}, {0, 0.5f, 0.5f, 0}};
    uint32_t border = fetch[5] & 3;
    si.borderColor = border == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSamplerCustomBorderColorCreateInfoEXT custom{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    bool reads_border = si.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                        si.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                        si.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (border >= 2 && reads_border && custom_border_) {
        std::copy_n(kBorders[border], 4, custom.customBorderColor.float32);
        si.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        si.pNext = &custom;
    }
    uint64_t key = Hash64(&si.magFilter, offsetof(VkSamplerCreateInfo, unnormalizedCoordinates) -
                                             offsetof(VkSamplerCreateInfo, magFilter), border);
    VkSampler out = VK_NULL_HANDLE;
    {
        std::shared_lock lock(shared_lock_);
        auto it = samplers_.find(key);
        if (it != samplers_.end()) out = it->second;
    }
    if (!out) {
        std::unique_lock lock(shared_lock_);
        auto [it, added] = samplers_.try_emplace(key, VK_NULL_HANDLE);
        if (added && vkCreateSampler(device_, &si, nullptr, &it->second) != VK_SUCCESS) it->second = VK_NULL_HANDLE;
        out = it->second;
    }
    return out ? out : point_;
}

// a stage's views and samplers as set 1 or 2: cached pre-decode by (info, fetch[]) and written only for used slots
VkDescriptorSet VulkanBackend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage,
                                            uint32_t slots) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    Lane& l = L();
    if (used == 0) {
        l.draw_resolves[side] = {};
        if (l.empty_stage_set[side] && l.empty_stage_frame[side] == frame_) return l.empty_stage_set[side];
        VkDescriptorSet set = NewSet(draw_layouts_[1 + side]);
        if (!set) return VK_NULL_HANDLE;
        l.empty_stage_set[side] = set;
        l.empty_stage_frame[side] = frame_;
        return set;
    }
    uint32_t fetches[kPsTextures][6];
    for (uint32_t i = 0; i < used; i++) ReadFetch(s, info.textures[i].fetch, fetches[i]);
    uint32_t aniso = app::Get().aniso;
    size_t fetch_bytes = used * sizeof(fetches[0]);
    FetchStageSet& last_f = l.last_fetch_set[side];
    if (last_f.set && last_f.frame == frame_ && last_f.epoch == stage_epoch_ && last_f.info == &info &&
        last_f.aniso == aniso && last_f.used == used && std::memcmp(last_f.fetch, fetches, fetch_bytes) == 0) {
        l.draw_resolves[side] = last_f.resolves;
        return last_f.set;
    }
    uint64_t fh = Hash64(fetches, fetch_bytes,
                         uint64_t(reinterpret_cast<uintptr_t>(&info)) ^ (uint64_t(aniso) << 56));
    FetchStageSet& fentry = l.fetch_sets[side][fh];
    if (fentry.set && fentry.frame == frame_ && fentry.epoch == stage_epoch_ && fentry.info == &info &&
        fentry.aniso == aniso && fentry.used == used && std::memcmp(fentry.fetch, fetches, fetch_bytes) == 0) {
        std::memcpy(last_f.fetch, fetches, fetch_bytes);
        last_f.info = &info;
        last_f.aniso = aniso;
        last_f.frame = frame_;
        last_f.epoch = stage_epoch_;
        last_f.used = used;
        last_f.set = fentry.set;
        last_f.resolves = fentry.resolves;
        l.draw_resolves[side] = fentry.resolves;
        return fentry.set;
    }
    VkImageView views[kPsTextures] = {};
    VkSampler samplers[kPsTextures] = {};
    ResolveShift resolves;
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        const uint32_t* fetch = fetches[i];
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool stacked = StackedFetch(b, t);
        uint32_t dim = FlatFetch(b, t) ? uint32_t(xenos::Dimension::D2) : b.dimension;
        float shift = 0;
        VkImageView view = TextureView(b, fetch, &shift);
        if (!view) {
            view = stacked ? dummy_[3].view : (dim == 3 ? dummy_[2].view : (dim == 2 ? dummy_[1].view : dummy_[0].view));
        }
        views[i] = view;
        bool point = false;
        samplers[i] = Sampler(b, fetch, &point);
        if (shift > 0) {
            resolves.slots |= 1u << i;
            if (point) resolves.point |= 1u << i;
            resolves.shift = shift;
        }
    }
    l.draw_resolves[side] = resolves;
    auto record_fetch = [&](VkDescriptorSet set) {
        std::memcpy(fentry.fetch, fetches, fetch_bytes);
        std::memcpy(last_f.fetch, fetches, fetch_bytes);
        fentry.info = last_f.info = &info;
        fentry.aniso = last_f.aniso = aniso;
        fentry.frame = last_f.frame = frame_;
        fentry.epoch = last_f.epoch = stage_epoch_;
        fentry.used = last_f.used = used;
        fentry.set = last_f.set = set;
        fentry.resolves = last_f.resolves = resolves;
        return set;
    };
    StageSet& last = l.last_stage_set[side];
    if (last.set && last.frame == frame_ && last.epoch == stage_epoch_ && last.used == used &&
        std::memcmp(last.views, views, used * sizeof(VkImageView)) == 0 &&
        std::memcmp(last.samplers, samplers, used * sizeof(VkSampler)) == 0) {
        return record_fetch(last.set);
    }
    uint64_t h = Hash64(views, used * sizeof(VkImageView), Hash64(samplers, used * sizeof(VkSampler), used));
    StageSet& entry = l.stage_sets[side][h];
    if (entry.set && entry.frame == frame_ && entry.epoch == stage_epoch_ && entry.used == used &&
        std::memcmp(entry.views, views, used * sizeof(VkImageView)) == 0 &&
        std::memcmp(entry.samplers, samplers, used * sizeof(VkSampler)) == 0) {
        std::memcpy(last.views, views, used * sizeof(VkImageView));
        std::memcpy(last.samplers, samplers, used * sizeof(VkSampler));
        last.set = entry.set;
        last.frame = frame_;
        last.epoch = stage_epoch_;
        last.used = used;
        return record_fetch(entry.set);
    }
    VkDescriptorSet set = NewSet(draw_layouts_[1 + side]);
    if (!set) return VK_NULL_HANDLE;
    VkDescriptorImageInfo images[kPsTextures];
    VkDescriptorImageInfo sampler_infos[kPsTextures];
    for (uint32_t i = 0; i < used; i++) {
        images[i] = {VK_NULL_HANDLE, views[i], kReadOnly};
        sampler_infos[i] = {samplers[i], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }
    VkWriteDescriptorSet w[2] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.dstSet = set;
        x.descriptorCount = used;
    }
    w[0].dstBinding = 0;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = images;
    w[1].dstBinding = kSpirvSamplerBinding;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = sampler_infos;
    vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
    std::memcpy(entry.views, views, used * sizeof(VkImageView));
    std::memcpy(entry.samplers, samplers, used * sizeof(VkSampler));
    std::memcpy(last.views, views, used * sizeof(VkImageView));
    std::memcpy(last.samplers, samplers, used * sizeof(VkSampler));
    entry.set = last.set = set;
    entry.frame = last.frame = frame_;
    entry.epoch = last.epoch = stage_epoch_;
    entry.used = last.used = used;
    return record_fetch(set);
}

// Draws

void VulkanBackend::FillKeyStates(const State& s, float scale, StateKey& k) const {
    for (uint32_t i = 0; i < 4; i++) k.blend[i] = s.Reg(i == 0 ? kRbBlendControl0 : kRbBlendControl1 + i - 1);
    k.color_mask = s.Reg(kRbColorMask);
    k.color_control = s.Reg(kRbColorControl) & 0x10;
    k.depth_control = PipelineDepthControl(s.Reg(kRbDepthControl));
    uint32_t sr = s.Reg(kRbStencilRefMask);
    if (Bits(k.depth_control, 0, 1)) k.stencil = Bits(sr, 8, 8) | Bits(sr, 16, 8) << 8;
    k.su_mode = s.Reg(kPaSuScModeCntl) & 0x9FFF;
    bool poly_front = Bits(k.su_mode, 11, 1) && !Bits(k.su_mode, 0, 1);
    bool poly_back = Bits(k.su_mode, 12, 1) && !Bits(k.su_mode, 1, 1);
    if (poly_front || poly_back) {
        uint32_t reg = poly_front ? kPaSuPolyOffsetFrontScale : kPaSuPolyOffsetFrontScale + 2;
        // the console's slope is per sixteenth of a guest pixel, the host's per host pixel
        k.poly_offset[0] = s.RegF(reg) / 16 * scale;
        k.poly_offset[1] = s.RegF(reg + 1);
        k.depth_float24 = Bits(s.Reg(kRbDepthInfo), 16, 1);
    }
}

// the colour targets the pixel shader writes and the mask lets through, and the depth target when tested; the
// instance drawing to them opens
bool VulkanBackend::BindTargets(const State& s, const ShaderInfo& ps, Bound& b) {
    uint32_t height = TargetHeight(s);
    Target* rts[kTitleTargets] = {};
    b = {TargetWidth(s), height, scale_};
    bool any = false;
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        if (!(ps.exports >> i & 1) || !Bits(s.Reg(kRbColorMask), 4 * i, 4)) continue;
        rts[i] = ColorTarget(s, i, height);
        any = any || rts[i];
    }
    Target* ds = Bits(s.Reg(kRbDepthControl), 0, 3) ? DepthTarget(s, height) : nullptr;
    if (!any && !ds) return false;
    // targets made or cleared above may have moved the others' instance on: their clears land first
    for (Target* t : rts) {
        if (t) ApplySpanClear(*t);
    }
    if (ds) ApplySpanClear(*ds);
    Image* colors[kColorSlots] = {};
    VkImageView views[kColorSlots] = {};
    for (uint32_t i = 0; i < kTitleTargets; i++) {
        if (!rts[i]) continue;
        if (!b.rt) b.rt = rts[i];
        colors[i] = &rts[i]->img;
        views[i] = TargetView(*rts[i]);
        b.colors[i] = rts[i]->fmt;
    }
    b.ds = ds;
    b.scale = b.rt ? b.rt->scale : ds->scale;
    b.samples = b.rt ? b.rt->samples : ds->samples;
    BeginRendering(colors, views, ds ? &ds->img : nullptr);
    return true;
}

// the title's indices straight into the data chunk, byte order fixed
bool VulkanBackend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max) {
    Lane& l = L();
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    KeptIndices& kept = l.kept_indices[KeptSlot(a.indices, a.count, format)];
    bool match = kept.data == a.indices && kept.count == a.count && kept.format == format;
    bool same = match && kept.epoch == l.upload_epoch;
    bool held = OnRenderThread() && match && kept.data_epoch == data_epoch_ && UnwrittenRange(kept);
    if (a.fenced && (same || held)) {
        if (OnRenderThread()) g_perf.idx_hits++;
        else l.idx_hits++;
        if (held) kept.rewrites = 0;
        min = kept.min;
        max = kept.max;
        l.index_offset = kept.offset;
        return true;
    }
    if (OnRenderThread()) {
        g_perf.idx_misses++;
        g_perf.idx_bytes += a.count * 4ull;
    } else {
        l.idx_misses++;
        l.idx_bytes += a.count * 4ull;
    }
    Alloc ib = TakeData(a.count * 4, 4);
    if (!ib.cpu) return false;
    uint32_t rewrites = match ? kept.rewrites : 0;
    uint64_t src_bytes = uint64_t(a.count) * (a.index32 ? 4u : 2u);
    if (a.fenced) {
        kept = {a.indices, a.count, format, l.upload_epoch, uint32_t(ib.offset), 0, 0,
                OnRenderThread() ? data_epoch_ : 0, false, 0, 0, 0, 0, rewrites};
        if (OnRenderThread() && src_bytes >= 64 && rewrites < kRewritesWatched) {
            WatchRange(kept, a.indices, src_bytes);
        }
    }
    auto* out = reinterpret_cast<uint32_t*>(ib.cpu);
    xenos::Endian e = xenos::Endian(a.index_endian);
    bool swap16 = e == xenos::Endian::Swap8In16;  // of the swaps only 8 in 16 stays within a 16 bit index
    IndexRange r = a.index32 ? CopyIndices32(a.indices, a.count, e, out)
                             : CopyIndices16(a.indices, a.count, swap16, out);
    if (r.min > r.max) return false;
    min = r.min;
    max = r.max;
    l.index_buffer = ib.buffer;
    l.index_offset = ib.offset;
    if (a.fenced) {
        kept.min = min;
        kept.max = max;
    }
    return true;
}

// indices into the data chunk as the host draws them: byte order fixed, fans, quads and loops made lists
bool VulkanBackend::UploadIndices(const DrawArgs& a, VkPrimitiveTopology& topo, uint32_t& count, uint32_t& min,
                                  uint32_t& max) {
    Lane& l = L();
    ChunkRing& data_ring = DataRing();
    count = a.count;
    l.index_buffer = OnRenderThread()
                         ? persistent_data_[data_cur_].buffer
                         : (data_ring.chunks.empty() ? VK_NULL_HANDLE : data_ring.chunks[data_ring.at].buffer);
    D3D_PRIMITIVE_TOPOLOGY direct;
    if (a.indices && DirectTopology(a.prim, direct)) {
        switch (a.prim) {
            case kPrimPointList: topo = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
            case kPrimLineList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
            case kPrimLineStrip: topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
            case kPrimTriangleStrip: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
            default: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        }
        return count && UploadDirectIndices(a, min, max);
    }
    std::vector<uint32_t>& src = l.index_src;
    src.resize(a.count);
    if (a.indices && a.index32) {
        std::memcpy(src.data(), a.indices, size_t(a.count) * 4);
        xenos::SwapEndian(reinterpret_cast<uint8_t*>(src.data()), size_t(a.count) * 4, xenos::Endian(a.index_endian));
    } else if (a.indices) {
        // of the swaps only 8 in 16 stays within a 16 bit index
        bool swap = xenos::Endian(a.index_endian) == xenos::Endian::Swap8In16;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            if (swap) v = __builtin_bswap16(v);
            src[i] = v == 0xFFFF ? 0xFFFFFFFF : v;  // strip cut as the host's 32 bit cut value
        }
    } else {
        for (uint32_t i = 0; i < a.count; i++) src[i] = a.start + i;
    }
    std::vector<uint32_t>& out = l.index_out;
    out.clear();
    switch (a.prim) {
        case kPrimPointList: topo = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        case kPrimLineList: topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case kPrimLineStrip: topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
        case kPrimTriangleStrip: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
        case kPrimLineLoop:
            topo = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            if (!src.empty()) src.push_back(src[0]);
            break;
        case kPrimTriangleFan:
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            for (uint32_t i = 1; i + 1 < src.size(); i++) out.insert(out.end(), {src[0], src[i], src[i + 1]});
            break;
        case kPrimQuadList:
            topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            for (uint32_t i = 0; i + 3 < src.size(); i += 4) {
                out.insert(out.end(), {src[i], src[i + 1], src[i + 2], src[i], src[i + 2], src[i + 3]});
            }
            break;
        case kPrimTriangleList: topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
        default:
            static bool logged = false;
            if (!std::exchange(logged, true)) LOGR("Vulkan: primitive type %u left out", a.prim);
            return false;
    }
    const std::vector<uint32_t>& list = out.empty() ? src : out;
    count = uint32_t(list.size());
    if (!count) return false;
    min = UINT32_MAX;
    max = 0;
    for (uint32_t v : list) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) continue;  // strip cuts
        min = std::min(min, v);
        max = std::max(max, v);
    }
    if (min > max) return false;
    if (OnRenderThread()) {
        g_perf.idx_misses++;
        g_perf.idx_bytes += list.size() * 4ull;
    } else {
        l.idx_misses++;
        l.idx_bytes += list.size() * 4ull;
    }
    Alloc ib = TakeData(list.size() * 4, 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    l.index_buffer = ib.buffer;
    l.index_offset = ib.offset;
    return true;
}

// the vertices the draw reads, copied raw into the data chunk; the vertex shader decodes them
void VulkanBackend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    Lane& l = L();
    std::vector<VertexFetchConstant>& fetch = l.stream_consts;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    auto& copied = l.stream_copies;  // stream and stride to chunk offset of vertex 0
    copied.clear();
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        VertexFetchConstant c = sf.fetch;
        c.format |= sf.endian << 8;
        uint32_t stride = std::max(c.stride, 4u);
        auto key = std::make_pair(sf.data, stride);
        auto it = std::find_if(copied.begin(), copied.end(), [&](const auto& c) { return c.first == key; });
        if (it == copied.end()) {
            // a fetch at an index the shader computed may read any vertex of its stream; the rest read the draw's
            bool anywhere = false;
            for (size_t j = 0; j < vs.fetches.size(); j++) {
                anywhere = anywhere || (vs.fetches[j].anywhere && a.streams[j].data == sf.data);
            }
            int64_t low = anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
            int64_t high = anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
            uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
            uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
            uint64_t bytes = end > first ? end - first : 0;
            KeptVertices& kept = l.kept_vertices[KeptSlot(sf.data, first, end)];
            bool match = kept.data == sf.data && kept.first == first && kept.end == end;
            bool same = match && kept.epoch == l.upload_epoch;
            bool held = OnRenderThread() && match && kept.data_epoch == data_epoch_ && UnwrittenRange(kept);
            if (a.fenced && (same || held)) {
                if (OnRenderThread()) g_perf.vtx_hits++;
                else l.vtx_hits++;
                if (held) kept.rewrites = 0;
                copied.emplace_back(key, uint32_t(kept.offset - first));
            } else {
                if (OnRenderThread()) {
                    g_perf.vtx_misses++;
                    g_perf.vtx_bytes += bytes;
                } else {
                    l.vtx_misses++;
                    l.vtx_bytes += bytes;
                }
                Alloc v = TakeData(std::max<uint64_t>(bytes, 16), ssbo_align_);
                const uint8_t* from = sf.data + (first - sf.first);
                if (a.fenced && v.cpu) {
                    uint32_t rewrites = match ? kept.rewrites : 0;
                    kept = {sf.data, first, end, l.upload_epoch, uint32_t(v.offset),
                            OnRenderThread() ? data_epoch_ : 0, false, 0, 0, 0, 0, rewrites};
                    if (OnRenderThread() && bytes >= 64 && rewrites < kRewritesWatched) {
                        WatchRange(kept, from, bytes);
                    }
                }
                if (bytes && v.cpu) std::memcpy(v.cpu, from, size_t(bytes));
                copied.emplace_back(key, uint32_t(v.offset - first));
            }
            it = copied.end() - 1;
        }
        c.address += it->second;
        fetch[k] = c;
    }
    BindBuffer(kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

// a small constant buffer: the last upload again while its bytes hold
void VulkanBackend::BindBuffer(uint32_t slot, const void* data, uint32_t size) {
    Lane& l = L();
    Held& h = l.held[slot];
    bool same = h.epoch == l.const_epoch_now && h.bytes.size() == size && std::memcmp(h.bytes.data(), data, size) == 0;
    if (!same) {
        Alloc a = Take(ConstsRing(), size, ubo_align_, kCbRange[slot]);
        if (a.cpu) std::memcpy(a.cpu, data, size);
        auto* p = static_cast<const uint8_t*>(data);
        h.bytes.assign(p, p + size);
        h.offset = uint32_t(a.offset);
        h.epoch = l.const_epoch_now;
    }
    l.offsets[slot] = h.offset;
}

// a stage's float constants: only the blocks its shader reads are compared and swapped into the chunk; an upload is
// kept while it holds every block a draw reads. Constants from 0 to the last block read go up, the others unread
void VulkanBackend::BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;  // two constants, a bit of read
    Lane& l = L();
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t slot = side == 0 ? kCbFloats : kCbPsFloats;
    uint64_t(&held)[2] = l.const_held[side];
    bool same = l.const_valid[side] && l.const_epoch[side] == l.const_epoch_now && !(read[0] & ~held[0]) &&
                !(read[1] & ~held[1]);
    for (uint32_t w = 0; w < 2 && same; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(l.const_last[side] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        uint32_t hi = 0;
        if (read[0] | read[1]) hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
        uint32_t end = std::max(hi * kBlock, kBlock);
        Alloc a = Take(ConstsRing(), end, ubo_align_, kConstBytes);
        for (uint32_t w = 0; w < 2 && a.cpu; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    uint32_t v = Be32(be + at + i);
                    std::memcpy(a.cpu + at + i, &v, 4);
                }
                std::memcpy(l.const_last[side] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        l.const_offset[side] = uint32_t(a.offset);
        l.const_valid[side] = true;
        l.const_epoch[side] = l.const_epoch_now;
    }
    l.offsets[slot] = l.const_offset[side];
}

// float, bool and loop constants come big endian from the title's banks: swapped as they go up
void VulkanBackend::BindConstants(const State& s, const DrawConstants& c) {
    static const uint64_t kNone[2] = {};
    static const uint64_t kAll[2] = {~0ull, ~0ull};
    BindFloats(ShaderStage::Vertex, s.consts, s.vs->info.constants);
    bool all_ps = ext_ && ext_->NeedsConstants();
    BindFloats(ShaderStage::Pixel, s.consts + kConstBytes, all_ps ? kAll : (s.ps ? s.ps->info.constants : kNone));
    uint32_t flow[sizeof(FlowConstants) / 4];
    for (uint32_t i = 0; i < 8; i++) flow[i] = Be32(s.bools + i * 4);
    for (uint32_t i = 0; i < 32; i++) flow[8 + i] = Be32(s.loops + i * 4);
    BindBuffer(kCbFlow, flow, sizeof(flow));
    BindBuffer(kCbDraw, &c, sizeof(c));
}

// set 0 over the constant and data chunks in use, written once for each pair
VkDescriptorSet VulkanBackend::DrawSet() {
    Lane& l = L();
    ChunkRing& cr = ConstsRing();
    VkBuffer consts = cr.chunks[cr.at].buffer;
    VkBuffer data = OnRenderThread() ? persistent_data_[data_cur_].buffer : DataRing().chunks[DataRing().at].buffer;
    if (!data) return VK_NULL_HANDLE;
    if (l.draw_set && l.draw_set_buffers[0] == consts && l.draw_set_buffers[1] == data) return l.draw_set;
    VkDescriptorSet set = NewSet(draw_layouts_[0]);
    if (!set) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo buffers[kDrawBuffers];
    for (uint32_t i = 0; i < kDrawBuffers; i++) buffers[i] = {consts, 0, kCbRange[i]};
    VkDescriptorBufferInfo vertices{data, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {};
    for (VkWriteDescriptorSet& x : w) {
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.dstSet = set;
    }
    w[0].dstBinding = 0;
    w[0].descriptorCount = kDrawBuffers;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w[0].pBufferInfo = buffers;
    w[1].dstBinding = kSpirvVertexBinding;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &vertices;
    vkUpdateDescriptorSets(device_, 2, w, 0, nullptr);
    l.draw_set = set;
    l.draw_set_buffers[0] = consts;
    l.draw_set_buffers[1] = data;
    return set;
}

// RB_DEPTHCONTROL: stencil 0, z 1, z write 2, z func 4, back stencil 7, stencil func, fail, pass, z fail from 8, the
// back face's from 20. PA_SU_SC_MODE_CNTL: cull front 0, back 1, clockwise front 2, offsets 11 and 12
void VulkanBackend::SetDynamicState(const State& s, const StateKey& k, const Bound& b, VkPrimitiveTopology topo) {
    Lane& l = L();
    VkCommandBuffer cmd = Cmd();
    float vw = std::ceil(b.w * b.scale);
    float vh = std::ceil(b.h * b.scale);
    VkViewport vp{0, vh, vw, -vh, 0, 1};
    if (Latch(l.binds.viewport, vp)) vkCmdSetViewport(cmd, 0, 1, &vp);
    RECT sr = HostRect(GuestScissor(s, b.w, b.h), b.scale);
    VkRect2D sc = Rect2D(sr);
    if (Latch(l.binds.scissor, sc)) vkCmdSetScissor(cmd, 0, 1, &sc);
    float factor[4];
    for (uint32_t i = 0; i < 4; i++) factor[i] = s.RegF(kRbBlendRed + i);
    if (Latch(l.binds.blend_factor, factor)) vkCmdSetBlendConstants(cmd, factor);
    uint32_t c = k.depth_control;
    uint32_t stencil[3] = {Bits(s.Reg(kRbStencilRefMask), 0, 8), Bits(k.stencil, 0, 8), Bits(k.stencil, 8, 8)};
    if (Latch(l.binds.stencil, stencil)) {
        vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0]);
        vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[1]);
        vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil[2]);
    }
    uint32_t depth[4] = {Bits(c, 1, 1), Bits(c, 2, 1), uint32_t(ReversedCompare(Bits(c, 4, 3))), Bits(c, 0, 1)};
    if (Latch(l.binds.depth, depth)) {
        vkCmdSetDepthTestEnable(cmd, depth[0]);
        vkCmdSetDepthWriteEnable(cmd, depth[1]);
        vkCmdSetDepthCompareOp(cmd, VkCompareOp(depth[2]));
        vkCmdSetStencilTestEnable(cmd, depth[3]);
    }
    for (uint32_t face = 0; face < 2; face++) {
        uint32_t at = face == 1 && Bits(c, 7, 1) ? 20 : 8;
        uint32_t ops[4] = {Bits(c, at + 3, 3), Bits(c, at + 6, 3), Bits(c, at + 9, 3), Bits(c, at, 3)};
        if (!Latch(l.binds.stencil_ops[face], ops)) continue;
        VkStencilFaceFlags which = face == 0 ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_BACK_BIT;
        vkCmdSetStencilOp(cmd, which, StencilOp(ops[0]), StencilOp(ops[1]), StencilOp(ops[2]), Compare(ops[3]));
    }
    uint32_t m = k.su_mode;
    VkCullModeFlags cull = Bits(m, 0, 1) ? VK_CULL_MODE_FRONT_BIT : (Bits(m, 1, 1) ? VK_CULL_MODE_BACK_BIT : 0);
    // with y flipped a counterclockwise front stays counterclockwise in Vulkan's framebuffer
    VkFrontFace front = Bits(m, 2, 1) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    uint32_t raster[2] = {uint32_t(cull), uint32_t(front)};
    if (Latch(l.binds.raster, raster)) {
        vkCmdSetCullMode(cmd, cull);
        vkCmdSetFrontFace(cmd, front);
    }
    bool poly_front = Bits(m, 11, 1) && !Bits(m, 0, 1);
    bool poly_back = Bits(m, 12, 1) && !Bits(m, 1, 1);
    bool biased = poly_front || poly_back;
    float constant = 0;
    float slope = 0;
    if (biased) {
        // Round non-zero guest polygon offsets up to host D32_FLOAT ULPs (D24FS8 in multiples of 8); negated for reversed depth
        constexpr float kUnorm24 = float((1u << 24) - 1);
        constexpr float kFloat24 = float(1u << 21);  // (1 << (21 + 3)) / 8
        float mag = std::fabs(k.poly_offset[1]);
        int32_t ulps = int32_t(std::ceil(mag * (k.depth_float24 ? kFloat24 : kUnorm24)));
        if (k.depth_float24) ulps <<= 3;
        if (k.poly_offset[1] < 0.0f) ulps = -ulps;
        constant = float(-ulps);
        slope = -k.poly_offset[0];
    }
    float bias[3] = {biased ? 1.0f : 0.0f, constant, slope};
    if (Latch(l.binds.bias, bias)) {
        vkCmdSetDepthBiasEnable(cmd, biased);
        vkCmdSetDepthBias(cmd, bias[1], 0, bias[2]);
    }
    bool strip = topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    uint32_t topology[2] = {uint32_t(topo), uint32_t(strip)};
    if (Latch(l.binds.topology, topology)) {
        vkCmdSetPrimitiveTopology(cmd, topo);
        vkCmdSetPrimitiveRestartEnable(cmd, strip);
    }
}

// the draw state set since is set again by the next draw
void VulkanBackend::Unbind() { L().binds = {}; }

// a pipeline's topology class: points, lines or triangles
VkPrimitiveTopology TopologyClass(VkPrimitiveTopology t) {
    if (t == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) return t;
    if (t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST || t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) {
        return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    }
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

void VulkanBackend::TexFlags(const State& s, const ShaderInfo& info, ShaderStage, uint8_t flags[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool resolve = FindResolved(t, info.textures[i]) != nullptr;
        ext_->Sampled(t, resolve, 0, flags[i]);
    }
}

void VulkanBackend::Prepare(const State& s) {
    if (!s.vs || !s.consts || !s.fetch) return;
    static const ShaderInfo kNoPixelShader;
    PrepareTargetCache cur{
        true,
        s.Reg(kRbSurfaceInfo),
        {ColorInfo(s, 0), ColorInfo(s, 1), ColorInfo(s, 2), ColorInfo(s, 3)},
        s.Reg(kRbDepthInfo),
        s.Reg(kRbColorMask),
        s.Reg(kRbDepthControl),
        s.Reg(kPaScWindowScissorBr),
        s.tiled_width,
        s.tiled_height,
        (s.ps ? s.ps->info.exports : 0u) & 0xFu,
    };
    if (!prepare_target_.valid || std::memcmp(&prepare_target_, &cur, sizeof(cur)) != 0) {
        Bound b;
        BindTargets(s, s.ps ? s.ps->info : kNoPixelShader, b);
        prepare_target_ = cur;
    }
    PrepareTextures(s, s.vs->info, ShaderStage::Vertex, kVsTextures);
    if (s.ps) PrepareTextures(s, s.ps->info, ShaderStage::Pixel, kPsTextures);
}

void VulkanBackend::PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        PreparedSlot& p = prepared_[stage == ShaderStage::Vertex ? 0 : 1][i];
        if (p.binding == &b && std::memcmp(p.fetch, fetch, sizeof(fetch)) == 0) {
            if (p.img) Transition(*p.img, kReadOnly);
            continue;
        }
        struct BatchTexKey {
            uint32_t fetch[6];
            uint8_t dim, mag, min, mip, aniso;
            uint8_t pad[3] = {};
        } bkey{{fetch[0], fetch[1], fetch[2], fetch[3], fetch[4], fetch[5]},
               b.dimension, b.mag, b.min, b.mip, b.aniso};
        PreparedBatchEntry& batch_entry = prepared_batch_[Hash64(&bkey, sizeof(bkey)) & 511];
        if (batch_entry.epoch == prepare_epoch_ && batch_entry.dim == b.dimension && batch_entry.mag == b.mag &&
            batch_entry.min == b.min && batch_entry.mip == b.mip && batch_entry.aniso == b.aniso &&
            std::memcmp(batch_entry.fetch, fetch, sizeof(fetch)) == 0) {
            continue;
        }
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        Image* img = nullptr;
        if (Resolved* r = FindResolved(t, b)) {
            img = &r->img;
            Transition(*img, kReadOnly);
        } else if (Texture* tex = FrameTexture(fetch, t)) {
            if (tex->swap) tex = tex->swap;
            img = &tex->img;
        }
        Sampler(b, fetch);
        p.binding = &b;
        std::copy(fetch, fetch + 6, p.fetch);
        p.img = img;
        batch_entry.epoch = prepare_epoch_;
        std::copy(fetch, fetch + 6, batch_entry.fetch);
        batch_entry.dim = b.dimension;
        batch_entry.mag = b.mag;
        batch_entry.min = b.min;
        batch_entry.mip = b.mip;
        batch_entry.aniso = b.aniso;
    }
}

size_t VulkanBackend::DrawBatchLanes(size_t) const {
    // Keep all draws on the render thread in a single render pass & single vkQueueSubmit2 per frame:
    // avoids 6x MSAA 8x CB/DB render-pass splits, mid-frame WDDM submits, and per-lane upload duplication.
    return 1;
}

void VulkanBackend::DrawBatchRun(size_t count, size_t lanes,
                                 const std::function<const State*(size_t)>& prepare_state,
                                 const std::function<void(size_t, size_t, size_t)>& record_lane) {
    lanes = std::min<size_t>(lanes, kLanes - 1);
    if (lanes < 2 || (ext_ && !ext_->SupportsDrawBatch()) || cap_ || !open_queries_.empty()) {
        for (size_t i = 0; i < count; i++) prepare_state(i);
        record_lane(0, 0, count);
        return;
    }
    const bool perf = PerfActive();
    ScopedTimer total_timer(g_perf.draw_ns, perf);
    if (perf) g_perf.batch_draws += uint32_t(count);
    for (auto& stage : prepared_) std::fill(std::begin(stage), std::end(stage), PreparedSlot{});
    prepare_target_.valid = false;
    prepare_epoch_++;
    {
        ScopedTimer prep_timer(g_perf.prepare_ns, perf);
        for (size_t i = 0; i < count; i++) {
            if (const State* s = prepare_state(i)) Prepare(*s);
        }
    }
    EndRendering();
    uint32_t fi = uint32_t(frame_ % kFrames);
    lane_pool_.Run(lanes, [&](size_t i) {
        Lane& lane = *lanes_[i + 1];
        t_lane_ = &lane;
        FrameLane& fl = lane.frames[fi];
        if (fl.used == fl.buffers.size()) {
            VkCommandBuffer cb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = fl.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            vkAllocateCommandBuffers(device_, &ai, &cb);
            fl.buffers.push_back(cb);
        }
        fl.cmd = fl.buffers[fl.used++];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(fl.cmd, &bi);
        lane.binds = {};
        lane.rendering = false;
        std::fill(std::begin(lane.open), std::end(lane.open), nullptr);
        std::fill(std::begin(lane.open_views), std::end(lane.open_views), VK_NULL_HANDLE);
        lane.attachments_written = true;
        record_lane(i, i * count / lanes, (i + 1) * count / lanes);
        EndRendering();
        vkEndCommandBuffer(fl.cmd);
        t_lane_ = nullptr;
    });
    for (size_t i = 0; i < lanes; i++) {
        Lane& lane = *lanes_[i + 1];
        g_perf.draws += lane.draws;
        lane.draws = 0;
        g_perf.fences += lane.fences;
        lane.fences = 0;
        g_perf.chunks += lane.chunks;
        lane.chunks = 0;
        g_perf.sets += lane.sets;
        lane.sets = 0;
        g_perf.upload_bytes += lane.upload_bytes;
        lane.upload_bytes = 0;
        g_perf.vtx_bytes += lane.vtx_bytes;
        lane.vtx_bytes = 0;
        g_perf.idx_bytes += lane.idx_bytes;
        lane.idx_bytes = 0;
        g_perf.vtx_hits += lane.vtx_hits;
        lane.vtx_hits = 0;
        g_perf.vtx_misses += lane.vtx_misses;
        lane.vtx_misses = 0;
        g_perf.idx_hits += lane.idx_hits;
        lane.idx_hits = 0;
        g_perf.idx_misses += lane.idx_misses;
        lane.idx_misses = 0;
    }
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.upload);
    vkEndCommandBuffer(f.cmd);
    VkCommandBufferSubmitInfo cbs[kLanes + 1] = {};
    cbs[0] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.upload, 0};
    cbs[1] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.cmd, 0};
    for (size_t i = 0; i < lanes; i++) {
        cbs[2 + i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, lanes_[i + 1]->frames[fi].cmd, 0};
    }
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, ++value_,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = uint32_t(lanes + 2);
    si.pCommandBufferInfos = cbs;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &signal;
    VkResult r = vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && !lost_.exchange(true)) LOGE("Vulkan: submit failed (%d), the GPU is lost", int(r));
    f.value = value_;
    Begin();
    lanes_[0]->attachments_written = true;
}

void VulkanBackend::Draw(const State& s, const DrawArgs& a) {
    if (!s.vs || !s.consts || !s.fetch || !a.count) return;
    // a cull of both faces draws nothing
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return;
    Lane& l = L();
    const bool perf = PerfActive() && OnRenderThread();
    ScopedTimer draw_timer(g_perf.draw_ns, perf);
    struct ExtDrawGuard {
        Extension* ext;
        ~ExtDrawGuard() {
            if (ext) ext->EndDraw();
        }
    } ext_guard{ext_};
    if (ext_) ext_->BeginDraw(s);
    ShaderOptions vs_opt;
    std::copy(std::begin(s.link.export_map), std::end(s.link.export_map), vs_opt.export_map);
    ShaderOptions ps_opt;
    ps_opt.vpos_reg = s.link.vpos_reg;
    ps_opt.alpha_test = Bits(s.Reg(kRbColorControl), 3, 1) && Bits(s.Reg(kRbColorControl), 0, 3) != 7;
    Classify3DFetches(s, s.vs->info, vs_opt.flat, vs_opt.stacked);
    if (s.ps) Classify3DFetches(s, s.ps->info, ps_opt.flat, ps_opt.stacked);
    if (ext_ && ext_->NeedsSampled() && s.ps) TexFlags(s, s.ps->info, ShaderStage::Pixel, ps_opt.tex_flags);
    Variant* vs = EnsureVariant(s.vs, vs_opt);
    // no pixel shader: a depth only draw
    Variant* ps = s.ps ? EnsureVariant(s.ps, ps_opt) : nullptr;
    if (!vs || (s.ps && !ps) || (!vs->info.fetches.empty() && !a.streams)) return;
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;

    // the draw's uploads fit before either chunk moves on
    ReserveData(kDrawData);
    Take(ConstsRing(), 0, 1, kDrawConsts);
    if (a.fences != l.draw_fences) {
        l.draw_fences = a.fences;
        l.upload_epoch++;
        if (OnRenderThread()) g_perf.fences++;
        else l.fences++;
    }
    VkPrimitiveTopology topo;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    {
        ScopedTimer idx_timer(g_perf.idx_ns, perf);
        if (!UploadIndices(a, topo, count, min, max)) return;
    }
    {
        ScopedTimer vtx_timer(g_perf.vtx_ns, perf);
        UploadStreams(a, vs->info, min, max);
    }
    // textures before the targets: their barriers end the instance the targets open
    VkDescriptorSet vs_set = VK_NULL_HANDLE;
    VkDescriptorSet ps_set = VK_NULL_HANDLE;
    {
        ScopedTimer tex_timer(g_perf.tex_ns, perf);
        vs_set = BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
        ps_set = BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
    }
    StateKey k;
    Bound bound;
    if (!vs_set || !ps_set || !BindTargets(s, ps_info, bound)) return;
    // saving the last target drew passes over what this draw set
    if (cap_ && bound.rt && CapStep(bound.rt)) {
        vs_set = BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
        ps_set = BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
        BindTargets(s, ps_info, bound);
    }
    FillKeyStates(s, bound.scale, k);
    GpuPassMark(bound.rt ? (bound.ds ? GpuPass::Scene : GpuPass::Color) : GpuPass::Shadow,
                uint64_t(uintptr_t(bound.rt)) ^ uint64_t(uintptr_t(bound.ds)) * 31,
                uint32_t(std::ceil(bound.w * bound.scale)), uint32_t(std::ceil(bound.h * bound.scale)));
    if (!bound.ds) k.depth_control = 0;
    DrawConstants c{};
    FillDrawConstants(s, bound.w, bound.h, bound.scale, c);
    c.base_vertex = a.base_vertex;
    bool tested = Bits(s.Reg(kRbDepthControl), 0, 2) != 0;
    c.resolved_ps = l.draw_resolves[1].slots;
    c.resolve_shift = l.draw_resolves[1].shift;
    c.point_ps = tested ? 0 : l.draw_resolves[1].point;
    if (ext_ && ext_->NeedsConstants()) ext_->Constants(nullptr, c.ext, nullptr, 0);
    {
        ScopedTimer const_timer(g_perf.const_ns, perf);
        BindConstants(s, c);
    }
    VkDescriptorSet draw_set = DrawSet();
    if (!draw_set) return;

    PipelineKey pk;
    pk.vs = vs;
    pk.ps = ps;
    std::copy(std::begin(k.blend), std::end(k.blend), pk.blend);
    pk.color_mask = k.color_mask;
    pk.alpha_to_coverage = Bits(k.color_control, 4, 1);
    std::copy(std::begin(bound.colors), std::end(bound.colors), pk.colors);
    pk.depth = bound.ds ? kDepthFormat : VK_FORMAT_UNDEFINED;
    pk.samples = bound.samples;
    pk.topology = uint32_t(TopologyClass(topo));
    pk.wireframe = wireframe_ && Bits(k.su_mode, 3, 2) && Bits(k.su_mode, 5, 3) == 1;
    VkPipeline pipeline = EnsurePipeline(pk);
    if (!pipeline) return;
    if (OnRenderThread()) g_perf.draws++;
    else l.draws++;

    VkCommandBuffer cmd = Cmd();
    if (Latch(l.binds.pipeline, pipeline)) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    SetDynamicState(s, k, bound, topo);
    VkDescriptorSet sets[3] = {draw_set, vs_set, ps_set};
    bool sets_changed = Latch(l.binds.sets, sets);
    if (Latch(l.binds.offsets, l.offsets) || sets_changed) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout_, 0, 3, sets, kDrawBuffers,
                                l.offsets);
    }
    bool buffer_changed = Latch(l.binds.index_buffer, l.index_buffer);
    if (Latch(l.binds.index_offset, l.index_offset) || buffer_changed) {
        vkCmdBindIndexBuffer(cmd, l.index_buffer, l.index_offset, VK_INDEX_TYPE_UINT32);
    }
    uint32_t query = OnRenderThread() ? BeginCountedDraw() : UINT32_MAX;
    vkCmdDrawIndexed(cmd, count, 1, 0, 0, 0);
    if (OnRenderThread()) EndCountedDraw(query);
    l.binds.valid = true;
    if (bound.ds && bound.ds->width >= guest_w_ && bound.ds->height > 0 && (s.Reg(kRbDepthControl) & 0x6) != 0) {
        last_scene_ds_.store(bound.ds, std::memory_order_release);
    }
    if (ext_ && ext_->PreHudPostProcess() && bound.rt) {
        GpuPassMark(GpuPass::Post, 0, 0, 0);
        RunPreHudPostProcess(bound.rt);
    }
    if (cap_) {
        uint32_t rt = bound.rt ? bound.rt->surface.base : 0;
        uint32_t ds = bound.ds ? bound.ds->surface.base : 0;
        std::fprintf(cap_, "%04u draw prim %u count %u into %ux%u rt %u ds %u vs %p ps %p\n", cap_i_++, a.prim,
                     count, bound.w, bound.h, rt, ds, static_cast<const void*>(vs), static_cast<const void*>(ps));
        CapState(cap_, s);
        CapShader(s.vs, vs_opt, vs);
        if (s.ps) CapShader(s.ps, ps_opt, ps);
        CapConstants(cap_, "vs", s.consts, vs->info);
        CapConstants(cap_, "ps", s.consts + kConstBytes, ps_info);
        CapStreams(cap_, a, vs->info, min, max);
        for (uint32_t i = 0; i < ps_info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, ps_info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, ps_info.textures[i]) != nullptr;
            std::fprintf(cap_, "     tex %u at %08X format %u %ux%u%s\n", i, t.base, uint32_t(t.format), t.width,
                         t.height, resolve ? " resolve" : "");
            CapFetch(cap_, fetch, t);
        }
    }
}

// D3D Clear, within the scissor: a whole target clear also clears the targets its EDRAM range holds
void VulkanBackend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                          const Rect* rect) {
    ScopedTimer res_timer(g_perf.resolve_ns);
    g_perf.clears++;
    uint32_t height = TargetHeight(s);
    uint32_t width = TargetWidth(s);
    Rect r = GuestScissor(s, width, height);
    if (rect) {
        r = {std::max(r.x1, rect->x1), std::max(r.y1, rect->y1), std::min(r.x2, rect->x2), std::min(r.y2, rect->y2)};
    }
    if (r.x1 >= r.x2 || r.y1 >= r.y2) return;
    bool whole = r.x1 == 0 && r.y1 == 0 && r.x2 == int32_t(width) && r.y2 == int32_t(height);
    if (cap_) {
        std::fprintf(cap_, "%04u clear flags %X colour %g %g %g %g z %g stencil %u rect %d %d %d %d\n", cap_i_++, flags,
                     color[0], color[1], color[2], color[3], z, stencil, r.x1, r.y1, r.x2, r.y2);
        CapState(cap_, s);
    }
    auto clear = [&](Target* t, uint32_t which) {
        if (!t) return;
        if (cap_ && !t->depth) CapStep(t);
        RECT host = HostRect(r, t->scale);
        ClearTarget(*t, which, color, z, uint8_t(stencil), whole ? nullptr : &host);
        if (whole) ClearSpan(*t, which, color, z, uint8_t(stencil));
    };
    for (uint32_t i = 0; i < 4; i++) {
        if (flags >> i & 1) clear(ColorTarget(s, i, height), 1u << i);
    }
    if (flags & (kClearZ | kClearStencil)) clear(DepthTarget(s, height), flags & (kClearZ | kClearStencil));
}

// D3D Resolve: the target's rect to the texture at dst_base, held on the host and read in place of guest memory
void VulkanBackend::Resolve(const State& s, const ResolveArgs& r) {
    ScopedTimer res_timer(g_perf.resolve_ns);
    GpuPassMark(GpuPass::Resolve, 0, 0, 0);
    g_perf.resolves++;
    uint32_t height = std::max<uint32_t>(TargetHeight(s), uint32_t(r.rect.y2));
    Target* src = r.source < 4 ? ColorTarget(s, r.source, height) : DepthTarget(s, height);
    if (src) ApplySpanClear(*src);
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(r.dst_format));
    if (src && cap_) {
        if (r.dst_faces > 1) {
            std::fprintf(cap_, "%04u resolve %s %u to %08X format %u slice %u/%u\n", cap_i_,
                         src->depth ? "depth" : "colour", src->surface.base, r.dst_base, r.dst_format, r.dst_face,
                         r.dst_faces);
        } else {
            std::fprintf(cap_, "%04u resolve %s %u to %08X format %u\n", cap_i_, src->depth ? "depth" : "colour",
                         src->surface.base, r.dst_base, r.dst_format);
        }
        std::fprintf(cap_, "     rect %d %d %d %d at %d %d bias %d clear %X colour %g %g %g %g z %g\n", r.rect.x1,
                     r.rect.y1, r.rect.x2, r.rect.y2, r.dst_x, r.dst_y, r.exp_bias, r.clear, r.clear_color[0],
                     r.clear_color[1], r.clear_color[2], r.clear_color[3], r.clear_z);
        CapState(cap_, s);
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_resolve_%08X", cap_i_++, r.dst_base);
        CapSave(*src, name);
    }
    if (src && fi.block == 1 && fi.convert != xenos::Convert::Unsupported && Vk(fi.host) != VK_FORMAT_UNDEFINED) {
        uint32_t w = std::max(r.dst_pitch, 1u);
        uint32_t h = std::max(r.dst_height, 1u);
        DXGI_FORMAT resolve_fmt = fi.host;
        if (!src->depth && src->fmt == VK_FORMAT_R16G16B16A16_SFLOAT &&
            Vk(ColorFormat(src->surface.format)) != src->fmt && fi.host == DXGI_FORMAT_R8G8B8A8_UNORM &&
            cpu_reads_.find(r.dst_base) == cpu_reads_.end()) {
            resolve_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        }
        Resolved& dst =
            EnsureResolved(ResolvedKey(r.dst_base, 0), resolve_fmt, w, h, src->scale, r.dst_faces, r.dst_cube);
        dst.copied = -1;
        dst.depth = src->depth;
        if (dst.img.image) {
            CopyResolve(*src, dst, r);
            stage_epoch_++;
            if (src->depth && w >= guest_w_ && h >= guest_h_) {
                last_resolved_depth_.store(&dst, std::memory_order_release);
            }
        }
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (src) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("Vulkan: resolve to format %u left out", r.dst_format);
    }
    // the copy clears only the rect it copied, as a title resolving tile by tile needs
    if (src && r.clear) {
        const Rect& c = r.rect;
        bool whole = c.x1 <= 0 && c.y1 <= 0 && c.x2 >= int32_t(TargetWidth(s)) && c.y2 >= int32_t(height);
        RECT host = HostRect(c, src->scale);
        uint8_t stencil = uint8_t(r.clear_stencil);
        ClearTarget(*src, r.clear, r.clear_color, r.clear_z, stencil, whole ? nullptr : &host);
        if (whole) ClearSpan(*src, r.clear, r.clear_color, r.clear_z, stencil);
    }
}

bool Fits(const Resolved& r, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, bool cube, float scale) {
    return r.img.image && r.format == format && r.width == w && r.height == h && r.faces == faces && r.cube == cube &&
           r.scale == scale;
}

// the host texture read in place of guest memory; an address taking turns between formats or sizes (a depth and a
// colour resolve to one address each frame) keeps its other textures instead of making them every time
Resolved& VulkanBackend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                                        uint32_t faces, bool cube) {
    constexpr size_t kSpares = 8;
    scale = EdgeScale(scale, w, h);
    Resolved& dst = resolved_[key];
    if (Fits(dst, format, w, h, faces, cube, scale)) return dst;
    for (auto it = spare_resolved_.find(key); it != spare_resolved_.end() && it->first == key;) {
        auto next = std::next(it);
        if (it->second.scale != scale) {
            DropSpare(it);
        } else if (Fits(it->second, format, w, h, faces, cube, scale)) {
            std::swap(dst, it->second);
            return dst;
        }
        it = next;
    }
    if (dst.img.image) {
        if (spare_resolved_.count(key) == kSpares) DropSpare(spare_resolved_.find(key));
        spare_resolved_.emplace(key, std::move(dst));
        dst = {};
    }
    dst.format = format;
    dst.width = w;
    dst.height = h;
    dst.faces = faces;
    dst.cube = cube;
    dst.scale = scale;
    ImageDesc d;
    d.format = Vk(format);
    d.w = std::max(uint32_t(std::ceil(w * scale)), 1u);
    d.h = std::max(uint32_t(std::ceil(h * scale)), 1u);
    d.layers = faces;
    d.cube = cube;
    d.usage = kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!CreateImage(d, dst.img)) dst.img = {};
    return dst;
}

void VulkanBackend::DropResolvedImage(Resolved& r) { Retire(r.img); }

void VulkanBackend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) {
    DropResolvedImage(it->second);
    spare_resolved_.erase(it);
}

// guest memory at base is read again
void VulkanBackend::DropResolved(uint32_t base) {
    std::erase_if(resolved_, [&](auto& entry) {
        if (uint32_t(entry.first) != base) return false;
        if (last_resolved_depth_.load(std::memory_order_relaxed) == &entry.second) {
            last_resolved_depth_.store(nullptr, std::memory_order_release);
        }
        DropResolvedImage(entry.second);
        return true;
    });
    std::erase_if(spare_resolved_, [&](auto& entry) {
        if (uint32_t(entry.first) != base) return false;
        DropResolvedImage(entry.second);
        return true;
    });
    stage_epoch_++;
}

// D3DX copies through guest memory: a resolve's copy is made here and kept like the resolve, any other copy leaves
// the destination to guest memory
void VulkanBackend::Copy(const CopyArgs& c) {
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    auto from = resolved_.find(ResolvedKey(src.base, 0));
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (src.mip_min || from == resolved_.end() || !from->second.img.image ||
        fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // a block compressed destination is held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    if (Vk(host) == VK_FORMAT_UNDEFINED) return;
    Rect sr = c.src_rect;
    if (sr.x2 <= sr.x1 || sr.y2 <= sr.y1) sr = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect dr = c.dst_rect;
    if (dr.x2 <= dr.x1 || dr.y2 <= dr.y1) dr = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    float scale = from->second.scale;
    Resolved& out = EnsureResolved(ResolvedKey(dst.base, 0), host, dst.width, dst.height, scale);
    out.copied = int32_t(dst.format);
    out.depth = false;
    if (out.img.image) {
        CopyResolved(resolved_[ResolvedKey(src.base, 0)], out, sr, dr);
        stage_epoch_++;
    }
}

// from's rect over to's, filtered as D3DX's linear and box filters do
void VulkanBackend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    float w = float(from.width);
    float h = float(from.height);
    PassConstants c;
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    std::copy(std::begin(uv), std::end(uv), c.rect);
    c.opts[1] = 1;  // alpha kept
    c.opts[2] = 1;  // one tap
    c.opts[3] = 1;
    float x1 = std::floor(dst.x1 * to.scale);
    float y1 = std::floor(dst.y1 * to.scale);
    float x2 = std::ceil(dst.x2 * to.scale);
    float y2 = std::ceil(dst.y2 * to.scale);
    VkViewport vp{x1, y1, x2 - x1, y2 - y1, 0, 1};
    RECT sc{0, 0, LONG(to.img.w), LONG(to.img.h)};
    Transition(from.img, kReadOnly);
    VkImageView source = View(from.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle);
    RunPass(Pass::Blit, to.img, to.img.attach, to.img.format, source, c, vp, sc);
}

// a lock: resolves to the texture are read back from now on, when the host holds its texels as the guest's bytes
void VulkanBackend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool same_bytes = fi.block == 1 && fi.convert == xenos::Convert::None && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

// a resolve the CPU reads: its host texels into the next staging buffer, unless the GPU is a whole ring behind
void VulkanBackend::ReadBackResolve(CpuRead& read, Resolved& from) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    // another texture took the address
    if (read.value[slot] || !from.img.image || from.faces != 1 || xenos::Info(t.format).host != from.format) return;
    uint32_t texel = TexelBytes(from.img.format);
    VkDeviceSize bytes = VkDeviceSize(from.img.w) * from.img.h * texel;
    Buffer& staging = read.staging[slot];
    if (staging.size < bytes) {
        Retire(staging);
        if (!CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, staging)) return;
    }
    Transition(from.img, kCopySource);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {from.img.w, from.img.h, 1};
    vkCmdCopyImageToBuffer(Cmd(), from.img.image, kCopySource, staging.buffer, 1, &c);
    HostBarrier();
    // the copy goes in the submit at the present
    read.value[slot] = value_ + 1;
    read.scale[slot] = from.scale;
    read.row[slot] = from.img.w * texel;
    read.next = (slot + 1) % kReadSlots;
}

// copies the GPU finished, oldest first per texture
void VulkanBackend::LandCpuReads() {
    uint64_t done = Completed();
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.value[slot]) continue;
            if (read.value[slot] > done) break;
            read.value[slot] = 0;
            const uint8_t* p = read.staging[slot].mem.map;
            if (p) WriteTexels(p, read.row[slot], read.scale[slot], t);
        }
    }
}

void VulkanBackend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    uint32_t face = std::min(r.dst_face, dst.faces - 1);
    if (!src.depth && r.exp_bias == 0 && !r.swap && r.dst_x == 0 && r.dst_y == 0 && r.rect.x1 == 0 && r.rect.y1 == 0 &&
        r.rect.x2 == int32_t(src.width) && r.rect.y2 == int32_t(src.height) && dst.width == src.width &&
        dst.height == src.height && src.scale == dst.scale && src.img.w == dst.img.w && src.img.h == dst.img.h &&
        src.img.format == dst.img.format && dst.img.samples == 1) {
        EndRendering();
        Transition(src.img, kCopySource);
        Transition(dst.img, kCopyDest);
        if (src.samples > 1) {
            VkImageResolve reg{};
            reg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face, 1};
            reg.extent = {dst.img.w, dst.img.h, 1};
            vkCmdResolveImage(Cmd(), src.img.image, kCopySource, dst.img.image, kCopyDest, 1, &reg);
        } else {
            VkImageCopy reg{};
            reg.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face, 1};
            reg.extent = {dst.img.w, dst.img.h, 1};
            vkCmdCopyImage(Cmd(), src.img.image, kCopySource, dst.img.image, kCopyDest, 1, &reg);
        }
        return;
    }
    bool ms = src.samples > 1;
    Pass pass = ms ? Pass::ResolveMs : Pass::Resolve;
    // source in its own host pixels; destination in whole host pixels by HostRect's rule, so tiled resolves meet
    float ss = src.scale;
    float ds = dst.scale;
    float k = ss / ds;
    Rect span{r.dst_x, r.dst_y, r.dst_x + r.rect.x2 - r.rect.x1, r.dst_y + r.rect.y2 - r.rect.y1};
    RECT to = HostRect(span, ds);
    float bias = src.depth ? 1.0f : std::exp2(float(r.exp_bias));
    PassConstants c;
    c.rect[0] = r.rect.x1 * ss + (to.left - r.dst_x * ds) * k;
    c.rect[1] = r.rect.y1 * ss + (to.top - r.dst_y * ds) * k;
    c.rect[2] = (to.right - to.left) * k;
    c.rect[3] = (to.bottom - to.top) * k;
    c.opts[0] = float(src.samples);
    c.opts[1] = src.depth ? 1.0f : 0.0f;
    c.opts[3] = bias;
    c.swizzle[0] = r.swap && !src.depth ? kRedBlueSwizzle : kIdentitySwizzle;
    VkViewport vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    RECT sc{0, 0, LONG(dst.img.w), LONG(dst.img.h)};
    Transition(src.img, kReadOnly);
    VkImageView view = dst.img.layers.empty() ? dst.img.attach : dst.img.layers[face];
    RunPass(pass, dst.img, view, dst.img.format, src.read_view, c, vp, sc);
}

// Present

// the window's size, vsync or HDR setting changed: a new swap chain once the GPU is idle
bool VulkanBackend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 0));
    if (!w || !h) return false;
    const ULONGLONG now = GetTickCount64();
    bool setting_changed = app::Get().hdr != hdr_setting_;
    if (setting_changed || now >= hdr_check_ms_) {
        hdr_check_ms_ = now + 1000;
        hdr_setting_ = app::Get().hdr;
        QueryDisplayHdr(hwnd, hdr_display_, hdr_display_max_nits_);
    }
    bool want_hdr = hdr_setting_ && hdr_display_ && hdr_surface_;
    bool changed = w != swap_w_ || h != swap_h_ || app::Get().vsync != vsync_ || want_hdr != hdr_active_ ||
                   swap_stale_ || !swapchain_;
    if (!changed) {
        if (hdr_active_) UpdateHdrMetadata(false);
        return true;
    }
    vkDeviceWaitIdle(device_);
    return CreateSwapChain() && swapchain_;
}

bool VulkanBackend::EnsureUiTarget() {
    if (ui_rt_.image && ui_rt_.w == swap_w_ && ui_rt_.h == swap_h_) return true;
    Retire(ui_rt_);
    ImageDesc d{kSwapFormat, swap_w_, swap_h_, kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    return CreateImage(d, ui_rt_);
}

bool VulkanBackend::EnsureHdrPass() {
    if (hdr_pipeline_) return true;
    std::vector<uint8_t> code;
    if (!hdr_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kHdrPresentHlsl, L"vs_6_0", code, ShaderTarget::Spirv)) {
            return false;
        }
        hdr_vs_ = Module(code);
        if (!hdr_vs_) return false;
    }
    if (!hdr_ps_) {
        if (!CompileHlsl(std::string("#define hdr_present main\n") + kHdrPresentHlsl, L"ps_6_0", code,
                         ShaderTarget::Spirv)) {
            return false;
        }
        hdr_ps_ = Module(code);
        if (!hdr_ps_) return false;
    }
    VkFormat format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, hdr_vs_, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, hdr_ps_,
         "main"}};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = kAllChannels;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;
    constexpr VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(dynamic));
    dy.pDynamicStates = dynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &format;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = pass_layout_;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &hdr_pipeline_) != VK_SUCCESS) {
        LOGE("Vulkan: HDR present pipeline failed");
        hdr_pipeline_ = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool VulkanBackend::EnsureFsrTargets(uint32_t w, uint32_t h, VkFormat fmt, bool need_second) {
    for (int i = 0; i < (need_second ? 2 : 1); i++) {
        if (fsr_rt_[i].image && fsr_rt_[i].w == w && fsr_rt_[i].h == h && fsr_rt_[i].format == fmt) continue;
        Retire(fsr_rt_[i]);
        ImageDesc d{fmt, w, h, kTargetUsage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        if (!CreateImage(d, fsr_rt_[i])) return false;
    }
    return true;
}

bool VulkanBackend::EnsureFsrPass(VkFormat inter_fmt, VkFormat out_fmt, bool hdr) {
    const int slot = hdr ? 1 : 0;
    if (!hdr && fsr_rcas_pipeline_[0] && fsr_rcas_sdr_fmt_ != out_fmt) {
        vkDestroyPipeline(device_, fsr_rcas_pipeline_[0], nullptr);
        fsr_rcas_pipeline_[0] = VK_NULL_HANDLE;
    }
    if (fsr_easu_pipeline_[slot] && fsr_rcas_pipeline_[slot]) return true;
    std::vector<uint8_t> code;
    if (!fsr_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kFsr1Hlsl, L"vs_6_0", code, ShaderTarget::Spirv)) {
            return false;
        }
        fsr_vs_ = Module(code);
        if (!fsr_vs_) return false;
    }
    if (!fsr_easu_ps_) {
        if (!CompileHlsl(std::string("#define fsr_easu main\n") + kFsr1Hlsl, L"ps_6_0", code, ShaderTarget::Spirv)) {
            return false;
        }
        fsr_easu_ps_ = Module(code);
        if (!fsr_easu_ps_) return false;
    }
    if (!fsr_rcas_ps_) {
        if (!CompileHlsl(std::string("#define fsr_rcas main\n") + kFsr1Hlsl, L"ps_6_0", code, ShaderTarget::Spirv)) {
            return false;
        }
        fsr_rcas_ps_ = Module(code);
        if (!fsr_rcas_ps_) return false;
    }
    auto make_pipe = [&](VkShaderModule ps, VkFormat fmt) -> VkPipeline {
        VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, fsr_vs_,
             "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main"}};
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = kAllChannels;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        constexpr VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = uint32_t(std::size(dynamic));
        dy.pDynamicStates = dynamic;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &fmt;
        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        gi.stageCount = 2;
        gi.pStages = stages;
        gi.pVertexInputState = &input;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vp;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pDepthStencilState = &ds;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &dy;
        gi.layout = pass_layout_;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &pipe) != VK_SUCCESS) return VK_NULL_HANDLE;
        return pipe;
    };
    if (!fsr_easu_pipeline_[slot]) {
        fsr_easu_pipeline_[slot] = make_pipe(fsr_easu_ps_, inter_fmt);
        if (!fsr_easu_pipeline_[slot]) return false;
    }
    if (!fsr_rcas_pipeline_[slot]) {
        fsr_rcas_pipeline_[slot] = make_pipe(fsr_rcas_ps_, out_fmt);
        if (!fsr_rcas_pipeline_[slot]) return false;
        if (!hdr) fsr_rcas_sdr_fmt_ = out_fmt;
    }
    return true;
}

bool VulkanBackend::RunFsr1(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w, uint32_t h,
                            uint32_t out_w, uint32_t out_h, bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y,
                            Image& rcas_dst, VkImageView rcas_view, uint32_t rcas_sc_w, uint32_t rcas_sc_h) {
    VkFormat inter_fmt = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    if (!EnsureFsrPass(inter_fmt, rcas_dst.format, hdr) || !EnsureFsrTargets(out_w, out_h, inter_fmt, hdr)) {
        return false;
    }
    const int slot = hdr ? 1 : 0;

    auto draw_quad = [&](VkPipeline pipe, Image& dst, VkImageView dst_view, VkImageView in_view,
                         const FsrPassConstants& con, float vx, float vy, float vw, float vh, uint32_t sc_w,
                         uint32_t sc_h) {
        Alloc cb = Take(CurrentFrame().consts, sizeof(con), ubo_align_);
        if (!cb.cpu) return;
        std::memcpy(cb.cpu, &con, sizeof(con));
        BeginRendering(dst, dst_view);
        vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        SetViewport(vx, vy, vw, vh);
        VkRect2D sc{{0, 0}, {sc_w, sc_h}};
        vkCmdSetScissor(Cmd(), 0, 1, &sc);
        VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, sizeof(con)};
        VkDescriptorImageInfo view{VK_NULL_HANDLE, in_view, kReadOnly};
        VkDescriptorImageInfo sampler{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet wds[3] = {};
        for (VkWriteDescriptorSet& x : wds) {
            x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            x.descriptorCount = 1;
        }
        wds[0].dstBinding = 0;
        wds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        wds[0].pBufferInfo = &buffer;
        wds[1].dstBinding = kSpirvPassTexture;
        wds[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        wds[1].pImageInfo = &view;
        wds[2].dstBinding = kSpirvPassSampler;
        wds[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        wds[2].pImageInfo = &sampler;
        vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, wds);
        vkCmdDraw(Cmd(), 4, 1, 0, 0);
        Unbind();
    };

    FsrPassConstants con;
    FsrEasuCon(con, float(w), float(h), float(tex_w > 0 ? tex_w : w), float(tex_h > 0 ? tex_h : h), float(out_w),
               float(out_h), swizzle);
    draw_quad(fsr_easu_pipeline_[slot], fsr_rt_[0], fsr_rt_[0].attach, src, con, 0.0f, 0.0f, float(out_w), float(out_h),
              out_w, out_h);
    Transition(fsr_rt_[0], kReadOnly);

    uint32_t sp = std::min(app::Get().fsr_sharpness, 120u);
    float stops = (sp <= 100u) ? float(100u - sp) * 0.02f : -float(sp - 100u) * 0.01f;
    FsrRcasCon(con, stops, hdr ? 8.0f : 1.0f);
    con.con1[0] = rcas_vp_x;
    con.con1[1] = rcas_vp_y;
    con.con1[2] = out_w - 1;
    con.con1[3] = out_h - 1;
    draw_quad(fsr_rcas_pipeline_[slot], rcas_dst, rcas_view, fsr_rt_[0].view, con, float(rcas_vp_x), float(rcas_vp_y),
              float(out_w), float(out_h), rcas_sc_w, rcas_sc_h);
    if (hdr) Transition(rcas_dst, kReadOnly);
    return true;
}

bool VulkanBackend::EnsurePostPass(VkFormat out_fmt, bool msaa_ds) {
    const int slot = msaa_ds ? 1 : 0;
    if (post_pipeline_[slot] && post_pipeline_fmt_[slot] != out_fmt) {
        vkDestroyPipeline(device_, post_pipeline_[slot], nullptr);
        post_pipeline_[slot] = VK_NULL_HANDLE;
    }
    if (post_pipeline_[slot]) return true;
    std::vector<uint8_t> code;
    if (!post_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kPostProcessHlsl, L"vs_6_0", code, ShaderTarget::Spirv)) {
            return false;
        }
        post_vs_ = Module(code);
        if (!post_vs_) return false;
    }
    if (!post_ps_[slot]) {
        std::string src = std::string("#define post_process main\n") +
                          (msaa_ds ? "#define MSAA_DEPTH 1\n" : "") + kPostProcessHlsl;
        if (!CompileHlsl(src, L"ps_6_0", code, ShaderTarget::Spirv)) return false;
        post_ps_[slot] = Module(code);
        if (!post_ps_[slot]) return false;
    }
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, post_vs_, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, post_ps_[slot],
         "main"}};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = kAllChannels;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;
    constexpr VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(std::size(dynamic));
    dy.pDynamicStates = dynamic;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &out_fmt;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = pass_layout_;
    if (vkCreateGraphicsPipelines(device_, cache_, 1, &gi, nullptr, &post_pipeline_[slot]) != VK_SUCCESS) {
        post_pipeline_[slot] = VK_NULL_HANDLE;
        return false;
    }
    post_pipeline_fmt_[slot] = out_fmt;
    return true;
}

void VulkanBackend::RunPreHudPostProcess(Target* rt) {
    if (!rt || !rt->img.image || rt->samples != 1 || rt->w == 0 || rt->h == 0) return;
    float raw_vx = 0.0f, raw_vy = 0.0f;
    app::ConsumeCameraVelocity(raw_vx, raw_vy);
    cam_vel_x_ = cam_vel_x_ * 0.35f + raw_vx * 0.65f;
    cam_vel_y_ = cam_vel_y_ * 0.35f + raw_vy * 0.65f;
    if (std::abs(cam_vel_x_) < 1e-4f) cam_vel_x_ = 0.0f;
    if (std::abs(cam_vel_y_) < 1e-4f) cam_vel_y_ = 0.0f;

    const app::Settings& s = app::Get();
    const bool want_dof = s.dof && app::IsAdsActive();
    if (!s.motion_blur && !want_dof) return;
    if (!want_dof && cam_vel_x_ == 0.0f && cam_vel_y_ == 0.0f) return;

    Resolved* rd = want_dof ? last_resolved_depth_.load(std::memory_order_acquire) : nullptr;
    Target* ds = (want_dof && !rd) ? last_scene_ds_.load(std::memory_order_acquire) : nullptr;
    const bool use_resolved = rd && rd->img.image;
    const bool use_ds = !use_resolved && ds && ds->img.image && ds->w > 0 && ds->h > 0;
    const bool has_depth = use_resolved || use_ds;
    const bool msaa_ds = use_ds && ds->samples > 1;
    const bool reversed_z = !use_resolved;
    const uint32_t depth_w = use_resolved ? rd->img.w : (use_ds ? ds->w : rt->w);
    const uint32_t depth_h = use_resolved ? rd->img.h : (use_ds ? ds->h : rt->h);
    static bool logged_once = false;
    if (want_dof && !logged_once) {
        logged_once = true;
        LOGR("Vulkan: pre-HUD post-process active (rt=%ux%u, has_depth=%d, resolved=%d, depth=%ux%u %ux, mb=%d, dof=%d)",
             rt->w, rt->h, has_depth ? 1 : 0, use_resolved ? 1 : 0, depth_w, depth_h, use_ds ? ds->samples : 1,
             s.motion_blur ? 1 : 0, want_dof ? 1 : 0);
    }

    std::lock_guard<std::mutex> lock(post_lock_);
    if (!EnsurePostPass(rt->img.format, msaa_ds)) return;
    if (!post_rt_.image || post_rt_.w != rt->w || post_rt_.h != rt->h || post_rt_.format != rt->img.format) {
        Retire(post_rt_);
        ImageDesc d{rt->img.format, rt->w, rt->h,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        if (!CreateImage(d, post_rt_)) return;
    }

    Unbind();
    Transition(rt->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(post_rt_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {rt->w, rt->h, 1};
    vkCmdCopyImage(Cmd(), rt->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, post_rt_.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    Transition(post_rt_, kReadOnly);
    VkImageView depth_view = dummy_[0].view;
    if (use_resolved) {
        Transition(rd->img, kReadOnly);
        depth_view = View(rd->img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle);
    } else if (use_ds) {
        Transition(ds->img, kReadOnly);
        depth_view = View(ds->img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle);
    }

    PostProcessConstants ppc;
    FillPostProcessConstants(ppc, rt->w, rt->h, depth_w, depth_h, has_depth, reversed_z, cam_vel_x_, cam_vel_y_,
                             s.motion_blur_strength, s.motion_blur, s.dof_strength, want_dof);
    Alloc cb = Take(ConstsRing(), sizeof(ppc), ubo_align_);
    if (!cb.cpu) return;
    std::memcpy(cb.cpu, &ppc, sizeof(ppc));

    BeginRendering(rt->img, rt->img.attach);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, post_pipeline_[msaa_ds ? 1 : 0]);
    SetViewport(0.0f, 0.0f, float(rt->w), float(rt->h));
    VkRect2D sc{{0, 0}, {rt->w, rt->h}};
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{cb.buffer, cb.offset, sizeof(ppc)};
    VkDescriptorImageInfo views[2] = {
        {VK_NULL_HANDLE, post_rt_.view, kReadOnly},
        {VK_NULL_HANDLE, depth_view, kReadOnly},
    };
    VkDescriptorImageInfo sampler{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet wds[3] = {};
    for (VkWriteDescriptorSet& x : wds) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds[0].dstBinding = 0;
    wds[0].descriptorCount = 1;
    wds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    wds[0].pBufferInfo = &buffer;
    wds[1].dstBinding = kSpirvPassTexture;
    wds[1].descriptorCount = 2;
    wds[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    wds[1].pImageInfo = views;
    wds[2].dstBinding = kSpirvPassSampler;
    wds[2].descriptorCount = 1;
    wds[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    wds[2].pImageInfo = &sampler;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, wds);
    vkCmdDraw(Cmd(), 4, 1, 0, 0);
    Unbind();
}

bool VulkanBackend::Acquire(uint32_t& index) {
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, CurrentFrame().acquired, VK_NULL_HANDLE,
                                       &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        swap_stale_ = true;
        return false;
    }
    if (r == VK_SUBOPTIMAL_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) LOGE("Vulkan: the GPU is lost");
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

// the frame over the window at the console's aspect, bars around it
void VulkanBackend::BlitToSwap(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w, uint32_t h,
                               uint32_t index) {
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    Image& bb = swap_images_[index];
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        uint32_t vx = uint32_t(std::max(0L, std::lround((swap_w_ - float(out_w)) * 0.5f)));
        uint32_t vy = uint32_t(std::max(0L, std::lround((swap_h_ - float(out_h)) * 0.5f)));
        if (RunFsr1(src, swizzle, tex_w, tex_h, w, h, out_w, out_h, false, vx, vy, bb, bb.attach, swap_w_, swap_h_)) {
            return;
        }
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = 1;
    c.swizzle[0] = swizzle;
    VkViewport vp{(swap_w_ - vw) / 2, (swap_h_ - vh) / 2, vw, vh, 0, 1};
    RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    RunPass(Pass::ResolveFilter, bb, bb.attach, swap_format_, src, c, vp, sc);
}

// black where the frame's box leaves bars; a swap chain image is an attachment alone
void VulkanBackend::ClearSwapImage(Image& bb) {
    BeginRendering(bb, bb.attach);
    VkClearAttachment a{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
    a.clearValue.color = {{0, 0, 0, 1}};
    VkClearRect cr{{{0, 0}, {bb.w, bb.h}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &a, 1, &cr);
}

void VulkanBackend::RenderUi(uint32_t index) {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    Image& bb = swap_images_[index];
    BeginRendering(bb, bb.attach);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), Cmd());
    Unbind();
}

void VulkanBackend::BlitToSwapHdr(VkImageView src, uint32_t swizzle, uint32_t tex_w, uint32_t tex_h, uint32_t w,
                                  uint32_t h, bool has_ui, uint32_t index) {
    if (!EnsureHdrPass()) return;
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        if (RunFsr1(src, swizzle, tex_w, tex_h, w, h, out_w, out_h, true, 0, 0, fsr_rt_[1],
                    fsr_rt_[1].attach, out_w, out_h)) {
            src = fsr_rt_[1].view;
            swizzle = kIdentitySwizzle;
            tex_w = w = out_w;
            tex_h = h = out_h;
        }
    }
    float vx = (swap_w_ - vw) / 2.0f;
    float vy = (swap_h_ - vh) / 2.0f;
    float uv_sx = tex_w > 0 ? float(w) / float(tex_w) : 1.0f;
    float uv_sy = tex_h > 0 ? float(h) / float(tex_h) : 1.0f;
    const app::Settings& s = app::Get();
    float paper = float(std::clamp(s.hdr_paper_white, 80u, 500u));
    float peak = std::max(float(std::clamp(s.hdr_peak_nits, 300u, 4000u)), paper);
    struct {
        float game_rect[4];
        float uv_scale[4];
        float opts[4];
        uint32_t swz[4];
    } cb = {
        {vx / float(swap_w_), vy / float(swap_h_), vw / float(swap_w_), vh / float(swap_h_)},
        {uv_sx, uv_sy, 0.0f, 0.0f},
        {paper, peak, has_ui ? 1.0f : 0.0f, 0.0f},
        {swizzle, 0, 0, 0},
    };
    Alloc a = Take(CurrentFrame().consts, sizeof(cb), ubo_align_);
    if (!a.cpu) return;
    std::memcpy(a.cpu, &cb, sizeof(cb));
    Image& bb = swap_images_[index];
    BeginRendering(bb, bb.attach);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, hdr_pipeline_);
    SetViewport(0, 0, float(swap_w_), float(swap_h_));
    VkRect2D sc{{0, 0}, {swap_w_, swap_h_}};
    vkCmdSetScissor(Cmd(), 0, 1, &sc);
    VkDescriptorBufferInfo buffer{a.buffer, a.offset, sizeof(cb)};
    VkDescriptorImageInfo views[2] = {
        {VK_NULL_HANDLE, src ? src : dummy_[0].view, kReadOnly},
        {VK_NULL_HANDLE, has_ui ? ui_rt_.view : dummy_[0].view, kReadOnly},
    };
    VkDescriptorImageInfo sampler{linear_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet wds[3] = {};
    for (VkWriteDescriptorSet& x : wds) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds[0].dstBinding = 0;
    wds[0].descriptorCount = 1;
    wds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    wds[0].pBufferInfo = &buffer;
    wds[1].dstBinding = kSpirvPassTexture;
    wds[1].descriptorCount = 2;
    wds[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    wds[1].pImageInfo = views;
    wds[2].dstBinding = kSpirvPassSampler;
    wds[2].descriptorCount = 1;
    wds[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    wds[2].pImageInfo = &sampler;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pass_layout_, 0, 3, wds);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
    Unbind();
}

// the frame and the UI into the swap chain image, then shown; a minimized window shows nothing
void VulkanBackend::ShowFrame(const xenos::TextureFetch& t) {
    GpuPassMark(GpuPass::Present, 0, 0, 0);
    uint32_t index = 0;
    bool shown = ResizeSwap() && Acquire(index);
    if (!shown) {
        Submit(false);
        return;
    }
    Image& bb = swap_images_[index];
    bb.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (hdr_active_) {
        bool has_ui = false;
        {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();
            if (app::kGame.ui) app::kGame.ui(fps_);
            ImGui::Render();
            ImDrawData* dd = ImGui::GetDrawData();
            if (dd && dd->TotalVtxCount > 0 && EnsureUiTarget()) {
                BeginRendering(ui_rt_, ui_rt_.attach);
                VkClearAttachment ca{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
                ca.clearValue.color = {{0, 0, 0, 0}};
                VkClearRect cr{{{0, 0}, {ui_rt_.w, ui_rt_.h}}, 0, 1};
                vkCmdClearAttachments(Cmd(), 1, &ca, 1, &cr);
                ImGui_ImplVulkan_RenderDrawData(dd, Cmd());
                Unbind();
                Transition(ui_rt_, kReadOnly);
                has_ui = true;
            }
        }
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end() && resolved->second.img.image) {
            Resolved& r = resolved->second;
            uint32_t w = uint32_t(std::ceil(r.width * r.scale));
            uint32_t h = uint32_t(std::ceil(r.height * r.scale));
            Transition(r.img, kReadOnly);
            BlitToSwapHdr(View(r.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t), r.img.w, r.img.h, w, h,
                          has_ui, index);
        } else if (Texture* tex = EnsureTexture(t)) {
            BlitToSwapHdr(View(tex->img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t), tex->img.w, tex->img.h,
                          t.width, t.height, has_ui, index);
        } else if (has_ui) {
            BlitToSwapHdr(VK_NULL_HANDLE, kIdentitySwizzle, 1, 1, 1, 1, true, index);
        } else {
            ClearSwapImage(bb);
        }
        if (ext_) ext_->Presenting(ext_ctx_);
    } else {
        ClearSwapImage(bb);
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end() && resolved->second.img.image) {
            Resolved& r = resolved->second;
            uint32_t w = uint32_t(std::ceil(r.width * r.scale));
            uint32_t h = uint32_t(std::ceil(r.height * r.scale));
            Transition(r.img, kReadOnly);
            BlitToSwap(View(r.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t), r.img.w, r.img.h, w, h,
                       index);
        } else if (Texture* tex = EnsureTexture(t)) {
            BlitToSwap(View(tex->img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), Swizzle(t), tex->img.w, tex->img.h,
                       t.width, t.height, index);
        }
        if (ext_) ext_->Presenting(ext_ctx_);
        RenderUi(index);
    }
    Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    Presenting p{CurrentFrame().acquired, rendered_[index]};
    GpuPassEnd();
    Submit(false, &p);
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &p.rendered;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    VkResult r;
    {
        ScopedTimer flip_timer(g_perf.flip_ns);
        r = vkQueuePresentKHR(queue_, &pi);
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST && !lost_.exchange(true)) LOGE("Vulkan: present lost the GPU");
    bool failed = r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && r != VK_ERROR_OUT_OF_DATE_KHR;
    if (failed && !std::exchange(present_failed_, true)) LOGE("Vulkan: present failed (%d)", int(r));
}

void VulkanBackend::Present(const uint32_t front[6]) {
    static bool was_perf = false;
    const bool perf = PerfActive();
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    if (cap_) {
        FinishCapture(t);
    } else if (g_capture.exchange(false)) {
        StartCapture();
    }
    {
        ScopedTimer pres_timer(g_perf.present_ns, perf);
        ShowFrame(t);
    }
    latency::Submitted(latency_fence_, value_);
    presents_++;
    frame_++;
    {
        ScopedTimer post_timer(g_perf.post_present_ns, perf);
        HashAhead();
        frame_textures_.clear();
    }
    RecycleFrame(CurrentFrame());
    GpuFrameCollect();
    {
        ScopedTimer post_timer(g_perf.post_present_ns, perf);
        Begin();
        GpuFrameBegin();
        LandCpuReads();
        if (texturedumper::Update()) ReleasePackTextures();
    }

    fps_frames_++;
    auto now = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(now - fps_start_).count();
    if (secs >= 0.5) {
        fps_ = fps_frames_ / secs;
        fps_frames_ = 0;
        fps_start_ = now;
    }
    const bool perf_now = PerfActive();
    if (perf_now && !was_perf) {
        g_perf = Perf{};
        g_perf_title_wait_ns.store(0, std::memory_order_relaxed);
        g_perf_title_d3d_ns.store(0, std::memory_order_relaxed);
        g_perf_render_idle_ns.store(0, std::memory_order_relaxed);
        g_perf_apply_ns.store(0, std::memory_order_relaxed);
        g_perf_max_draw_run_sum.store(0, std::memory_order_relaxed);
    } else if (perf_now) {
        std::string logged;
        LogPerf(&logged);
        if (!logged.empty()) {
            std::string gpu = gpu_seg_.Report();
            if (!gpu.empty()) LOGR("perf: %s", gpu.c_str());
        }
    }
    was_perf = perf_now;
    // new pipelines reach the cache file within a minute, the game may quit without the renderer going
    if (pipelines_made_ != pipelines_saved_ && now - cache_saved_ > std::chrono::seconds(60)) SavePipelineCache(false);
    ApplySettings();
}

// a render scale or MSAA setting changed: every target made again
void VulkanBackend::ApplySettings() {
    bool drop = false;
    float scale = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    if (scale != scale_) {
        scale_ = scale;
        drop = true;
        LOGR("Vulkan: render scale %.3f", scale_);
    }
    if (app::Get().msaa != msaa_set_) {
        msaa_set_ = app::Get().msaa;
        msaa_ = Samples(msaa_set_);
        drop = true;
    }
    if (ext_ && ext_->Settings()) drop = true;
    if (drop) {
        DropTargets();
        if (ext_) ext_->Reset(ext_ctx_);
    }
}

// Capture

void VulkanBackend::StartCapture() {
    // without XEX_CAPTURE_DIR, beside the exe
    std::filesystem::path root = diag::CaptureDir();
    if (root.empty()) root = app::ExeDir() / "captures";
    cap_dir_ = root / ("frame_" + std::to_string(presents_));
    std::error_code ec;
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "draws.txt").c_str(), L"w");
    cap_i_ = 0;
    cap_rt_ = nullptr;
    cap_shaders_.clear();
    if (cap_) LOGR("capture: frame %llu into %ls", static_cast<unsigned long long>(presents_), cap_dir_.c_str());
}

// the frame ends: its last target and the picture presented saved
void VulkanBackend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end() && resolved->second.img.image) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.img, View(r.img, VK_IMAGE_VIEW_TYPE_2D, kIdentitySwizzle), 1, false, w, h, "present");
    }
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

// the frame moves to another colour target: save the one it leaves
bool VulkanBackend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name);
    }
    return last != nullptr;
}

void VulkanBackend::CapSave(Target& t, const std::string& name) {
    CapSave(t.img, t.read_view, t.samples, t.depth, t.w, t.h, name);
}

// drawn into an 8 bit copy, read back and written as a BMP; waits for the GPU
void VulkanBackend::CapSave(Image& src, VkImageView view, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                            const std::string& name) {
    Pass pass = samples > 1 ? Pass::ResolveMs : Pass::Resolve;
    if (!view || !w || !h) return;
    Image copy;
    ImageDesc d{VK_FORMAT_B8G8R8A8_UNORM, w, h, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    Buffer readback;
    if (!CreateImage(d, copy)) return;
    if (!CreateBuffer(VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, readback)) {
        DestroyImage(copy);
        return;
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = float(samples);
    c.opts[1] = depth ? 1.0f : 0.0f;
    VkViewport vp{0, 0, float(w), float(h), 0, 1};
    RECT sc{0, 0, LONG(w), LONG(h)};
    Transition(src, kReadOnly);
    RunPass(pass, copy, copy.attach, copy.format, view, c, vp, sc);
    Transition(copy, kCopySource);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(Cmd(), copy.image, kCopySource, readback.buffer, 1, &region);
    HostBarrier();
    Submit(true);
    Begin();
    std::vector<uint8_t> px(readback.mem.map, readback.mem.map + size_t(w) * h * 4);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
    Retire(copy);
    Retire(readback);
}

// a shader's HLSL as the draw used it, once per capture in the shaders folder, named by its variant in draws.txt
void VulkanBackend::CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v) {
    if (!cap_shaders_.insert(v).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info, ShaderTarget::Spirv);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%p.hlsl", static_cast<const void*>(v));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}

// Queries

// a query of the pool for this draw while any of the title's is open; one the GPU has not run since its last use
// leaves the draw uncounted
uint32_t VulkanBackend::BeginCountedDraw() {
    if (open_queries_.empty() || !query_pool_) return UINT32_MAX;
    uint32_t q = query_next_;
    if (query_value_[q] > Completed()) return UINT32_MAX;
    query_next_ = (query_next_ + 1) % kQueries;
    vkCmdResetQueryPool(UploadCmd(), query_pool_, q, 1);
    query_value_[q] = value_ + 1;
    vkCmdBeginQuery(Cmd(), query_pool_, q, precise_ ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    for (uint32_t open : open_queries_) {
        title_queries_[open].draws.push_back(q);
        title_queries_[open].value = value_ + 1;
    }
    return q;
}

void VulkanBackend::EndCountedDraw(uint32_t q) {
    if (q != UINT32_MAX) vkCmdEndQuery(Cmd(), query_pool_, q);
}

void VulkanBackend::BeginQuery(uint32_t q) {
    g_perf.queries++;
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (t.open) return;
    t.open = true;
    t.draws.clear();
    t.value = 0;
    open_queries_.push_back(q);
}

void VulkanBackend::EndQuery(uint32_t q) {
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (!t.open) return;
    t.open = false;
    std::erase(open_queries_, q);
}

bool VulkanBackend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQuerySlots;
    TitleQuery& t = title_queries_[q];
    if (t.open || t.value > Completed()) return false;
    uint64_t sum = 0;
    for (uint32_t d : t.draws) {
        uint64_t n = 0;
        VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT;
        if (vkGetQueryPoolResults(device_, query_pool_, d, 1, sizeof(n), &n, sizeof(n), flags) == VK_SUCCESS) sum += n;
    }
    samples = uint32_t(std::min<uint64_t>(sum, UINT32_MAX));
    return true;
}

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }

}  // namespace gpu
