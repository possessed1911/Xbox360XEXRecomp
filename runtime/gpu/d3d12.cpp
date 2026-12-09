#include "gpu/backend.h"
#include "gpu/compiler.h"
#include "gpu/ext.h"
#include "gpu/fsr1.h"
#include "gpu/gpu_segments.h"
#include "gpu/latency.h"
#include "gpu/postprocess.h"
#include "gpu/shaders.h"
#include "gpu/texturedumper.h"
#include "gpu/xenos_format.h"

#include <dxgi1_6.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_dx12.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/memory.h"

namespace gpu {
namespace {

// a translation of the title's microcode for one set of options
struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> dxil;
    uint64_t key = 0;  // of the DXIL, so a cached pipeline of other DXIL never matches
    std::atomic<bool> building{false};  // compiling on a build thread; dxil and key are read once it is done
    Wanted wanted{0};  // when a draw last asked for it while building
    const Shader* source = nullptr;
    ShaderOptions opt;
};

// the variants this renderer built for a shader
struct DxilShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

DxilShader& Host(const Shader* s) { return static_cast<DxilShader&>(*s->host[size_t(ShaderTarget::Dxil)]); }

using Microsoft::WRL::ComPtr;

// what anti latency waits on: the frame fence
class FenceWaiter final : public latency::FrameFence {
public:
    explicit FenceWaiter(ComPtr<ID3D12Fence> fence)
        : fence_(std::move(fence)), event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~FenceWaiter() override { CloseHandle(event_); }
    void Wait(uint64_t value) override {
        if (fence_->GetCompletedValue() < value && SUCCEEDED(fence_->SetEventOnCompletion(value, event_))) {
            WaitForSingleObject(event_, INFINITE);
        }
    }

private:
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_;
};

constexpr int kFrames = 3;  // frames in flight, one more queued than the GPU runs
constexpr uint64_t kUploadSize = 16ull << 20;  // per-frame constants ring, more chunks while a frame needs them
constexpr uint64_t kDataRingSize = 128ull << 20;  // per-buffer persistent cross-frame vertex/index upload ring
constexpr uint64_t kDrawUploads = 16ull << 20;  // a draw's indices, vertices and constants, at most
constexpr uint64_t kTexelChunk = 32ull << 20;  // texture data per frame, more chunks while a burst lasts
constexpr uint32_t kViewsPerFrame = 1u << 18;
constexpr uint32_t kLanes = 8;  // the render thread's and seven that record batches of draws (DrawBatch)
// the render thread's lane takes half of a frame's descriptors, the batch lanes share the rest
constexpr uint32_t kRenderLaneViews = kViewsPerFrame / 2;
constexpr uint32_t kBatchLaneViews = (kViewsPerFrame - kRenderLaneViews) / (kLanes - 1);
// a batch lane's upload ring chunks; above kDrawUploads, the room each draw makes, or every draw takes a new one
constexpr uint64_t kLaneChunk = kDrawUploads * 2;
constexpr size_t kLaneDraws = 64;  // fewest draws a lane takes; smaller batches stay on the render thread
constexpr uint32_t kSamplerCount = kSamplerHeapSlots;
constexpr uint32_t kSamplerHeaps = 8;  // a full heap is used again once the GPU is past its draws
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
constexpr uint32_t kQueryCount = kQuerySlots;
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kTextureViews = 16384;  // made views kept for copying, started over when full
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kCbAlign = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;  // samples per EDRAM tile column
constexpr DXGI_FORMAT kSwapFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr uint32_t kNullRtv = kRtvCount + kFrames;  // a target slot between bound ones, written nowhere
constexpr uint32_t kUiRtv = kNullRtv + 1;
constexpr uint32_t kFsrRtv = kUiRtv + 1;
constexpr uint32_t kFsrRtv2 = kFsrRtv + 1;
constexpr DXGI_FORMAT kNullRtvFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

enum : uint32_t {
    kRootVsConsts,
    kRootPsConsts,
    kRootFlow,
    kRootDraw,
    kRootFetch,
    kRootVsViews,
    kRootPsViews,
    kRootVsSamplers,
    kRootPsSamplers,
    kRootSamplerHeap,  // the whole sampler heap, for translated shaders
    kRootCount,
};

uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) { return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n); }

uint32_t Be32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

// GPU addresses are physical, read through the 4 KB page window
const uint8_t* Guest(uint32_t address) { return mem::Base() + mem::VirtualFromPhysical(address); }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

D3D12_RESOURCE_DESC TextureDesc(DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t depth = 1, uint32_t mips = 1,
                                bool volume = false) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = std::max(w, 1u);
    d.Height = std::max(h, 1u);
    d.DepthOrArraySize = UINT16(std::max(depth, 1u));
    d.MipLevels = UINT16(std::max(mips, 1u));
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    return d;
}

// render target formats (RB_COLOR_INFO), held in the closest host format with at least their range
DXGI_FORMAT ColorFormat(uint32_t f) {
    switch (f) {
        case 0: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case 1: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        case 2:
        case 10: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case 4:
        case 6: return DXGI_FORMAT_R16G16_FLOAT;
        case 14: return DXGI_FORMAT_R32_FLOAT;
        case 15: return DXGI_FORMAT_R32G32_FLOAT;
        default: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    }
}
DXGI_FORMAT ColorResourceFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_TYPELESS : ColorFormat(f); }
DXGI_FORMAT ColorReadFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : ColorFormat(f); }
bool WideColor(uint32_t f) { return f == 5 || f == 7 || f == 15; }

// D3D12 compare functions are the console's plus one; depth is stored reversed
D3D12_COMPARISON_FUNC Compare(uint32_t f) { return D3D12_COMPARISON_FUNC(f + 1); }
D3D12_COMPARISON_FUNC ReversedCompare(uint32_t f) {
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

D3D12_BLEND BlendFactor(uint32_t f, bool alpha) {
    switch (f) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 4: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 5: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 6: return D3D12_BLEND_SRC_ALPHA;
        case 7: return D3D12_BLEND_INV_SRC_ALPHA;
        case 8: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 9: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 10: return D3D12_BLEND_DEST_ALPHA;
        case 11: return D3D12_BLEND_INV_DEST_ALPHA;
        case 12:
        case 14: return D3D12_BLEND_BLEND_FACTOR;
        case 13:
        case 15: return D3D12_BLEND_INV_BLEND_FACTOR;
        case 16: return D3D12_BLEND_SRC_ALPHA_SAT;
        default: return D3D12_BLEND_ONE;
    }
}

D3D12_BLEND_OP BlendOp(uint32_t f) {
    switch (f) {
        case 1: return D3D12_BLEND_OP_SUBTRACT;
        case 2: return D3D12_BLEND_OP_MIN;
        case 3: return D3D12_BLEND_OP_MAX;
        case 4: return D3D12_BLEND_OP_REV_SUBTRACT;
        default: return D3D12_BLEND_OP_ADD;
    }
}

D3D12_TEXTURE_ADDRESS_MODE AddressMode(uint32_t clamp) {
    switch (clamp) {
        case 0: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        case 1: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3:
        case 5:
        case 7: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE;
        case 6: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    }
}

// a resource a texture view shows, read in the shader resource state
struct Shown {
    ID3D12Resource* res;
    D3D12_RESOURCE_STATES* state;
    float shift = 0;  // DrawConstants::resolve_shift of a resolve, else 0
};

// a stage's textures that are resolves and their shift (DrawConstants::resolved_ps)
struct ResolveShift {
    uint32_t slots = 0;
    uint32_t point = 0;  // of slots, those point filtered (DrawConstants::point_ps)
    float shift = 0;
};

// what a texture fetch constant points at, uploaded once per change of its guest bytes
struct Texture {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COPY_DEST;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t hash = 0;
    uint64_t checked = ~0ull;  // present it was last hashed in
    uint8_t flags = 0;         // Extension::Decoded's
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
void TakeHash(Texture& tex);

// a resolve's copy, read in place of the guest texture at its address
struct Resolved {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;  // title texels
    uint32_t height = 0;
    uint32_t view = 0;  // RTV slot
    float scale = 1;    // host texels per title texel
    uint32_t faces = 1;  // 6 for a cube, or slice count for a 2D array
    bool cube = false;
    bool depth = false;
    int32_t copied = -1;  // the guest format a D3DX copy wrote, which block compressed fetches may read
};

constexpr uint32_t kReadSlots = 4;  // copies of one texture on their way back: frames in flight plus one

// a texture the title's CPU reads: each resolve to it copied back and written to guest memory once the GPU finished
// it, as the console's resolve lands in RAM
struct CpuRead {
    uint32_t fetch[6] = {};  // from its lock, host order
    ComPtr<ID3D12Resource> buffer[kReadSlots];
    uint64_t fence[kReadSlots] = {};  // the submission each copy lands in, 0 once written
    uint32_t row_pitch[kReadSlots] = {};
    float scale[kReadSlots] = {};  // host texels per title texel in the copy
    uint32_t next = 0;
};

// everything a pipeline depends on beyond the root signature
struct PipelineKey {
    uint64_t vs = 0;
    uint64_t ps = 0;
    uint32_t rt_formats[4] = {};
    uint32_t ds_format = 0;
    uint32_t samples = 1;
    uint32_t blend[4] = {};
    uint32_t color_mask = 0;
    uint32_t color_control = 0;
    uint32_t depth_control = 0;
    uint32_t stencil = 0;  // read and write masks
    uint32_t su_mode = 0;
    float poly_offset[2] = {};
    uint32_t topology = 0;
    uint32_t strip_cut = 0;
    uint32_t depth_float24 = 0;  // 1 when RB_DEPTH_INFO is D24FS8 (no padding: hashed and compared as bytes)
};

// cache/pipelines.bin: the header, then per pipeline its record, the shaders' DXIL and the driver's blob
constexpr uint32_t kPipelineCacheMagic = 0x32505358;
struct PipelineRecord {
    PipelineKey key;
    uint32_t vs_size = 0;
    uint32_t ps_size = 0;
    uint32_t blob_size = 0;
    uint32_t unused = 0;  // no padding: written as bytes
};

// a pipeline read from the cache, pointing into the file's bytes
struct CachedPipeline {
    PipelineKey key;
    D3D12_SHADER_BYTECODE vs{};
    D3D12_SHADER_BYTECODE ps{};
    D3D12_CACHED_PIPELINE_STATE blob{};
};

// a pipeline for a build thread to make, handed back with what it made
struct BuiltPipeline {
    PipelineKey key;
    D3D12_SHADER_BYTECODE vs{};
    D3D12_SHADER_BYTECODE ps{};
    ComPtr<ID3D12PipelineState> pso;
};


struct UploadChunk {
    ComPtr<ID3D12Resource> res;
    uint8_t* map = nullptr;
    uint64_t size = 0;
    uint64_t used = 0;
    uint32_t idle = 0;  // the ring's turns since a frame last reached it
};

// a chunk the ring stopped reaching stays this many turns: making one again zeroes it and maps it, milliseconds
constexpr uint32_t kChunkIdleTurns = 600;

struct UploadChunks {
    std::vector<UploadChunk> list;
    size_t at = 0;  // the chunk in use
};

struct Frame {
    ComPtr<ID3D12CommandAllocator> alloc;
    UploadChunks texels;  // apart from the lanes' rings, as a draw's vertex view covers one ring chunk
    uint64_t fence = 0;
    std::vector<ComPtr<ID3D12Resource>> garbage;
};

// a draw's render targets as OMSetRenderTargets takes them, 0 for none
struct TargetViews {
    SIZE_T rtv[4] = {};
    SIZE_T dsv = 0;
};

struct Alloc {
    ID3D12Resource* res;
    uint64_t offset;
    uint8_t* cpu;
    D3D12_GPU_VIRTUAL_ADDRESS gpu;
};

UploadChunk MakeChunk(ID3D12Device* dev, uint64_t size, bool gpu_upload = false) {
    UploadChunk c;
    c.size = size;
    D3D12_RESOURCE_DESC bd = BufferDesc(size);
    if (gpu_upload) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_GPU_UPLOAD};
        if (SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                   nullptr, IID_PPV_ARGS(&c.res)))) {
            c.res->Map(0, nullptr, reinterpret_cast<void**>(&c.map));
            return c;
        }
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                 IID_PPV_ARGS(&c.res));
    c.res->Map(0, nullptr, reinterpret_cast<void**>(&c.map));
    return c;
}

// where size bytes fit in the chunk in use, moving on to the next chunk or a new one
uint64_t Room(ID3D12Device* dev, UploadChunks& chunks, uint64_t size, uint64_t align, uint64_t chunk_size) {
    for (; chunks.at < chunks.list.size(); chunks.at++) {
        const UploadChunk& c = chunks.list[chunks.at];
        uint64_t o = (c.used + align - 1) & ~(align - 1);
        if (o + size <= c.size) return o;
    }
    chunks.list.push_back(MakeChunk(dev, std::max(size, chunk_size)));
    return 0;
}

Alloc Take(UploadChunks& chunks, uint64_t offset, uint64_t size) {
    UploadChunk& c = chunks.list[chunks.at];
    c.used = offset + size;
    return {c.res.Get(), offset, c.map + offset, c.res->GetGPUVirtualAddress() + offset};
}

// once the frame's GPU work is done; chunks it did not reach last time go
void Recycle(UploadChunks& chunks) {
    if (chunks.list.empty()) return;
    for (size_t i = 0; i < chunks.list.size(); i++) {
        UploadChunk& c = chunks.list[i];
        c.idle = i <= chunks.at ? 0 : c.idle + 1;
        c.used = 0;
    }
    while (chunks.list.size() > chunks.at + 1 && chunks.list.back().idle > kChunkIdleTurns) chunks.list.pop_back();
    chunks.at = 0;
}

// the vertex bytes: a whole ring chunk, raw
D3D12_SHADER_RESOURCE_VIEW_DESC RawView(const UploadChunk& c) {
    D3D12_SHADER_RESOURCE_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    raw.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    raw.Buffer.NumElements = UINT(c.size / 4);
    raw.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    return raw;
}

// Fenced draws read guest memory the title leaves alone until a fence past them passes, so what a fenced draw
// uploaded is used again by later ones until a fence passes or the upload ring starts over (an epoch)
constexpr size_t kKeptUploads = 16384;  // a power of two

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint64_t offset = 0;  // in the upload ring
    // a stream read at computed indices is copied to the end of its buffer, so draws starting further in share it
    const uint8_t* tail = nullptr;
    // a big one stays kept past passing fences while its watched pages go unwritten
    const ID3D12Resource* chunk = nullptr;
    uint64_t frame = 0;
    bool watched = false;
    uint32_t pa = 0;
    uint32_t bytes = 0;
    uint64_t write_sum = 0;
    uint64_t writes_seen = 0;
    uint32_t rewrites = 0;  // times in a row the title wrote it between draws: past kRewritesWatched no longer watched
};

constexpr uint64_t kWatchedStream = 64;
constexpr uint32_t kRewritesWatched = 4;

template <class T>
bool UnwrittenRange(T& k) {
    if (!k.watched) return false;
    uint64_t writes = mem::Writes();
    if (writes == k.writes_seen) return true;
    if (mem::WriteSum(k.pa, k.bytes) != k.write_sum) {
        k.watched = false;
        k.rewrites++;
        return false;
    }
    k.writes_seen = writes;
    return true;
}

template <class T>
void WatchRange(T& k, const uint8_t* bytes, uint64_t size) {
    if (!size || size > mem::kPhysicalSize) return;
    uintptr_t base = reinterpret_cast<uintptr_t>(mem::Base());
    uintptr_t at = reinterpret_cast<uintptr_t>(bytes);
    if (at < base || at - base >= 0x100000000ull) return;
    uint32_t va = uint32_t(at - base);
    if (!mem::InPhysical(va)) return;
    k.pa = mem::PhysicalFromVirtual(va);
    k.bytes = uint32_t(size);
    k.writes_seen = mem::Writes();
    k.write_sum = mem::WriteSum(k.pa, k.bytes);
    k.watched = mem::Watch(k.pa, k.bytes);
}

struct KeptIndices {
    const uint8_t* data = nullptr;
    uint32_t count = 0;
    uint32_t format = 0;  // index32, then the endian from bit 1
    uint64_t epoch = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gpu = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    uint64_t frame = 0;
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

struct Query {
    uint64_t fence = 0;  // submission the result is resolved in, 0 while recording
    bool open = false;
};

const char* kResolveHlsl = R"(
cbuffer R : register(b0) { float4 src_rect; float4 opts; };
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = src_rect.xy + t * src_rect.zw;
    return o;
}
#if MS
Texture2DMS<float4> img : register(t0);
#else
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
#endif
float4 ps(O i) : SV_Target {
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
    return c;
}
)";

// Context::Blit: taps per axis averaged, colour times mul, sRGB encoded when asked
const char* kBlitHlsl = R"(
cbuffer P : register(b1) { float4 uvrect; float4 opts; };
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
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
)";

const char* kHdrPresentHlsl = R"(
cbuffer P : register(b1) { float4 game_rect; float4 uv_scale; float4 opts; };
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
        float3 g = max(game_tex.SampleLevel(ls, guv * uv_scale.xy, 0).rgb, 0.0);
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

uint64_t ResolvedKey(uint32_t base, uint64_t key) { return uint64_t(base) | key << 32; }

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
    uint32_t query_stalls = 0;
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
    uint64_t var_ns = 0;
    uint64_t tgt_ns = 0;
    uint64_t pso_ns = 0;
    uint64_t cmd_ns = 0;
    uint64_t resolve_ns = 0;
    uint64_t post_present_ns = 0;
    uint32_t shaders = 0;
    uint32_t pipelines = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
Perf g_perf;
std::mutex g_perf_snapshot_lock;
PerfStats g_perf_snapshot;

void LogPerf(std::string* gpu_line = nullptr) {
    Perf& p = g_perf;
    p.frames++;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.start).count();
    if (secs < 1) return;
    if (gpu_line) gpu_line->clear();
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
    s.query_stalls = p.query_stalls / n;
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
         "present %.2f ms (flip %.2f) | draw %.2f ms (prep %.2f, idx %.2f, vtx %.2f, tex %.2f, const %.2f) | apply %.2f, "
         "res %.2f, post %.2f",
         s.fps, s.frame_ms, s.title_wait_ms, s.title_d3d_ms, s.render_idle_ms, s.gpu_wait_ms, s.present_ms, s.flip_ms,
         s.draw_ms, s.prepare_ms, s.idx_ms, s.vtx_ms, s.tex_ms, s.const_ms, s.apply_ms, s.resolve_ms,
         s.post_present_ms);
    LOGR("perf: %.0f draws (batch %.0f, max_run %.0f), %.1f queries (%.1f stalls), %.1f fences, %.1f chunks | "
         "upload %.1f MB (vtx %.1f MB %.0f/%.0f, idx %.1f MB %.0f/%.0f, tex %.1f MB) | %u sh, %u pso",
         s.draws, s.batch_draws, s.max_draw_run, s.queries, s.query_stalls, s.fences, s.chunks, s.upload_mb, s.vtx_mb,
         s.vtx_hits, s.vtx_misses, s.idx_mb, s.idx_hits, s.idx_misses, s.tex_mb, p.shaders, p.pipelines);
    LOGR("perf: draw_sub: var %.2f, tgt %.2f, pso %.2f, cmd %.2f", p.var_ns / kMs / n, p.tgt_ns / kMs / n,
         p.pso_ns / kMs / n, p.cmd_ns / kMs / n);
    p = Perf{};
    if (gpu_line) *gpu_line = "1";
}

// BMP: BITMAPFILEHEADER then BITMAPINFOHEADER, 32 bit top down
constexpr uint32_t kBmpHeaderBytes = 54;
constexpr uint32_t kBmpInfoBytes = 40;

void WriteBmp(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& bgra) {
    uint8_t hd[kBmpHeaderBytes] = {'B', 'M'};
    auto put = [&](int at, uint32_t v) { std::memcpy(hd + at, &v, 4); };
    put(2, kBmpHeaderBytes + uint32_t(bgra.size()));
    put(10, kBmpHeaderBytes);
    put(14, kBmpInfoBytes);
    put(18, w);
    put(22, uint32_t(-int32_t(h)));
    hd[26] = 1;   // planes
    hd[28] = 32;  // bits per pixel
    put(34, uint32_t(bgra.size()));
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hd), kBmpHeaderBytes);
    f.write(reinterpret_cast<const char*>(bgra.data()), std::streamsize(bgra.size()));
}

// runs a job over an index range on the workers, with the caller (Run) or in the background (Start, then Wait).
// Start wakes a worker per index, up to their count; Wait runs what none took yet and waits only for those awake
class WorkPool {
public:
    explicit WorkPool(uint32_t max_workers = 0) {
        uint32_t cores = std::max(1u, std::thread::hardware_concurrency());
        uint32_t workers = max_workers > 0 ? std::min(max_workers, cores - 1) : std::max(1u, cores / 2) - 1;
        for (uint32_t i = 0; i < workers; i++) threads_.emplace_back([this] { Work(); });
    }
    ~WorkPool() {
        {
            std::lock_guard lock(lock_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void Run(size_t count, const std::function<void(size_t)>& job) {
        Start(count, job);
        Wait();
    }
    // job lives until Wait returns
    void Start(size_t count, const std::function<void(size_t)>& job) {
        Wait();
        if (!count) return;
        size_t wake = std::min(count, threads_.size());
        {
            std::lock_guard lock(lock_);
            job_ = &job;
            count_ = count;
            next_ = 0;
            tickets_ = wake;
            busy_ = wake;
        }
        for (size_t i = 0; i < wake; i++) wake_.notify_one();
    }
    void Wait() {
        if (job_) Take();
        std::unique_lock lock(lock_);
        busy_ -= tickets_;
        tickets_ = 0;
        done_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
    }

private:
    void Take() {
        for (size_t i = next_++; i < count_; i = next_++) (*job_)(i);
    }

    void Work() {
        for (;;) {
            {
                std::unique_lock lock(lock_);
                wake_.wait(lock, [&] { return stop_ || tickets_ > 0; });
                if (stop_) return;
                tickets_--;
            }
            Take();
            std::lock_guard lock(lock_);
            if (--busy_ == 0) done_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t count_ = 0;
    std::atomic<size_t> next_ = 0;
    size_t tickets_ = 0;  // wakes Start gave that no worker took yet
    size_t busy_ = 0;
    bool stop_ = false;
};

// a texture view as the draw needs it; Texture pointers live as long as the backend
struct ViewKey {
    const Texture* tex = nullptr;
    uint32_t dimension = 0;
    uint32_t mapping = 0;
    uint32_t fits = 0;
    uint32_t unused = 0;  // keeps the hashed bytes defined
    bool operator==(const ViewKey&) const = default;
};

struct ViewKeyHash {
    size_t operator()(const ViewKey& k) const { return size_t(Hash64(&k, sizeof(k))); }
};

struct FetchHash {
    size_t operator()(const std::array<uint32_t, 6>& f) const { return size_t(Hash64(f.data(), sizeof(f))); }
};

class D3D12Backend final : public Backend, public Context {
public:
    ~D3D12Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
    bool BatchesDraws() const override { return false; }
    void DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) override;
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override;
    void Resolve(const State& s, const ResolveArgs& r) override;
    void Copy(const CopyArgs& c) override;
    void Present(const uint32_t front[6]) override;
    void BeginQuery(uint32_t query) override;
    void EndQuery(uint32_t query) override;
    bool QueryResult(uint32_t query, uint32_t& samples) override;
    bool Lost() override { return lost_.load(std::memory_order_relaxed); }

    // Context
    ID3D12Device* Device() override { return dev_.Get(); }
    ID3D12GraphicsCommandList* List() override { return L().cl.Get(); }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) override;
    void Release(ComPtr<ID3D12Resource> r) override { CurrentFrame().garbage.push_back(std::move(r)); }
    D3D12_CPU_DESCRIPTOR_HANDLE View(const Target& t) override { return Rtv(t.view); }
    void Unbind() override;
    ID3D12Resource* Feedback(Target& t) override;
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha, uint32_t taps,
              float mul, DXGI_FORMAT rtv) override;
    void Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w,
              uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3], const float p[8],
              float blend) override;
    void Capture(Target& t, const char* tag, float mul) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    bool CreateDevice();
    bool CreateSwapChain();
    void CreateHeaps();
    bool CreateRootSignature();
    void CreateFrames();
    void LoadPipelineCache();
    void StorePipeline(const PipelineKey& k, D3D12_SHADER_BYTECODE vs, D3D12_SHADER_BYTECODE ps,
                       ID3D12PipelineState* pso);

    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    void Begin();
    void Submit(bool wait);
    void Kick();
    void WaitFence(uint64_t value);
    uint64_t RingRoom(uint64_t size, uint64_t align);
    void DataRingRoom(uint64_t size);
    Alloc Upload(uint64_t size, uint64_t align);
    Alloc UploadData(uint64_t size, uint64_t align);
    Alloc UploadTexels(uint64_t size);
    D3D12_GPU_VIRTUAL_ADDRESS UploadConstants(const void* data, uint32_t size);
    D3D12_GPU_VIRTUAL_ADDRESS HeldConstants(uint32_t root, const void* data, uint32_t size);
    uint32_t AllocViews(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE ViewCpu(uint32_t i) const;
    D3D12_GPU_DESCRIPTOR_HANDLE ViewGuest(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE Rtv(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE CopyView(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE TextureView(uint32_t i) const;
    D3D12_CPU_DESCRIPTOR_HANDLE Dsv(uint32_t i) const;

    // targets
    uint32_t TargetHeight(const State& s) const;
    Target* EnsureTarget(const Surface& sf, bool depth, uint32_t width, uint32_t height);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height);
    Target* DepthTarget(const State& s, uint32_t height);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const D3D12_RECT* rects,
                     uint32_t count);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);

    // shaders and pipelines
    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    ID3D12PipelineState* EnsurePipeline(const PipelineKey& k, const Variant& vs, const Variant* ps);
    ID3D12PipelineState* FindPipeline(const PipelineKey& k, const Variant& vs, const Variant* ps);
    ComPtr<ID3D12PipelineState> MakePipeline(const BuiltPipeline& b) const;
    void TakeBuilt();
    bool Async() const { return app::Get().async_shaders && !cap_; }
    void FillPipelineDesc(const PipelineKey& k, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    ID3D12PipelineState* EnsureResolvePipeline(DXGI_FORMAT rtv, bool ms, bool filter = false);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    // textures
    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage, uint32_t slot);
    void TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]);
    Shown FillTextureView(const TextureBinding& b, const uint32_t fetch[6], D3D12_CPU_DESCRIPTOR_HANDLE at,
                          ShaderStage stage, uint32_t slot);
    uint32_t MakeTextureView(const ViewKey& key, const D3D12_SHADER_RESOURCE_VIEW_DESC& v);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    ComPtr<ID3D12Resource> PlaceTexture(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void UploadRows(ID3D12Resource* res, uint32_t sub, const std::vector<uint8_t>& rows, uint32_t pitch);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    D3D12_SAMPLER_DESC SamplerDesc(const TextureBinding& b, const uint32_t fetch[6]) const;
    void NextSamplerHeap();
    uint32_t SamplerRun(const D3D12_SAMPLER_DESC* descs, uint32_t n);
    D3D12_GPU_DESCRIPTOR_HANDLE SamplerTable(uint32_t first) const;
    D3D12_GPU_DESCRIPTOR_HANDLE LinearSamplers();
    uint32_t BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t first, uint32_t slots,
                          uint32_t* samplers, bool& made);
    void NullViews(uint32_t first, uint32_t count);
    void BindViews(const State& s, const ShaderInfo& vs, const ShaderInfo& ps);

    // draws
    struct Bound {
        uint32_t w = 0;  // title pixels
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;  // the first colour target
        Target* ds = nullptr;
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, PipelineKey& k, Bound& b);
    void FillDrawConstants(const State& s, const Bound& b, DrawConstants& c) const;
    Rect GuestScissor(const State& s, uint32_t w, uint32_t h) const;
    D3D12_RECT HostRect(const Rect& r, float scale) const;
    bool UploadIndices(const DrawArgs& a, D3D12_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                       uint32_t& max, bool& idx16);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max, bool& idx16);
    D3D12_GPU_VIRTUAL_ADDRESS UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, D3D12_GPU_VIRTUAL_ADDRESS fetch, DrawConstants& c, const Target* rt,
                       uint32_t src_blend);
    void BindFloats(uint32_t root, const uint8_t* be, const uint64_t (&read)[2]);
    void FillKeyStates(const State& s, float scale, PipelineKey& k) const;

    // present
    bool QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits);
    void UpdateHdrMetadata(bool force);
    bool ApplySwapColorSpace(bool want_hdr);
    bool EnsureUiTarget();
    void ResizeSwap();
    void BlitToSwap(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping, uint32_t w,
                    uint32_t h);
    void BlitToSwapHdr(ID3D12Resource* src, D3D12_RESOURCE_STATES* state, DXGI_FORMAT fmt, UINT mapping, uint32_t w,
                       uint32_t h, bool has_ui);
    bool EnsureFsrTargets(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool need_second);
    bool RunFsr1(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping, uint32_t w,
                 uint32_t h, uint32_t out_w, uint32_t out_h, bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y,
                 D3D12_CPU_DESCRIPTOR_HANDLE rcas_rtv, uint32_t rcas_sc_w, uint32_t rcas_sc_h, DXGI_FORMAT rcas_fmt);
    void RunPreHudPostProcess(Target* rt);
    void RenderUi();
    void ShowFrame(const xenos::TextureFetch& t);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    void LandCpuReads();
    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, bool cube,
                             float scale);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);

    // passes
    ID3D12PipelineState* EnsurePassPipeline(const std::string& hlsl, const char* entry, DXGI_FORMAT rtv, float blend);
    void ShaderView(ID3D12Resource* res, DXGI_FORMAT fmt, uint32_t slot);
    void FullScreen(ID3D12PipelineState* pso, uint32_t views, const float p[8]);

    // F3 capture under XEX_CAPTURE_DIR, else captures beside the exe: the next frame's draws listed, each target
    // saved as the frame leaves it
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    bool CapStep(Target* rt);
    void CapSave(ID3D12Resource* res, D3D12_RESOURCE_STATES& state, DXGI_FORMAT view, uint32_t samples, bool depth,
                 uint32_t w, uint32_t h, float mul, const std::string& name);
    void CapSave(Target& t, const std::string& name, float mul);
    void CapRaw(Resolved& r, const std::string& name, uint32_t slice = 0);
    void CapState(const State& s);
    void CapFetch(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void CapShader(const Shader* sh, const ShaderOptions& opt, uint64_t key);
    void CapConstants(const char* stage, const uint8_t* be, const ShaderInfo& info);
    void CapStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    FILE* cap_ = nullptr;
    std::unordered_set<uint64_t> cap_shaders_;  // variant keys whose HLSL this capture wrote
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    Target* cap_rt_ = nullptr;

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12DescriptorHeap> view_heap_, sampler_heap_, rtv_heap_, dsv_heap_, ui_heap_;
    uint32_t view_inc_ = 0, sampler_inc_ = 0, rtv_inc_ = 0, dsv_inc_ = 0;
    ComPtr<ID3D12DescriptorHeap> copy_heap_;  // copied into tables: kPsTextures null views, then each frame's raw ring
    ComPtr<ID3D12DescriptorHeap> texture_view_heap_;
    std::unordered_map<ViewKey, uint32_t, ViewKeyHash> texture_views_;  // to their slot in texture_view_heap_
    uint32_t texture_view_resets_ = 0;  // times texture_views_ started over
    std::vector<uint32_t> free_rtv_, free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12Fence> fence_;
    std::shared_ptr<latency::FrameFence> latency_fence_;
    HANDLE event_ = nullptr;
    bool started_ = false;  // Init went through
    bool present_failed_ = false;  // logged once
    std::atomic<bool> lost_{false};
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    UploadChunk data_ring_[2];
    uint32_t data_active_ = 0;
    uint64_t data_done_[2] = {};
    uint64_t data_frame_[2] = {};
    uint64_t data_ring_epoch_ = 1;
    uint64_t data_ring_frame_bytes_ = 0;
    bool gpu_upload_ = false;
    std::vector<uint16_t> idx16_tmp_;
    std::unordered_map<DXGI_FORMAT, bool> resolve_support_;
    struct TargetCache {
        bool valid = false;
        uint32_t surface_info = 0;
        uint32_t color_info[4] = {};
        uint32_t depth_info = 0;
        uint32_t color_mask = 0;
        uint32_t depth_control = 0;
        uint32_t exports = 0;
        uint32_t tiled_width = 0;
        uint32_t height = 0;
        float scale = 0;
        Target* rt[4] = {};
        uint32_t rt_count = 0;
        Target* ds = nullptr;
        Bound bound{};
        uint32_t rt_formats[4] = {};
        uint32_t ds_format = 0;
        uint32_t samples = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE rtv[4] = {};
        D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
        TargetViews views{};
    } target_cache_;
    uint64_t frame_ = 0;
    uint64_t presents_ = 0;
    bool tearing_ = false;
    uint32_t swap_w_ = 0, swap_h_ = 0;
    DXGI_FORMAT swap_fmt_ = kSwapFormat;
    bool hdr_active_ = false;
    bool hdr_display_ = false;
    bool hdr_setting_ = false;
    float hdr_display_max_nits_ = 0.0f;
    uint32_t hdr_meta_peak_ = 0;
    uint32_t hdr_meta_paper_ = 0;
    ULONGLONG hdr_check_ms_ = 0;
    ComPtr<ID3D12Resource> ui_rt_;
    D3D12_RESOURCE_STATES ui_rt_state_ = D3D12_RESOURCE_STATE_COMMON;
    uint32_t ui_rt_w_ = 0, ui_rt_h_ = 0;
    ComPtr<ID3D12Resource> fsr_rt_[2];
    D3D12_RESOURCE_STATES fsr_rt_state_[2] = {D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON};
    uint32_t fsr_rt_w_ = 0, fsr_rt_h_ = 0;
    DXGI_FORMAT fsr_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    std::atomic<Target*> last_scene_ds_{nullptr};
    std::atomic<Resolved*> last_resolved_depth_{nullptr};
    std::mutex post_lock_;
    ComPtr<ID3D12Resource> post_rt_;
    D3D12_RESOURCE_STATES post_rt_state_ = D3D12_RESOURCE_STATE_COMMON;
    uint32_t post_rt_w_ = 0, post_rt_h_ = 0;
    DXGI_FORMAT post_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    float cam_vel_x_ = 0.0f, cam_vel_y_ = 0.0f;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;      // host samples of the title's multisampled targets
    uint32_t msaa_set_ = 0;  // app::Settings::msaa they came from
    Extension* ext_ = nullptr;

    std::unordered_map<uint64_t, Target> targets_;
    // a clear of a target's EDRAM range, held until the target is next drawn to, read or cleared
    struct SpanClear {
        uint32_t flags = 0;
        float color[4] = {};
        float z = 0;
        uint8_t stencil = 0;
    };
    std::unordered_map<const Target*, SpanClear> span_clears_;
    // before textures_, so their placed resources go first
    std::vector<ComPtr<ID3D12Heap>> texture_heaps_;
    uint64_t texture_heap_used_ = 0;
    std::unordered_map<uint64_t, Texture> textures_;
    std::unordered_map<uint64_t, Texture> pack_textures_;  // by pack key, shared by the textures drawing them
    std::unordered_map<std::array<uint32_t, 6>, Texture*, FetchHash> frame_textures_;  // by fetch constant, this frame
    std::vector<Texture*> hash_ahead_;
    std::function<void(size_t)> hash_job_ = [this](size_t i) { TakeHash(*hash_ahead_[i]); };
    WorkPool pool_;  // after what its jobs use, so it stops first
    std::unordered_map<uint64_t, Resolved> resolved_;  // by ResolvedKey
    std::unordered_multimap<uint64_t, Resolved> spare_resolved_;  // earlier formats or sizes of a key
    std::unordered_map<uint32_t, CpuRead> cpu_reads_;  // by address
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> pass_pipelines_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> pipelines_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> resolve_pipelines_;
    std::unordered_map<uint64_t, uint32_t> sampler_sets_;
    uint32_t samplers_used_ = 0;
    // sampler_heap_ is sampler_heaps_[sampler_at_]; each one's fence is past its last draws
    ComPtr<ID3D12DescriptorHeap> sampler_heaps_[kSamplerHeaps];
    uint64_t sampler_fences_[kSamplerHeaps] = {};
    uint32_t sampler_at_ = 0;
    uint32_t sampler_switches_ = 0;
    // a stage slot's last texture readied in a batch, so the draws after it with the same fetch skip the lookups
    struct PreparedSlot {
        const TextureBinding* binding = nullptr;
        uint32_t fetch[6] = {};
        uint32_t heap = 0;  // sampler_switches_ once its sampler was made
        ID3D12Resource* res = nullptr;
        D3D12_RESOURCE_STATES* state = nullptr;
    };
    PreparedSlot prepared_[2][kPsTextures];
    // the target registers the last prepared draw readied its targets for, all of them false at a batch's start
    std::array<uint32_t, 11> prepared_targets_{};
    bool targets_prepared_ = false;
    // every texture slot a batch prepared, so a draw sharing an earlier draw's texture skips finding it again
    struct PreparedKey {
        uint32_t fetch[6] = {};
        const TextureBinding* binding = nullptr;
        uint32_t slot = 0;  // vertex slots first, then pixel
        uint32_t unused = 0;  // keeps the hashed bytes defined
        bool operator==(const PreparedKey&) const = default;
    };
    // open addressed and emptied by a new generation per batch, so finding a slot allocates nothing
    struct PreparedEntry {
        PreparedKey key;
        PreparedSlot slot;
        uint32_t generation = 0;
    };
    static constexpr size_t kPreparedEntries = 1 << 14;  // a power of two, far past a batch's textures
    std::vector<PreparedEntry> prepared_batch_ = std::vector<PreparedEntry>(kPreparedEntries);
    uint32_t prepared_generation_ = 1;
    PreparedEntry* FindPrepared(const PreparedKey& k, bool& added);
    void ClearPrepared();
    std::ofstream pipeline_cache_;  // each pipeline appended as it is made
    std::mutex pipeline_cache_lock_;  // build threads store pipelines too
    // async shaders: pipelines on the build threads and those they made
    std::unordered_set<uint64_t> building_;
    std::vector<BuiltPipeline> built_;
    std::mutex built_lock_;
    std::atomic<bool> built_ready_{false};

    // what the last draw set on the command list, set again only where a draw differs; Unbind forgets it
    struct Binds {
        bool valid = false;
        TargetViews targets;
        D3D12_VIEWPORT viewport{};
        D3D12_RECT scissor{};
        float blend[4] = {};
        uint32_t stencil_ref = 0;
        ID3D12PipelineState* pso = nullptr;
        D3D12_PRIMITIVE_TOPOLOGY topology{};
        D3D12_INDEX_BUFFER_VIEW ib{};
        UINT64 roots[kRootCount] = {};  // constant buffers, view and sampler tables
        // the textures a stage's last draw bound, vertex then pixel
        struct Stage {
            const ShaderInfo* info = nullptr;  // null: none kept
            uint32_t aniso = 0;
            uint32_t fetch[kPsTextures][6] = {};
            uint32_t table = 0;
            uint32_t samplers[kPsTextures] = {};
            ResolveShift resolves;
        } stages[2];
    };
    // a stage's texture tables made since Unbind, by shader and fetch constants; the upload chunk stays the same
    struct Table {
        const ShaderInfo* info;
        uint32_t aniso;
        uint32_t fetch[kPsTextures][6];
        uint32_t table;
        uint32_t samplers[kPsTextures];
        Shown shown[kPsTextures];
        ResolveShift resolves;
    };
    // true where now differs from what the last draw set, which keeps it
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = L().binds.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }

    // a thread recording draws: its command list, upload ring and descriptors per frame, and what its last draws set.
    // lanes_[0] is the render thread's; the others record a batch's draws side by side (DrawBatch)
    struct Lane {
        ComPtr<ID3D12GraphicsCommandList> cl;
        ComPtr<ID3D12CommandAllocator> allocs[kFrames];  // lanes_[0] records with Frame::alloc
        UploadChunks rings[kFrames];
        uint32_t views[kFrames] = {};  // used of its slice of each frame's descriptors
        uint32_t view_base = 0;
        uint32_t view_count = kRenderLaneViews;
        uint64_t chunk_size = kUploadSize;
        uint64_t unbinds = 0;  // unbinds_ as of its last batch
        Binds binds;
        std::unordered_map<uint64_t, Table> tables[2];  // vertex then pixel
        // the last constant blocks bound, skipped when unchanged; no address means upload again
        uint8_t const_last[kRootCount][kConstBytes] = {};
        D3D12_GPU_VIRTUAL_ADDRESS const_gpu[kRootCount] = {};
        uint32_t const_size[kRootCount] = {};  // HeldConstants: bytes of the upload
        uint64_t const_held[kRootCount][2] = {};  // the float constant blocks const_gpu holds, as ShaderInfo::constants
        PipelineKey last_key;  // the last draw's, found again without a hash
        ID3D12PipelineState* last_pso = nullptr;
        // pipelines and sampler sets found before, so draws skip shared_lock_; the sets until the heap switches
        static constexpr uint32_t kPsoSlots = 2048;
        struct PsoSlot {
            uint64_t key = 0;
            ID3D12PipelineState* pso = nullptr;
        };
        std::array<PsoSlot, kPsoSlots> pso_slots{};
        std::unordered_map<uint64_t, uint32_t> sampler_sets;
        uint32_t sampler_switches = 0;
        uint32_t empty_table[2] = {~0u, ~0u};
        // variants by options and shader hash and texture views by slot, found before; the views until texture_views_ starts over
        std::unordered_map<uint64_t, Variant*> kept_variants;
        std::unordered_map<ViewKey, uint32_t, ViewKeyHash> texture_views;
        uint32_t view_resets = 0;
        // each stage's last variant, found again without a hash, vertex then pixel
        struct LastVariant {
            Shader* shader = nullptr;
            ShaderOptions opt;
            Variant* variant = nullptr;
        } variants[2];
        uint32_t draw_samplers[2][kPsTextures] = {};  // BindViews' sampler slots, vertex then pixel
        ResolveShift draw_resolves[2];  // BindViews' resolves, vertex then pixel
        // per draw scratch, kept to save allocations
        std::vector<uint32_t> index_src;
        std::vector<uint32_t> index_out;
        std::vector<VertexFetchConstant> stream_consts;
        std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies;
        std::vector<KeptVertices> kept_vertices = std::vector<KeptVertices>(kKeptUploads);
        std::vector<KeptIndices> kept_indices = std::vector<KeptIndices>(kKeptUploads);
        uint64_t upload_epoch = 1;
        ID3D12Resource* vertex_chunk = nullptr;  // the ring chunk the bound vertex view covers
        uint64_t draw_fences = 0;  // DrawArgs::fences of the last draw
        struct LanePerf {
            uint32_t draws = 0;
            uint32_t fences = 0;
            uint32_t vtx_hits = 0;
            uint32_t vtx_misses = 0;
            uint32_t idx_hits = 0;
            uint32_t idx_misses = 0;
            uint64_t vtx_bytes = 0;
            uint64_t idx_bytes = 0;
        } perf;
        struct CachedVariant {
            const Shader* shader = nullptr;
            uint64_t key = 0;
            Variant* variant = nullptr;
        } variant_cache[256];
        struct CachedPso {
            uint64_t key = 0;
            ID3D12PipelineState* pso = nullptr;
        } pso_cache[512];
        struct CachedSampler {
            uint64_t key = 0;
            uint32_t heap = 0;
            uint32_t slot = 0;
        } sampler_cache[256];
        struct CachedView {
            ViewKey key;
            uint32_t gen = 0;
            uint32_t slot = 0;
        } view_cache[1024];
    };
    static thread_local Lane* t_lane_;  // a batch lane's, null on the render thread
    static std::vector<std::unique_ptr<Lane>> MakeLanes();
    std::vector<std::unique_ptr<Lane>> lanes_ = MakeLanes();
    uint64_t unbinds_ = 0;  // the render thread's Unbinds, which lanes follow at their next batch
    std::vector<std::pair<const State*, const DrawArgs*>> batch_;
    std::shared_mutex shared_lock_;  // variants, pipelines, samplers and texture views, which lanes find or make
    WorkPool lane_pool_;  // after what its jobs use, so it stops first
    Lane& L() const { return t_lane_ ? *t_lane_ : *lanes_[0]; }
    bool OnRenderThread() const { return !t_lane_; }
    UploadChunks& LaneRing() const { return L().rings[frame_ % kFrames]; }
    void Rebind();
    void RecycleLanes();
    void Prepare(const State& s);
    void PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);
    void RecordLane(Lane& lane, size_t first, size_t end, const DrawFinish& finish);


    ComPtr<ID3D12QueryHeap> query_heap_;
    ComPtr<ID3D12Resource> query_read_;
    // per-pass GPU time: a timestamp where each pass starts, read back once the frame's fence is past
    static constexpr uint32_t kStampStride = 256;
    ComPtr<ID3D12QueryHeap> ts_heap_;
    ComPtr<ID3D12Resource> ts_read_;
    const uint64_t* ts_map_ = nullptr;
    double ts_ms_ = 0;
    bool ts_on_ = false;
    bool ts_valid_[kFrames] = {};
    GpuSegments gpu_seg_;
    void GpuPassMark(GpuPass p, uint64_t target, uint32_t w, uint32_t h) {
        if (!ts_on_ || !OnRenderThread()) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Mark(slot, p, target, w, h);
        if (i != GpuSegments::kNone) L().cl->EndQuery(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kStampStride + i);
    }
    // the frame's last timestamp and the copy of them all to the readback buffer
    void GpuPassEnd() {
        if (!ts_on_) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Close(slot);
        if (i == GpuSegments::kNone) return;
        L().cl->EndQuery(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kStampStride + i);
        L().cl->ResolveQueryData(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * kStampStride, i + 1,
                                 ts_read_.Get(), uint64_t(slot) * kStampStride * sizeof(uint64_t));
        ts_valid_[slot] = true;
    }
    // the slot's frame is done: its passes into the averages; then the slot starts the frame now recording
    void GpuFrameBegin() {
        uint32_t slot = uint32_t(frame_ % kFrames);
        if (ts_valid_[slot] && ts_map_) {
            gpu_seg_.Collect(slot, ts_map_ + size_t(slot) * kStampStride, ts_ms_);
            ts_valid_[slot] = false;
        }
        ts_on_ = ts_heap_ && ts_map_ && PerfActive();
        if (ts_on_) gpu_seg_.BeginFrame(slot);
    }
    Query queries_[kQueryCount];
    uint32_t open_queries_ = 0;  // a query begun and ended in one command list keeps batches whole

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;

};

// the renderer the build threads make pipelines with, held shared while one does
std::shared_mutex g_d3d12_lock;
D3D12Backend* g_d3d12 = nullptr;

D3D12Backend::~D3D12Backend() {
    {
        // a build job using this renderer finishes first
        std::unique_lock lock(g_d3d12_lock);
        if (g_d3d12 == this) g_d3d12 = nullptr;
    }
    if (started_) {
        Submit(true);
        ImGui_ImplDX12_Shutdown();
    }
    if (event_) CloseHandle(event_);
}

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    if (!CreateDevice() || !CreateSwapChain()) return false;
    CreateHeaps();
    if (!CreateRootSignature()) return false;
    CreateFrames();
    LoadPipelineCache();
    ImGui_ImplDX12_InitInfo ui_init{};
    ui_init.Device = dev_.Get();
    ui_init.CommandQueue = queue_.Get();
    ui_init.NumFramesInFlight = kFrames;
    ui_init.RTVFormat = kSwapFormat;
    ui_init.SrvDescriptorHeap = ui_heap_.Get();
    ui_init.LegacySingleSrvCpuDescriptor = ui_heap_->GetCPUDescriptorHandleForHeapStart();
    ui_init.LegacySingleSrvGpuDescriptor = ui_heap_->GetGPUDescriptorHandleForHeapStart();
    ImGui_ImplDX12_Init(&ui_init);
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    ext_ = g_extension.get();
    if (ext_) {
        ext_->Settings();
        ext_->Reset(*this);
    }
    Begin();
    LOGR("D3D12: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    std::unique_lock lock(g_d3d12_lock);
    g_d3d12 = this;
    return true;
}

bool D3D12Backend::CreateDevice() {
    if (diag::kDebug && GetEnvironmentVariableW(L"XEX_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // the dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_))) &&
        FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        LOGE("D3D12: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D12 adapter: %ls", adapter ? ad.Description : L"default");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 opts16{};
    gpu_upload_ = SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &opts16, sizeof(opts16))) &&
                  opts16.GPUUploadHeapSupported;
    LOGR("D3D12: GPU upload heap %d", gpu_upload_ ? 1 : 0);
    return true;
}

bool D3D12Backend::QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits) {
    hdr_capable = false;
    max_nits = 0.0f;
    ComPtr<IDXGIFactory4> factory = factory_;
    bool stale = !factory || !factory->IsCurrent();
    if (stale) {
        ComPtr<IDXGIFactory4> fresh;
        if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fresh)))) factory = fresh;
    }
    ComPtr<IDXGIOutput> output;
    if (swap_ && !stale) swap_->GetContainingOutput(&output);
    if (!output && factory) {
        HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY);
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
    app::SetHdrInfo({hdr_active_, hdr_capable, max_nits});
    return hdr_capable;
}

void D3D12Backend::UpdateHdrMetadata(bool force) {
    if (!hdr_active_ || !swap_) return;
    uint32_t peak = std::clamp(app::Get().hdr_peak_nits, 300u, 4000u);
    uint32_t paper = std::clamp(app::Get().hdr_paper_white, 80u, 500u);
    if (!force && peak == hdr_meta_peak_ && paper == hdr_meta_paper_) return;
    ComPtr<IDXGISwapChain4> sc4;
    if (SUCCEEDED(swap_.As(&sc4))) {
        DXGI_HDR_METADATA_HDR10 meta{};
        meta.RedPrimary[0] = 35400;
        meta.RedPrimary[1] = 14600;
        meta.GreenPrimary[0] = 8500;
        meta.GreenPrimary[1] = 39850;
        meta.BluePrimary[0] = 6550;
        meta.BluePrimary[1] = 2300;
        meta.WhitePoint[0] = 15635;
        meta.WhitePoint[1] = 16450;
        meta.MaxMasteringLuminance = peak;
        meta.MinMasteringLuminance = 10;
        meta.MaxContentLightLevel = static_cast<UINT16>(peak);
        meta.MaxFrameAverageLightLevel = static_cast<UINT16>(paper);
        sc4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(meta), &meta);
    }
    hdr_meta_peak_ = peak;
    hdr_meta_paper_ = paper;
}

bool D3D12Backend::ApplySwapColorSpace(bool want_hdr) {
    if (!swap_) return false;
    bool was_hdr = hdr_active_;
    if (want_hdr) {
        UINT sup = 0;
        if (SUCCEEDED(swap_->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, &sup)) &&
            (sup & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) &&
            SUCCEEDED(swap_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020))) {
            hdr_active_ = true;
            UpdateHdrMetadata(true);
            app::SetHdrInfo({true, hdr_display_, hdr_display_max_nits_});
            if (!was_hdr) {
                LOGR("D3D12: HDR10 enabled (R10G10B10A2 PQ BT.2020, display max %.0f nits)", hdr_display_max_nits_);
            }
            return true;
        }
    }
    swap_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    hdr_active_ = false;
    app::SetHdrInfo({false, hdr_display_, hdr_display_max_nits_});
    if (was_hdr) LOGR("D3D12: switched to SDR (B8G8R8A8)");
    return false;
}

bool D3D12Backend::CreateSwapChain() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    swap_w_ = std::max<LONG>(rc.right - rc.left, 1);
    swap_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    QueryDisplayHdr(hwnd, hdr_display_, hdr_display_max_nits_);
    hdr_check_ms_ = GetTickCount64() + 1000;
    hdr_setting_ = app::Get().hdr;
    bool want_hdr = hdr_setting_ && hdr_display_;
    swap_fmt_ = want_hdr ? DXGI_FORMAT_R10G10B10A2_UNORM : kSwapFormat;
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = swap_w_;
    sd.Height = swap_h_;
    sd.Format = swap_fmt_;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        if (want_hdr) {
            want_hdr = false;
            swap_fmt_ = kSwapFormat;
            sd.Format = swap_fmt_;
            if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
                LOGE("D3D12: no swap chain");
                return false;
            }
        } else {
            LOGE("D3D12: no swap chain");
            return false;
        }
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    if (want_hdr && !ApplySwapColorSpace(true)) {
        swap_fmt_ = kSwapFormat;
        swap_->ResizeBuffers(kFrames, swap_w_, swap_h_, swap_fmt_,
                             tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
        ApplySwapColorSpace(false);
    } else if (!want_hdr) {
        ApplySwapColorSpace(false);
    }
    for (int i = 0; i < kFrames; i++) swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
    return true;
}

void D3D12Backend::CreateHeaps() {
    auto make = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out) {
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = t;
        hd.NumDescriptors = n;
        hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out));
        return dev_->GetDescriptorHandleIncrementSize(t);
    };
    view_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViewsPerFrame * kFrames, true, view_heap_);
    for (auto& heap : sampler_heaps_) {
        sampler_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, heap);
    }
    sampler_heap_ = sampler_heaps_[0];
    // every slot holds a sampler, as draws index the whole heap
    D3D12_SAMPLER_DESC fill{};
    fill.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    fill.AddressU = fill.AddressV = fill.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    fill.MaxLOD = D3D12_FLOAT32_MAX;
    for (auto& heap : sampler_heaps_) {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
        for (uint32_t i = 0; i < kSamplerCount; i++) dev_->CreateSampler(&fill, {cpu.ptr + SIZE_T(i) * sampler_inc_});
    }
    rtv_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kFsrRtv2 + 1, false, rtv_heap_);
    dsv_inc_ = make(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true, ui_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kPsTextures + kFrames, false, copy_heap_);
    make(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kTextureViews, false, texture_view_heap_);
    D3D12_SHADER_RESOURCE_VIEW_DESC nv{};
    nv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    nv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    nv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    nv.Texture2D.MipLevels = 1;
    for (uint32_t i = 0; i < kPsTextures; i++) dev_->CreateShaderResourceView(nullptr, &nv, CopyView(i));
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
    for (int i = 0; i < kFrames; i++) dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Rtv(kRtvCount + i));
    D3D12_RENDER_TARGET_VIEW_DESC null{};
    null.Format = kNullRtvFormat;
    null.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    dev_->CreateRenderTargetView(nullptr, &null, Rtv(kNullRtv));
}

// b0 to b3 as root constant buffers, then a texture table and a sampler table per stage
bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE vs_views[2] = {};
    vs_views[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    vs_views[0].NumDescriptors = 1;
    vs_views[0].RegisterSpace = 1;
    vs_views[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    vs_views[1].NumDescriptors = kVsTextures;
    vs_views[1].OffsetInDescriptorsFromTableStart = 1;
    D3D12_DESCRIPTOR_RANGE ps_views{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kPsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE vs_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kVsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE ps_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kPsTextures, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE heap_samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kSamplerCount, 0, 1, 0};

    D3D12_ROOT_PARAMETER p[kRootCount] = {};
    auto cbv = [&](uint32_t i, uint32_t reg, D3D12_SHADER_VISIBILITY vis) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[i].Descriptor.ShaderRegister = reg;
        p[i].ShaderVisibility = vis;
    };
    auto table = [&](uint32_t i, const D3D12_DESCRIPTOR_RANGE* r, uint32_t n, D3D12_SHADER_VISIBILITY vis) {
        p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[i].DescriptorTable.NumDescriptorRanges = n;
        p[i].DescriptorTable.pDescriptorRanges = r;
        p[i].ShaderVisibility = vis;
    };
    cbv(kRootVsConsts, 0, D3D12_SHADER_VISIBILITY_VERTEX);
    cbv(kRootPsConsts, 0, D3D12_SHADER_VISIBILITY_PIXEL);
    cbv(kRootFlow, 1, D3D12_SHADER_VISIBILITY_ALL);
    cbv(kRootDraw, 2, D3D12_SHADER_VISIBILITY_ALL);
    cbv(kRootFetch, 3, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootVsViews, vs_views, 2, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootPsViews, &ps_views, 1, D3D12_SHADER_VISIBILITY_PIXEL);
    table(kRootVsSamplers, &vs_samplers, 1, D3D12_SHADER_VISIBILITY_VERTEX);
    table(kRootPsSamplers, &ps_samplers, 1, D3D12_SHADER_VISIBILITY_PIXEL);
    table(kRootSamplerHeap, &heap_samplers, 1, D3D12_SHADER_VISIBILITY_ALL);

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = kRootCount;
    rsd.pParameters = p;
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
        LOGE("D3D12: root signature: %s", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        return false;
    }
    return SUCCEEDED(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                               IID_PPV_ARGS(&root_)));
}

void D3D12Backend::CreateFrames() {
    for (int i = 0; i < kFrames; i++) {
        Frame& f = frames_[i];
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc));
        UploadChunks& ring = lanes_[0]->rings[i];
        ring.list.push_back(MakeChunk(dev_.Get(), kUploadSize));
    }
    for (uint32_t i = 0; i < 2; i++) {
        data_ring_[i] = MakeChunk(dev_.Get(), kDataRingSize, gpu_upload_);
        D3D12_SHADER_RESOURCE_VIEW_DESC data_raw = RawView(data_ring_[i]);
        dev_->CreateShaderResourceView(data_ring_[i].res.Get(), &data_raw, CopyView(kPsTextures + i));
    }
    dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    latency_fence_ = std::make_shared<FenceWaiter>(fence_);
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&L().cl));
    for (size_t l = 1; l < lanes_.size(); l++) {
        Lane& lane = *lanes_[l];
        for (auto& alloc : lane.allocs) {
            dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
        }
        ID3D12CommandAllocator* first = lane.allocs[0].Get();
        dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, first, nullptr, IID_PPV_ARGS(&lane.cl));
        lane.cl->Close();
    }

    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kQueryCount, 0};
    dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&query_heap_));
    D3D12_HEAP_PROPERTIES readback{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd = BufferDesc(kQueryCount * sizeof(uint64_t));
    dev_->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&query_read_));
    uint64_t ts_freq = 0;
    D3D12_QUERY_HEAP_DESC td{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kStampStride * kFrames, 0};
    D3D12_RESOURCE_DESC trd = BufferDesc(uint64_t(kStampStride) * kFrames * sizeof(uint64_t));
    if (SUCCEEDED(queue_->GetTimestampFrequency(&ts_freq)) && ts_freq &&
        SUCCEEDED(dev_->CreateQueryHeap(&td, IID_PPV_ARGS(&ts_heap_))) &&
        SUCCEEDED(dev_->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &trd,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&ts_read_))) &&
        SUCCEEDED(ts_read_->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint64_t**>(&ts_map_))))) {
        ts_ms_ = 1000.0 / double(ts_freq);
    } else {
        ts_heap_.Reset();
        ts_map_ = nullptr;
    }
}

std::filesystem::path PipelineCachePath() { return app::ExeDir() / "cache" / "pipelines.bin"; }

std::vector<char> ReadWhole(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<char> bytes(size_t(f.tellg()));
    f.seekg(0);
    f.read(bytes.data(), std::streamsize(bytes.size()));
    return bytes;
}

// the whole records; at is left past the last
std::vector<CachedPipeline> ParsePipelines(const std::vector<char>& file, size_t& at) {
    std::vector<CachedPipeline> cached;
    while (file.size() - at >= sizeof(PipelineRecord)) {
        PipelineRecord r;
        std::memcpy(&r, &file[at], sizeof(r));
        size_t size = sizeof(r) + size_t(r.vs_size) + r.ps_size + r.blob_size;
        if (file.size() - at < size) break;
        const char* p = &file[at + sizeof(r)];
        CachedPipeline c{r.key};
        c.vs = {p, r.vs_size};
        if (r.ps_size) c.ps = {p + r.vs_size, r.ps_size};
        c.blob = {p + r.vs_size + r.ps_size, r.blob_size};
        cached.push_back(c);
        at += size;
    }
    return cached;
}

// every pipeline earlier runs made is made again before the first frame, so none is made mid game; a driver change
// makes them from the DXIL and writes the file again
void D3D12Backend::LoadPipelineCache() {
    auto start = std::chrono::steady_clock::now();
    std::filesystem::path path = PipelineCachePath();
    std::vector<char> file = ReadWhole(path);
    const uint32_t header[2] = {kPipelineCacheMagic, sizeof(PipelineRecord)};
    size_t at = sizeof(header);
    bool known = file.size() >= at && std::memcmp(file.data(), header, at) == 0;
    std::vector<CachedPipeline> cached;
    if (known) cached = ParsePipelines(file, at);

    std::vector<ComPtr<ID3D12PipelineState>> made(cached.size());
    std::atomic<bool> stale = false;
    std::function<void(size_t)> make = [&](size_t i) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        FillPipelineDesc(cached[i].key, d);
        d.VS = cached[i].vs;
        d.PS = cached[i].ps;
        d.CachedPSO = cached[i].blob;
        if (SUCCEEDED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&made[i])))) return;
        stale = true;
        d.CachedPSO = {};
        dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&made[i]));
    };
    pool_.Run(cached.size(), make);

    // a cut off record or a stale blob: written again from what was made
    bool rewrite = !known || at != file.size() || stale;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    pipeline_cache_.open(path, std::ios::binary | (rewrite ? std::ios::trunc : std::ios::app));
    if (rewrite) pipeline_cache_.write(reinterpret_cast<const char*>(header), sizeof(header));
    size_t count = 0;
    for (size_t i = 0; i < cached.size(); i++) {
        if (!made[i]) continue;
        pipelines_[Hash64(&cached[i].key, sizeof(PipelineKey))] = made[i];
        if (rewrite) StorePipeline(cached[i].key, cached[i].vs, cached[i].ps, made[i].Get());
        count++;
    }
    auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOGR("D3D12: %zu pipelines made from the cache in %lld ms%s", count, static_cast<long long>(took.count()),
         stale ? ", driver changed" : "");
}

// flushed per pipeline, so an exit or a crash keeps every one before it
void D3D12Backend::StorePipeline(const PipelineKey& k, D3D12_SHADER_BYTECODE vs, D3D12_SHADER_BYTECODE ps,
                                 ID3D12PipelineState* pso) {
    ComPtr<ID3DBlob> blob;
    if (!pipeline_cache_.is_open() || FAILED(pso->GetCachedBlob(&blob))) return;
    std::lock_guard lock(pipeline_cache_lock_);
    PipelineRecord r{k, uint32_t(vs.BytecodeLength), uint32_t(ps.BytecodeLength), uint32_t(blob->GetBufferSize())};
    pipeline_cache_.write(reinterpret_cast<const char*>(&r), sizeof(r));
    pipeline_cache_.write(static_cast<const char*>(vs.pShaderBytecode), std::streamsize(vs.BytecodeLength));
    pipeline_cache_.write(static_cast<const char*>(ps.pShaderBytecode), std::streamsize(ps.BytecodeLength));
    pipeline_cache_.write(static_cast<const char*>(blob->GetBufferPointer()), std::streamsize(blob->GetBufferSize()));
    pipeline_cache_.flush();
}

void D3D12Backend::Begin() {
    Rebind();
    Unbind();
}

// a command list just reset: its heaps, root signature and sampler table, and draw state set again from scratch
void D3D12Backend::Rebind() {
    ID3D12DescriptorHeap* heaps[] = {view_heap_.Get(), sampler_heap_.Get()};
    L().cl->SetDescriptorHeaps(2, heaps);
    L().cl->SetGraphicsRootSignature(root_.Get());
    L().cl->SetGraphicsRootDescriptorTable(kRootSamplerHeap, sampler_heap_->GetGPUDescriptorHandleForHeapStart());
    L().binds = {};
}

void D3D12Backend::Submit(bool wait) {
    L().cl->Close();
    ID3D12CommandList* lists[] = {L().cl.Get()};
    latency::Executed();
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    data_done_[data_active_] = fence_value_;
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (!wait) return;
    WaitFence(fence_value_);
    f.alloc->Reset();
    f.garbage.clear();
    RecycleLanes();
    Recycle(f.texels);
    L().cl->Reset(f.alloc.Get(), nullptr);
    Begin();
}

// what the render thread recorded so far goes to the GPU, recording goes on in the same frame
void D3D12Backend::Kick() {
    L().cl->Close();
    ID3D12CommandList* lists[] = {L().cl.Get()};
    latency::Executed();
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    CurrentFrame().fence = fence_value_;
    L().cl->Reset(CurrentFrame().alloc.Get(), nullptr);
    Rebind();
}

void D3D12Backend::WaitFence(uint64_t value) {
    if (fence_->GetCompletedValue() >= value) return;
    fence_->SetEventOnCompletion(value, event_);
    WaitForSingleObject(event_, INFINITE);
}

// where size bytes fit in the constant ring; a new chunk unbinds constant state
uint64_t D3D12Backend::RingRoom(uint64_t size, uint64_t align) {
    UploadChunks& ring = LaneRing();
    size_t at = ring.at;
    uint64_t o = Room(dev_.Get(), ring, size, align, L().chunk_size);
    if (ring.at == at) return o;
    Unbind();
    return o;
}

// ensure the persistent vertex/index ring has room for a draw; switch buffers or wait before wrapping
void D3D12Backend::DataRingRoom(uint64_t size) {
    UploadChunk& cur = data_ring_[data_active_];
    uint64_t o = (cur.used + 15ull) & ~15ull;
    if (o + size <= cur.size) {
        data_frame_[data_active_] = presents_;
        return;
    }
    uint32_t next = data_active_ ^ 1;
    if (data_frame_[next] == presents_) {
        Submit(true);
    } else {
        WaitFence(data_done_[next]);
    }
    data_active_ = next;
    data_ring_[data_active_].used = 0;
    data_frame_[data_active_] = presents_;
    data_ring_epoch_++;
    L().upload_epoch++;
    L().binds.stages[0] = {};
    L().tables[0].clear();
    L().empty_table[0] = ~0u;
    L().binds.roots[kRootVsViews] = 0;
}

Alloc D3D12Backend::UploadData(uint64_t size, uint64_t align) {
    UploadChunk& cur = data_ring_[data_active_];
    uint64_t o = (cur.used + align - 1) & ~(align - 1);
    if (o + size > cur.size) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: draw upload %llu exceeds data ring", static_cast<unsigned long long>(size));
        return {};
    }
    cur.used = o + size;
    data_ring_frame_bytes_ += size;
    return {cur.res.Get(), o, cur.map + o, cur.res->GetGPUVirtualAddress() + o};
}

Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    uint64_t o = RingRoom(size, align);
    return Take(LaneRing(), o, size);
}

Alloc D3D12Backend::UploadTexels(uint64_t size) {
    constexpr uint64_t kAlign = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    UploadChunks& texels = CurrentFrame().texels;
    uint64_t o = Room(dev_.Get(), texels, size, kAlign, kTexelChunk);
    return Take(texels, o, size);
}

D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::UploadConstants(const void* data, uint32_t size) {
    Alloc a = Upload(size, kCbAlign);
    std::memcpy(a.cpu, data, size);
    return a.gpu;
}

// host order constants for root: the last draw's upload again while the bytes are the same
D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::HeldConstants(uint32_t root, const void* data, uint32_t size) {
    Lane& lane = L();
    bool same = lane.const_gpu[root] && lane.const_size[root] == size;
    if (same && std::memcmp(lane.const_last[root], data, size) == 0) return lane.const_gpu[root];
    std::memcpy(lane.const_last[root], data, size);
    lane.const_size[root] = size;
    lane.const_gpu[root] = UploadConstants(data, size);
    return lane.const_gpu[root];
}

uint32_t D3D12Backend::AllocViews(uint32_t n) {
    uint32_t& used = L().views[frame_ % kFrames];
    if (used + n > L().view_count && OnRenderThread()) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: descriptor ring full within a frame, waiting for the GPU");
        Submit(true);
    } else if (used + n > L().view_count) {
        // a lane starts its slice over; tables it made early in the frame may still be read
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) LOGR("D3D12: a draw batch ran out of descriptors");
        used = 0;
    }
    uint32_t i = uint32_t(frame_ % kFrames) * kViewsPerFrame + L().view_base + used;
    used += n;
    return i;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::ViewCpu(uint32_t i) const {
    return {view_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::ViewGuest(uint32_t i) const {
    return {view_heap_->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::Rtv(uint32_t i) const {
    return {rtv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * rtv_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::CopyView(uint32_t i) const {
    return {copy_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::TextureView(uint32_t i) const {
    return {texture_view_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * view_inc_};
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::Dsv(uint32_t i) const {
    return {dsv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * dsv_inc_};
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    if (!OnRenderThread()) {
        // Prepare moved a batch's resources to their states before it
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) LOGR("D3D12: a draw batch met a resource in another state");
        return;
    }
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    L().cl->ResourceBarrier(1, &b);
    cur = want;
}

// Targets

// the title never says how tall a target is: the scissor it draws with is its height
uint32_t D3D12Backend::TargetHeight(const State& s) const {
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    return std::max<uint32_t>({Bits(br, 16, 15), s.tiled_height, 1});
}

uint64_t TargetMapKey(const Surface& sf, bool depth, uint32_t width, uint64_t key) {
    uint64_t k = uint64_t(sf.base) | uint64_t(sf.format) << 12 | uint64_t(depth) << 16 | uint64_t(sf.samples) << 17 |
                 uint64_t(width) << 24;
    return k ^ key * 0x9E3779B97F4A7C15ull;
}

// a colour target's view format when the extension left the console's
DXGI_FORMAT ReadFormat(const Target& t) {
    return t.fmt == ColorFormat(t.surface.format) ? ColorReadFormat(t.surface.format) : t.fmt;
}

Target* D3D12Backend::EnsureTarget(const Surface& sf, bool depth, uint32_t width, uint32_t height) {
    if (width == 0) return nullptr;
    uint64_t key = 0;
    if (ext_ && !ext_->TargetKey(sf, depth, key)) return nullptr;
    uint64_t map_key = TargetMapKey(sf, depth, width, key);
    if (!OnRenderThread()) {
        auto made = targets_.find(map_key);
        bool fits = made != targets_.end() && made->second.res && made->second.height >= height;
        return fits ? &made->second : nullptr;
    }
    Target& t = targets_[map_key];
    if (t.res && t.height >= height) return &t;
    target_cache_.valid = false;
    Target old = std::move(t);
    t = {};
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.key = key;
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = scale_;
    t.fmt = depth ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : ColorFormat(sf.format);
    if (ext_) ext_->MakeTarget(sf, depth, t.width, t.height, t.scale, t.fmt);
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    DXGI_FORMAT resource = t.fmt == ColorFormat(sf.format) ? ColorResourceFormat(sf.format) : t.fmt;
    D3D12_RESOURCE_DESC d = TextureDesc(depth ? DXGI_FORMAT_R32G8X24_TYPELESS : resource, t.w, t.h);
    d.SampleDesc.Count = t.samples;
    d.Flags = depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = t.fmt;
    if (depth) cv.DepthStencil.Depth = 1.0f;
    t.state = depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, t.state, &cv, IID_PPV_ARGS(&t.res)))) {
        LOGE("D3D12: target %ux%u format %u failed", t.w, t.h, sf.format);
        if (old.res) (depth ? free_dsv_ : free_rtv_).push_back(old.view);
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    std::vector<uint32_t>& pool = depth ? free_dsv_ : free_rtv_;
    if (old.res) {
        t.view = old.view;
        t.tag = old.tag;
        Release(old.res);
        Release(old.fb);
    } else if (!pool.empty()) {
        t.view = pool.back();
        pool.pop_back();
    }
    if (depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        dv.ViewDimension = t.samples > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Dsv(t.view));
        L().cl->ClearDepthStencilView(Dsv(t.view), D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0, 0, 0, nullptr);
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = t.fmt;
        rv.ViewDimension = t.samples > 1 ? D3D12_RTV_DIMENSION_TEXTURE2DMS : D3D12_RTV_DIMENSION_TEXTURE2D;
        dev_->CreateRenderTargetView(t.res.Get(), &rv, Rtv(t.view));
        float black[4] = {};
        L().cl->ClearRenderTargetView(Rtv(t.view), black, 0, nullptr);
    }
    // a grown target keeps what was drawn
    if (old.res && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        Transition(old.res.Get(), old.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION dst{t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION src{old.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    return &t;
}

// want samples, fewer until the GPU has them for every target format; 0 is 1
uint32_t D3D12Backend::Samples(uint32_t want) {
    static constexpr DXGI_FORMAT kFormats[] = {
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16_FLOAT,   DXGI_FORMAT_R16G16B16A16_FLOAT,  DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G32_FLOAT,   DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{f, n};
        HRESULT hr = dev_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof(q));
        return SUCCEEDED(hr) && q.NumQualityLevels;
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("D3D12: MSAA %ux (asked %u)", n, want);
    return n;
}

// every target dropped, their views back in the pools
void D3D12Backend::DropTargets() {
    for (auto& [key, t] : targets_) (t.depth ? free_dsv_ : free_rtv_).push_back(t.view);
    targets_.clear();
    target_cache_.valid = false;
    span_clears_.clear();
    cap_rt_ = nullptr;
    last_scene_ds_.store(nullptr, std::memory_order_release);
    Unbind();
}

// RB_SURFACE_INFO: pitch in pixels, samples 1, 2 or 4
uint32_t SurfacePitch(const State& s) { return Bits(s.Reg(kRbSurfaceInfo), 0, 14); }
uint32_t SurfaceSamples(const State& s) { return 1u << std::min<uint32_t>(Bits(s.Reg(kRbSurfaceInfo), 16, 2), 2); }
uint32_t TargetWidth(const State& s) { return std::max(SurfacePitch(s), s.tiled_width); }

uint32_t ColorInfo(const State& s, uint32_t i) { return s.Reg(i == 0 ? kRbColorInfo : kRbColor1Info + i - 1); }

// the _AS_ formats keep the same EDRAM bytes as their base format, so they are one target with it
uint32_t EdramColorFormat(uint32_t f) {
    constexpr uint32_t k2_10_10_10_As10_10_10_10 = 10;
    constexpr uint32_t k2_10_10_10_FloatAs16_16_16_16 = 12;
    if (f == k2_10_10_10_As10_10_10_10) return 2;
    if (f == k2_10_10_10_FloatAs16_16_16_16) return 3;
    return f;
}

Target* D3D12Backend::ColorTarget(const State& s, uint32_t i, uint32_t height) {
    uint32_t info = ColorInfo(s, i);
    Surface sf{Bits(info, 0, 12), EdramColorFormat(Bits(info, 16, 4)), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, false, TargetWidth(s), height);
}

Target* D3D12Backend::DepthTarget(const State& s, uint32_t height) {
    uint32_t info = s.Reg(kRbDepthInfo);
    Surface sf{Bits(info, 0, 12), Bits(info, 16, 1), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, true, TargetWidth(s), height);
}

// EDRAM tiles hold 80 x 16 samples of 32 bits, 40 x 16 of 64
uint32_t D3D12Backend::SpanTiles(const Target& t) const {
    const Surface& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

void D3D12Backend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
                               const D3D12_RECT* rects, uint32_t count) {
    // a whole clear replaces the held span clear where it reaches, a rect clear lands on it
    if (auto held = span_clears_.find(&t); held != span_clears_.end()) {
        if (count) {
            ApplySpanClear(t);
        } else {
            uint32_t colors = flags & kClearColors ? kClearColors : 0;
            held->second.flags &= ~(t.depth ? flags & (kClearZ | kClearStencil) : colors);
            if (!held->second.flags) span_clears_.erase(held);
        }
    }
    if (t.depth) {
        D3D12_CLEAR_FLAGS f = D3D12_CLEAR_FLAGS(((flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                ((flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        if (!f) return;
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        // depth is held reversed
        L().cl->ClearDepthStencilView(Dsv(t.view), f, 1 - z, stencil, count, rects);
    } else if (flags & kClearColors) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        L().cl->ClearRenderTargetView(Rtv(t.view), color, count, rects);
    }
}

// the console clears EDRAM: every target the cleared range holds is cleared with it
void D3D12Backend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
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

void D3D12Backend::ApplySpanClear(Target& t) {
    if (!OnRenderThread() || span_clears_.empty()) return;  // Prepare cleared a batch's targets
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr, 0);
}

// Shaders and pipelines

// a shader drawn again after a renderer swap keeps the variants built before it
void D3D12Backend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Dxil)];
    if (!host) host = std::make_unique<DxilShader>();
}

Variant* D3D12Backend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    Lane& lane = L();
    Lane::LastVariant& last = lane.variants[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
        auto kept = lane.kept_variants.find(key);
        bool same = kept != lane.kept_variants.end() && kept->second->source == s &&
                    std::memcmp(&kept->second->opt, &opt, sizeof(opt)) == 0;
        last.variant = same ? kept->second : nullptr;
        if (!last.variant) {
            std::lock_guard lock(shared_lock_);
            last.variant = FindVariant(s, opt);
            lane.kept_variants[key] = last.variant;
        }
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) {
        Want(last.variant->wanted);
        return nullptr;
    }
    return last.variant->dxil.empty() ? nullptr : last.variant;
}

// on a build thread when async
void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.dxil)) v.dxil.clear();
    v.key = Hash64(v.dxil.data(), v.dxil.size());
    v.building.store(false, std::memory_order_release);
}

Variant* D3D12Backend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& v = Host(s).variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    v->source = s;
    v->opt = opt;
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_6_0" : L"ps_6_0";
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v->dxil)) {
        v->key = Hash64(v->dxil.data(), v->dxil.size());
    } else if (Async()) {
        v->building = true;
        Want(v->wanted);
        auto build = [variant = v.get(), hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); };
        PostShader(std::move(build), v->wanted, false);
    } else {
        BuildVariant(*v, hlsl, profile);
    }
    return v.get();
}

void FillBlend(const PipelineKey& k, D3D12_BLEND_DESC& d) {
    d.AlphaToCoverageEnable = Bits(k.color_control, 4, 1);
    d.IndependentBlendEnable = TRUE;
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t b = k.blend[i];
        D3D12_RENDER_TARGET_BLEND_DESC& rt = d.RenderTarget[i];
        rt.SrcBlend = BlendFactor(Bits(b, 0, 5), false);
        rt.BlendOp = BlendOp(Bits(b, 5, 3));
        rt.DestBlend = BlendFactor(Bits(b, 8, 5), false);
        rt.SrcBlendAlpha = BlendFactor(Bits(b, 16, 5), true);
        rt.BlendOpAlpha = BlendOp(Bits(b, 21, 3));
        rt.DestBlendAlpha = BlendFactor(Bits(b, 24, 5), true);
        // one, zero, add on both is no blending
        rt.BlendEnable = (b & 0x1FFF1FFF) != 0x00010001;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = UINT8(Bits(k.color_mask, 4 * i, 4));
    }
}

// RB_DEPTHCONTROL: stencil 0, z 1, z write 2, z func 4, back stencil 7, stencil func, fail, pass, z fail from 8,
// the back face's from 20
void FillDepthStencil(const PipelineKey& k, D3D12_DEPTH_STENCIL_DESC& d) {
    uint32_t c = k.depth_control;
    d.DepthEnable = Bits(c, 1, 1);
    d.DepthWriteMask = Bits(c, 2, 1) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    d.DepthFunc = ReversedCompare(Bits(c, 4, 3));
    d.StencilEnable = Bits(c, 0, 1);
    d.StencilReadMask = UINT8(Bits(k.stencil, 0, 8));
    d.StencilWriteMask = UINT8(Bits(k.stencil, 8, 8));
    auto face = [&](uint32_t at, D3D12_DEPTH_STENCILOP_DESC& f) {
        f.StencilFunc = Compare(Bits(c, at, 3));
        f.StencilFailOp = D3D12_STENCIL_OP(Bits(c, at + 3, 3) + 1);
        f.StencilPassOp = D3D12_STENCIL_OP(Bits(c, at + 6, 3) + 1);
        f.StencilDepthFailOp = D3D12_STENCIL_OP(Bits(c, at + 9, 3) + 1);
    };
    face(8, d.FrontFace);
    face(Bits(c, 7, 1) ? 20 : 8, d.BackFace);
}

// PA_SU_SC_MODE_CNTL: cull front 0, back 1, clockwise front 2, polygon mode 3, front type 5, offsets 11 and 12,
// multisample 15
void FillRasterizer(const PipelineKey& k, D3D12_RASTERIZER_DESC& d) {
    uint32_t m = k.su_mode;
    d.FillMode = Bits(m, 3, 2) && Bits(m, 5, 3) == 1 ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.CullMode = Bits(m, 0, 1) ? D3D12_CULL_MODE_FRONT : (Bits(m, 1, 1) ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE);
    d.FrontCounterClockwise = !Bits(m, 2, 1);
    bool poly_front = Bits(m, 11, 1) && !Bits(m, 0, 1);
    bool poly_back = Bits(m, 12, 1) && !Bits(m, 1, 1);
    if (poly_front || poly_back) {
        // Round non-zero guest polygon offsets up to host D32_FLOAT ULPs (D24FS8 in multiples of 8); negated for reversed depth
        constexpr float kUnorm24 = float((1u << 24) - 1);
        constexpr float kFloat24 = float(1u << 21);  // (1 << (21 + 3)) / 8
        float mag = std::fabs(k.poly_offset[1]);
        int32_t bias = int32_t(std::ceil(mag * (k.depth_float24 ? kFloat24 : kUnorm24)));
        if (k.depth_float24) bias <<= 3;
        if (k.poly_offset[1] < 0.0f) bias = -bias;
        d.DepthBias = -bias;
        d.SlopeScaledDepthBias = -k.poly_offset[0];
    }
    d.DepthClipEnable = TRUE;
    d.MultisampleEnable = Bits(m, 15, 1);
}

void D3D12Backend::FillPipelineDesc(const PipelineKey& k, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    FillBlend(k, d.BlendState);
    d.SampleMask = UINT_MAX;
    FillRasterizer(k, d.RasterizerState);
    FillDepthStencil(k, d.DepthStencilState);
    d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(k.strip_cut);
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE(k.topology);
    for (uint32_t i = 0; i < 4; i++) {
        d.RTVFormats[i] = DXGI_FORMAT(k.rt_formats[i]);
        if (k.rt_formats[i]) d.NumRenderTargets = i + 1;
    }
    d.DSVFormat = DXGI_FORMAT(k.ds_format);
    d.SampleDesc.Count = k.samples;
}

ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PipelineKey& k, const Variant& vs, const Variant* ps) {
    Lane& lane = L();
    if (lane.last_pso && std::memcmp(&k, &lane.last_key, sizeof(k)) == 0) return lane.last_pso;
    lane.last_key = k;
    uint64_t key = Hash64(&k, sizeof(k));
    Lane::PsoSlot& slot = lane.pso_slots[key & (Lane::kPsoSlots - 1)];
    if (slot.pso && slot.key == key) {
        lane.last_pso = slot.pso;
        return lane.last_pso;
    }
    std::lock_guard lock(shared_lock_);
    lane.last_pso = FindPipeline(k, vs, ps);
    // a pipeline still building comes back null, so it is looked for again
    if (lane.last_pso) slot = {key, lane.last_pso};
    return lane.last_pso;
}

ID3D12PipelineState* D3D12Backend::FindPipeline(const PipelineKey& k, const Variant& vs, const Variant* ps) {
    if (built_ready_.load(std::memory_order_acquire)) TakeBuilt();
    uint64_t key = Hash64(&k, sizeof(k));
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second.Get();
    BuiltPipeline b{k, {vs.dxil.data(), vs.dxil.size()}};
    if (ps) b.ps = {ps->dxil.data(), ps->dxil.size()};
    if (Async()) {
        if (!building_.insert(key).second) return nullptr;
        g_perf.pipelines++;
        // ahead of the queued shaders: its own are built and its draws wait on it alone
        Post([this, b]() mutable {
            std::shared_lock lock(g_d3d12_lock);
            if (g_d3d12 != this) return;
            b.pso = MakePipeline(b);
            if (b.pso) StorePipeline(b.key, b.vs, b.ps, b.pso.Get());
            std::lock_guard built(built_lock_);
            built_.push_back(std::move(b));
            built_ready_.store(true, std::memory_order_release);
        }, true);
        return nullptr;
    }
    g_perf.pipelines++;
    b.pso = MakePipeline(b);
    if (b.pso) StorePipeline(b.key, b.vs, b.ps, b.pso.Get());
    pipelines_[key] = b.pso;
    return b.pso.Get();
}

// any thread
ComPtr<ID3D12PipelineState> D3D12Backend::MakePipeline(const BuiltPipeline& b) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    FillPipelineDesc(b.key, d);
    d.VS = b.vs;
    d.PS = b.ps;
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) {
        LOGE("D3D12: pipeline %016llx failed", static_cast<unsigned long long>(Hash64(&b.key, sizeof(b.key))));
    }
    return pso;
}

// what the build threads made and wrote to the cache, kept on the render thread
void D3D12Backend::TakeBuilt() {
    std::lock_guard lock(built_lock_);
    built_ready_ = false;
    for (BuiltPipeline& b : built_) {
        uint64_t key = Hash64(&b.key, sizeof(b.key));
        building_.erase(key);
        pipelines_[key] = std::move(b.pso);
    }
    built_.clear();
}

ID3D12PipelineState* D3D12Backend::EnsureResolvePipeline(DXGI_FORMAT rtv, bool ms, bool filter) {
    uint64_t key = uint64_t(rtv) << 2 | uint64_t(filter) << 1 | ms;
    auto& pso = resolve_pipelines_[key];
    if (pso) return pso.Get();
    std::string src = std::string("#define MS ") + (ms ? "1" : "0") + "\n#define FILTER " + (filter ? "1" : "0") + "\n" +
                      kResolveHlsl;
    std::vector<uint8_t> vs;
    std::vector<uint8_t> ps;
    if (!CompileHlsl("#define vs main\n" + src, L"vs_6_0", vs)) return nullptr;
    if (!CompileHlsl("#define ps main\n" + src, L"ps_6_0", ps)) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs.data(), vs.size()};
    d.PS = {ps.data(), ps.size()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = 1;
    dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso));
    return pso.Get();
}

// Textures

// change detection over large spans: four lanes run side by side instead of one multiply chain
uint64_t SpanHash(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    constexpr size_t kLanes = 4;
    auto* p = static_cast<const uint8_t*>(data);
    uint64_t h[kLanes] = {seed, seed + 1, seed + 2, seed + 3};
    size_t i = 0;
    for (; i + kLanes * 8 <= n; i += kLanes * 8) {
        for (size_t k = 0; k < kLanes; k++) {
            uint64_t v;
            std::memcpy(&v, p + i + k * 8, 8);
            h[k] = (h[k] ^ v) * kMul;
            h[k] ^= h[k] >> 29;
        }
    }
    return Hash64(h, sizeof(h), Hash64(p + i, n - i, n));
}

// the guest bytes a texture covers, levels and faces included, as address and size
template <class F>
void EachSpan(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels, F f) {
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    uint32_t prev_addr = 0;
    uint64_t prev_total = 0;
    bool has_prev = false;
    for (const xenos::Level& l : levels) {
        uint64_t bytes = uint64_t(l.pitch_blocks) * l.rows_blocks * fi.bytes;
        uint64_t total = l.face_stride ? uint64_t(l.face_stride) * (t.depth - 1) + bytes : bytes;
        if (has_prev && l.address == prev_addr) {
            prev_total = std::max(prev_total, total);
            continue;
        }
        if (has_prev) f(prev_addr, uint32_t(std::min<uint64_t>(prev_total, UINT32_MAX - prev_addr)));
        prev_addr = l.address;
        prev_total = total;
        has_prev = true;
    }
    if (has_prev) f(prev_addr, uint32_t(std::min<uint64_t>(prev_total, UINT32_MAX - prev_addr)));
}

uint64_t GuestHash(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
    uint64_t h = 0;
    EachSpan(t, levels, [&](uint32_t address, uint32_t size) { h = SpanHash(Guest(address), size, h); });
    return h;
}

// checks a texture's bytes hold before its pages are watched for writes: well past a 15 fps video even at 2000 fps
constexpr uint32_t kWatchAfter = 240;

uint32_t PhysicalOf(uint32_t address) { return address & (mem::kPhysicalSize - 1); }

uint64_t PageWrites(const Texture& tex) {
    uint64_t sum = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        sum += mem::WriteSum(PhysicalOf(address), size);
    });
    return sum;
}

// nothing wrote a watched texture's pages since it was watched; a write ends the watch
bool Unwritten(Texture& tex) {
    if (!tex.watched) return false;
    uint64_t writes = mem::Writes();
    if (writes == tex.writes_seen) return true;
    if (PageWrites(tex) != tex.write_sum) {
        tex.watched = false;
        tex.stable = 0;
        return false;
    }
    tex.writes_seen = writes;
    return true;
}

// counts before protection: a write that lands after the hash that follows still moves them
bool WatchPages(Texture& tex) {
    tex.writes_seen = mem::Writes();
    tex.write_sum = PageWrites(tex);
    bool ok = true;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        ok = ok && mem::Watch(PhysicalOf(address), size);
    });
    tex.watched = ok;
    return ok;
}

DXGI_FORMAT HostTextureFormat(const xenos::TextureFetch& t) {
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool is_signed = std::any_of(std::begin(t.sign), std::end(t.sign), [](xenos::Sign s) {
        return s == xenos::Sign::Signed;
    });
    return is_signed && fi.host_signed != DXGI_FORMAT_UNKNOWN ? fi.host_signed : fi.host;
}

// a committed resource per texture cost ~0.25 ms on the render thread, hundreds a frame while the title streams
constexpr uint64_t kTextureHeapSize = 128ull << 20;

ComPtr<ID3D12Resource> D3D12Backend::PlaceTexture(const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state) {
    ComPtr<ID3D12Resource> res;
    D3D12_RESOURCE_ALLOCATION_INFO info = dev_->GetResourceAllocationInfo(0, 1, &d);
    if (info.SizeInBytes > kTextureHeapSize) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&res));
        return res;
    }
    uint64_t at = (texture_heap_used_ + info.Alignment - 1) & ~(info.Alignment - 1);
    if (texture_heaps_.empty() || at + info.SizeInBytes > kTextureHeapSize) {
        D3D12_HEAP_DESC hd{kTextureHeapSize, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES};
        ComPtr<ID3D12Heap> heap;
        if (FAILED(dev_->CreateHeap(&hd, IID_PPV_ARGS(&heap)))) return res;
        texture_heaps_.push_back(heap);
        at = 0;
    }
    if (FAILED(dev_->CreatePlacedResource(texture_heaps_.back().Get(), at, &d, state, nullptr, IID_PPV_ARGS(&res)))) {
        return res;
    }
    texture_heap_used_ = at + info.SizeInBytes;
    return res;
}

Texture* D3D12Backend::EnsureTexture(const xenos::TextureFetch& t) {
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty()) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.res) {
        bool volume = t.dimension == xenos::Dimension::D3;
        tex.format = HostTextureFormat(t);
        tex.levels = uint32_t(levels.size());
        // block compressed textures are whole blocks on the host
        uint32_t block = xenos::Info(t.format).host_block;
        uint32_t w = (t.width + block - 1) / block * block;
        uint32_t h = (t.height + block - 1) / block * block;
        D3D12_RESOURCE_DESC d = TextureDesc(tex.format, w, h, t.depth, tex.levels, volume);
        tex.state = D3D12_RESOURCE_STATE_COPY_DEST;
        tex.res = PlaceTexture(d, tex.state);
        if (!tex.res) {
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

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void D3D12Backend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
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
void D3D12Backend::LatchPackImage(Texture& tex) {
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
    if (it->second.res) tex.swap = &it->second;
    tex.pack_key = 0;
}

void D3D12Backend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    D3D12_RESOURCE_DESC d = TextureDesc(r.format, img.width, img.height, 1, r.levels);
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    r.state = D3D12_RESOURCE_STATE_COPY_DEST;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, r.state, nullptr, IID_PPV_ARGS(&r.res)))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    for (uint32_t l = 0; l < r.levels; l++) UploadRows(r.res.Get(), l, img.levels[l].px, img.levels[l].pitch);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets go
// of its old copy before it draws
void D3D12Backend::ReleasePackTextures() {
    for (auto& [key, pack] : pack_textures_) CurrentFrame().garbage.push_back(pack.res);
    pack_textures_.clear();
    texture_views_.clear();
    texture_view_resets_++;
}

// the bytes hashed again and uploaded when they changed; bytes that held long enough get their pages watched first, so
// the hash after it sees every write before it
void D3D12Backend::CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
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
uint64_t D3D12Backend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// the textures this frame bound are hashed for the next on the pool threads while the render thread goes on, as
// most are bound again
void D3D12Backend::HashAhead() {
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
Texture* D3D12Backend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    if (!OnRenderThread()) {
        auto made = frame_textures_.find(key);
        return made != frame_textures_.end() ? made->second : nullptr;
    }
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

// a level's slice into plane z of an upload footprint
void CopyRows(const std::vector<uint8_t>& rows, uint32_t pitch, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp,
              UINT row_count, UINT64 row_size, uint32_t z, uint8_t* out) {
    for (UINT r = 0; r < row_count; r++) {
        size_t src = size_t(r) * pitch;
        if (src + row_size > rows.size()) break;
        std::memcpy(out + (size_t(z) * row_count + r) * fp.Footprint.RowPitch, rows.data() + src, size_t(row_size));
    }
}

// each level of each face or array slice is a subresource; a volume's slices are planes of one
void D3D12Backend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = t.dimension == xenos::Dimension::D3;
    uint32_t faces = volume ? 1 : t.depth;
    Transition(tex.res.Get(), tex.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_RESOURCE_DESC desc = tex.res->GetDesc();
    std::vector<uint8_t> rows;
    tex.flags = 0;
    g_perf.tex_uploads++;
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size(); l++) {
            uint32_t sub = l + face * tex.levels;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
            UINT row_count;
            UINT64 row_size;
            UINT64 total;
            dev_->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &row_count, &row_size, &total);
            Alloc a = UploadTexels(total);
            g_perf.tex_bytes += total;
            uint32_t planes = volume ? fp.Footprint.Depth : 1;
            const uint8_t* memory = Guest(0);
            for (uint32_t z = 0; z < planes; z++) {
                uint32_t pitch = 0;
                xenos::LoadLevel(memory, t, levels[l], volume ? z : face, rows, pitch);
                if (ext_) ext_->Decoded(t, volume ? z : face, l, rows, pitch, tex.flags);
                CopyRows(rows, pitch, fp, row_count, row_size, z, a.cpu);
            }
            fp.Offset = a.offset;
            D3D12_TEXTURE_COPY_LOCATION dst{tex.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            dst.SubresourceIndex = sub;
            D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            src.PlacedFootprint = fp;
            L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
    }
}

// one 2D subresource from host rows
void D3D12Backend::UploadRows(ID3D12Resource* res, uint32_t sub, const std::vector<uint8_t>& rows, uint32_t pitch) {
    D3D12_RESOURCE_DESC desc = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT row_count;
    UINT64 row_size;
    UINT64 total;
    dev_->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &row_count, &row_size, &total);
    Alloc a = UploadTexels(total);
    CopyRows(rows, pitch, fp, row_count, row_size, 0, a.cpu);
    fp.Offset = a.offset;
    D3D12_TEXTURE_COPY_LOCATION dst{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    dst.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    src.PlacedFootprint = fp;
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

// the fetch constant's swizzle numbers components as D3D12's component mapping does: 0 to 3, 4 zero, 5 one
UINT ComponentMapping(const xenos::TextureFetch& t) {
    uint8_t s[4] = {t.swizzle[0], t.swizzle[1], t.swizzle[2], t.swizzle[3]};
    if (t.format == xenos::TexFormat::k_DXT5A || t.format == xenos::TexFormat::k_DXT3A) {
        for (uint8_t& c : s) {
            if (c < 4) c = 0;
        }
    }
    return D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(s[0], s[1], s[2], s[3]);
}

// the resolve a fetch reads in place of guest memory, null for none
// a 3D or stacked fetch whose fetch constant holds a 2D texture: one layer as 2D, or multiple slices as a 2D array
bool FlatFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2 && t.depth <= 1;
}

bool StackedFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2 && t.depth > 1;
}

Resolved* D3D12Backend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b, ShaderStage stage,
                                     uint32_t slot) {
    uint64_t key = 0;
    if (ext_ && ext_->RemapsSamples()) ext_->Sample(t.base, stage, slot, key);
    auto resolved = resolved_.find(ResolvedKey(t.base, key));
    if (resolved == resolved_.end()) return nullptr;
    // a block compressed fetch never reads a resolve: the address was reused since
    bool blocks = xenos::Info(t.format).block > 1 && resolved->second.copied != int32_t(t.format);
    bool cube = b.dimension == uint8_t(xenos::Dimension::Cube);
    bool stacked = StackedFetch(b, t);
    bool fits = resolved->second.cube ? cube
              : resolved->second.faces > 1 ? (stacked || b.dimension <= 1)
                                           : (b.dimension <= 1 || FlatFetch(b, t));
    return fits && !blocks ? &resolved->second : nullptr;
}

void ReadFetch(const State& s, uint32_t index, uint32_t out[6]) {
    for (uint32_t k = 0; k < 6; k++) out[k] = Be32(s.fetch + (index * 6 + k) * 4);
}

// which of the stage's fetches are flat (FlatFetch) or stacked 2D arrays (StackedFetch)
void Classify3DFetches(const State& s, const ShaderInfo& info, bool flat[32], bool stacked[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        if (info.textures[i].dimension != uint8_t(xenos::Dimension::D3)) continue;
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        flat[i] = FlatFetch(info.textures[i], t);
        stacked[i] = StackedFetch(info.textures[i], t);
    }
}

// what the extension's Sampled makes of each texture the stage binds
void D3D12Backend::TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool resolve = FindResolved(t, info.textures[i], stage, i) != nullptr;
        Texture* tex = resolve ? nullptr : FrameTexture(fetch, t);
        ext_->Sampled(t, resolve, tex ? tex->flags : 0, flags[i]);
    }
}

// a texture view's slot in texture_view_heap_, made the first time any lane wants it
uint32_t D3D12Backend::MakeTextureView(const ViewKey& key, const D3D12_SHADER_RESOURCE_VIEW_DESC& v) {
    std::lock_guard lock(shared_lock_);
    if (texture_views_.size() >= kTextureViews) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: %u texture views made, starting over", kTextureViews);
        texture_views_.clear();
        texture_view_resets_++;
    }
    Lane& lane = L();
    if (lane.view_resets != texture_view_resets_) {
        lane.texture_views.clear();
        lane.view_resets = texture_view_resets_;
    }
    auto [view, added] = texture_views_.try_emplace(key, uint32_t(texture_views_.size()));
    if (added) {
        ID3D12Resource* res = key.fits ? key.tex->res.Get() : nullptr;
        dev_->CreateShaderResourceView(res, &v, TextureView(view->second));
    }
    lane.texture_views.emplace(key, view->second);
    return view->second;
}

Shown D3D12Backend::FillTextureView(const TextureBinding& b, const uint32_t fetch[6], D3D12_CPU_DESCRIPTOR_HANDLE at,
                                    ShaderStage stage, uint32_t slot) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Shader4ComponentMapping = ComponentMapping(t);
    if (Resolved* found = FindResolved(t, b, stage, slot)) {
        Resolved& r = *found;
        Transition(r.res.Get(), r.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        v.Format = r.format;
        if (r.cube) {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            v.TextureCube.MipLevels = 1;
        } else if (r.faces > 1 && StackedFetch(b, t)) {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            v.Texture2DArray.MipLevels = 1;
            v.Texture2DArray.FirstArraySlice = 0;
            v.Texture2DArray.ArraySize = r.faces;
        } else {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            v.Texture2D.MipLevels = 1;
        }
        dev_->CreateShaderResourceView(r.res.Get(), &v, at);
        // host texel i holds title position i / s, the console's texel i title position i;
        // depth resolves (shadow maps, scene depth) stay at full host resolution for PCF and depth reads
        float shift = (r.faces > 1 || r.depth) ? 0 : (r.scale - 1) / 2;
        return {r.res.Get(), &r.state, shift};
    }
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    v.Format = tex ? tex->format : DXGI_FORMAT_R8G8B8A8_UNORM;
    bool flat = FlatFetch(b, t);
    bool stacked = StackedFetch(b, t);
    if (stacked) {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipLevels = tex ? tex->levels : 1;
        v.Texture2DArray.FirstArraySlice = 0;
        v.Texture2DArray.ArraySize = t.depth;
    } else {
        switch (flat ? uint8_t(xenos::Dimension::D2) : b.dimension) {
            case 2:
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                v.Texture3D.MipLevels = tex ? tex->levels : 1;
                break;
            case 3:
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                v.TextureCube.MipLevels = tex ? tex->levels : 1;
                break;
            default:
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                v.Texture2D.MipLevels = tex ? tex->levels : 1;
                break;
        }
    }
    // a fetch whose texture the host cannot hold reads zero, as does a dimension the texture lacks
    bool fits = tex && (b.dimension != 3 || t.dimension == xenos::Dimension::Cube) &&
                (b.dimension != 2 || t.dimension == xenos::Dimension::D3 || flat || stacked);
    if (fits) Transition(tex->res.Get(), tex->state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    // made once, copied after
    ViewKey key{tex, uint32_t(b.dimension), v.Shader4ComponentMapping, fits};
    Lane& lane = L();
    if (lane.view_resets != texture_view_resets_) {
        lane.texture_views.clear();
        lane.view_resets = texture_view_resets_;
    }
    auto kept = lane.texture_views.find(key);
    uint32_t view = kept != lane.texture_views.end() ? kept->second : MakeTextureView(key, v);
    dev_->CopyDescriptorsSimple(1, at, TextureView(view), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (!fits) return {};
    return {tex->res.Get(), &tex->state};
}

// the fetch constant's filters, overridden by the instruction's where it sets them
D3D12_SAMPLER_DESC D3D12Backend::SamplerDesc(const TextureBinding& b, const uint32_t fetch[6]) const {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    uint32_t mip = b.mip != kFilterFromFetch ? b.mip : t.mip_filter;
    // the setting, on linear mipped textures only: depth maps and resolves keep their own filter
    bool mipped = t.mip_base && t.mip_max && mip != 2;
    // 0 off, else 2 to 16 as a level of 2 to 5
    uint32_t level = std::min<uint32_t>(std::bit_width(std::max(app::Get().aniso, 1u)), 5);
    uint32_t aniso = (min & 1) && mipped ? level : 0;
    D3D12_SAMPLER_DESC d{};
    if (aniso > 1 && ((min & 1) || (mag & 1))) {
        d.Filter = D3D12_FILTER_ANISOTROPIC;
        d.MaxAnisotropy = 1u << (aniso - 1);
    } else {
        d.Filter = D3D12_ENCODE_BASIC_FILTER(min & 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mag & 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mip == 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             D3D12_FILTER_REDUCTION_TYPE_STANDARD);
    }
    d.AddressU = AddressMode(t.clamp[0]);
    d.AddressV = AddressMode(t.clamp[1]);
    d.AddressW = AddressMode(t.clamp[2]);
    // fetch dword 5 bits 0 and 1: black, white, then the two YCbCr blacks
    static constexpr float kBorders[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0.5f, 0, 0.5f, 0}, {0, 0.5f, 0.5f, 0}};
    const float(&border)[4] = kBorders[fetch[5] & 3];
    std::copy(std::begin(border), std::end(border), d.BorderColor);
    d.MipLODBias = t.lod_bias / 32.0f;
    d.MinLOD = float(t.mip_min);
    // the base map filter samples level mip_min alone
    d.MaxLOD = mip == 2 ? float(t.mip_min) + 0.25f : float(t.mip_max);
    return d;
}

// a full sampler heap waits for the GPU only while the next one is still in use
void D3D12Backend::NextSamplerHeap() {
    sampler_fences_[sampler_at_] = fence_value_ + 1;  // the next Submit's fence
    sampler_at_ = (sampler_at_ + 1) % kSamplerHeaps;
    if (sampler_fences_[sampler_at_] > fence_value_) {
        Submit(true);
    } else {
        WaitFence(sampler_fences_[sampler_at_]);
    }
    sampler_heap_ = sampler_heaps_[sampler_at_];
    sampler_sets_.clear();
    samplers_used_ = 0;
    sampler_switches_++;
    Begin();  // binds the new heap, dropping tables made with the old one
}

// the first of n samplers made for descs in a row, found again for the same descs
uint32_t D3D12Backend::SamplerRun(const D3D12_SAMPLER_DESC* descs, uint32_t n) {
    uint64_t key = Hash64(descs, n * sizeof(D3D12_SAMPLER_DESC), n);
    Lane& lane = L();
    if (lane.sampler_switches != sampler_switches_) {
        lane.sampler_sets.clear();
        lane.sampler_switches = sampler_switches_;
    }
    auto kept = lane.sampler_sets.find(key);
    if (kept != lane.sampler_sets.end()) return kept->second;
    std::lock_guard lock(shared_lock_);
    auto it = sampler_sets_.find(key);
    if (it == sampler_sets_.end()) {
        if (samplers_used_ + n > kSamplerCount) {
            // a batch draws with the heap bound before it, which Prepare filled
            if (!OnRenderThread()) return 0;
            NextSamplerHeap();
            lane.sampler_sets.clear();
            lane.sampler_switches = sampler_switches_;
        }
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = sampler_heap_->GetCPUDescriptorHandleForHeapStart();
        for (uint32_t i = 0; i < n; i++) {
            dev_->CreateSampler(&descs[i], {cpu.ptr + SIZE_T(samplers_used_ + i) * sampler_inc_});
        }
        it = sampler_sets_.emplace(key, samplers_used_).first;
        samplers_used_ += n;
    }
    lane.sampler_sets.emplace(key, it->second);
    return it->second;
}

D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::SamplerTable(uint32_t first) const {
    return {sampler_heap_->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(first) * sampler_inc_};
}

// copied from the ready made ones, count at most kPsTextures
void D3D12Backend::NullViews(uint32_t first, uint32_t count) {
    if (count) dev_->CopyDescriptorsSimple(count, ViewCpu(first), CopyView(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

// a table with texture views from slot first on and their samplers; slots past the shader's hold null views
uint32_t D3D12Backend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t first,
                                    uint32_t slots, uint32_t* samplers, bool& made) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    made = false;
    if (used == 0) {
        L().draw_resolves[side] = {};
        if (L().empty_table[side] == ~0u) {
            made = true;
            uint32_t tbl = AllocViews(first + slots);
            NullViews(tbl + first, slots);
            L().empty_table[side] = tbl;
        }
        return L().empty_table[side];
    }
    Table t;
    t.info = &info;
    t.aniso = app::Get().aniso;
    for (uint32_t i = 0; i < used; i++) ReadFetch(s, info.textures[i].fetch, t.fetch[i]);
    size_t fetch_bytes = used * sizeof(t.fetch[0]);
    // the shader and fetch constants of the stage's last draw: its tables again. An extension may pick by pass.
    bool cache_tables = !ext_ || !ext_->RemapsSamples();
    Binds::Stage& kept = L().binds.stages[side];
    bool same = cache_tables && kept.info == &info && kept.aniso == t.aniso;
    if (same && std::memcmp(kept.fetch, t.fetch, fetch_bytes) == 0) {
        std::copy_n(kept.samplers, used, samplers);
        L().draw_resolves[side] = kept.resolves;
        return kept.table;
    }
    // or the tables an earlier draw made for them
    uint64_t key = Hash64(t.fetch, fetch_bytes, uint64_t(uintptr_t(&info)) + t.aniso);
    auto found = L().tables[side].find(key);
    bool hit = cache_tables && found != L().tables[side].end() && found->second.info == &info &&
               found->second.aniso == t.aniso && std::memcmp(found->second.fetch, t.fetch, fetch_bytes) == 0;
    if (hit) {
        for (uint32_t i = 0; i < used; i++) {
            const Shown& shown = found->second.shown[i];
            if (shown.res) Transition(shown.res, *shown.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        }
        t.table = found->second.table;
        std::copy_n(found->second.samplers, used, t.samplers);
        t.resolves = found->second.resolves;
    } else {
        made = true;
        t.table = AllocViews(first + slots);
        for (uint32_t i = 0; i < used; i++) {
            const TextureBinding& b = info.textures[i];
            t.shown[i] = FillTextureView(b, t.fetch[i], ViewCpu(t.table + first + i), stage, i);
            D3D12_SAMPLER_DESC d = SamplerDesc(b, t.fetch[i]);
            t.samplers[i] = SamplerRun(&d, 1);
            if (t.shown[i].shift > 0) {
                bool point = D3D12_DECODE_MIN_FILTER(d.Filter) == D3D12_FILTER_TYPE_POINT &&
                             D3D12_DECODE_MAG_FILTER(d.Filter) == D3D12_FILTER_TYPE_POINT;
                t.resolves.slots |= 1u << i;
                if (point) t.resolves.point |= 1u << i;
                t.resolves.shift = t.shown[i].shift;
            }
        }
        NullViews(t.table + first + used, slots - used);
        if (cache_tables) L().tables[side][key] = t;
    }
    kept.info = &info;
    kept.aniso = t.aniso;
    std::memcpy(kept.fetch, t.fetch, fetch_bytes);
    kept.table = t.table;
    std::copy_n(t.samplers, used, kept.samplers);
    kept.resolves = t.resolves;
    L().draw_resolves[side] = t.resolves;
    std::copy_n(t.samplers, used, samplers);
    return t.table;
}

// Draws

// RB_DEPTHCONTROL bits the pipeline reads; the unread ones made a pipeline per value
uint32_t PipelineDepthControl(uint32_t c) {
    uint32_t used = 0;
    if (Bits(c, 1, 1)) used |= 0x76;
    if (Bits(c, 0, 1)) used |= Bits(c, 7, 1) ? 0xFFFFFF81 : 0x000FFF01;
    return c & used;
}

void D3D12Backend::FillKeyStates(const State& s, float scale, PipelineKey& k) const {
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

// the colour targets the pixel shader writes and the mask lets through, and the depth target when tested
bool D3D12Backend::BindTargets(const State& s, const ShaderInfo& ps, PipelineKey& k, Bound& b) {
    uint32_t height = TargetHeight(s);
    uint32_t surface_info = s.Reg(kRbSurfaceInfo);
    uint32_t color_mask = s.Reg(kRbColorMask);
    uint32_t depth_control = Bits(s.Reg(kRbDepthControl), 0, 3);
    uint32_t depth_info = depth_control ? s.Reg(kRbDepthInfo) : 0;
    uint32_t color_info[4] = {};
    for (uint32_t i = 0; i < 4; i++) {
        if ((ps.exports >> i & 1) && Bits(color_mask, 4 * i, 4)) color_info[i] = ColorInfo(s, i);
    }
    bool can_cache = OnRenderThread() && span_clears_.empty() && (!ext_ || !ext_->RemapsSamples());
    if (can_cache && target_cache_.valid && target_cache_.surface_info == surface_info &&
        target_cache_.color_mask == color_mask && target_cache_.depth_control == depth_control &&
        target_cache_.depth_info == depth_info && target_cache_.exports == ps.exports &&
        target_cache_.tiled_width == s.tiled_width && target_cache_.height == height &&
        target_cache_.scale == scale_ && std::memcmp(target_cache_.color_info, color_info, sizeof(color_info)) == 0) {
        for (uint32_t i = 0; i < target_cache_.rt_count; i++) {
            if (target_cache_.rt[i]) {
                Transition(target_cache_.rt[i]->res.Get(), target_cache_.rt[i]->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
        }
        if (target_cache_.ds) {
            Transition(target_cache_.ds->res.Get(), target_cache_.ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        }
        b = target_cache_.bound;
        k.samples = target_cache_.samples;
        for (uint32_t i = 0; i < 4; i++) k.rt_formats[i] = target_cache_.rt_formats[i];
        k.ds_format = target_cache_.ds_format;
        if (Latch(L().binds.targets, target_cache_.views)) {
            L().cl->OMSetRenderTargets(target_cache_.rt_count, target_cache_.rt_count ? target_cache_.rtv : nullptr,
                                       FALSE, target_cache_.ds ? &target_cache_.dsv : nullptr);
        }
        return true;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE rtv[4];
    Target* rt_ptrs[4] = {};
    uint32_t count = 0;
    b = {TargetWidth(s), height, scale_};
    k.samples = HostSamples(SurfaceSamples(s));
    for (uint32_t i = 0; i < 4; i++) {
        if (!(ps.exports >> i & 1) || !Bits(color_mask, 4 * i, 4)) continue;
        Target* t = ColorTarget(s, i, height);
        if (!t) continue;
        ApplySpanClear(*t);
        Transition(t->res.Get(), t->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        if (!b.rt) b.rt = t;
        k.rt_formats[i] = t->fmt;
        while (count < i) {
            k.rt_formats[count] = kNullRtvFormat;
            rt_ptrs[count] = nullptr;
            rtv[count++] = Rtv(kNullRtv);
        }
        rt_ptrs[count] = t;
        rtv[count++] = Rtv(t->view);
    }
    Target* ds = nullptr;
    if (depth_control) {
        ds = DepthTarget(s, height);
        if (ds) {
            ApplySpanClear(*ds);
            Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            k.ds_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        }
    }
    if (!count && !ds) return false;
    b.ds = ds;
    b.scale = b.rt ? b.rt->scale : ds->scale;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = ds ? Dsv(ds->view) : D3D12_CPU_DESCRIPTOR_HANDLE{};
    TargetViews views;
    for (uint32_t i = 0; i < count; i++) views.rtv[i] = rtv[i].ptr;
    views.dsv = dsv.ptr;
    if (Latch(L().binds.targets, views)) {
        L().cl->OMSetRenderTargets(count, count ? rtv : nullptr, FALSE, ds ? &dsv : nullptr);
    }
    if (can_cache) {
        target_cache_.valid = true;
        target_cache_.surface_info = surface_info;
        std::memcpy(target_cache_.color_info, color_info, sizeof(color_info));
        target_cache_.depth_info = depth_info;
        target_cache_.color_mask = color_mask;
        target_cache_.depth_control = depth_control;
        target_cache_.exports = ps.exports;
        target_cache_.tiled_width = s.tiled_width;
        target_cache_.height = height;
        target_cache_.scale = scale_;
        for (uint32_t i = 0; i < 4; i++) {
            target_cache_.rt[i] = rt_ptrs[i];
            target_cache_.rt_formats[i] = k.rt_formats[i];
            target_cache_.rtv[i] = i < count ? rtv[i] : D3D12_CPU_DESCRIPTOR_HANDLE{};
        }
        target_cache_.rt_count = count;
        target_cache_.ds = ds;
        target_cache_.bound = b;
        target_cache_.ds_format = k.ds_format;
        target_cache_.samples = k.samples;
        target_cache_.dsv = dsv;
        target_cache_.views = views;
    }
    return true;
}

// the title's viewport over a w x h target: window = ndc * scale + offset, mapped to the host's ndc
void D3D12Backend::FillDrawConstants(const State& s, const Bound& b, DrawConstants& c) const {
    float w = float(b.w);
    float h = float(b.h);
    uint32_t vte = s.Reg(kPaClVteCntl);
    auto vp = [&](uint32_t i, float fallback) { return Bits(vte, i, 1) ? s.RegF(kPaClVportXScale + i) : fallback; };
    float xs = vp(0, 1);
    float xo = vp(1, 0);
    float ys = vp(2, 1);
    float yo = vp(3, 0);
    float zs = vp(4, 1);
    float zo = vp(5, 0);
    if (Bits(s.Reg(kPaSuScModeCntl), 16, 1)) {
        uint32_t wo = s.Reg(kPaScWindowOffset);
        xo += float(SignedBits(wo, 0, 15));
        yo += float(SignedBits(wo, 16, 15));
    }
    // Direct3D 9 pixel centres sit on whole coordinates: positions move half a host pixel, so an edge through a title
    // pixel centre covers that whole title pixel. Inputs are read where the pixel covers; resolves sampled back by
    // resolve_shift then read as the console's textures do, so copies stay pixel exact at any scale
    bool whole_centres = !Bits(s.Reg(kPaSuVtxCntl), 0, 1);
    bool screen_space = !Bits(vte, 0, 1);
    if (whole_centres) {
        float half = screen_space ? 0.5f : 0.5f / b.scale;
        xo += half;
        yo += half;
    }
    c = {};
    c.ndc_scale[0] = xs * 2 / w;
    c.ndc_scale[1] = -ys * 2 / h;
    c.ndc_scale[2] = zs;
    c.ndc_offset[0] = xo * 2 / w - 1;
    c.ndc_offset[1] = 1 - yo * 2 / h;
    c.ndc_offset[2] = zo;
    uint32_t cc = s.Reg(kRbColorControl);
    c.alpha_func = Bits(cc, 3, 1) ? Bits(cc, 0, 3) : 7;
    c.alpha_ref = s.RegF(kRbAlphaRef);
    c.vpos_scale = 1 / b.scale;
    c.vtx_fmt = Bits(vte, 8, 3);
    // bits 0 to 5 enable the user planes, 16 turns clipping off
    uint32_t clip = s.Reg(kPaClClipCntl);
    for (uint32_t i = 0; i < 6; i++) {
        bool on = Bits(clip, i, 1) && !Bits(clip, 16, 1);
        if (on) std::memcpy(c.clip[i], s.clip_planes[i], sizeof(c.clip[i]));
    }
}

// the window scissor in the target's pixels, within w x h
Rect D3D12Backend::GuestScissor(const State& s, uint32_t w, uint32_t h) const {
    uint32_t tl = s.Reg(kPaScWindowScissorTl);
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    int32_t x1 = Bits(tl, 0, 15);
    int32_t y1 = Bits(tl, 16, 15);
    int32_t x2 = Bits(br, 0, 15);
    int32_t y2 = Bits(br, 16, 15);
    if (!Bits(tl, 31, 1)) {
        uint32_t wo = s.Reg(kPaScWindowOffset);
        x1 += SignedBits(wo, 0, 15);
        x2 += SignedBits(wo, 0, 15);
        y1 += SignedBits(wo, 16, 15);
        y2 += SignedBits(wo, 16, 15);
    }
    // a draw predicated to some tiles covers only them
    const Rect& p = s.predicated;
    if (p.x2 > p.x1) {
        x1 = std::max(x1, p.x1);
        y1 = std::max(y1, p.y1);
        x2 = std::max(std::min(x2, p.x2), x1);
        y2 = std::max(std::min(y2, p.y2), y1);
    }
    auto clamp = [](int32_t v, uint32_t limit) { return std::clamp(v, 0, int32_t(limit)); };
    return {clamp(x1, w), clamp(y1, h), clamp(x2, w), clamp(y2, h)};
}

// a pixel is in the rect when its centre is, as the scaled geometry rasterizes, so tiles meet without a gap
D3D12_RECT D3D12Backend::HostRect(const Rect& r, float scale) const {
    auto edge = [scale](int32_t v) { return LONG(std::ceil(v * scale - 0.5f)); };
    return {edge(r.x1), edge(r.y1), edge(r.x2), edge(r.y2)};
}

// the topology of a primitive type the host draws as the title gives it; false for the ones made lists
bool DirectTopology(uint32_t prim, D3D12_PRIMITIVE_TOPOLOGY& topo) {
    switch (prim) {
        case kPrimPointList: topo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST; return true;
        case kPrimLineList: topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST; return true;
        case kPrimLineStrip: topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP; return true;
        case kPrimTriangleList: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST; return true;
        case kPrimTriangleStrip: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP; return true;
        default: return false;
    }
}

struct IndexRange {
    uint32_t min;
    uint32_t max;
};

// 16 bit indices widened, a strip cut as the host's 32 bit one; their range without cuts, in one branch free pass
IndexRange CopyIndices16(const uint8_t* in, uint32_t count, bool swap, uint32_t* out) {
    uint16_t lo = 0xFFFF;
    uint16_t hi = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint16_t v;
        std::memcpy(&v, in + i * 2, 2);
        v = swap ? __builtin_bswap16(v) : v;
        bool cut = v == 0xFFFF;
        lo = std::min(lo, v);
        hi = std::max(hi, uint16_t(cut ? 0 : v));
        out[i] = cut ? 0xFFFFFFFFu : v;
    }
    return {lo, hi};
}

template <class Swap>
IndexRange CopyIndices32(const uint8_t* in, uint32_t count, Swap swap, uint32_t* out) {
    uint32_t lo = UINT32_MAX;
    uint32_t hi = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t v;
        std::memcpy(&v, in + i * 4, 4);
        v = swap(v);
        bool cut = v == 0xFFFF || v == 0xFFFFFFFF;
        lo = std::min(lo, cut ? UINT32_MAX : v);
        hi = std::max(hi, cut ? 0u : v);
        out[i] = v;
    }
    return {lo, hi};
}

IndexRange CopyIndices32(const uint8_t* in, uint32_t count, xenos::Endian e, uint32_t* out) {
    auto swap8in16 = [](uint32_t v) { return (v & 0xFF00FF00u) >> 8 | (v & 0x00FF00FFu) << 8; };
    auto swap8in32 = [](uint32_t v) { return __builtin_bswap32(v); };
    auto swap16in32 = [](uint32_t v) { return v >> 16 | v << 16; };
    auto none = [](uint32_t v) { return v; };
    switch (e) {
        case xenos::Endian::Swap8In16: return CopyIndices32(in, count, swap8in16, out);
        case xenos::Endian::Swap8In32: return CopyIndices32(in, count, swap8in32, out);
        case xenos::Endian::Swap16In32: return CopyIndices32(in, count, swap16in32, out);
        default: return CopyIndices32(in, count, none, out);
    }
}

// the title's indices straight into the upload ring, byte order fixed
bool D3D12Backend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max, bool& idx16) {
    idx16 = !a.index32;
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    KeptIndices& kept = L().kept_indices[KeptSlot(a.indices, a.count, format)];
    bool match = kept.data == a.indices && kept.count == a.count && kept.format == format;
    bool same = match && kept.epoch == L().upload_epoch;
    bool held = match && kept.frame == data_ring_epoch_ && UnwrittenRange(kept);
    if (a.fenced && (same || held)) {
        L().perf.idx_hits++;
        if (held) kept.rewrites = 0;
        min = kept.min;
        max = kept.max;
        DXGI_FORMAT fmt = idx16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
        UINT bytes = UINT(a.count) * (idx16 ? 2u : 4u);
        D3D12_INDEX_BUFFER_VIEW v{kept.gpu, bytes, fmt};
        if (Latch(L().binds.ib, v)) L().cl->IASetIndexBuffer(&v);
        return true;
    }
    size_t bytes = size_t(a.count) * (idx16 ? 2u : 4u);
    L().perf.idx_misses++;
    L().perf.idx_bytes += bytes;
    Alloc ib = UploadData(bytes, idx16 ? 2 : 4);
    if (!ib.cpu) return false;
    uint32_t rewrites = match ? kept.rewrites : 0;
    if (a.fenced) {
        kept = {a.indices, a.count, format, L().upload_epoch, ib.gpu, 0, 0, data_ring_epoch_,
                false,     0,       0,      0,               0,      rewrites};
        if (bytes >= kWatchedStream && rewrites < kRewritesWatched) WatchRange(kept, a.indices, bytes);
    }
    xenos::Endian e = xenos::Endian(a.index_endian);
    IndexRange r{};
    if (idx16) {
        bool swap16 = e == xenos::Endian::Swap8In16;
        idx16_tmp_.resize(a.count);
        uint16_t* tmp = idx16_tmp_.data();
        uint32_t lo = UINT32_MAX, hi = 0;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            if (swap16) v = __builtin_bswap16(v);
            tmp[i] = v;
            if (v == 0xFFFF) continue;
            lo = std::min(lo, uint32_t(v));
            hi = std::max(hi, uint32_t(v));
        }
        std::memcpy(ib.cpu, tmp, bytes);
        r = {lo, hi};
    } else {
        r = CopyIndices32(a.indices, a.count, e, reinterpret_cast<uint32_t*>(ib.cpu));
    }
    if (r.min > r.max) return false;
    min = r.min;
    max = r.max;
    if (a.fenced) {
        kept.min = min;
        kept.max = max;
    }
    DXGI_FORMAT fmt = idx16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    D3D12_INDEX_BUFFER_VIEW v{ib.gpu, UINT(bytes), fmt};
    if (Latch(L().binds.ib, v)) L().cl->IASetIndexBuffer(&v);
    return true;
}

// indices into the upload ring as the host draws them: byte order fixed, fans, quads and loops made lists
bool D3D12Backend::UploadIndices(const DrawArgs& a, D3D12_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                                 uint32_t& max, bool& idx16) {
    count = a.count;
    idx16 = false;
    if (a.indices && DirectTopology(a.prim, topo)) return count && UploadDirectIndices(a, min, max, idx16);
    std::vector<uint32_t>& src = L().index_src;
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
    std::vector<uint32_t>& out = L().index_out;
    out.clear();
    switch (a.prim) {
        case kPrimPointList: topo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST; break;
        case kPrimLineList: topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST; break;
        case kPrimLineStrip: topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP; break;
        case kPrimTriangleStrip: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP; break;
        case kPrimLineLoop:
            topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
            if (!src.empty()) src.push_back(src[0]);
            break;
        case kPrimTriangleFan:
            topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            for (uint32_t i = 1; i + 1 < src.size(); i++) out.insert(out.end(), {src[0], src[i], src[i + 1]});
            break;
        case kPrimQuadList:
            topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            for (uint32_t i = 0; i + 3 < src.size(); i += 4) {
                out.insert(out.end(), {src[i], src[i + 1], src[i + 2], src[i], src[i + 2], src[i + 3]});
            }
            break;
        case kPrimTriangleList: topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST; break;
        default:
            static bool logged = false;
            if (!std::exchange(logged, true)) LOGR("D3D12: primitive type %u left out", a.prim);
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
    L().perf.idx_misses++;
    L().perf.idx_bytes += list.size() * 4;
    Alloc ib = UploadData(list.size() * 4, 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    D3D12_INDEX_BUFFER_VIEW v{ib.gpu, UINT(list.size() * 4), DXGI_FORMAT_R32_UINT};
    if (Latch(L().binds.ib, v)) L().cl->IASetIndexBuffer(&v);
    return true;
}

// the vertices the draw reads, copied raw into the upload ring; the vertex shader decodes them
D3D12_GPU_VIRTUAL_ADDRESS D3D12Backend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min,
                                                      uint32_t max) {
    std::vector<VertexFetchConstant>& fetch = L().stream_consts;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    auto& copied = L().stream_copies;  // stream and stride to ring offset of vertex 0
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
            const uint8_t* from = sf.data + (first - sf.first);
            const uint8_t* tail = sf.data + (std::max(end, first) - sf.first);
            KeptVertices& kept = anywhere ? L().kept_vertices[KeptSlot(tail, 0, 0)]
                                          : L().kept_vertices[KeptSlot(sf.data, first, end)];
            bool range = anywhere ? kept.tail == tail && kept.data <= from
                                  : !kept.tail && kept.data == sf.data && kept.first == first && kept.end == end;
            bool same = range && kept.epoch == L().upload_epoch;
            bool held = range && kept.chunk == L().vertex_chunk && kept.frame == data_ring_epoch_ && UnwrittenRange(kept);
            if (a.fenced && (same || held)) {
                L().perf.vtx_hits++;
                if (held) kept.rewrites = 0;
                // ring offset of this draw's first byte, less first
                uint64_t at = kept.offset + uint64_t(from - (anywhere ? kept.data : from));
                copied.emplace_back(key, uint32_t(at - first));
            } else {
                L().perf.vtx_misses++;
                L().perf.vtx_bytes += bytes;
                Alloc v = UploadData(std::max<uint64_t>(bytes, 16), 16);
                if (!v.cpu) {
                    copied.emplace_back(key, 0u);
                } else {
                    if (v.res != L().vertex_chunk) {
                        static bool logged = false;
                        if (!std::exchange(logged, true)) LOGR("D3D12: vertex data past its upload chunk reads as zero");
                    } else if (a.fenced) {
                        uint32_t rewrites = range ? kept.rewrites : 0;
                        kept = {anywhere ? from : sf.data, first, end, L().upload_epoch, v.offset,
                                anywhere ? tail : nullptr, v.res, data_ring_epoch_};
                        kept.rewrites = rewrites;
                        if (bytes >= kWatchedStream && rewrites < kRewritesWatched) {
                            WatchRange(kept, from, bytes);
                        }
                    }
                    if (bytes) std::memcpy(v.cpu, from, size_t(bytes));
                    copied.emplace_back(key, uint32_t(v.offset - first));
                }
            }
            it = copied.end() - 1;
        }
        c.address += it->second;
        fetch[k] = c;
    }
    return HeldConstants(kRootFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

// float constants come big endian from the title's banks: swapped as they go up, skipped when unchanged
void D3D12Backend::BindConstants(const State& s, D3D12_GPU_VIRTUAL_ADDRESS fetch, DrawConstants& c, const Target* rt,
                                 uint32_t src_blend) {
    auto bind = [&](uint32_t root, const uint8_t* be, uint32_t bytes) {
        bool full = L().const_held[root][0] == ~0ull && L().const_held[root][1] == ~0ull;
        if (!L().const_gpu[root] || !full || std::memcmp(L().const_last[root], be, bytes) != 0) {
            Alloc a = Upload(bytes, kCbAlign);
            for (uint32_t i = 0; i < bytes; i += 4) {
                uint32_t v = Be32(be + i);
                std::memcpy(a.cpu + i, &v, 4);
            }
            std::memcpy(L().const_last[root], be, bytes);
            L().const_gpu[root] = a.gpu;
            L().const_held[root][0] = L().const_held[root][1] = ~0ull;
        }
        D3D12_GPU_VIRTUAL_ADDRESS gpu = L().const_gpu[root];
        if (Latch(L().binds.roots[root], gpu)) L().cl->SetGraphicsRootConstantBufferView(root, gpu);
    };
    if (ext_ && ext_->NeedsConstants()) {
        float vsc[256][4];
        for (uint32_t i = 0; i < kConstBytes; i += 4) {
            uint32_t v = Be32(s.consts + i);
            std::memcpy(reinterpret_cast<uint8_t*>(vsc) + i, &v, 4);
        }
        ext_->Constants(vsc, c.ext, rt, src_blend);
        // back to the title's byte order, so one upload path serves both
        uint8_t be[kConstBytes];
        for (uint32_t i = 0; i < kConstBytes; i += 4) {
            uint32_t v;
            std::memcpy(&v, reinterpret_cast<uint8_t*>(vsc) + i, 4);
            v = __builtin_bswap32(v);
            std::memcpy(be + i, &v, 4);
        }
        bind(kRootVsConsts, be, kConstBytes);
        bind(kRootPsConsts, s.consts + kConstBytes, kConstBytes);
    } else {
        static const uint64_t kNone[2] = {};
        BindFloats(kRootVsConsts, s.consts, s.vs->info.constants);
        BindFloats(kRootPsConsts, s.consts + kConstBytes, s.ps ? s.ps->info.constants : kNone);
    }
    uint8_t flow[sizeof(FlowConstants)];
    std::memcpy(flow, s.bools, 32);
    std::memcpy(flow + 32, s.loops, 128);
    bind(kRootFlow, flow, sizeof(flow));
    D3D12_GPU_VIRTUAL_ADDRESS draw = HeldConstants(kRootDraw, &c, sizeof(c));
    if (Latch(L().binds.roots[kRootDraw], draw)) L().cl->SetGraphicsRootConstantBufferView(kRootDraw, draw);
    if (Latch(L().binds.roots[kRootFetch], fetch)) L().cl->SetGraphicsRootConstantBufferView(kRootFetch, fetch);
}

// a stage's float constants: only the blocks its shader reads are compared and swapped into the ring; an upload is
// kept while it holds every block a draw reads
void D3D12Backend::BindFloats(uint32_t root, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;  // two constants, a bit of read
    uint64_t(&held)[2] = L().const_held[root];
    bool same = L().const_gpu[root] && !(read[0] & ~held[0]) && !(read[1] & ~held[1]);
    for (uint32_t w = 0; w < 2 && same; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(L().const_last[root] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        // only the span the shaders read goes up; the view's base sits where constant 0 would be
        uint32_t lo = 0;
        uint32_t hi = 0;
        if (read[0] | read[1]) {
            lo = read[0] ? std::countr_zero(read[0]) : 64 + std::countr_zero(read[1]);
            hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
        }
        uint32_t start = lo * kBlock / kCbAlign * kCbAlign;
        uint32_t end = std::max(hi * kBlock, start + kBlock);
        Alloc a = Upload(end - start, kCbAlign);
        for (uint32_t w = 0; w < 2; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    uint32_t v = Be32(be + at + i);
                    std::memcpy(a.cpu + at - start + i, &v, 4);
                }
                std::memcpy(L().const_last[root] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        L().const_gpu[root] = a.gpu - start;
    }
    D3D12_GPU_VIRTUAL_ADDRESS gpu = L().const_gpu[root];
    if (Latch(L().binds.roots[root], gpu)) L().cl->SetGraphicsRootConstantBufferView(root, gpu);
}

// the texture tables of both stages and the vertex bytes; first, as running out of descriptors submits the list
void D3D12Backend::BindViews(const State& s, const ShaderInfo& vs, const ShaderInfo& ps) {
    uint32_t* vs_samplers = L().draw_samplers[0];
    uint32_t* ps_samplers = L().draw_samplers[1];
    bool fresh = false;
    bool ps_made = false;
    uint32_t heap = sampler_switches_;
    uint32_t vs_views = BindTextures(s, vs, ShaderStage::Vertex, 1, kVsTextures, vs_samplers, fresh);
    uint32_t ps_views = BindTextures(s, ps, ShaderStage::Pixel, 0, kPsTextures, ps_samplers, ps_made);
    // the pixel samplers went to a new heap: the vertex ones follow
    if (sampler_switches_ != heap) {
        vs_views = BindTextures(s, vs, ShaderStage::Vertex, 1, kVsTextures, vs_samplers, fresh);
    }
    L().vertex_chunk = data_ring_[data_active_].res.Get();
    if (fresh) {
        dev_->CopyDescriptorsSimple(1, ViewCpu(vs_views), CopyView(kPsTextures + data_active_),
                                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    if (Latch(L().binds.roots[kRootVsViews], ViewGuest(vs_views).ptr)) {
        L().cl->SetGraphicsRootDescriptorTable(kRootVsViews, ViewGuest(vs_views));
    }
    if (Latch(L().binds.roots[kRootPsViews], ViewGuest(ps_views).ptr)) {
        L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(ps_views));
    }
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(D3D12_PRIMITIVE_TOPOLOGY topo) {
    if (topo == D3D_PRIMITIVE_TOPOLOGY_POINTLIST) return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    if (topo == D3D_PRIMITIVE_TOPOLOGY_LINELIST || topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP) {
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
    }
    return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
}

// Batches: the draws of a run of recorded commands split over the lanes, each recording its share into its own
// command list. Prepare first does on the render thread's list everything they would change in what they share

std::vector<std::unique_ptr<D3D12Backend::Lane>> D3D12Backend::MakeLanes() {
    std::vector<std::unique_ptr<Lane>> lanes;
    for (uint32_t i = 0; i < kLanes; i++) {
        lanes.push_back(std::make_unique<Lane>());
        if (i) {
            lanes.back()->view_base = kRenderLaneViews + (i - 1) * kBatchLaneViews;
            lanes.back()->view_count = kBatchLaneViews;
            lanes.back()->chunk_size = kLaneChunk;
        }
    }
    return lanes;
}

thread_local D3D12Backend::Lane* D3D12Backend::t_lane_ = nullptr;

// a frame's lane rings, descriptors and allocators, once the GPU is past them
void D3D12Backend::RecycleLanes() {
    uint32_t f = uint32_t(frame_ % kFrames);
    for (auto& lane : lanes_) {
        Recycle(lane->rings[f]);
        lane->views[f] = 0;
        if (lane->allocs[f]) lane->allocs[f]->Reset();
    }
}

// a batch draw's targets made, cleared and drawable, its textures uploaded and readable, its samplers made
void D3D12Backend::Prepare(const State& s) {
    if (!s.vs || !s.consts || !s.fetch) return;
    static const ShaderInfo kNoPixelShader;
    // surface, colour and depth infos, then what else picks and sizes the targets
    constexpr uint32_t kTargetInfos = 6;
    std::array<uint32_t, 11> regs;
    for (uint32_t i = 0; i < kTargetInfos; i++) regs[i] = s.Reg(kRbSurfaceInfo + i);
    regs[6] = s.Reg(kPaScWindowScissorBr);
    regs[7] = s.Reg(kRbColorMask);
    regs[8] = s.Reg(kRbDepthControl);
    regs[9] = s.ps ? s.ps->info.exports : 0;
    regs[10] = std::bit_cast<uint32_t>(scale_);
    // the draw before readied the same targets
    if (!targets_prepared_ || regs != prepared_targets_) {
        PipelineKey k;
        Bound b;
        BindTargets(s, s.ps ? s.ps->info : kNoPixelShader, k, b);
        prepared_targets_ = regs;
        targets_prepared_ = true;
    }
    PrepareTextures(s, s.vs->info, ShaderStage::Vertex, kVsTextures);
    if (s.ps) PrepareTextures(s, s.ps->info, ShaderStage::Pixel, kPsTextures);
}

void D3D12Backend::PrepareTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots) {
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    const bool check_batch = !ext_ || !ext_->RemapsSamples();
    for (uint32_t i = 0; i < used; i++) {
        const TextureBinding& b = info.textures[i];
        uint32_t fetch[6];
        ReadFetch(s, b.fetch, fetch);
        PreparedSlot& p = prepared_[stage == ShaderStage::Vertex ? 0 : 1][i];
        bool same_fetch = std::memcmp(p.fetch, fetch, sizeof(fetch)) == 0;
        if (p.binding == &b && p.heap == sampler_switches_ && same_fetch) {
            if (p.res) Transition(p.res, *p.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            continue;
        }
        PreparedKey key;
        std::copy(fetch, fetch + 6, key.fetch);
        key.binding = &b;
        key.slot = (stage == ShaderStage::Vertex ? 0 : kPsTextures) + i;
        bool added = false;
        PreparedEntry* seen = FindPrepared(key, added);
        if (seen && !added && seen->slot.heap == sampler_switches_) {
            p = seen->slot;
            if (p.res) Transition(p.res, *p.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            continue;
        }
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        ID3D12Resource* res = nullptr;
        D3D12_RESOURCE_STATES* state = nullptr;
        if (Resolved* r = FindResolved(t, b, stage, i)) {
            res = r->res.Get();
            state = &r->state;
        } else if (Texture* tex = FrameTexture(fetch, t)) {
            if (tex->swap) tex = tex->swap;
            res = tex->res.Get();
            state = &tex->state;
        }
        if (res) Transition(res, *state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_SAMPLER_DESC d = SamplerDesc(b, fetch);
        SamplerRun(&d, 1);
        p.binding = &b;
        std::copy(fetch, fetch + 6, p.fetch);
        p.heap = sampler_switches_;
        p.res = res;
        p.state = state;
        if (seen) seen->slot = p;
    }
}

// the batch's entry for k, emptied for it when new; null once the table is full
D3D12Backend::PreparedEntry* D3D12Backend::FindPrepared(const PreparedKey& k, bool& added) {
    constexpr size_t kMask = kPreparedEntries - 1;
    uint64_t h = reinterpret_cast<uintptr_t>(k.binding) ^ k.slot;
    for (uint32_t f : k.fetch) h = (h ^ f) * 0x9E3779B97F4A7C15ull;
    size_t at = size_t(h ^ (h >> 29)) & kMask;
    for (size_t probe = 0; probe < kPreparedEntries; probe++, at = (at + 1) & kMask) {
        PreparedEntry& e = prepared_batch_[at];
        if (e.generation != prepared_generation_) {
            e = {k, {}, prepared_generation_};
            added = true;
            return &e;
        }
        if (e.key == k) {
            added = false;
            return &e;
        }
    }
    return nullptr;
}

void D3D12Backend::ClearPrepared() {
    if (++prepared_generation_ != 0) return;
    for (PreparedEntry& e : prepared_batch_) e.generation = 0;
    prepared_generation_ = 1;
}

// on a pool thread: draws first to end of batch_ into the lane's own list
void D3D12Backend::RecordLane(Lane& lane, size_t first, size_t end, const DrawFinish& finish) {
    t_lane_ = &lane;
    lane.cl->Reset(lane.allocs[frame_ % kFrames].Get(), nullptr);
    Rebind();
    if (lane.unbinds != unbinds_) Unbind();
    lane.unbinds = unbinds_;
    for (size_t i = first; i < end; i++) {
        if (finish) finish(i);
        Draw(*batch_[i].first, *batch_[i].second);
    }
    lane.cl->Close();
    t_lane_ = nullptr;
}

void D3D12Backend::DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish) {
    size_t lanes = std::min<size_t>(kLanes - 1, count / kLaneDraws);
    if (lanes < 2 || !BatchesDraws()) {
        Backend::DrawBatch(count, get, finish);
        return;
    }
    const bool perf = PerfActive();
    ScopedTimer total_timer(g_perf.draw_ns, perf);
    if (perf) g_perf.batch_draws += uint32_t(count);
    batch_.resize(count);
    // textures and resolves may have changed since the last batch
    for (auto& stage : prepared_) std::fill(std::begin(stage), std::end(stage), PreparedSlot{});
    targets_prepared_ = false;
    ClearPrepared();
    {
        ScopedTimer prep_timer(g_perf.prepare_ns, perf);
        for (size_t i = 0; i < count; i++) {
            get(i, batch_[i].first, batch_[i].second);
            Prepare(*batch_[i].first);
        }
    }
    lane_pool_.Run(lanes, [&](size_t i) {
        RecordLane(*lanes_[i + 1], i * count / lanes, (i + 1) * count / lanes, finish);
    });
    // the render thread's list so far runs first, then each lane's share in draw order
    ID3D12CommandList* lists[kLanes] = {};
    L().cl->Close();
    lists[0] = L().cl.Get();
    for (size_t i = 0; i < lanes; i++) lists[i + 1] = lanes_[i + 1]->cl.Get();
    queue_->ExecuteCommandLists(UINT(lanes + 1), lists);
    L().cl->Reset(CurrentFrame().alloc.Get(), nullptr);
    Rebind();
}

void D3D12Backend::Draw(const State& s, const DrawArgs& a) {
    if (!s.vs || !s.consts || !s.fetch || !a.count) return;
    // a cull of both faces draws nothing
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return;
    const bool perf = PerfActive() && OnRenderThread();
    // EndDraw on every way out
    struct DrawScope {
        Extension* ext;
        ScopedTimer timer;
        ~DrawScope() {
            if (ext) ext->EndDraw();
        }
    } scope{ext_, ScopedTimer{g_perf.draw_ns, perf}};
    Variant* vs = nullptr;
    Variant* ps = nullptr;
    ShaderOptions vs_opt;
    ShaderOptions ps_opt;
    {
        ScopedTimer t(g_perf.var_ns, perf);
        if (ext_) ext_->BeginDraw(s);
        std::copy(std::begin(s.link.export_map), std::end(s.link.export_map), vs_opt.export_map);
        vs_opt.sampler_heap = true;
        ps_opt.sampler_heap = true;
        ps_opt.vpos_reg = s.link.vpos_reg;
        ps_opt.alpha_test = Bits(s.Reg(kRbColorControl), 3, 1) && Bits(s.Reg(kRbColorControl), 0, 3) != 7;
        if (!s.vs->info.textures.empty()) Classify3DFetches(s, s.vs->info, vs_opt.flat, vs_opt.stacked);
        if (s.ps && !s.ps->info.textures.empty()) {
            Classify3DFetches(s, s.ps->info, ps_opt.flat, ps_opt.stacked);
            if (ext_ && ext_->NeedsSampled()) {
                TexFlags(s, s.ps->info, ShaderStage::Pixel, ps_opt.tex_flags);
            }
        }
        vs = EnsureVariant(s.vs, vs_opt);
        // no pixel shader: a depth only draw
        ps = s.ps ? EnsureVariant(s.ps, ps_opt) : nullptr;
    }
    if (!vs || (s.ps && !ps) || (!vs->info.fetches.empty() && !a.streams)) return;
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;
    // the draw's vertices land in the persistent data ring
    DataRingRoom(kDrawUploads);
    {
        ScopedTimer t(g_perf.tex_ns, perf);
        BindViews(s, vs->info, ps_info);
    }

    PipelineKey k;
    k.vs = vs->key;
    k.ps = ps ? ps->key : 0;
    Bound bound;
    {
        ScopedTimer t(g_perf.tgt_ns, perf);
        PipelineKey unbound = k;
        if (!BindTargets(s, ps_info, k, bound)) return;
        if (ext_ && ext_->Bound(*this, s, bound.rt, bound.ds)) {
            k = unbound;
            if (!BindTargets(s, ps_info, k, bound)) return;
        }
        // saving the last target submitted the list this draw's views and targets were set on
        if (cap_ && bound.rt && CapStep(bound.rt)) {
            BindViews(s, vs->info, ps_info);
            BindTargets(s, ps_info, k, bound);
        }
        FillKeyStates(s, bound.scale, k);
    }
    GpuPassMark(bound.rt ? (bound.ds ? GpuPass::Scene : GpuPass::Color) : GpuPass::Shadow,
            uint64_t(uintptr_t(bound.rt)) ^ uint64_t(uintptr_t(bound.ds)) * 31, uint32_t(std::ceil(bound.w * bound.scale)),
            uint32_t(std::ceil(bound.h * bound.scale)));
    if (!k.ds_format) k.depth_control = 0;
    D3D12_PRIMITIVE_TOPOLOGY topo;
    uint32_t count = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    if (a.fences != L().draw_fences) {
        L().draw_fences = a.fences;
        L().upload_epoch++;
        L().perf.fences++;
    }
    bool idx16 = false;
    {
        ScopedTimer t(g_perf.idx_ns, perf);
        if (!UploadIndices(a, topo, count, min, max, idx16)) return;
    }
    k.topology = TopologyType(topo);
    bool strip = topo == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP || topo == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    // PA_SU_SC_MODE_CNTL multi_prim_ib_ena: strips restart at an all ones index
    if (strip && Bits(s.Reg(kPaSuScModeCntl), 21, 1)) {
        k.strip_cut = idx16 ? D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF : D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
    }
    ID3D12PipelineState* pso = nullptr;
    {
        ScopedTimer t(g_perf.pso_ns, perf);
        pso = EnsurePipeline(k, *vs, ps);
    }
    if (!pso) return;
    L().perf.draws++;

    DrawConstants c{};
    FillDrawConstants(s, bound, c);
    c.base_vertex = a.base_vertex;
    std::copy(std::begin(L().draw_samplers[0]), std::end(L().draw_samplers[0]), c.vs_samplers);
    std::copy(std::begin(L().draw_samplers[1]), std::end(L().draw_samplers[1]), c.ps_samplers);
    bool tested = Bits(s.Reg(kRbDepthControl), 0, 2) != 0;
    c.resolved_ps = L().draw_resolves[1].slots;
    c.resolve_shift = L().draw_resolves[1].shift;
    c.point_ps = tested ? 0 : L().draw_resolves[1].point;
    // the source factor of colour 0, 1 without blending
    uint32_t b0 = k.blend[0];
    uint32_t src_blend = (b0 & 0x1FFF1FFF) != 0x00010001 ? Bits(b0, 0, 5) : 1;
    D3D12_GPU_VIRTUAL_ADDRESS stream_fetch = 0;
    {
        ScopedTimer t(g_perf.vtx_ns, perf);
        stream_fetch = UploadStreams(a, vs->info, min, max);
    }
    {
        ScopedTimer t(g_perf.const_ns, perf);
        BindConstants(s, stream_fetch, c, bound.rt, src_blend);
    }
    {
        ScopedTimer t(g_perf.cmd_ns, perf);
        D3D12_VIEWPORT vp{0, 0, std::ceil(bound.w * bound.scale), std::ceil(bound.h * bound.scale), 0, 1};
        D3D12_RECT sc = HostRect(GuestScissor(s, bound.w, bound.h), bound.scale);
        if (Latch(L().binds.viewport, vp)) L().cl->RSSetViewports(1, &vp);
        if (Latch(L().binds.scissor, sc)) L().cl->RSSetScissorRects(1, &sc);
        float blend[4];
        for (uint32_t i = 0; i < 4; i++) blend[i] = s.RegF(kRbBlendRed + i);
        if (Latch(L().binds.blend, blend)) L().cl->OMSetBlendFactor(blend);
        uint32_t stencil_ref = Bits(s.Reg(kRbStencilRefMask), 0, 8);
        if (Latch(L().binds.stencil_ref, stencil_ref)) L().cl->OMSetStencilRef(stencil_ref);
        if (Latch(L().binds.pso, pso)) L().cl->SetPipelineState(pso);
        if (Latch(L().binds.topology, topo)) L().cl->IASetPrimitiveTopology(topo);
        L().cl->DrawIndexedInstanced(count, 1, 0, 0, 0);
    }
    L().binds.valid = true;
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
        std::fprintf(cap_, "%04u draw prim %u count %u into %ux%u rt %u ds %u vs %016llx ps %016llx\n", cap_i_++,
                     a.prim, count, bound.w, bound.h, rt, ds, static_cast<unsigned long long>(k.vs),
                     static_cast<unsigned long long>(k.ps));
        CapState(s);
        CapShader(s.vs, vs_opt, k.vs);
        if (s.ps) CapShader(s.ps, ps_opt, k.ps);
        CapConstants("vs", s.consts, vs->info);
        CapConstants("ps", s.consts + kConstBytes, ps_info);
        CapStreams(a, vs->info, min, max);
        // what each pixel shader fetch reads: a resolve, or guest memory
        for (uint32_t i = 0; i < ps_info.textures.size(); i++) {
            uint32_t fetch[6];
            ReadFetch(s, ps_info.textures[i].fetch, fetch);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            bool resolve = FindResolved(t, ps_info.textures[i], ShaderStage::Pixel, i) != nullptr;
            std::fprintf(cap_, "     tex %u at %08X format %u %ux%u%s\n", i, t.base, uint32_t(t.format), t.width,
                         t.height, resolve ? " resolve" : "");
            CapFetch(fetch, t);
        }
    }
}

// D3D Clear, within the scissor: a whole target clear also clears the targets its EDRAM range holds
void D3D12Backend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                         const Rect* rect) {
    ScopedTimer timer(g_perf.resolve_ns);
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
        CapState(s);
    }
    auto clear = [&](Target* t, uint32_t which) {
        if (!t) return;
        if (cap_ && !t->depth) CapStep(t);
        D3D12_RECT host = HostRect(r, t->scale);
        ClearTarget(*t, which, color, z, uint8_t(stencil), whole ? nullptr : &host, whole ? 0 : 1);
        if (whole) ClearSpan(*t, which, color, z, uint8_t(stencil));
    };
    for (uint32_t i = 0; i < 4; i++) {
        if (flags >> i & 1) clear(ColorTarget(s, i, height), 1u << i);
    }
    if (flags & (kClearZ | kClearStencil)) clear(DepthTarget(s, height), flags & (kClearZ | kClearStencil));
}

// D3D Resolve: the target's rect to the texture at dst_base, held on the host and read in place of guest memory
void D3D12Backend::Resolve(const State& s, const ResolveArgs& r) {
    ScopedTimer timer(g_perf.resolve_ns);
    GpuPassMark(GpuPass::Resolve, 0, 0, 0);
    g_perf.resolves++;
    uint32_t height = std::max<uint32_t>(TargetHeight(s), uint32_t(r.rect.y2));
    Target* src = r.source < 4 ? ColorTarget(s, r.source, height) : DepthTarget(s, height);
    if (src) ApplySpanClear(*src);
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(r.dst_format));
    if (src && src->range != 1 && ext_) ext_->Resolve(*this, *src);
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
        CapState(s);
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_resolve_%08X", cap_i_++, r.dst_base);
        CapSave(*src, name, 1);
    }
    if (src && fi.block == 1 && fi.convert != xenos::Convert::Unsupported) {
        uint32_t w = std::max(r.dst_pitch, 1u);
        uint32_t h = std::max(r.dst_height, 1u);
        DXGI_FORMAT resolve_fmt = fi.host;
        if (!src->depth && src->fmt == DXGI_FORMAT_R16G16B16A16_FLOAT &&
            ColorFormat(src->surface.format) != src->fmt && fi.host == DXGI_FORMAT_R8G8B8A8_UNORM &&
            cpu_reads_.find(r.dst_base) == cpu_reads_.end()) {
            resolve_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        }
        Resolved& dst =
            EnsureResolved(ResolvedKey(r.dst_base, src->key), resolve_fmt, w, h, r.dst_faces, r.dst_cube, src->scale);
        dst.copied = -1;
        dst.depth = src->depth;
        if (dst.res) {
            CopyResolve(*src, dst, r);
            if (src->depth && w >= guest_w_ && h >= guest_h_) {
                last_resolved_depth_.store(&dst, std::memory_order_release);
            }
        }
        if (cap_ && dst.res) {
            CapRaw(dst, std::to_string(cap_i_ - 1) + "_raw_" + std::to_string(r.dst_base), r.dst_face);
        }
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (src) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D12: resolve to format %u left out", r.dst_format);
    }
    // the copy clears only the rect it copied, as a title resolving tile by tile needs
    if (src && r.clear) {
        const Rect& c = r.rect;
        bool whole = c.x1 <= 0 && c.y1 <= 0 && c.x2 >= int32_t(TargetWidth(s)) && c.y2 >= int32_t(height);
        D3D12_RECT host = HostRect(c, src->scale);
        uint8_t stencil = uint8_t(r.clear_stencil);
        ClearTarget(*src, r.clear, r.clear_color, r.clear_z, stencil, whole ? nullptr : &host, whole ? 0 : 1);
        if (whole) ClearSpan(*src, r.clear, r.clear_color, r.clear_z, stencil);
    }
}

bool Fits(const Resolved& r, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces, bool cube, float scale) {
    return r.res && r.format == format && r.width == w && r.height == h && r.faces == faces && r.cube == cube &&
           r.scale == scale;
}

// the host texture read in place of guest memory; an address taking turns between formats or sizes (a depth and a
// colour resolve to one address each frame) keeps its other textures instead of making them every time
Resolved& D3D12Backend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, uint32_t faces,
                                       bool cube, float scale) {
    constexpr size_t kSpares = 8;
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
    if (dst.res) {
        if (spare_resolved_.count(key) == kSpares) DropSpare(spare_resolved_.find(key));
        spare_resolved_.emplace(key, std::move(dst));
        dst = {};
    }
    if (!free_rtv_.empty()) {
        dst.view = free_rtv_.back();
        free_rtv_.pop_back();
    }
    dst.format = format;
    dst.width = w;
    dst.height = h;
    dst.faces = faces;
    dst.cube = cube;
    dst.scale = scale;
    uint32_t hw = uint32_t(std::ceil(w * scale));
    uint32_t hh = uint32_t(std::ceil(h * scale));
    D3D12_RESOURCE_DESC d = TextureDesc(format, hw, hh, faces);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    dst.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, dst.state, nullptr, IID_PPV_ARGS(&dst.res));
    dev_->CreateRenderTargetView(dst.res.Get(), nullptr, Rtv(dst.view));
    return dst;
}

void D3D12Backend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) {
    Release(it->second.res);
    free_rtv_.push_back(it->second.view);
    spare_resolved_.erase(it);
}

// guest memory at base is read again
void D3D12Backend::DropResolved(uint32_t base) {
    std::erase_if(resolved_, [&](auto& entry) {
        Resolved& r = entry.second;
        if (uint32_t(entry.first) != base) return false;
        if (last_resolved_depth_.load(std::memory_order_relaxed) == &r) {
            last_resolved_depth_.store(nullptr, std::memory_order_release);
        }
        if (r.res) {
            Release(r.res);
            free_rtv_.push_back(r.view);
        }
        return true;
    });
    for (auto it = spare_resolved_.begin(); it != spare_resolved_.end();) {
        auto next = std::next(it);
        if (uint32_t(it->first) == base) DropSpare(it);
        it = next;
    }
    // a kept table may show the resolve
    Unbind();
}

// D3DX copies through guest memory: a resolve's copy is made here and kept like the resolve, any other copy leaves
// the destination to guest memory
void D3D12Backend::Copy(const CopyArgs& c) {
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    std::vector<uint64_t> keys;  // the source's resolves, one per target key
    for (auto& [key, r] : resolved_) {
        if (uint32_t(key) == src.base && !src.mip_min && r.res) keys.push_back(key >> 32);
    }
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (keys.empty() || fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // a block compressed destination is held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    Rect from = c.src_rect;
    if (from.x2 <= from.x1 || from.y2 <= from.y1) from = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect to = c.dst_rect;
    if (to.x2 <= to.x1 || to.y2 <= to.y1) to = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    for (uint64_t key : keys) {
        float s = resolved_[ResolvedKey(src.base, key)].scale;
        Resolved& out = EnsureResolved(ResolvedKey(dst.base, key), host, dst.width, dst.height, 1, false, s);
        out.copied = int32_t(dst.format);
        if (out.res) CopyResolved(resolved_[ResolvedKey(src.base, key)], out, from, to);
    }
}

// from's rect over to's, filtered as D3DX's linear and box filters do
void D3D12Backend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    Transition(from.res.Get(), from.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Transition(to.res.Get(), to.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(to.view);
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    float x1 = std::floor(dst.x1 * to.scale);
    float y1 = std::floor(dst.y1 * to.scale);
    float x2 = std::ceil(dst.x2 * to.scale);
    float y2 = std::ceil(dst.y2 * to.scale);
    D3D12_VIEWPORT vp{x1, y1, x2 - x1, y2 - y1, 0, 1};
    D3D12_RECT sc{0, 0, LONG(std::ceil(to.width * to.scale)), LONG(std::ceil(to.height * to.scale))};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    float w = float(from.width);
    float h = float(from.height);
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    Blit(from.res.Get(), from.format, uv, false, true, 1, 1, to.format);
}

// a lock: resolves to the texture are read back from now on, when the host holds its texels as the guest's bytes
void D3D12Backend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool same_bytes = fi.block == 1 && fi.convert == xenos::Convert::None && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

// a resolve the CPU reads: its host texels into the next readback slot, unless the GPU is a whole ring behind
void D3D12Backend::ReadBackResolve(CpuRead& read, Resolved& from) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    // another texture took the address
    if (read.fence[slot] || !from.res || xenos::Info(t.format).host != from.format) return;
    D3D12_RESOURCE_DESC rd = from.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 bytes = 0;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &bytes);
    ComPtr<ID3D12Resource>& buffer = read.buffer[slot];
    if (buffer && buffer->GetDesc().Width < bytes) Release(std::move(buffer));
    if (!buffer) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                   nullptr, IID_PPV_ARGS(&buffer));
        if (FAILED(hr)) return;
    }
    Transition(from.res.Get(), from.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION to{buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    to.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION texels{from.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&to, 0, 0, 0, &texels, nullptr);
    read.fence[slot] = fence_value_ + 1;
    read.row_pitch[slot] = fp.Footprint.RowPitch;
    read.scale[slot] = from.scale;
    read.next = (slot + 1) % kReadSlots;
}

// a host copy at scale into guest memory as the texture lays it out, each title texel the host texel at its centre
void WriteTexels(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t) {
    uint32_t bytes = xenos::Info(t.format).bytes;
    uint32_t log2 = uint32_t(std::countr_zero(bytes));
    xenos::Level l = xenos::Levels(t)[0];
    uint8_t* memory = const_cast<uint8_t*>(Guest(l.address));
    uint32_t w = std::min(t.width, l.pitch_blocks);
    uint32_t h = std::min(t.height, l.rows_blocks);
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = p + size_t((y + 0.5f) * scale) * row_pitch;
        for (uint32_t x = 0; x < w; x++) {
            uint8_t texel[16];
            std::memcpy(texel, row + size_t((x + 0.5f) * scale) * bytes, bytes);
            xenos::SwapEndian(texel, bytes, t.endian);
            uint32_t index = t.tiled ? xenos::TiledOffset2D(x, y, l.pitch_blocks, log2) : y * l.pitch_blocks + x;
            std::memcpy(memory + (size_t(index) << log2), texel, bytes);
        }
    }
}

// copies the GPU finished, oldest first per texture
void D3D12Backend::LandCpuReads() {
    uint64_t done = fence_->GetCompletedValue();
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.fence[slot] || read.fence[slot] > done) continue;
            read.fence[slot] = 0;
            uint8_t* p = nullptr;
            if (FAILED(read.buffer[slot]->Map(0, nullptr, reinterpret_cast<void**>(&p)))) continue;
            WriteTexels(p, read.row_pitch[slot], read.scale[slot], t);
            D3D12_RANGE none{0, 0};
            read.buffer[slot]->Unmap(0, &none);
        }
    }
}

void D3D12Backend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    bool ms = src.samples > 1;
    if (!src.depth && r.exp_bias == 0 && !r.swap && r.dst_x == 0 && r.dst_y == 0 && r.rect.x1 == 0 && r.rect.y1 == 0 &&
        r.rect.x2 == src.width && r.rect.y2 == src.height && dst.width == src.width && dst.height == src.height &&
        src.scale == dst.scale && ReadFormat(src) == dst.format) {
        uint32_t face = std::min(r.dst_face, dst.faces - 1);
        if (ms) {
            auto [it, ins] = resolve_support_.emplace(dst.format, false);
            if (ins) {
                D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{dst.format, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE};
                it->second = SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs))) &&
                             (fs.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE);
            }
            if (it->second) {
                Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
                Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_RESOLVE_DEST);
                L().cl->ResolveSubresource(dst.res.Get(), face, src.res.Get(), 0, dst.format);
                return;
            }
        } else {
            Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
            Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_COPY_DEST);
            if (dst.faces == 1) {
                L().cl->CopyResource(dst.res.Get(), src.res.Get());
            } else {
                D3D12_TEXTURE_COPY_LOCATION dloc{};
                dloc.pResource = dst.res.Get();
                dloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                dloc.SubresourceIndex = face;
                D3D12_TEXTURE_COPY_LOCATION sloc{};
                sloc.pResource = src.res.Get();
                sloc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                sloc.SubresourceIndex = 0;
                L().cl->CopyTextureRegion(&dloc, 0, 0, 0, &sloc, nullptr);
            }
            return;
        }
    }
    ID3D12PipelineState* pso = EnsureResolvePipeline(dst.format, ms);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = src.depth ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS : ReadFormat(src);
    v.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (r.swap && !src.depth) v.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(2, 1, 0, 3);
    v.Texture2D.MipLevels = 1;
    Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(src.res.Get(), &v, ViewCpu(views));
    Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    // source in its own host pixels; destination in whole host pixels by HostRect's rule, so tiled resolves meet
    float ss = src.scale;
    float ds = dst.scale;
    float k = ss / ds;
    Rect span{r.dst_x, r.dst_y, r.dst_x + r.rect.x2 - r.rect.x1, r.dst_y + r.rect.y2 - r.rect.y1};
    D3D12_RECT to = HostRect(span, ds);
    float bias = src.depth ? 1.0f : std::exp2(float(r.exp_bias));
    float sx = r.rect.x1 * ss + (to.left - r.dst_x * ds) * k;
    float sy = r.rect.y1 * ss + (to.top - r.dst_y * ds) * k;
    float sw = (to.right - to.left) * k;
    float sh = (to.bottom - to.top) * k;
    float cb[8] = {sx, sy, sw, sh, float(src.samples), src.depth ? 1.0f : 0.0f, 0, bias};
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = Rtv(dst.view);
    if (dst.faces > 1) {
        D3D12_RENDER_TARGET_VIEW_DESC face{};
        face.Format = dst.format;
        face.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        face.Texture2DArray.FirstArraySlice = r.dst_face;
        face.Texture2DArray.ArraySize = 1;
        dev_->CreateRenderTargetView(dst.res.Get(), &face, rtv);
    }
    L().cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    D3D12_RECT sc{0, 0, LONG(std::ceil(dst.width * ds)), LONG(std::ceil(dst.height * ds))};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Unbind();
}

// Present

bool D3D12Backend::EnsureUiTarget() {
    if (ui_rt_ && ui_rt_w_ == swap_w_ && ui_rt_h_ == swap_h_) return true;
    if (ui_rt_) Release(std::move(ui_rt_));
    D3D12_RESOURCE_DESC d = TextureDesc(kSwapFormat, swap_w_, swap_h_);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = kSwapFormat;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    ui_rt_state_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, ui_rt_state_, &cv,
                                             IID_PPV_ARGS(&ui_rt_)))) {
        ui_rt_w_ = ui_rt_h_ = 0;
        return false;
    }
    dev_->CreateRenderTargetView(ui_rt_.Get(), nullptr, Rtv(kUiRtv));
    ui_rt_w_ = swap_w_;
    ui_rt_h_ = swap_h_;
    return true;
}

void D3D12Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    bool size_changed = (w != swap_w_ || h != swap_h_);
    bool hdr_setting = app::Get().hdr;
    ULONGLONG now = GetTickCount64();
    if (size_changed || hdr_setting != hdr_setting_ || now >= hdr_check_ms_) {
        QueryDisplayHdr(hwnd, hdr_display_, hdr_display_max_nits_);
        hdr_check_ms_ = now + 1000;
    }
    hdr_setting_ = hdr_setting;
    bool want_hdr = hdr_setting_ && hdr_display_;
    DXGI_FORMAT want_fmt = want_hdr ? DXGI_FORMAT_R10G10B10A2_UNORM : kSwapFormat;
    if (!size_changed && want_fmt == swap_fmt_ && want_hdr == hdr_active_) {
        if (hdr_active_) UpdateHdrMetadata(false);
        return;
    }
    Submit(true);
    for (auto& b : bb_) b.Reset();
    ui_rt_.Reset();
    ui_rt_w_ = ui_rt_h_ = 0;
    ui_rt_state_ = D3D12_RESOURCE_STATE_COMMON;
    for (int i = 0; i < 2; i++) {
        fsr_rt_[i].Reset();
        fsr_rt_state_[i] = D3D12_RESOURCE_STATE_COMMON;
    }
    fsr_rt_w_ = fsr_rt_h_ = 0;
    fsr_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    post_rt_.Reset();
    post_rt_state_ = D3D12_RESOURCE_STATE_COMMON;
    post_rt_w_ = post_rt_h_ = 0;
    post_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(swap_->ResizeBuffers(kFrames, w, h, want_fmt, flags)) && want_hdr) {
        want_hdr = false;
        want_fmt = kSwapFormat;
        swap_->ResizeBuffers(kFrames, w, h, want_fmt, flags);
    }
    swap_w_ = w;
    swap_h_ = h;
    swap_fmt_ = want_fmt;
    if (want_hdr && !ApplySwapColorSpace(true)) {
        swap_fmt_ = kSwapFormat;
        swap_->ResizeBuffers(kFrames, w, h, swap_fmt_, flags);
        ApplySwapColorSpace(false);
    } else if (!want_hdr) {
        ApplySwapColorSpace(false);
    }
    for (int i = 0; i < kFrames; i++) {
        swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
        dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Rtv(kRtvCount + i));
    }
}

bool D3D12Backend::EnsureFsrTargets(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool need_second) {
    if (fsr_rt_w_ != w || fsr_rt_h_ != h || fsr_rt_fmt_ != fmt) {
        for (int i = 0; i < 2; i++) {
            if (fsr_rt_[i]) Release(std::move(fsr_rt_[i]));
            fsr_rt_state_[i] = D3D12_RESOURCE_STATE_COMMON;
        }
        fsr_rt_w_ = w;
        fsr_rt_h_ = h;
        fsr_rt_fmt_ = fmt;
    }
    for (int i = 0; i < (need_second ? 2 : 1); i++) {
        if (fsr_rt_[i]) continue;
        D3D12_RESOURCE_DESC d = TextureDesc(fmt, w, h);
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE cv{};
        cv.Format = fmt;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        fsr_rt_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, fsr_rt_state_[i], &cv,
                                                 IID_PPV_ARGS(&fsr_rt_[i])))) {
            return false;
        }
        dev_->CreateRenderTargetView(fsr_rt_[i].Get(), nullptr, Rtv(kFsrRtv + uint32_t(i)));
    }
    return true;
}

bool D3D12Backend::RunFsr1(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping, uint32_t w,
                           uint32_t h, uint32_t out_w, uint32_t out_h, bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y,
                           D3D12_CPU_DESCRIPTOR_HANDLE rcas_rtv, uint32_t rcas_sc_w, uint32_t rcas_sc_h,
                           DXGI_FORMAT rcas_fmt) {
    DXGI_FORMAT inter_fmt = hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    ID3D12PipelineState* easu_pso = EnsurePassPipeline(kFsr1Hlsl, "fsr_easu", inter_fmt, -1);
    ID3D12PipelineState* rcas_pso = EnsurePassPipeline(kFsr1Hlsl, "fsr_rcas", rcas_fmt, -1);
    if (!easu_pso || !rcas_pso || !EnsureFsrTargets(out_w, out_h, inter_fmt, hdr)) return false;

    Transition(src, state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Transition(fsr_rt_[0].Get(), fsr_rt_state_[0], D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE easu_rh = Rtv(kFsrRtv);
    L().cl->OMSetRenderTargets(1, &easu_rh, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(out_w), float(out_h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(out_w), LONG(out_h)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);

    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = fmt;
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = mapping;
    v.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &v, ViewCpu(views));

    D3D12_RESOURCE_DESC rd = src->GetDesc();
    FsrPassConstants con;
    FsrEasuCon(con, float(w), float(h), float(rd.Width), float(rd.Height), float(out_w), float(out_h),
               0u | (1u << 3) | (2u << 6) | (3u << 9));
    D3D12_GPU_DESCRIPTOR_HANDLE samplers = LinearSamplers();
    L().cl->SetPipelineState(easu_pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, UploadConstants(&con, sizeof(con)));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, samplers);
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);

    Transition(fsr_rt_[0].Get(), fsr_rt_state_[0], D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    if (hdr) Transition(fsr_rt_[1].Get(), fsr_rt_state_[1], D3D12_RESOURCE_STATE_RENDER_TARGET);
    L().cl->OMSetRenderTargets(1, &rcas_rtv, FALSE, nullptr);
    D3D12_VIEWPORT rvp{float(rcas_vp_x), float(rcas_vp_y), float(out_w), float(out_h), 0, 1};
    D3D12_RECT rsc{0, 0, LONG(rcas_sc_w), LONG(rcas_sc_h)};
    L().cl->RSSetViewports(1, &rvp);
    L().cl->RSSetScissorRects(1, &rsc);

    uint32_t rviews = AllocViews(kPsTextures);
    ShaderView(fsr_rt_[0].Get(), inter_fmt, rviews);
    NullViews(rviews + 1, kPsTextures - 1);
    uint32_t sp = std::min(app::Get().fsr_sharpness, 120u);
    float stops = (sp <= 100u) ? float(100u - sp) * 0.02f : -float(sp - 100u) * 0.01f;
    FsrRcasCon(con, stops, hdr ? 8.0f : 1.0f);
    con.con1[0] = rcas_vp_x;
    con.con1[1] = rcas_vp_y;
    con.con1[2] = out_w - 1;
    con.con1[3] = out_h - 1;
    L().cl->SetPipelineState(rcas_pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, UploadConstants(&con, sizeof(con)));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(rviews));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, samplers);
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Unbind();
    if (hdr) Transition(fsr_rt_[1].Get(), fsr_rt_state_[1], D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    return true;
}

void D3D12Backend::RunPreHudPostProcess(Target* rt) {
    if (!rt || !rt->res || rt->samples != 1 || rt->w == 0 || rt->h == 0) return;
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
    const bool use_resolved = rd && rd->res;
    const bool use_ds = !use_resolved && ds && ds->res && ds->w > 0 && ds->h > 0;
    const bool has_depth = use_resolved || use_ds;
    const bool msaa_ds = use_ds && ds->samples > 1;
    const bool reversed_z = !use_resolved;
    uint32_t depth_w = rt->w, depth_h = rt->h;
    if (use_resolved) {
        D3D12_RESOURCE_DESC dd = rd->res->GetDesc();
        depth_w = uint32_t(dd.Width);
        depth_h = uint32_t(dd.Height);
    } else if (use_ds) {
        depth_w = ds->w;
        depth_h = ds->h;
    }
    static bool logged_once = false;
    if (want_dof && !logged_once) {
        logged_once = true;
        LOGR("D3D12: pre-HUD post-process active (rt=%ux%u, has_depth=%d, resolved=%d, depth=%ux%u %ux, mb=%d, dof=%d)",
             rt->w, rt->h, has_depth ? 1 : 0, use_resolved ? 1 : 0, depth_w, depth_h, use_ds ? ds->samples : 1,
             s.motion_blur ? 1 : 0, want_dof ? 1 : 0);
    }
    std::string hlsl = msaa_ds ? std::string("#define MSAA_DEPTH 1\n") + kPostProcessHlsl : std::string(kPostProcessHlsl);
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, "post_process", rt->fmt, -1);
    if (!pso) return;

    std::lock_guard<std::mutex> lock(post_lock_);
    if (!post_rt_ || post_rt_w_ != rt->w || post_rt_h_ != rt->h || post_rt_fmt_ != rt->fmt) {
        if (post_rt_) Release(std::move(post_rt_));
        D3D12_RESOURCE_DESC d = TextureDesc(rt->fmt, rt->w, rt->h);
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        post_rt_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, post_rt_state_, nullptr,
                                                 IID_PPV_ARGS(&post_rt_)))) {
            post_rt_w_ = post_rt_h_ = 0;
            return;
        }
        post_rt_w_ = rt->w;
        post_rt_h_ = rt->h;
        post_rt_fmt_ = rt->fmt;
    }

    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(post_rt_.Get(), post_rt_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    L().cl->CopyResource(post_rt_.Get(), rt->res.Get());
    Transition(post_rt_.Get(), post_rt_state_, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);

    uint32_t views = AllocViews(kPsTextures);
    ShaderView(post_rt_.Get(), rt->fmt, views);
    if (use_resolved) {
        Transition(rd->res.Get(), rd->state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        ShaderView(rd->res.Get(), rd->format, views + 1);
    } else if (use_ds) {
        Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        dv.ViewDimension = msaa_ds ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
        dv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (!msaa_ds) dv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(ds->res.Get(), &dv, ViewCpu(views + 1));
    } else {
        ShaderView(nullptr, DXGI_FORMAT_R32_FLOAT, views + 1);
    }
    NullViews(views + 2, kPsTextures - 2);

    PostProcessConstants ppc;
    FillPostProcessConstants(ppc, rt->w, rt->h, depth_w, depth_h, has_depth, reversed_z, cam_vel_x_, cam_vel_y_,
                             s.motion_blur_strength, s.motion_blur, s.dof_strength, want_dof);

    D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(rt->view);
    L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(rt->w), float(rt->h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(rt->w), LONG(rt->h)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, UploadConstants(&ppc, sizeof(ppc)));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, LinearSamplers());
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Unbind();
}

// the frame over the window at the console's aspect, bars around it
void D3D12Backend::BlitToSwap(ID3D12Resource* src, D3D12_RESOURCE_STATES& state, DXGI_FORMAT fmt, UINT mapping,
                              uint32_t w, uint32_t h) {
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        uint32_t vx = uint32_t(std::max(0L, std::lround((swap_w_ - float(out_w)) * 0.5f)));
        uint32_t vy = uint32_t(std::max(0L, std::lround((swap_h_ - float(out_h)) * 0.5f)));
        D3D12_CPU_DESCRIPTOR_HANDLE bb_rh = Rtv(kRtvCount + swap_->GetCurrentBackBufferIndex());
        if (RunFsr1(src, state, fmt, mapping, w, h, out_w, out_h, false, vx, vy, bb_rh, swap_w_, swap_h_, swap_fmt_))
            return;
    }
    ID3D12PipelineState* pso = EnsureResolvePipeline(swap_fmt_, false, true);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = fmt;
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = mapping;
    v.Texture2D.MipLevels = 1;
    Transition(src, state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(src, &v, ViewCpu(views));
    float cb[8] = {0, 0, float(w), float(h), 1, 0, 0, 0};
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_VIEWPORT vp{(swap_w_ - vw) / 2, (swap_h_ - vh) / 2, vw, vh, 0, 1};
    D3D12_RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, LinearSamplers());
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Unbind();
}

void D3D12Backend::BlitToSwapHdr(ID3D12Resource* src, D3D12_RESOURCE_STATES* state, DXGI_FORMAT fmt, UINT mapping,
                                 uint32_t w, uint32_t h, bool has_ui) {
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && state && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        if (RunFsr1(src, *state, fmt, mapping, w, h, out_w, out_h, true, 0, 0, Rtv(kFsrRtv2), out_w, out_h,
                    DXGI_FORMAT_R16G16B16A16_FLOAT)) {
            src = fsr_rt_[1].Get();
            state = &fsr_rt_state_[1];
            fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
            mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            w = out_w;
            h = out_h;
            D3D12_CPU_DESCRIPTOR_HANDLE bb_rh = Rtv(kRtvCount + swap_->GetCurrentBackBufferIndex());
            L().cl->OMSetRenderTargets(1, &bb_rh, FALSE, nullptr);
        }
    }
    ID3D12PipelineState* pso = EnsurePassPipeline(kHdrPresentHlsl, "hdr_present", swap_fmt_, -1);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    if (src && state) {
        Transition(src, *state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = fmt;
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = mapping;
        v.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(src, &v, ViewCpu(views));
    } else {
        ShaderView(nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, views);
    }
    ShaderView(has_ui ? ui_rt_.Get() : nullptr, kSwapFormat, views + 1);
    NullViews(views + 2, kPsTextures - 2);
    float vx = (swap_w_ - vw) / 2.0f;
    float vy = (swap_h_ - vh) / 2.0f;
    float uv_sx = 1.0f;
    float uv_sy = 1.0f;
    if (src) {
        D3D12_RESOURCE_DESC rd = src->GetDesc();
        if (rd.Width > 0) uv_sx = float(w) / float(rd.Width);
        if (rd.Height > 0) uv_sy = float(h) / float(rd.Height);
    }
    const app::Settings& s = app::Get();
    float paper = float(std::clamp(s.hdr_paper_white, 80u, 500u));
    float peak = std::max(float(std::clamp(s.hdr_peak_nits, 300u, 4000u)), paper);
    float cb[12] = {
        vx / float(swap_w_), vy / float(swap_h_), vw / float(swap_w_), vh / float(swap_h_),
        uv_sx, uv_sy, 0.0f, 0.0f,
        paper, peak, has_ui ? 1.0f : 0.0f, 0.0f,
    };
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_VIEWPORT vp{0, 0, float(swap_w_), float(swap_h_), 0, 1};
    D3D12_RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootFlow, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, LinearSamplers());
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    L().cl->DrawInstanced(3, 1, 0, 0);
    Unbind();
}

void D3D12Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    L().cl->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), L().cl.Get());
}

// the frame and the UI into the back buffer, then shown
void D3D12Backend::ShowFrame(const xenos::TextureFetch& t) {
    GpuPassMark(GpuPass::Present, 0, 0, 0);
    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    if (hdr_active_) {
        bool has_ui = false;
        {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplDX12_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();
            if (app::kGame.ui) app::kGame.ui(fps_);
            ImGui::Render();
            ImDrawData* dd = ImGui::GetDrawData();
            if (dd && dd->TotalVtxCount > 0 && EnsureUiTarget()) {
                Transition(ui_rt_.Get(), ui_rt_state_, D3D12_RESOURCE_STATE_RENDER_TARGET);
                D3D12_CPU_DESCRIPTOR_HANDLE urh = Rtv(kUiRtv);
                float clear[4] = {0, 0, 0, 0};
                L().cl->ClearRenderTargetView(urh, clear, 0, nullptr);
                L().cl->OMSetRenderTargets(1, &urh, FALSE, nullptr);
                D3D12_VIEWPORT uvp{0, 0, float(swap_w_), float(swap_h_), 0, 1};
                D3D12_RECT usc{0, 0, LONG(swap_w_), LONG(swap_h_)};
                L().cl->RSSetViewports(1, &uvp);
                L().cl->RSSetScissorRects(1, &usc);
                ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
                L().cl->SetDescriptorHeaps(1, uh);
                ImGui_ImplDX12_RenderDrawData(dd, L().cl.Get());
                Rebind();
                Transition(ui_rt_.Get(), ui_rt_state_, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
                has_ui = true;
            }
        }
        Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(kRtvCount + bi);
        L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end()) {
            Resolved& r = resolved->second;
            BlitToSwapHdr(r.res.Get(), &r.state, r.format, ComponentMapping(t), uint32_t(std::ceil(r.width * r.scale)),
                          uint32_t(std::ceil(r.height * r.scale)), has_ui);
        } else if (Texture* tex = EnsureTexture(t)) {
            BlitToSwapHdr(tex->res.Get(), &tex->state, tex->format, ComponentMapping(t), t.width, t.height, has_ui);
        } else if (has_ui) {
            BlitToSwapHdr(nullptr, nullptr, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 1, 1,
                          true);
        } else {
            float black[4] = {0, 0, 0, 1};
            L().cl->ClearRenderTargetView(rh, black, 0, nullptr);
        }
        if (ext_) ext_->Presenting(*this);
    } else {
        Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(kRtvCount + bi);
        float black[4] = {0, 0, 0, 1};
        L().cl->ClearRenderTargetView(rh, black, 0, nullptr);
        L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end()) {
            Resolved& r = resolved->second;
            BlitToSwap(r.res.Get(), r.state, r.format, ComponentMapping(t), uint32_t(std::ceil(r.width * r.scale)),
                       uint32_t(std::ceil(r.height * r.scale)));
        } else if (Texture* tex = EnsureTexture(t)) {
            BlitToSwap(tex->res.Get(), tex->state, tex->format, ComponentMapping(t), t.width, t.height);
        }
        if (ext_) ext_->Presenting(*this);
        RenderUi();
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
    GpuPassEnd();
    Submit(false);
    bool vsync = app::Get().vsync;
    HRESULT hr = S_OK;
    {
        ScopedTimer flip_timer(g_perf.flip_ns, PerfActive());
        hr = swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    }
    if (FAILED(hr) && !std::exchange(present_failed_, true)) {
        uint32_t why = uint32_t(dev_->GetDeviceRemovedReason());
        LOGE("D3D12: present failed %08X, device removed for %08X", uint32_t(hr), why);
    }
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) lost_ = true;
}

void D3D12Backend::Present(const uint32_t front[6]) {
    const bool perf = PerfActive();
    static bool was_perf = false;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    {
        ScopedTimer post_pre(g_perf.post_present_ns, perf);
        if (cap_) {
            FinishCapture(t);
        } else if (g_capture.exchange(false)) {
            StartCapture();
        }
        ResizeSwap();
    }
    {
        ScopedTimer show_timer(g_perf.present_ns, perf);
        ShowFrame(t);
    }
    latency::Submitted(latency_fence_, CurrentFrame().fence);

    g_perf.upload_bytes += data_ring_frame_bytes_;
    data_ring_frame_bytes_ = 0;
    for (const auto& lane : lanes_) {
        g_perf.draws += lane->perf.draws;
        g_perf.fences += lane->perf.fences;
        g_perf.vtx_hits += lane->perf.vtx_hits;
        g_perf.vtx_misses += lane->perf.vtx_misses;
        g_perf.idx_hits += lane->perf.idx_hits;
        g_perf.idx_misses += lane->perf.idx_misses;
        g_perf.vtx_bytes += lane->perf.vtx_bytes;
        g_perf.idx_bytes += lane->perf.idx_bytes;
        lane->perf = {};
        const UploadChunks& ring = lane->rings[frame_ % kFrames];
        for (const UploadChunk& c : ring.list) {
            g_perf.upload_bytes += c.used;
            if (c.used) g_perf.chunks++;
        }
    }
    {
        ScopedTimer post_mid(g_perf.post_present_ns, perf);
        presents_++;
        frame_++;
        HashAhead();
        frame_textures_.clear();
    }
    Frame& next = CurrentFrame();
    {
        ScopedTimer wait_timer(g_perf.gpu_wait_ns, perf);
        WaitFence(next.fence);
    }
    GpuFrameBegin();
    {
        ScopedTimer post_end(g_perf.post_present_ns, perf);
        LandCpuReads();
        next.alloc->Reset();
        next.garbage.clear();
        RecycleLanes();
        Recycle(next.texels);
        if (texturedumper::Update()) ReleasePackTextures();
        if (texture_views_.size() >= kTextureViews - 1024) {
            texture_views_.clear();
            texture_view_resets_++;
        }
        L().cl->Reset(next.alloc.Get(), nullptr);
        Begin();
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
    if (float scale = app::RenderScale(guest_h_); scale != scale_) {
        Submit(true);
        DropTargets();
        scale_ = scale;
        if (ext_) ext_->Reset(*this);
        LOGR("D3D12: render scale %.3f", scale_);
    }
    if (app::Get().msaa != msaa_set_) {
        Submit(true);
        DropTargets();
        msaa_set_ = app::Get().msaa;
        msaa_ = Samples(msaa_set_);
        if (ext_) ext_->Reset(*this);
    }
    if (ext_ && ext_->Settings()) {
        Submit(true);
        DropTargets();
        ext_->Reset(*this);
    }
}

// Extension passes

// the draw state set since is set again by the next draw
void D3D12Backend::Unbind() {
    Lane& lane = L();
    std::fill(std::begin(lane.const_gpu), std::end(lane.const_gpu), 0);
    lane.binds = {};
    lane.tables[0].clear();
    lane.tables[1].clear();
    lane.empty_table[0] = ~0u;
    lane.empty_table[1] = ~0u;
    if (OnRenderThread()) unbinds_++;
}

// a copy of the target to read while drawing to it; a multisampled one is resolved into it
ID3D12Resource* D3D12Backend::Feedback(Target& t) {
    if (t.depth) return nullptr;
    bool ms = t.samples > 1;
    if (!t.fb) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d = t.res->GetDesc();
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        d.SampleDesc.Count = 1;
        if (ms) d.Format = t.fmt;
        t.fb_state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, t.fb_state, nullptr,
                                                 IID_PPV_ARGS(&t.fb)))) {
            return nullptr;
        }
    }
    auto read = ms ? D3D12_RESOURCE_STATE_RESOLVE_SOURCE : D3D12_RESOURCE_STATE_COPY_SOURCE;
    auto write = ms ? D3D12_RESOURCE_STATE_RESOLVE_DEST : D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(t.res.Get(), t.state, read);
    Transition(t.fb.Get(), t.fb_state, write);
    if (ms)
        L().cl->ResolveSubresource(t.fb.Get(), 0, t.res.Get(), 0, t.fmt);
    else
        L().cl->CopyResource(t.fb.Get(), t.res.Get());
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    return t.fb.Get();
}

// a full screen pipeline of hlsl's vs and entry, kept by its source; null when it cannot be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const std::string& hlsl, const char* entry, DXGI_FORMAT rtv,
                                                      float blend) {
    uint64_t seed = uint64_t(rtv) << 1 | (blend >= 0 ? 1 : 0);
    uint64_t key = Hash64(entry, std::strlen(entry), Hash64(hlsl.data(), hlsl.size(), seed));
    auto& pso = pass_pipelines_[key];
    if (pso) return pso.Get();
    std::vector<uint8_t> vs;
    std::vector<uint8_t> ps;
    if (!CompileHlsl("#define vs main\n" + hlsl, L"vs_6_0", vs)) return nullptr;
    if (!CompileHlsl(std::string("#define ") + entry + " main\n" + hlsl, L"ps_6_0", ps)) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs.data(), vs.size()};
    d.PS = {ps.data(), ps.size()};
    D3D12_RENDER_TARGET_BLEND_DESC& b = d.BlendState.RenderTarget[0];
    b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    if (blend >= 0) {
        b.BlendEnable = TRUE;
        b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_BLEND_FACTOR;
        b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_INV_BLEND_FACTOR;
        b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = 1;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

void D3D12Backend::ShaderView(ID3D12Resource* res, DXGI_FORMAT fmt, uint32_t slot) {
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = res ? fmt : DXGI_FORMAT_R8G8B8A8_UNORM;
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(res, &v, ViewCpu(slot));
}

// one triangle over the viewport: p in b1, the views table from t0, s0 linear and s1 point, both clamped
// s0 linear, s1 point, both clamped
D3D12_GPU_DESCRIPTOR_HANDLE D3D12Backend::LinearSamplers() {
    D3D12_SAMPLER_DESC linear{};
    linear.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    linear.AddressU = linear.AddressV = linear.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    linear.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_SAMPLER_DESC point = linear;
    point.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    D3D12_SAMPLER_DESC pair[2] = {linear, point};
    return SamplerTable(SamplerRun(pair, 2));
}

void D3D12Backend::FullScreen(ID3D12PipelineState* pso, uint32_t views, const float p[8]) {
    D3D12_GPU_DESCRIPTOR_HANDLE samplers = LinearSamplers();
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootFlow, UploadConstants(p, 8 * sizeof(float)));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->SetGraphicsRootDescriptorTable(kRootPsSamplers, samplers);
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    L().cl->DrawInstanced(3, 1, 0, 0);
    Unbind();
}

void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha,
                        uint32_t taps, float mul, DXGI_FORMAT rtv) {
    ID3D12PipelineState* pso = EnsurePassPipeline(kBlitHlsl, "blit", rtv, -1);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    ShaderView(src, fmt, views);
    NullViews(views + 1, kPsTextures - 1);
    float p[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3], gamma ? 1.0f : 0.0f, alpha ? 1.0f : 0.0f, float(taps),
                  mul};
    FullScreen(pso, views, p);
}

void D3D12Backend::Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh,
                        uint32_t w, uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3],
                        const float p[8], float blend) {
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, entry, rtv, blend);
    if (!pso) return;
    uint32_t views = AllocViews(kPsTextures);
    for (uint32_t i = 0; i < 3; i++) ShaderView(src[i], fmt[i], views + i);
    NullViews(views + 3, kPsTextures - 3);
    L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    if (blend >= 0) {
        float f[4] = {blend, blend, blend, blend};
        L().cl->OMSetBlendFactor(f);
    }
    FullScreen(pso, views, p);
}

// Capture

void D3D12Backend::StartCapture() {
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
void D3D12Backend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end()) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.res.Get(), r.state, r.format, 1, false, w, h, 1, "present");
    }
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

// the frame moves to another colour target: save the one it leaves
bool D3D12Backend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name, last->range);
    }
    return last != nullptr;
}

// a float resolve's host texels as they are, which an 8 bit picture clips; rows packed, size in the name
void D3D12Backend::CapRaw(Resolved& r, const std::string& name, uint32_t slice) {
    static constexpr DXGI_FORMAT kFloats[] = {DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
                                              DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT};
    if (std::find(std::begin(kFloats), std::end(kFloats), r.format) == std::end(kFloats)) return;
    D3D12_RESOURCE_DESC d = r.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows = 0;
    UINT64 row_bytes = 0;
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, slice, 1, 0, &fp, &rows, &row_bytes, &total);
    ComPtr<ID3D12Resource> readback;
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(total);
    if (FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&readback))))
        return;
    Transition(r.res.Get(), r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{r.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    src.SubresourceIndex = slice;
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Submit(true);
    uint8_t* p = nullptr;
    if (FAILED(readback->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return;
    std::string file = name + "_" + std::to_string(d.Width) + "x" + std::to_string(rows) + "_" +
                       std::to_string(uint32_t(r.format)) + ".raw";
    std::ofstream out(cap_dir_ / file, std::ios::binary);
    for (UINT y = 0; y < rows; y++) out.write(reinterpret_cast<const char*>(p + y * fp.Footprint.RowPitch), row_bytes);
    readback->Unmap(0, nullptr);
}

void D3D12Backend::CapSave(Target& t, const std::string& name, float mul) {
    DXGI_FORMAT view = t.depth ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS : ReadFormat(t);
    CapSave(t.res.Get(), t.state, view, t.samples, t.depth, t.w, t.h, t.depth ? 1 : mul, name);
}

void D3D12Backend::Capture(Target& t, const char* tag, float mul) {
    if (!cap_) return;
    char name[48];
    std::snprintf(name, sizeof(name), "%04u_%s_%u", cap_i_++, tag, t.surface.base);
    CapSave(t, name, mul);
}

// the registers that pick a step's targets and how it blends and tests
void D3D12Backend::CapState(const State& s) {
    std::fprintf(cap_, "     colour %08X %08X %08X %08X mask %08X surface %08X depth %08X %08X blend %08X stencil %08X\n",
                 ColorInfo(s, 0), ColorInfo(s, 1), ColorInfo(s, 2), ColorInfo(s, 3), s.Reg(kRbColorMask),
                 s.Reg(kRbSurfaceInfo), s.Reg(kRbDepthInfo), s.Reg(kRbDepthControl), s.Reg(kRbBlendControl0),
                 s.Reg(kRbStencilRefMask));
    uint32_t tl = s.Reg(kPaScWindowScissorTl);
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    uint32_t wo = s.Reg(kPaScWindowOffset);
    std::fprintf(cap_, "     scissor %u %u %u %u%s offset %d %d viewport %g %g %g %g vte %08X tiled %u\n",
                 Bits(tl, 0, 15), Bits(tl, 16, 15), Bits(br, 0, 15), Bits(br, 16, 15),
                 Bits(tl, 31, 1) ? " no offset" : "", SignedBits(wo, 0, 15), SignedBits(wo, 16, 15),
                 s.RegF(kPaClVportXScale), s.RegF(kPaClVportXScale + 1), s.RegF(kPaClVportXScale + 2),
                 s.RegF(kPaClVportXScale + 3), s.Reg(kPaClVteCntl), s.tiled_height);
    std::fprintf(cap_, "     colour control %08X alpha ref %g mode %08X clip %08X\n", s.Reg(kRbColorControl),
                 s.RegF(kRbAlphaRef), s.Reg(kPaSuScModeCntl), s.Reg(kPaClClipCntl));
}

// a fetch constant as the guest wrote it, and the first bytes of a small texture as the host decodes them
void D3D12Backend::CapFetch(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::fprintf(cap_, "       fetch %08X %08X %08X %08X %08X %08X\n", fetch[0], fetch[1], fetch[2], fetch[3], fetch[4],
                 fetch[5]);
    constexpr uint32_t kSmallTexels = 256;
    constexpr size_t kShownBytes = 16;
    if (!t.base || t.width * t.height > kSmallTexels) return;
    std::vector<uint8_t> rows;
    uint32_t pitch = 0;
    xenos::LoadLevel(Guest(0), t, xenos::Levels(t)[0], 0, rows, pitch);
    std::fprintf(cap_, "       texels");
    for (size_t i = 0; i < std::min(rows.size(), kShownBytes); i++) std::fprintf(cap_, " %02X", rows[i]);
    std::fputc('\n', cap_);
}

// the float constants a shader reads, as the draw has them
void D3D12Backend::CapConstants(const char* stage, const uint8_t* be, const ShaderInfo& info) {
    bool relative = info.constants[0] == ~0ull && info.constants[1] == ~0ull;
    if (relative) std::fprintf(cap_, "     %s constants read relative\n", stage);
    for (uint32_t i = 0; i < 256; i++) {
        if (!relative && !(info.constants[i / 128] >> (i / 2 % 64) & 1)) continue;
        float v[4];
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t bits = Be32(be + i * 16 + k * 4);
            std::memcpy(&v[k], &bits, 4);
        }
        std::fprintf(cap_, "     %s c%u %g %g %g %g\n", stage, i, v[0], v[1], v[2], v[3]);
    }
}

// each vertex fetch as the draw reads it, with the raw bytes of its element in the draw's first vertex
void D3D12Backend::CapStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    constexpr uint32_t kShownBytes = 16;
    std::fprintf(cap_, "     vertices %u to %u base %d\n", min, max, a.base_vertex);
    for (size_t k = 0; k < vs.fetches.size(); k++) {
        const StreamFetch& sf = a.streams[k];
        const VertexFetchConstant& f = sf.fetch;
        std::fprintf(cap_, "     vfetch %zu offset %u stride %u format %X swizzle %03X endian %u size %u", k, f.address,
                     f.stride, f.format, f.swizzle, sf.endian, sf.size);
        int64_t at = (int64_t(min) + a.base_vertex) * f.stride + f.address;
        if (sf.data && at >= sf.first && at + kShownBytes <= sf.size) {
            const uint8_t* p = sf.data + (at - sf.first);
            std::fprintf(cap_, " bytes");
            for (uint32_t i = 0; i < kShownBytes; i++) std::fprintf(cap_, " %02X", p[i]);
        }
        std::fputc('\n', cap_);
    }
}

// a shader's HLSL as the draw used it, once per capture in the shaders folder, named by its key in draws.txt
void D3D12Backend::CapShader(const Shader* sh, const ShaderOptions& opt, uint64_t key) {
    if (!cap_shaders_.insert(key).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%016llx.hlsl", static_cast<unsigned long long>(key));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}

// drawn into an 8 bit copy, read back and written as a BMP; waits for the GPU
void D3D12Backend::CapSave(ID3D12Resource* res, D3D12_RESOURCE_STATES& state, DXGI_FORMAT view, uint32_t samples,
                           bool depth, uint32_t w, uint32_t h, float mul, const std::string& name) {
    constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;
    ID3D12PipelineState* pso = EnsureResolvePipeline(kBgra, samples > 1);
    if (!pso || !w || !h || free_rtv_.empty()) return;
    ComPtr<ID3D12Resource> copy;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC d = TextureDesc(kBgra, w, h);
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_RESOURCE_STATES copy_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, copy_state, nullptr, IID_PPV_ARGS(&copy))))
        return;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &total);
    ComPtr<ID3D12Resource> readback;
    D3D12_HEAP_PROPERTIES rp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(total);
    if (FAILED(dev_->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&readback))))
        return;
    uint32_t rtv = free_rtv_.back();
    dev_->CreateRenderTargetView(copy.Get(), nullptr, Rtv(rtv));
    uint32_t views = AllocViews(kPsTextures);
    NullViews(views + 1, kPsTextures - 1);
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = view;
    v.ViewDimension = samples > 1 ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Texture2D.MipLevels = 1;
    Transition(res, state, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    dev_->CreateShaderResourceView(res, &v, ViewCpu(views));
    float cb[8] = {0, 0, float(w), float(h), float(samples), depth ? 1.0f : 0.0f, mul, 0};
    D3D12_GPU_VIRTUAL_ADDRESS addr = UploadConstants(cb, sizeof(cb));
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Rtv(rtv);
    L().cl->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT sc{0, 0, LONG(w), LONG(h)};
    L().cl->RSSetViewports(1, &vp);
    L().cl->RSSetScissorRects(1, &sc);
    L().cl->SetPipelineState(pso);
    L().cl->SetGraphicsRootConstantBufferView(kRootVsConsts, addr);
    L().cl->SetGraphicsRootConstantBufferView(kRootPsConsts, addr);
    L().cl->SetGraphicsRootDescriptorTable(kRootPsViews, ViewGuest(views));
    L().cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    L().cl->DrawInstanced(4, 1, 0, 0);
    Transition(copy.Get(), copy_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src{copy.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    L().cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Submit(true);
    uint8_t* p = nullptr;
    if (FAILED(readback->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return;
    std::vector<uint8_t> px(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&px[size_t(y) * w * 4], p + size_t(y) * fp.Footprint.RowPitch, w * 4);
    readback->Unmap(0, nullptr);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
}

// Queries

void D3D12Backend::BeginQuery(uint32_t q) {
    g_perf.queries++;
    q %= kQueryCount;
    if (!queries_[q].open) open_queries_++;
    queries_[q] = {0, true};
    L().cl->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q);
}

void D3D12Backend::EndQuery(uint32_t q) {
    q %= kQueryCount;
    if (!queries_[q].open) return;
    queries_[q].open = false;
    open_queries_--;
    L().cl->EndQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q);
    L().cl->ResolveQueryData(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, q, 1, query_read_.Get(), q * 8ull);
    // resolved in the next submission
    queries_[q].fence = fence_value_ + 1;
}

bool D3D12Backend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQueryCount;
    const Query& query = queries_[q];
    if (query.open || !query.fence) return false;
    // a result of the frame still being recorded: the GPU gets that much, the title polls again as on the console
    if (query.fence > fence_value_) {
        g_perf.query_stalls++;
        Kick();
    }
    if (fence_->GetCompletedValue() < query.fence) return false;
    D3D12_RANGE range{q * 8ull, q * 8ull + 8};
    uint64_t* p = nullptr;
    if (FAILED(query_read_->Map(0, &range, reinterpret_cast<void**>(&p)))) return false;
    samples = uint32_t(std::min<uint64_t>(p[q], UINT32_MAX));
    D3D12_RANGE none{0, 0};
    query_read_->Unmap(0, &none);
    return true;
}

}  // namespace

PerfStats GetPerfStats() {
    std::lock_guard lock(g_perf_snapshot_lock);
    return g_perf_snapshot;
}

void PublishPerfStats(const PerfStats& s) {
    std::lock_guard lock(g_perf_snapshot_lock);
    g_perf_snapshot = s;
}

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<D3D12Backend>(); }

}  // namespace gpu
