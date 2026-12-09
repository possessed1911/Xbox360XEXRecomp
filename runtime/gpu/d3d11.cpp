// The native Direct3D 11 renderer. The title's draws run on the immediate context; its shaders are translated for FXC
// and compiled to DXBC; the vertex shader decodes the title's raw vertex bytes from a dynamic buffer; constants go up
// through a ring of constant buffers bound by offset, which Direct3D 11.1 allows.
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
#include "gpu/xenos_format.h"

#include <d3d11_4.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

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
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "app/app.h"
#include "backends/imgui_impl_dx11.h"
#include "backends/imgui_impl_win32.h"
#include "core/diag.h"
#include "core/log.h"
#include "imgui.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

constexpr int kFrames = 3;  // frames in flight, as the Direct3D 12 renderer keeps
constexpr uint32_t kDataRing = 128u << 20;  // indices and vertex bytes, discarded and started over when full
constexpr uint32_t kStaticData = 64u << 20;  // persistent VRAM cache for watched static vertex/index buffers
constexpr uint32_t kConstRing = 16u << 20;  // constant buffers, discarded and started over when full
constexpr uint32_t kDrawData = 16u << 20;   // a draw's indices and vertices, at most
constexpr uint32_t kDrawConsts = 64u << 10;  // a draw's constant buffers, at most
constexpr uint32_t kCbAlign = 256;          // constant buffer offsets go in 16 constant steps
constexpr uint32_t kVsTextures = 16;
constexpr uint32_t kPsTextures = 32;
constexpr uint32_t kConstBytes = 256 * 16;
constexpr uint32_t kEdramTiles = 2048;
constexpr uint32_t kTileRows = 16;  // samples per EDRAM tile column
constexpr DXGI_FORMAT kSwapFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr DXGI_FORMAT kDepthFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
constexpr uint32_t kIdentitySwizzle = 0 | 1 << 3 | 2 << 6 | 3 << 9;
constexpr uint32_t kRedBlueSwizzle = 2 | 1 << 3 | 0 << 6 | 3 << 9;

// constant buffer slots as the translated shaders read them: b0 the stage's floats, b1 flow, b2 draw, b3 vertex
// fetch, b4 texture swizzles
enum : uint32_t { kCbFloats, kCbFlow, kCbDraw, kCbFetch, kCbSwizzles, kCbCount };

// a renderer's frame fence for anti latency, where the driver has Direct3D 11.3 fences
class FenceWaiter final : public latency::FrameFence {
public:
    explicit FenceWaiter(ComPtr<ID3D11Fence> fence)
        : fence_(std::move(fence)), event_(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~FenceWaiter() override { CloseHandle(event_); }
    void Wait(uint64_t value) override {
        if (fence_->GetCompletedValue() < value && SUCCEEDED(fence_->SetEventOnCompletion(value, event_))) {
            WaitForSingleObject(event_, INFINITE);
        }
    }

private:
    ComPtr<ID3D11Fence> fence_;
    HANDLE event_;
};

// Direct3D 11 compare functions are the console's plus one; depth is stored reversed
D3D11_COMPARISON_FUNC Compare(uint32_t f) { return D3D11_COMPARISON_FUNC(f + 1); }
D3D11_COMPARISON_FUNC ReversedCompare(uint32_t f) {
    static const uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return Compare(kSwap[f & 7]);
}

D3D11_BLEND BlendFactor(uint32_t f, bool alpha) {
    switch (f) {
        case 0: return D3D11_BLEND_ZERO;
        case 1: return D3D11_BLEND_ONE;
        case 4: return alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_SRC_COLOR;
        case 5: return alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_INV_SRC_COLOR;
        case 6: return D3D11_BLEND_SRC_ALPHA;
        case 7: return D3D11_BLEND_INV_SRC_ALPHA;
        case 8: return alpha ? D3D11_BLEND_DEST_ALPHA : D3D11_BLEND_DEST_COLOR;
        case 9: return alpha ? D3D11_BLEND_INV_DEST_ALPHA : D3D11_BLEND_INV_DEST_COLOR;
        case 10: return D3D11_BLEND_DEST_ALPHA;
        case 11: return D3D11_BLEND_INV_DEST_ALPHA;
        case 12:
        case 14: return D3D11_BLEND_BLEND_FACTOR;
        case 13:
        case 15: return D3D11_BLEND_INV_BLEND_FACTOR;
        case 16: return D3D11_BLEND_SRC_ALPHA_SAT;
        default: return D3D11_BLEND_ONE;
    }
}

D3D11_BLEND_OP BlendOp(uint32_t f) {
    switch (f) {
        case 1: return D3D11_BLEND_OP_SUBTRACT;
        case 2: return D3D11_BLEND_OP_MIN;
        case 3: return D3D11_BLEND_OP_MAX;
        case 4: return D3D11_BLEND_OP_REV_SUBTRACT;
        default: return D3D11_BLEND_OP_ADD;
    }
}

D3D11_TEXTURE_ADDRESS_MODE AddressMode(uint32_t clamp) {
    switch (clamp) {
        case 0: return D3D11_TEXTURE_ADDRESS_WRAP;
        case 1: return D3D11_TEXTURE_ADDRESS_MIRROR;
        case 3:
        case 5:
        case 7: return D3D11_TEXTURE_ADDRESS_MIRROR_ONCE;
        case 6: return D3D11_TEXTURE_ADDRESS_BORDER;
        default: return D3D11_TEXTURE_ADDRESS_CLAMP;
    }
}

// 16 bit indices straight into the ring, byte order fixed; 0xFFFF is already D3D11's 16 bit strip cut
IndexRange CopyIndices16Native(const uint8_t* in, uint32_t count, bool swap, uint16_t* out) {
    uint16_t lo = 0xFFFF;
    uint16_t hi = 0;
    if (swap) {
        for (uint32_t i = 0; i < count; i++) {
            uint16_t v;
            std::memcpy(&v, in + i * 2, 2);
            v = __builtin_bswap16(v);
            lo = std::min(lo, v);
            hi = std::max(hi, uint16_t(v == 0xFFFF ? 0 : v));
            out[i] = v;
        }
    } else {
        for (uint32_t i = 0; i < count; i++) {
            uint16_t v;
            std::memcpy(&v, in + i * 2, 2);
            lo = std::min(lo, v);
            hi = std::max(hi, uint16_t(v == 0xFFFF ? 0 : v));
            out[i] = v;
        }
    }
    return {lo, hi};
}

// the fetch constant's swizzle as the translated shaders' Swizzled reads it: 3 bits a component, 4 zero, 5 one
uint32_t Swizzle(const xenos::TextureFetch& t) {
    uint8_t s[4] = {t.swizzle[0], t.swizzle[1], t.swizzle[2], t.swizzle[3]};
    if (t.format == xenos::TexFormat::k_DXT5A || t.format == xenos::TexFormat::k_DXT3A) {
        for (uint8_t& c : s) {
            if (c < 4) c = 0;
        }
    }
    return uint32_t(s[0]) | uint32_t(s[1]) << 3 | uint32_t(s[2]) << 6 | uint32_t(s[3]) << 9;
}

// where the title's Direct3D put a render target in EDRAM
struct Edram {
    uint32_t base = 0;    // EDRAM tile
    uint32_t format = 0;  // RB_COLOR_INFO or RB_DEPTH_INFO format
    uint32_t samples = 1;
    uint32_t pitch = 0;   // title pixels
};

// a console render target as this renderer holds it
struct Target {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> srv;  // the whole target, by sample when multisampled; depth as its float
    bool depth = false;
    Edram surface;
    uint32_t samples = 1;  // host samples: the title's, or the MSAA setting's on a multisampled target
    uint32_t width = 0;    // title pixels
    uint32_t height = 0;
    uint32_t w = 0;  // host pixels
    uint32_t h = 0;
    float scale = 1;
    DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM;  // a colour target's view format
};

// what a texture fetch constant points at, uploaded once per change of its guest bytes
struct Texture {
    ComPtr<ID3D11Resource> res;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    bool cube = false;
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
    ComPtr<ID3D11ShaderResourceView> views[4];  // as a 2D, 3D, cube or 2D array fetch reads it
};

// who hashes a texture ahead: a pool thread or, when it is wanted first, the render thread
enum HashState : uint32_t { kHashWaiting, kHashTaken, kHashDone };

// a stage's textures that are resolves and their shift (DrawConstants::resolved_ps)
struct ResolveShift {
    uint32_t slots = 0;
    uint32_t point = 0;  // of slots, those point filtered (DrawConstants::point_ps)
    float shift = 0;
};

// a resolve's copy, read in place of the guest texture at its address
struct Resolved {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;        // 2D, or a cube of its six faces
    ComPtr<ID3D11ShaderResourceView> array_srv;  // 2D array when faces > 1
    std::vector<ComPtr<ID3D11RenderTargetView>> rtv;  // a face each
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0;  // title texels
    uint32_t height = 0;
    float scale = 1;     // host texels per title texel
    uint32_t faces = 1;
    bool cube = false;
    bool depth = false;
    int32_t copied = -1;  // the guest format a D3DX copy wrote, which block compressed fetches may read
};

constexpr uint32_t kReadSlots = 4;  // copies of one texture on their way back: frames in flight plus one

// a texture the title's CPU reads: each resolve to it copied back and written to guest memory once the GPU finished
// it, as the console's resolve lands in RAM
struct CpuRead {
    uint32_t fetch[6] = {};  // from its lock, host order
    ComPtr<ID3D11Texture2D> staging[kReadSlots];
    bool pending[kReadSlots] = {};
    float scale[kReadSlots] = {};  // host texels per title texel in the copy
    uint32_t next = 0;
};

// a translation of the title's microcode for one set of options
struct Variant {
    ShaderInfo info;
    std::vector<uint8_t> dxbc;
    std::atomic<bool> building{false};  // compiling on a build thread; dxbc is read once it is done
};

// the variants this renderer built for a shader
struct DxbcShader final : ShaderHost {
    std::unordered_map<uint64_t, std::unique_ptr<Variant>> variants;
};

DxbcShader& Host(const Shader* s) { return static_cast<DxbcShader&>(*s->host[size_t(ShaderTarget::Dxbc)]); }

// on a build thread when async
void BuildVariant(Variant& v, const std::string& hlsl, const wchar_t* profile) {
    if (!CompileHlsl(hlsl, profile, v.dxbc, ShaderTarget::Dxbc)) v.dxbc.clear();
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
    uint32_t depth_float24 = 0;  // 1 when RB_DEPTH_INFO is D24FS8
};

// a ring of dynamic memory written ahead of the GPU: no overwrite while it fits, a discard and a new epoch when not
struct Ring {
    ComPtr<ID3D11Buffer> buffer;
    uint32_t size = 0;
    uint32_t at = 0;
    uint8_t* map = nullptr;
    uint64_t epoch = 1;
};

struct Alloc {
    uint32_t offset;
    uint8_t* cpu;
};

// Fenced draws read guest memory the title leaves alone until a fence past them passes, so what a fenced draw
// uploaded is used again by later ones until a fence passes or the ring starts over (an epoch)
constexpr size_t kKeptUploads = 16384;  // a power of two

struct KeptVertices {
    const uint8_t* data = nullptr;
    uint64_t first = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint32_t offset = 0;  // in the data ring
    uint64_t static_epoch = 0;
    uint32_t static_offset = 0;  // in static_data_ (VRAM)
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
    uint64_t static_epoch = 0;
    uint32_t static_offset = 0;  // in static_data_ (VRAM)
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
// multisampled, a depth reversed back; blit samples with taps per axis, gamma encoding when asked; clear_depth writes
// p.colour.x as depth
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
float clear_depth(O i) : SV_Depth { return colour.x; }
)";

// b0 of kPassHlsl
struct PassConstants {
    float rect[4] = {};
    float opts[4] = {};
    uint32_t swizzle[4] = {kIdentitySwizzle};
    float colour[4] = {};
};

enum class Pass : uint32_t { Resolve, ResolveMs, ResolveFilter, Blit, ClearDepth, Count };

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
    uint32_t clears = 0;
    uint32_t resolves = 0;
    uint32_t queries = 0;
    uint32_t fences = 0;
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
    uint64_t resolve_ns = 0;
    uint64_t post_present_ns = 0;
    uint32_t shaders = 0;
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
    s.resolve_ms = p.resolve_ns / kMs / n;
    s.post_present_ms = p.post_present_ns / kMs / n;
    s.apply_ms = apply_ns / kMs / n;
    s.draws = p.draws / n;
    s.queries = p.queries / n;
    s.max_draw_run = max_draw_run_sum / n;
    s.fences = p.fences / n;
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
         "present %.2f ms (flip %.2f) | draw %.2f ms (idx %.2f, vtx %.2f, tex %.2f, const %.2f) | apply %.2f, "
         "res %.2f, post %.2f",
         s.fps, s.frame_ms, s.title_wait_ms, s.title_d3d_ms, s.render_idle_ms, s.gpu_wait_ms, s.present_ms, s.flip_ms,
         s.draw_ms, s.idx_ms, s.vtx_ms, s.tex_ms, s.const_ms, s.apply_ms, s.resolve_ms, s.post_present_ms);
    LOGR("perf: %.0f draws (max_run %.0f), %.1f res, %.1f clr, %.1f queries, %.1f fences | "
         "upload %.1f MB (vtx %.1f MB %.0f/%.0f, idx %.1f MB %.0f/%.0f, tex %.1f MB %.1f up) | %u sh",
         s.draws, s.max_draw_run, p.resolves / n, p.clears / n, s.queries, s.fences, s.upload_mb, s.vtx_mb, s.vtx_hits,
         s.vtx_misses, s.idx_mb, s.idx_hits, s.idx_misses, s.tex_mb, s.tex_uploads, p.shaders);
    p = Perf{};
    if (logged) *logged = "1";
}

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

void TakeHash(Texture& tex);

class D3D11Backend final : public Backend {
public:
    ~D3D11Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Adopt(Shader& s, const std::string& hlsl) override;
    void Draw(const State& s, const DrawArgs& a) override;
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
    bool CreateDevice();
    bool CreateSwapChain();
    bool CreateRings();
    void CreateFrames();
    void WaitFrame(uint32_t f);
    Alloc Upload(Ring& ring, uint32_t size, uint32_t align);
    void Reserve(Ring& ring, uint32_t size);
    void Unmap();

    // targets
    Target* EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height);
    // scale, less where w x h title pixels would pass the largest texture edge
    float EdgeScale(float scale, uint32_t w, uint32_t h) const {
        return std::min(scale, float(max_size_) / float(std::max(w, h)));
    }
    void MakeTargetViews(Target& t);
    void DropTargets();
    Target* ColorTarget(const State& s, uint32_t i, uint32_t height);
    Target* DepthTarget(const State& s, uint32_t height);
    uint32_t SpanTiles(const Target& t) const;
    void ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil, const RECT* rect);
    void ClearDepthRect(Target& t, uint32_t flags, float z, uint8_t stencil, const RECT& rect);
    void ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil);
    void ApplySpanClear(Target& t);
    uint32_t Samples(uint32_t want);
    uint32_t HostSamples(uint32_t title) const { return title > 1 ? msaa_ : title; }

    // shaders and states
    Variant* EnsureVariant(Shader* s, const ShaderOptions& opt);
    Variant* FindVariant(Shader* s, const ShaderOptions& opt);
    ID3D11VertexShader* VertexShader(const Variant& v);
    ID3D11PixelShader* PixelShader(const Variant& v);
    bool Async() const { return app::Get().async_shaders && !cap_; }
    ID3D11BlendState* BlendState(const StateKey& k);
    ID3D11DepthStencilState* DepthState(const StateKey& k);
    ID3D11RasterizerState* RasterState(const StateKey& k);
    bool EnsurePass(Pass p);

    // textures
    Resolved* FindResolved(const xenos::TextureFetch& t, const TextureBinding& b);
    ID3D11ShaderResourceView* TextureView(const TextureBinding& b, const uint32_t fetch[6],
                                          const xenos::TextureFetch& t, float& shift);
    Texture* EnsureTexture(const xenos::TextureFetch& t);
    Texture* FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t);
    void HashAhead();
    uint64_t NextHash(Texture& tex);
    void CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
    void UploadTexture(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackKey(Texture& tex, const xenos::TextureFetch& t);
    void LatchPackImage(Texture& tex);
    void CreatePackTexture(Texture& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    D3D11_SAMPLER_DESC SamplerDesc(const TextureBinding& b, const uint32_t fetch[6], const xenos::TextureFetch& t,
                                   uint32_t aniso_level) const;
    ID3D11SamplerState* Sampler(const D3D11_SAMPLER_DESC& d);
    void BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots);

    // draws
    struct Bound {
        uint32_t w = 0;  // title pixels
        uint32_t h = 0;
        float scale = 1;
        Target* rt = nullptr;  // the first colour target
        Target* ds = nullptr;
    };
    bool BindTargets(const State& s, const ShaderInfo& ps, StateKey& k, Bound& b);
    void FillKeyStates(const State& s, float scale, StateKey& k) const;
    bool UploadIndices(const DrawArgs& a, D3D_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                       uint32_t& max);
    bool UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max);
    void UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);
    void BindConstants(const State& s, const DrawConstants& c);
    void BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]);
    void BindBuffer(uint32_t stages, uint32_t slot, const void* data, uint32_t size);
    void SetConstantBuffer(ShaderStage stage, uint32_t slot, uint32_t offset, uint32_t size);
    void Unbind();

    // resolves, copies and present
    Resolved& EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
                             uint32_t faces = 1, bool cube = false);
    void DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it);
    void DropResolved(uint32_t base);
    bool CanMsResolve(DXGI_FORMAT fmt);
    void CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r);
    void CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst);
    void LatchCpuRead(const uint32_t fetch[6]);
    void ReadBackResolve(CpuRead& read, Resolved& from);
    void LandCpuReads();
    void SetPass(Pass p, ID3D11ShaderResourceView* src, const PassConstants& c, const D3D11_VIEWPORT& vp,
                 const RECT& scissor);
    void RunPass(Pass p, ID3D11RenderTargetView* rtv, ID3D11ShaderResourceView* src, const PassConstants& c,
                 const D3D11_VIEWPORT& vp, const RECT& scissor);
    bool QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits);
    void UpdateHdrMetadata(bool force);
    bool ApplySwapColorSpace(bool want_hdr);
    bool EnsureUiTarget();
    bool EnsureHdrPass();
    bool EnsureFsrTargets(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool need_second);
    bool EnsureFsrPass();
    bool RunFsr1(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h, uint32_t out_w, uint32_t out_h,
                 bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y, ID3D11RenderTargetView* rcas_rtv, uint32_t rcas_sc_w,
                 uint32_t rcas_sc_h);
    bool EnsurePostPass(bool msaa_ds);
    void RunPreHudPostProcess(Target* rt);
    void TexFlags(const State& s, const ShaderInfo& info, ShaderStage stage, uint8_t flags[32]);
    void ResizeSwap();
    void BlitToSwap(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h);
    void BlitToSwapHdr(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h, bool has_ui);
    void RenderUi();
    void ShowFrame(const xenos::TextureFetch& t);
    void ApplySettings();

    class ExtContext final : public Context {
    public:
        explicit ExtContext(D3D11Backend& b) : b_(b) {}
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
        D3D11Backend& b_;
    };

    // F3 capture under XEX_CAPTURE_DIR, else captures beside the exe: the next frame's draws listed, each target
    // saved as the frame leaves it
    void StartCapture();
    void FinishCapture(const xenos::TextureFetch& front);
    bool CapStep(Target* rt);
    void CapSave(ID3D11ShaderResourceView* srv, uint32_t samples, bool depth, uint32_t w, uint32_t h,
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
    ComPtr<IDXGIFactory2> factory_;
    ComPtr<ID3D11Device1> dev_;
    ComPtr<ID3D11DeviceContext1> ctx_;
    ComPtr<ID3D11Device5> dev5_;   // fences, where the driver has them
    ComPtr<ID3D11DeviceContext4> ctx4_;
    ComPtr<ID3D11Fence> fence_;
    HANDLE fence_event_ = nullptr;
    uint64_t fence_value_ = 0;
    uint64_t frame_fence_[kFrames] = {};
    std::shared_ptr<latency::FrameFence> latency_fence_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D11RenderTargetView> bb_rtv_;
    DXGI_FORMAT swap_fmt_ = kSwapFormat;
    bool hdr_active_ = false;
    bool hdr_display_ = false;
    bool hdr_setting_ = false;
    float hdr_display_max_nits_ = 0.0f;
    uint32_t hdr_meta_peak_ = 0;
    uint32_t hdr_meta_paper_ = 0;
    ULONGLONG hdr_check_ms_ = 0;
    ComPtr<ID3D11Texture2D> ui_rt_;
    ComPtr<ID3D11RenderTargetView> ui_rt_rtv_;
    ComPtr<ID3D11ShaderResourceView> ui_rt_srv_;
    uint32_t ui_rt_w_ = 0, ui_rt_h_ = 0;
    ComPtr<ID3D11VertexShader> hdr_vs_;
    ComPtr<ID3D11PixelShader> hdr_ps_;
    ComPtr<ID3D11Texture2D> fsr_rt_[2];
    ComPtr<ID3D11RenderTargetView> fsr_rt_rtv_[2];
    ComPtr<ID3D11ShaderResourceView> fsr_rt_srv_[2];
    uint32_t fsr_rt_w_ = 0, fsr_rt_h_ = 0;
    DXGI_FORMAT fsr_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    ComPtr<ID3D11VertexShader> fsr_vs_;
    ComPtr<ID3D11PixelShader> fsr_easu_ps_;
    ComPtr<ID3D11PixelShader> fsr_rcas_ps_;
    Target* last_scene_ds_ = nullptr;
    Resolved* last_resolved_depth_ = nullptr;
    ComPtr<ID3D11Texture2D> post_rt_;
    ComPtr<ID3D11ShaderResourceView> post_rt_srv_;
    uint32_t post_rt_w_ = 0, post_rt_h_ = 0;
    DXGI_FORMAT post_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    ComPtr<ID3D11VertexShader> post_vs_;
    ComPtr<ID3D11PixelShader> post_ps_[2];
    float cam_vel_x_ = 0.0f, cam_vel_y_ = 0.0f;
    ComPtr<ID3D11Query> frame_done_[kFrames];
    bool frame_issued_[kFrames] = {};
    // per-pass GPU time: a timestamp where each pass starts, read back once the frame's GPU work is past
    ComPtr<ID3D11Query> ts_disjoint_[kFrames];
    ComPtr<ID3D11Query> ts_query_[kFrames][GpuSegments::kStamps];
    bool ts_ready_ = false;
    bool ts_on_ = false;
    bool ts_valid_[kFrames] = {};
    GpuSegments gpu_seg_;
    void GpuPassMark(GpuPass p, uint64_t target, uint32_t w, uint32_t h) {
        if (!ts_on_) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Mark(slot, p, target, w, h);
        if (i != GpuSegments::kNone) ctx_->End(ts_query_[slot][i].Get());
    }
    void GpuPassEnd() {
        if (!ts_on_) return;
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint32_t i = gpu_seg_.Close(slot);
        if (i == GpuSegments::kNone) {
            ctx_->End(ts_disjoint_[slot].Get());
            return;
        }
        ctx_->End(ts_query_[slot][i].Get());
        ctx_->End(ts_disjoint_[slot].Get());
        ts_valid_[slot] = true;
    }
    // the slot's frame is done: its passes into the averages; then the slot starts the frame now recording
    void GpuFrameBegin() {
        uint32_t slot = uint32_t(frame_ % kFrames);
        if (ts_valid_[slot]) {
            ts_valid_[slot] = false;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            uint64_t ticks[GpuSegments::kStamps];
            uint32_t n = gpu_seg_.Stamps(slot);
            bool ok = ctx_->GetData(ts_disjoint_[slot].Get(), &dj, sizeof(dj), 0) == S_OK && !dj.Disjoint && dj.Frequency;
            for (uint32_t i = 0; ok && i < n; i++) {
                ok = ctx_->GetData(ts_query_[slot][i].Get(), &ticks[i], sizeof(uint64_t), 0) == S_OK;
            }
            if (ok) gpu_seg_.Collect(slot, ticks, 1000.0 / double(dj.Frequency));
        }
        ts_on_ = ts_ready_ && PerfActive();
        if (ts_on_) {
            gpu_seg_.BeginFrame(slot);
            ctx_->Begin(ts_disjoint_[slot].Get());
        }
    }
    bool started_ = false;  // Init went through
    bool present_failed_ = false;  // logged once
    std::atomic<bool> lost_{false};
    uint64_t frame_ = 0;
    uint64_t presents_ = 0;
    bool tearing_ = false;
    uint32_t swap_w_ = 0, swap_h_ = 0;
    uint32_t guest_w_ = 0, guest_h_ = 0;
    float scale_ = 1;
    uint32_t msaa_ = 1;      // host samples of the title's multisampled targets
    uint32_t msaa_set_ = 0;  // app::Settings::msaa they came from
    uint32_t max_size_ = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;

    StateKey last_blend_key_{};
    ID3D11BlendState* last_blend_ = nullptr;
    StateKey last_depth_key_{};
    ID3D11DepthStencilState* last_depth_ = nullptr;
    StateKey last_raster_key_{};
    ID3D11RasterizerState* last_raster_ = nullptr;

    Ring data_;    // indices and vertex bytes
    Ring consts_;  // constant buffers
    ComPtr<ID3D11ShaderResourceView> vertices_view_;  // the data ring, raw, at the vertex bytes' slot
    ComPtr<ID3D11Buffer> static_data_;                // DEFAULT VRAM cache for watched static geometry
    ComPtr<ID3D11ShaderResourceView> static_vertices_view_;
    uint32_t static_at_ = 0;
    uint64_t static_epoch_ = 1;
    std::vector<uint8_t> static_idx_tmp_;
    uint32_t UploadStatic(const void* src, uint32_t bytes, uint32_t align) {
        uint32_t at = (static_at_ + align - 1) & ~(align - 1);
        if (at + bytes > kStaticData) {
            at = 0;
            static_epoch_++;
        }
        D3D11_BOX box{at, 0, 0, at + bytes, 1, 1};
        ctx_->UpdateSubresource(static_data_.Get(), 0, &box, src, 0, 0);
        static_at_ = at + bytes;
        return at;
    }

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
    std::unordered_map<const Variant*, ComPtr<ID3D11VertexShader>> vertex_shaders_;
    std::unordered_map<const Variant*, ComPtr<ID3D11PixelShader>> pixel_shaders_;
    const Variant* last_vs_variant_ = nullptr;
    ID3D11VertexShader* last_vs_ = nullptr;
    const Variant* last_ps_variant_ = nullptr;
    ID3D11PixelShader* last_ps_ = nullptr;
    std::unordered_map<uint64_t, ComPtr<ID3D11BlendState>> blend_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11DepthStencilState>> depth_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11RasterizerState>> raster_states_;
    std::unordered_map<uint64_t, ComPtr<ID3D11SamplerState>> samplers_;
    std::unordered_map<uint32_t, bool> resolve_support_;
    ComPtr<ID3D11VertexShader> pass_vs_;
    ComPtr<ID3D11PixelShader> pass_ps_[size_t(Pass::Count)];
    ComPtr<ID3D11SamplerState> linear_;
    ComPtr<ID3D11RasterizerState> pass_raster_;
    ComPtr<ID3D11DepthStencilState> pass_depth_[2];  // none, then clear_depth's: written always
    std::vector<ComPtr<ID3D11Query>> queries_ = std::vector<ComPtr<ID3D11Query>>(kQuerySlots);
    std::vector<uint8_t> open_ = std::vector<uint8_t>(kQuerySlots);

    // each stage's last variant, found again without a hash, vertex then pixel
    struct LastVariant {
        Shader* shader = nullptr;
        ShaderOptions opt;
        Variant* variant = nullptr;
    } last_variants_[2];

    // what the last draw set on the context, set again only where a draw differs; Unbind forgets it
    struct Binds {
        ID3D11RenderTargetView* rtv[4] = {};
        ID3D11DepthStencilView* dsv = nullptr;
        D3D11_VIEWPORT viewport{};
        RECT scissor{};
        ID3D11BlendState* blend = nullptr;
        float blend_factor[4] = {};
        ID3D11DepthStencilState* depth = nullptr;
        uint32_t stencil_ref = 0;
        ID3D11RasterizerState* raster = nullptr;
        ID3D11VertexShader* vs = nullptr;
        ID3D11PixelShader* ps = nullptr;
        D3D_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
        ID3D11Buffer* index_buf = nullptr;
        uint32_t index_bind[2] = {UINT32_MAX, 0};  // offset and DXGI_FORMAT
        ID3D11ShaderResourceView* vertex_srv = nullptr;
        uint32_t cb[2][kCbCount][2] = {};  // per stage and slot: offset and size, 0 none
        ID3D11ShaderResourceView* views[2][kPsTextures] = {};
        uint32_t views_set[2] = {};  // slots [0..views_set[side]) known to match views[side] on ctx_
        ID3D11SamplerState* samplers[2][kDxbcSamplers] = {};
        uint32_t samplers_set[2] = {};  // slots [0..samplers_set[side]) known to match samplers[side] on ctx_
        bool valid = false;
    } binds_;
    // 1-deep target resolution cache for BindTargets, cleared on DropTargets and EnsureTarget realloc/creation
    struct TargetCache {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t surface_info = 0;
        uint32_t color_info[4] = {};
        uint32_t color_mask = 0;
        uint32_t ps_exports = 0;
        uint32_t depth_info = 0;
        bool depth_on = false;
        bool valid = false;
        Bound bound;
        ID3D11RenderTargetView* rtv[4] = {};
        ID3D11DepthStencilView* dsv = nullptr;
    } target_cache_;
    // 1-deep texture decode/lookup cache per stage, invalidated when resolves/packs/frame_textures change
    struct TexStageCache {
        const ShaderInfo* info = nullptr;
        uint32_t aniso = 0;
        uint32_t sampler_count = 0;
        uint64_t gen = 0;
        uint8_t raw_fetch[kPsTextures][24] = {};
        ID3D11ShaderResourceView* views[kPsTextures] = {};
        ID3D11SamplerState* samplers[kDxbcSamplers] = {};
        uint32_t swizzles[kPsTextures] = {};
        ResolveShift resolves;
    } tex_cache_[2];
    uint64_t tex_cache_gen_ = 1;
    // raw big-endian bool/loop constants of the last kCbFlow upload
    uint8_t flow_bools_[32] = {};
    uint8_t flow_loops_[128] = {};
    uint32_t flow_offset_ = 0;
    uint64_t flow_epoch_ = 0;
    // true where now differs from what the last draw set, which keeps it
    template <class T>
    bool Latch(T& last, const T& now) {
        bool same = binds_.valid && std::memcmp(&last, &now, sizeof(T)) == 0;
        std::memcpy(&last, &now, sizeof(T));
        return !same;
    }
    // each stage's last float constant blocks, used again while the blocks its shader reads hold
    uint8_t const_last_[2][kConstBytes] = {};
    uint32_t const_offset_[2] = {};
    uint32_t const_size_[2] = {};  // 0 uploads again
    uint64_t const_held_[2][2] = {};  // the blocks the upload holds, as ShaderInfo::constants
    uint64_t const_epoch_[2] = {};    // consts_.epoch the upload is of
    // the last small buffer per slot, vertex or both stages then pixel alone, used again while its bytes hold
    struct Held {
        std::vector<uint8_t> bytes;
        uint32_t offset = 0;
        uint64_t epoch = 0;
    };
    Held held_[kCbCount][2];
    ResolveShift draw_resolves_[2];  // BindTextures' resolves, vertex then pixel
    // per draw scratch, kept to save allocations
    std::vector<uint32_t> index_src_;
    std::vector<uint32_t> index_out_;
    std::vector<VertexFetchConstant> stream_consts_;
    std::vector<std::pair<std::pair<const uint8_t*, uint32_t>, uint32_t>> stream_copies_;
    std::vector<KeptVertices> kept_vertices_ = std::vector<KeptVertices>(kKeptUploads);
    std::vector<KeptIndices> kept_indices_ = std::vector<KeptIndices>(kKeptUploads);
    uint64_t draw_fences_ = 0;  // DrawArgs::fences of the last draw
    uint64_t upload_epoch_ = 1;  // a new fence or the data ring starting over: kept uploads go

    std::chrono::steady_clock::time_point fps_start_ = std::chrono::steady_clock::now();
    uint32_t fps_frames_ = 0;
    double fps_ = 0;
};

D3D11Backend::~D3D11Backend() {
    if (started_) {
        Unmap();
        ImGui_ImplDX11_Shutdown();
        ctx_->ClearState();
        // D3D11 frees the swap chain only at a flush after its last reference, the window takes no other before
        bb_rtv_.Reset();
        swap_.Reset();
        ctx_->Flush();
    }
    if (fence_event_) CloseHandle(fence_event_);
}

bool D3D11Backend::Init(uint32_t width, uint32_t height) {
    ext_ = g_extension.get();
    guest_w_ = width;
    guest_h_ = height;
    if (!CreateDevice() || !CreateSwapChain() || !CreateRings()) return false;
    CreateFrames();
    if (!EnsurePass(Pass::Resolve)) return false;
    ImGui_ImplDX11_Init(dev_.Get(), ctx_.Get());
    scale_ = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    ctx_->IASetInputLayout(nullptr);
    ctx_->VSSetShaderResources(kDxbcVertexSlot, 1, vertices_view_.GetAddressOf());
    if (ext_) {
        ext_->Settings();
        ext_->Reset(ext_ctx_);
    }
    Unbind();
    LOGR("D3D11: %ux%u title, %ux%u window, render scale %.3f", width, height, swap_w_, swap_h_, scale_);
    started_ = true;
    return true;
}

// what the renderer cannot draw without: feature level 11_0, constant buffers bound by offset and dynamic buffers
// written without overwriting what the GPU still reads
bool D3D11Backend::CreateDevice() {
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // the dedicated GPU first on hybrid laptops, as the Direct3D 12 renderer
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_DRIVER_TYPE type = adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL got{};
    if (FAILED(D3D11CreateDevice(adapter.Get(), type, nullptr, flags, levels, UINT(std::size(levels)),
                                 D3D11_SDK_VERSION, &dev, &got, &ctx))) {
        LOGE("D3D11: no feature level 11_0 device");
        return false;
    }
    if (FAILED(dev.As(&dev_)) || FAILED(ctx.As(&ctx_))) {
        LOGE("D3D11: Direct3D 11.1 is needed");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    D3D11_FEATURE_DATA_D3D11_OPTIONS o{};
    dev_->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &o, sizeof(o));
    bool fences = SUCCEEDED(dev_.As(&dev5_)) && SUCCEEDED(ctx_.As(&ctx4_)) &&
                  SUCCEEDED(dev5_->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)));
    LOGR("D3D11 adapter: %ls, feature level %x, offsets %u, no overwrite %u %u, fences %u",
         adapter ? ad.Description : L"default", uint32_t(got), o.ConstantBufferOffsetting,
         o.MapNoOverwriteOnDynamicConstantBuffer, o.MapNoOverwriteOnDynamicBufferSRV, fences ? 1u : 0u);
    if (!o.ConstantBufferOffsetting || !o.MapNoOverwriteOnDynamicConstantBuffer ||
        !o.MapNoOverwriteOnDynamicBufferSRV) {
        LOGE("D3D11: the driver lacks constant buffer offsets or no overwrite maps");
        return false;
    }
    if (fences) {
        fence_event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        latency_fence_ = std::make_shared<FenceWaiter>(fence_);
    }
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D11Backend::QueryDisplayHdr(HWND hwnd, bool& hdr_capable, float& max_nits) {
    hdr_capable = false;
    max_nits = 0.0f;
    ComPtr<IDXGIFactory2> factory = factory_;
    bool stale = !factory || !factory->IsCurrent();
    if (stale) {
        ComPtr<IDXGIFactory2> fresh;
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

void D3D11Backend::UpdateHdrMetadata(bool force) {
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

bool D3D11Backend::ApplySwapColorSpace(bool want_hdr) {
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
                LOGR("D3D11: HDR10 enabled (R10G10B10A2 PQ BT.2020, display max %.0f nits)", hdr_display_max_nits_);
            }
            return true;
        }
    }
    swap_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    hdr_active_ = false;
    app::SetHdrInfo({false, hdr_display_, hdr_display_max_nits_});
    if (was_hdr) LOGR("D3D11: switched to SDR (B8G8R8A8)");
    return false;
}

bool D3D11Backend::CreateSwapChain() {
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
    if (FAILED(factory_->CreateSwapChainForHwnd(dev_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        if (want_hdr) {
            want_hdr = false;
            swap_fmt_ = kSwapFormat;
            sd.Format = swap_fmt_;
            if (FAILED(factory_->CreateSwapChainForHwnd(dev_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
                LOGE("D3D11: no swap chain");
                return false;
            }
        } else {
            LOGE("D3D11: no swap chain");
            return false;
        }
    }
    if (FAILED(sc1.As(&swap_))) {
        LOGE("D3D11: no IDXGISwapChain3");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    ApplySwapColorSpace(want_hdr);
    ComPtr<ID3D11Texture2D> bb;
    swap_->GetBuffer(0, IID_PPV_ARGS(&bb));
    dev_->CreateRenderTargetView(bb.Get(), nullptr, &bb_rtv_);
    return true;
}

// the data ring is also the index buffer and, raw, the vertex bytes every vertex shader reads
bool D3D11Backend::CreateRings() {
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = kDataRing;
    d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_INDEX_BUFFER | D3D11_BIND_SHADER_RESOURCE;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    if (FAILED(dev_->CreateBuffer(&d, nullptr, &data_.buffer))) return false;
    data_.size = kDataRing;
    D3D11_SHADER_RESOURCE_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    raw.BufferEx.NumElements = kDataRing / 4;
    raw.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
    if (FAILED(dev_->CreateShaderResourceView(data_.buffer.Get(), &raw, &vertices_view_))) return false;
    D3D11_BUFFER_DESC sd{};
    sd.ByteWidth = kStaticData;
    sd.Usage = D3D11_USAGE_DEFAULT;
    sd.BindFlags = D3D11_BIND_INDEX_BUFFER | D3D11_BIND_SHADER_RESOURCE;
    sd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    if (FAILED(dev_->CreateBuffer(&sd, nullptr, &static_data_))) return false;
    raw.BufferEx.NumElements = kStaticData / 4;
    if (FAILED(dev_->CreateShaderResourceView(static_data_.Get(), &raw, &static_vertices_view_))) return false;
    d.ByteWidth = kConstRing;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d.MiscFlags = 0;
    if (FAILED(dev_->CreateBuffer(&d, nullptr, &consts_.buffer))) return false;
    consts_.size = kConstRing;
    // full, so the first map is a discard
    data_.at = kDataRing;
    consts_.at = kConstRing;
    return true;
}

void D3D11Backend::CreateFrames() {
    if (!fence_ || !fence_event_) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        for (auto& q : frame_done_) dev_->CreateQuery(&qd, &q);
    }
    {
        D3D11_QUERY_DESC dq{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        D3D11_QUERY_DESC tq{D3D11_QUERY_TIMESTAMP, 0};
        bool ok = true;
        for (uint32_t f = 0; f < kFrames && ok; f++) {
            ok = SUCCEEDED(dev_->CreateQuery(&dq, &ts_disjoint_[f]));
            for (uint32_t i = 0; i < GpuSegments::kStamps && ok; i++) ok = SUCCEEDED(dev_->CreateQuery(&tq, &ts_query_[f][i]));
        }
        ts_ready_ = ok;
    }
    D3D11_SAMPLER_DESC ls{};
    ls.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    ls.AddressU = ls.AddressV = ls.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    ls.ComparisonFunc = D3D11_COMPARISON_NEVER;
    ls.MaxLOD = D3D11_FLOAT32_MAX;
    dev_->CreateSamplerState(&ls, &linear_);
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    dev_->CreateRasterizerState(&rd, &pass_raster_);
    D3D11_DEPTH_STENCIL_DESC dd{};
    dev_->CreateDepthStencilState(&dd, &pass_depth_[0]);
    dd.DepthEnable = TRUE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    dd.StencilEnable = TRUE;
    dd.StencilReadMask = dd.StencilWriteMask = 0xFF;
    dd.FrontFace = {D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE,
                    D3D11_COMPARISON_ALWAYS};
    dd.BackFace = dd.FrontFace;
    dev_->CreateDepthStencilState(&dd, &pass_depth_[1]);
}

// the GPU past the frame that last used slot f
void D3D11Backend::WaitFrame(uint32_t f) {
    if (fence_ && fence_event_) {
        uint64_t want = frame_fence_[f];
        if (!want || fence_->GetCompletedValue() >= want) return;
        if (SUCCEEDED(fence_->SetEventOnCompletion(want, fence_event_))) {
            WaitForSingleObject(fence_event_, INFINITE);
        }
        return;
    }
    if (!frame_issued_[f]) return;
    if (ctx_->GetData(frame_done_[f].Get(), nullptr, 0, 0) == S_FALSE) {
        while (ctx_->GetData(frame_done_[f].Get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_FALSE) {
            std::this_thread::yield();
        }
    }
    frame_issued_[f] = false;
}

// ensures room for size bytes before a draw uploads; discards when full, leaving Map() lazy until Upload() writes
void D3D11Backend::Reserve(Ring& ring, uint32_t size) {
    if (uint64_t(ring.at) + size <= ring.size) return;
    if (ring.map) {
        ctx_->Unmap(ring.buffer.Get(), 0);
        ring.map = nullptr;
    }
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(ring.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return;
    ring.map = static_cast<uint8_t*>(m.pData);
    ring.at = 0;
    ring.epoch++;
    if (&ring == &data_) upload_epoch_++;
}

Alloc D3D11Backend::Upload(Ring& ring, uint32_t size, uint32_t align) {
    if (size > ring.size) return {0, nullptr};
    uint32_t at = (ring.at + align - 1) & ~(align - 1);
    if (uint64_t(at) + size > ring.size) {
        ring.at = at;
        Reserve(ring, size);
        at = ring.at;
    } else if (!ring.map) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx_->Map(ring.buffer.Get(), 0, D3D11_MAP_WRITE_NO_OVERWRITE, 0, &m))) {
            ring.map = static_cast<uint8_t*>(m.pData);
        }
    }
    if (!ring.map) return {0, nullptr};
    ring.at = at + size;
    g_perf.upload_bytes += size;
    return {at, ring.map + at};
}

// the rings go to the GPU before anything draws from them
void D3D11Backend::Unmap() {
    for (Ring* ring : {&data_, &consts_}) {
        if (!ring->map) continue;
        ctx_->Unmap(ring->buffer.Get(), 0);
        ring->map = nullptr;
    }
}

// Targets

Target* D3D11Backend::EnsureTarget(const Edram& sf, bool depth, uint32_t width, uint32_t height) {
    if (width == 0) return nullptr;
    uint64_t map_key = TargetMapKey(sf.base, sf.format, sf.samples, depth, width, 0);
    Target& t = targets_[map_key];
    if (t.tex && t.height >= height) return &t;
    target_cache_.valid = false;
    Target old = std::move(t);
    t = {};
    t.depth = depth;
    t.surface = sf;
    t.samples = HostSamples(sf.samples);
    t.width = width;
    t.height = std::max(height, old.height);
    t.scale = EdgeScale(scale_, t.width, t.height);
    DXGI_FORMAT default_fmt = depth ? kDepthFormat : ColorFormat(sf.format);
    t.fmt = default_fmt;
    if (ext_) {
        Surface ext_sf{sf.base, sf.format, sf.samples, sf.pitch};
        ext_->MakeTarget(ext_sf, depth, t.width, t.height, t.scale, t.fmt);
        t.scale = EdgeScale(t.scale, t.width, t.height);
    }
    t.w = uint32_t(std::ceil(t.width * t.scale));
    t.h = uint32_t(std::ceil(t.height * t.scale));
    D3D11_TEXTURE2D_DESC d{};
    d.Width = std::max(t.w, 1u);
    d.Height = std::max(t.h, 1u);
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = depth ? DXGI_FORMAT_R32G8X24_TYPELESS
                     : (t.fmt != default_fmt ? t.fmt : ColorResourceFormat(sf.format));
    d.SampleDesc.Count = t.samples;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (depth ? D3D11_BIND_DEPTH_STENCIL : D3D11_BIND_RENDER_TARGET);
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &t.tex))) {
        LOGE("D3D11: target %ux%u format %u failed", t.w, t.h, sf.format);
        span_clears_.erase(&t);
        targets_.erase(map_key);
        return nullptr;
    }
    MakeTargetViews(t);
    if (depth) {
        ctx_->ClearDepthStencilView(t.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0, 0);
    } else {
        float black[4] = {};
        ctx_->ClearRenderTargetView(t.rtv.Get(), black);
    }
    // a grown target keeps what was drawn
    if (old.tex && t.samples == 1 && old.fmt == t.fmt && old.scale == t.scale) {
        D3D11_BOX box{0, 0, 0, old.w, old.h, 1};
        ctx_->CopySubresourceRegion(t.tex.Get(), 0, 0, 0, 0, old.tex.Get(), 0, &box);
    }
    Unbind();
    return &t;
}

void D3D11Backend::MakeTargetViews(Target& t) {
    bool ms = t.samples > 1;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.ViewDimension = ms ? D3D11_SRV_DIMENSION_TEXTURE2DMS : D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    if (t.depth) {
        D3D11_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = ms ? D3D11_DSV_DIMENSION_TEXTURE2DMS : D3D11_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.tex.Get(), &dv, &t.dsv);
        sv.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    } else {
        D3D11_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = t.fmt;
        rv.ViewDimension = ms ? D3D11_RTV_DIMENSION_TEXTURE2DMS : D3D11_RTV_DIMENSION_TEXTURE2D;
        dev_->CreateRenderTargetView(t.tex.Get(), &rv, &t.rtv);
        sv.Format = (t.fmt != ColorFormat(t.surface.format)) ? t.fmt : ColorReadFormat(t.surface.format);
    }
    dev_->CreateShaderResourceView(t.tex.Get(), &sv, &t.srv);
}

// want samples, fewer until the GPU has them for every target format; 0 is 1
uint32_t D3D11Backend::Samples(uint32_t want) {
    static constexpr DXGI_FORMAT kFormats[] = {
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16_FLOAT,   DXGI_FORMAT_R16G16B16A16_FLOAT,  DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G32_FLOAT,   DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    };
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        UINT levels = 0;
        return SUCCEEDED(dev_->CheckMultisampleQualityLevels(f, n, &levels)) && levels;
    };
    while (n > 1 && !std::all_of(std::begin(kFormats), std::end(kFormats), has)) n /= 2;
    LOGR("D3D11: MSAA %ux (asked %u)", n, want);
    return n;
}

void D3D11Backend::DropTargets() {
    targets_.clear();
    span_clears_.clear();
    target_cache_.valid = false;
    cap_rt_ = nullptr;
    last_scene_ds_ = nullptr;
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    Unbind();
}

Target* D3D11Backend::ColorTarget(const State& s, uint32_t i, uint32_t height) {
    uint32_t info = ColorInfo(s, i);
    Edram sf{Bits(info, 0, 12), EdramColorFormat(Bits(info, 16, 4)), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, false, TargetWidth(s), height);
}

Target* D3D11Backend::DepthTarget(const State& s, uint32_t height) {
    uint32_t info = s.Reg(kRbDepthInfo);
    Edram sf{Bits(info, 0, 12), Bits(info, 16, 1), SurfaceSamples(s), SurfacePitch(s)};
    return EnsureTarget(sf, true, TargetWidth(s), height);
}

// EDRAM tiles hold 80 x 16 samples of 32 bits, 40 x 16 of 64
uint32_t D3D11Backend::SpanTiles(const Target& t) const {
    const Edram& sf = t.surface;
    uint32_t tile_w = !t.depth && WideColor(sf.format) ? 40 : 80;
    uint32_t sx = sf.samples == 4 ? 2 : 1;
    uint32_t sy = sf.samples >= 2 ? 2 : 1;
    uint32_t cols = (sf.pitch * sx + tile_w - 1) / tile_w;
    uint32_t rows = (t.height * sy + kTileRows - 1) / kTileRows;
    return cols * rows;
}

void D3D11Backend::ClearTarget(Target& t, uint32_t flags, const float color[4], float z, uint8_t stencil,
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
    if (t.depth) {
        uint32_t f = ((flags & kClearZ) ? D3D11_CLEAR_DEPTH : 0) | ((flags & kClearStencil) ? D3D11_CLEAR_STENCIL : 0);
        if (!f) return;
        // depth is held reversed
        if (rect) {
            ClearDepthRect(t, flags, 1 - z, stencil, *rect);
        } else {
            ctx_->ClearDepthStencilView(t.dsv.Get(), f, 1 - z, stencil);
        }
    } else if (flags & kClearColors) {
        if (rect) {
            ctx_->ClearView(t.rtv.Get(), color, rect, 1);
        } else {
            ctx_->ClearRenderTargetView(t.rtv.Get(), color);
        }
    }
}

// Direct3D 11 clears a depth target only whole: a rect of it is drawn over, depth and stencil written always
void D3D11Backend::ClearDepthRect(Target& t, uint32_t flags, float z, uint8_t stencil, const RECT& rect) {
    if (!EnsurePass(Pass::ClearDepth)) return;
    PassConstants c;
    c.colour[0] = z;
    D3D11_DEPTH_STENCIL_DESC dd{};
    pass_depth_[1]->GetDesc(&dd);
    dd.DepthWriteMask = (flags & kClearZ) ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.StencilWriteMask = (flags & kClearStencil) ? 0xFF : 0;
    ComPtr<ID3D11DepthStencilState> state;
    dev_->CreateDepthStencilState(&dd, &state);
    D3D11_VIEWPORT vp{0, 0, float(t.w), float(t.h), 0, 1};
    SetPass(Pass::ClearDepth, nullptr, c, vp, rect);
    ctx_->OMSetRenderTargets(0, nullptr, t.dsv.Get());
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(state.Get(), stencil);
    ctx_->Draw(4, 0);
    Unbind();
}

// the console clears EDRAM: every target the cleared range holds is cleared with it
void D3D11Backend::ClearSpan(const Target& cleared, uint32_t flags, const float color[4], float z, uint8_t stencil) {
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

void D3D11Backend::ApplySpanClear(Target& t) {
    if (span_clears_.empty()) return;
    auto held = span_clears_.find(&t);
    if (held == span_clears_.end()) return;
    SpanClear c = held->second;
    span_clears_.erase(held);
    ClearTarget(t, c.flags, c.color, c.z, c.stencil, nullptr);
}

// Shaders and states

// a shader drawn again after a renderer swap keeps the variants built before it
void D3D11Backend::Adopt(Shader& s, const std::string&) {
    auto& host = s.host[size_t(ShaderTarget::Dxbc)];
    if (!host) host = std::make_unique<DxbcShader>();
}

Variant* D3D11Backend::EnsureVariant(Shader* s, const ShaderOptions& opt) {
    LastVariant& last = last_variants_[s->stage == ShaderStage::Vertex ? 0 : 1];
    if (last.shader != s || std::memcmp(&last.opt, &opt, sizeof(opt)) != 0) {
        last.variant = FindVariant(s, opt);
        last.shader = s;
        last.opt = opt;
    }
    if (last.variant->building.load(std::memory_order_acquire)) return nullptr;
    return last.variant->dxbc.empty() ? nullptr : last.variant;
}

Variant* D3D11Backend::FindVariant(Shader* s, const ShaderOptions& opt) {
    uint64_t key = Hash64(&opt, sizeof(opt), s->hash);
    auto& v = Host(s).variants[key];
    if (v) return v.get();
    v = std::make_unique<Variant>();
    std::string hlsl = TranslateShader(s->stage, s->code.data(), s->code.size(), opt, v->info, ShaderTarget::Dxbc);
    const wchar_t* profile = s->stage == ShaderStage::Vertex ? L"vs_5_0" : L"ps_5_0";
    g_perf.shaders++;
    if (FindHlsl(hlsl, profile, v->dxbc, ShaderTarget::Dxbc)) return v.get();
    if (Async()) {
        v->building = true;
        Post([variant = v.get(), hlsl = std::move(hlsl), profile] { BuildVariant(*variant, hlsl, profile); });
    } else {
        BuildVariant(*v, hlsl, profile);
    }
    return v.get();
}

ID3D11VertexShader* D3D11Backend::VertexShader(const Variant& v) {
    if (last_vs_variant_ == &v) return last_vs_;
    auto [it, added] = vertex_shaders_.try_emplace(&v);
    if (added && FAILED(dev_->CreateVertexShader(v.dxbc.data(), v.dxbc.size(), nullptr, &it->second))) {
        LOGE("D3D11: vertex shader failed");
    }
    last_vs_variant_ = &v;
    last_vs_ = it->second.Get();
    return last_vs_;
}

ID3D11PixelShader* D3D11Backend::PixelShader(const Variant& v) {
    if (last_ps_variant_ == &v) return last_ps_;
    auto [it, added] = pixel_shaders_.try_emplace(&v);
    if (added && FAILED(dev_->CreatePixelShader(v.dxbc.data(), v.dxbc.size(), nullptr, &it->second))) {
        LOGE("D3D11: pixel shader failed");
    }
    last_ps_variant_ = &v;
    last_ps_ = it->second.Get();
    return last_ps_;
}

ID3D11BlendState* D3D11Backend::BlendState(const StateKey& k) {
    if (last_blend_ && std::memcmp(last_blend_key_.blend, k.blend, sizeof(k.blend)) == 0 &&
        last_blend_key_.color_mask == k.color_mask && last_blend_key_.color_control == k.color_control) {
        return last_blend_;
    }
    uint64_t key = Hash64(k.blend, sizeof(k.blend), uint64_t(k.color_mask) << 32 | k.color_control);
    auto& state = blend_states_[key];
    if (state) {
        last_blend_key_ = k;
        last_blend_ = state.Get();
        return last_blend_;
    }
    D3D11_BLEND_DESC d{};
    d.AlphaToCoverageEnable = Bits(k.color_control, 4, 1);
    d.IndependentBlendEnable = TRUE;
    // the slots past the title's four as well: a zero factor is no D3D11_BLEND
    for (D3D11_RENDER_TARGET_BLEND_DESC& rt : d.RenderTarget) {
        rt = {FALSE, D3D11_BLEND_ONE, D3D11_BLEND_ZERO, D3D11_BLEND_OP_ADD, D3D11_BLEND_ONE, D3D11_BLEND_ZERO,
              D3D11_BLEND_OP_ADD, 0};
    }
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t b = k.blend[i];
        D3D11_RENDER_TARGET_BLEND_DESC& rt = d.RenderTarget[i];
        rt.SrcBlend = BlendFactor(Bits(b, 0, 5), false);
        rt.BlendOp = BlendOp(Bits(b, 5, 3));
        rt.DestBlend = BlendFactor(Bits(b, 8, 5), false);
        rt.SrcBlendAlpha = BlendFactor(Bits(b, 16, 5), true);
        rt.BlendOpAlpha = BlendOp(Bits(b, 21, 3));
        rt.DestBlendAlpha = BlendFactor(Bits(b, 24, 5), true);
        // one, zero, add on both is no blending
        rt.BlendEnable = (b & 0x1FFF1FFF) != 0x00010001;
        rt.RenderTargetWriteMask = UINT8(Bits(k.color_mask, 4 * i, 4));
    }
    dev_->CreateBlendState(&d, &state);
    last_blend_key_ = k;
    last_blend_ = state.Get();
    return last_blend_;
}

// RB_DEPTHCONTROL: stencil 0, z 1, z write 2, z func 4, back stencil 7, stencil func, fail, pass, z fail from 8,
// the back face's from 20
ID3D11DepthStencilState* D3D11Backend::DepthState(const StateKey& k) {
    if (last_depth_ && last_depth_key_.depth_control == k.depth_control && last_depth_key_.stencil == k.stencil) {
        return last_depth_;
    }
    uint64_t key = uint64_t(k.depth_control) | uint64_t(k.stencil) << 32;
    auto& state = depth_states_[key];
    if (state) {
        last_depth_key_ = k;
        last_depth_ = state.Get();
        return last_depth_;
    }
    uint32_t c = k.depth_control;
    D3D11_DEPTH_STENCIL_DESC d{};
    d.DepthEnable = Bits(c, 1, 1);
    d.DepthWriteMask = Bits(c, 2, 1) ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    d.DepthFunc = ReversedCompare(Bits(c, 4, 3));
    d.StencilEnable = Bits(c, 0, 1);
    d.StencilReadMask = UINT8(Bits(k.stencil, 0, 8));
    d.StencilWriteMask = UINT8(Bits(k.stencil, 8, 8));
    auto face = [&](uint32_t at, D3D11_DEPTH_STENCILOP_DESC& f) {
        f.StencilFunc = Compare(Bits(c, at, 3));
        f.StencilFailOp = D3D11_STENCIL_OP(Bits(c, at + 3, 3) + 1);
        f.StencilPassOp = D3D11_STENCIL_OP(Bits(c, at + 6, 3) + 1);
        f.StencilDepthFailOp = D3D11_STENCIL_OP(Bits(c, at + 9, 3) + 1);
    };
    face(8, d.FrontFace);
    face(Bits(c, 7, 1) ? 20 : 8, d.BackFace);
    dev_->CreateDepthStencilState(&d, &state);
    last_depth_key_ = k;
    last_depth_ = state.Get();
    return last_depth_;
}

// PA_SU_SC_MODE_CNTL: cull front 0, back 1, clockwise front 2, polygon mode 3, front type 5, offsets 11 and 12,
// multisample 15
ID3D11RasterizerState* D3D11Backend::RasterState(const StateKey& k) {
    if (last_raster_ && last_raster_key_.su_mode == k.su_mode && last_raster_key_.depth_float24 == k.depth_float24 &&
        std::memcmp(last_raster_key_.poly_offset, k.poly_offset, sizeof(k.poly_offset)) == 0) {
        return last_raster_;
    }
    uint64_t key = Hash64(k.poly_offset, sizeof(k.poly_offset), uint64_t(k.su_mode) | uint64_t(k.depth_float24) << 32);
    auto& state = raster_states_[key];
    if (state) {
        last_raster_key_ = k;
        last_raster_ = state.Get();
        return last_raster_;
    }
    uint32_t m = k.su_mode;
    D3D11_RASTERIZER_DESC d{};
    d.FillMode = Bits(m, 3, 2) && Bits(m, 5, 3) == 1 ? D3D11_FILL_WIREFRAME : D3D11_FILL_SOLID;
    d.CullMode = Bits(m, 0, 1) ? D3D11_CULL_FRONT : (Bits(m, 1, 1) ? D3D11_CULL_BACK : D3D11_CULL_NONE);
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
    d.ScissorEnable = TRUE;
    d.MultisampleEnable = Bits(m, 15, 1);
    dev_->CreateRasterizerState(&d, &state);
    last_raster_key_ = k;
    last_raster_ = state.Get();
    return last_raster_;
}

// kPassHlsl's vertex shader and the pass's pixel shader, compiled once
bool D3D11Backend::EnsurePass(Pass p) {
    if (pass_ps_[size_t(p)]) return true;
    static const char* const kEntries[] = {"resolve", "resolve", "resolve", "blit", "clear_depth"};
    bool ms = p == Pass::ResolveMs;
    std::string defs = std::string("#define MS ") + (ms ? "1" : "0") + "\n#define FILTER " +
                       (p == Pass::ResolveFilter ? "1" : "0") + "\n";
    std::vector<uint8_t> code;
    if (!pass_vs_) {
        if (!CompileHlsl(defs + "#define vs main\n" + kPassHlsl, L"vs_5_0", code, ShaderTarget::Dxbc)) return false;
        if (FAILED(dev_->CreateVertexShader(code.data(), code.size(), nullptr, &pass_vs_))) return false;
    }
    std::string ps = defs + "#define " + kEntries[size_t(p)] + " main\n" + kPassHlsl;
    if (!CompileHlsl(ps, L"ps_5_0", code, ShaderTarget::Dxbc)) return false;
    return SUCCEEDED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &pass_ps_[size_t(p)]));
}

void D3D11Backend::SetPass(Pass p, ID3D11ShaderResourceView* src, const PassConstants& c, const D3D11_VIEWPORT& vp,
                           const RECT& scissor) {
    Reserve(consts_, kDrawConsts);
    Alloc a = Upload(consts_, sizeof(c), kCbAlign);
    if (a.cpu) std::memcpy(a.cpu, &c, sizeof(c));
    Unmap();
    UINT first = a.offset / 16;
    UINT count = kCbAlign / 16;
    ctx_->VSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->PSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->VSSetShader(pass_vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(pass_ps_[size_t(p)].Get(), nullptr, 0);
    ctx_->PSSetShaderResources(0, 1, &src);
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ctx_->RSSetState(pass_raster_.Get());
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &scissor);
}

void D3D11Backend::RunPass(Pass p, ID3D11RenderTargetView* rtv, ID3D11ShaderResourceView* src,
                           const PassConstants& c, const D3D11_VIEWPORT& vp, const RECT& scissor) {
    if (!EnsurePass(p)) return;
    // the target first: a source still bound as one would be dropped from the shader
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    SetPass(p, src, c, vp, scissor);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(pass_depth_[0].Get(), 0);
    ctx_->Draw(4, 0);
    ID3D11ShaderResourceView* none = nullptr;
    ctx_->PSSetShaderResources(0, 1, &none);
    Unbind();
}

// Textures

// the resolve a fetch reads in place of guest memory, null for none
Resolved* D3D11Backend::FindResolved(const xenos::TextureFetch& t, const TextureBinding& b) {
    auto resolved = resolved_.find(ResolvedKey(t.base, 0));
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

// the view a fetch reads, null where the host holds no texture or not of the dimension the fetch reads, which reads
// zero
ID3D11ShaderResourceView* D3D11Backend::TextureView(const TextureBinding& b, const uint32_t fetch[6],
                                                    const xenos::TextureFetch& t, float& shift) {
    shift = 0;
    if (Resolved* r = FindResolved(t, b)) {
        // host texel i holds title position i / s, the console's texel i title position i;
        // depth resolves (shadow maps, scene depth) stay at full host resolution for PCF and depth reads
        shift = (r->faces > 1 || r->depth) ? 0 : (r->scale - 1) / 2;
        return (r->faces > 1 && StackedFetch(b, t) && r->array_srv) ? r->array_srv.Get() : r->srv.Get();
    }
    Texture* tex = FrameTexture(fetch, t);
    if (tex && tex->swap) tex = tex->swap;
    if (!tex) return nullptr;
    bool flat = FlatFetch(b, t);
    bool stacked = StackedFetch(b, t);
    uint32_t dim = flat ? uint32_t(xenos::Dimension::D2) : b.dimension;
    bool fits = (dim != 3 || tex->cube) && (dim != 2 || t.dimension == xenos::Dimension::D3 || flat || stacked);
    if (!fits) return nullptr;
    uint32_t kind = stacked ? 3 : (dim == 3 ? 2 : (dim == 2 ? 1 : 0));
    ComPtr<ID3D11ShaderResourceView>& view = tex->views[kind];
    if (view) return view.Get();
    D3D11_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = tex->format;
    if (kind == 3) {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipLevels = tex->levels;
        v.Texture2DArray.FirstArraySlice = 0;
        v.Texture2DArray.ArraySize = std::max(t.depth, 1u);
    } else if (kind == 1) {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
        v.Texture3D.MipLevels = tex->levels;
    } else if (kind == 2) {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
        v.TextureCube.MipLevels = tex->levels;
    } else {
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        v.Texture2D.MipLevels = tex->levels;
    }
    if (FAILED(dev_->CreateShaderResourceView(tex->res.Get(), &v, &view))) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D11: a texture view of dimension %u could not be made", dim);
    }
    return view.Get();
}

Texture* D3D11Backend::EnsureTexture(const xenos::TextureFetch& t) {
    if (!t.base || xenos::Info(t.format).convert == xenos::Convert::Unsupported) return nullptr;
    std::vector<xenos::Level> levels = xenos::Levels(t);
    if (levels.empty()) return nullptr;
    uint64_t key = Hash64(&levels[0], levels.size() * sizeof(xenos::Level),
                          uint64_t(t.format) | uint64_t(t.dimension) << 8 | uint64_t(t.depth) << 16 |
                              uint64_t(HostTextureFormat(t)) << 32);
    Texture& tex = textures_[key];
    if (!tex.res) {
        tex.format = HostTextureFormat(t);
        tex.levels = uint32_t(levels.size());
        tex.cube = t.dimension == xenos::Dimension::Cube;
        // block compressed textures are whole blocks on the host
        uint32_t block = xenos::Info(t.format).host_block;
        uint32_t w = (t.width + block - 1) / block * block;
        uint32_t h = (t.height + block - 1) / block * block;
        HRESULT hr = E_FAIL;
        if (t.dimension == xenos::Dimension::D3) {
            D3D11_TEXTURE3D_DESC d{w, h, std::max(t.depth, 1u), tex.levels, tex.format, D3D11_USAGE_DEFAULT,
                                   D3D11_BIND_SHADER_RESOURCE, 0, 0};
            ComPtr<ID3D11Texture3D> volume;
            hr = dev_->CreateTexture3D(&d, nullptr, &volume);
            tex.res = volume;
        } else {
            D3D11_TEXTURE2D_DESC d{w, h, tex.levels, std::max(t.depth, 1u), tex.format, {1, 0}, D3D11_USAGE_DEFAULT,
                                   D3D11_BIND_SHADER_RESOURCE, 0, tex.cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0u};
            ComPtr<ID3D11Texture2D> flat;
            hr = dev_->CreateTexture2D(&d, nullptr, &flat);
            tex.res = flat;
        }
        if (FAILED(hr)) {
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
void D3D11Backend::LatchPackKey(Texture& tex, const xenos::TextureFetch& t) {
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
void D3D11Backend::LatchPackImage(Texture& tex) {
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
    if (it->second.res) {
        tex.swap = &it->second;
        tex_cache_gen_++;
    }
    tex.pack_key = 0;
}

void D3D11Backend::CreatePackTexture(Texture& r, const texturedumper::Image& img) {
    r.format = img.format;
    r.levels = uint32_t(img.levels.size());
    std::vector<D3D11_SUBRESOURCE_DATA> data(r.levels);
    for (uint32_t l = 0; l < r.levels; l++) data[l] = {img.levels[l].px.data(), img.levels[l].pitch, 0};
    D3D11_TEXTURE2D_DESC d{img.width, img.height, r.levels, 1, r.format, {1, 0}, D3D11_USAGE_DEFAULT,
                           D3D11_BIND_SHADER_RESOURCE, 0, 0};
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev_->CreateTexture2D(&d, data.data(), &tex))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    r.res = tex;
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets go
// of its old copy before it draws
void D3D11Backend::ReleasePackTextures() {
    pack_textures_.clear();
    tex_cache_gen_++;
    Unbind();
}

// the bytes hashed again and uploaded when they changed; bytes that held long enough get their pages watched first, so
// the hash after it sees every write before it
void D3D11Backend::CheckBytes(Texture& tex, const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels) {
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
uint64_t D3D11Backend::NextHash(Texture& tex) {
    TakeHash(tex);
    while (tex.next_state.load(std::memory_order_acquire) != kHashDone) std::this_thread::yield();
    return tex.next_hash;
}

// the textures this frame bound are hashed for the next on the pool threads while the render thread goes on, as
// most are bound again
void D3D11Backend::HashAhead() {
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
Texture* D3D11Backend::FrameTexture(const uint32_t fetch[6], const xenos::TextureFetch& t) {
    std::array<uint32_t, 6> key;
    std::copy(fetch, fetch + 6, key.begin());
    auto [it, added] = frame_textures_.try_emplace(key, nullptr);
    if (added) it->second = EnsureTexture(t);
    return it->second;
}

// each level of each face or array slice is a subresource; a volume's slices are planes of one
void D3D11Backend::UploadTexture(Texture& tex, const xenos::TextureFetch& t) {
    std::vector<xenos::Level> levels = xenos::Levels(t);
    bool volume = t.dimension == xenos::Dimension::D3;
    uint32_t faces = volume ? 1 : std::max(t.depth, 1u);
    std::vector<uint8_t> rows;
    std::vector<uint8_t> planes;
    g_perf.tex_uploads++;
    const uint8_t* memory = Guest(0);
    for (uint32_t face = 0; face < faces; face++) {
        for (uint32_t l = 0; l < levels.size(); l++) {
            uint32_t sub = D3D11CalcSubresource(l, face, tex.levels);
            uint32_t pitch = 0;
            if (!volume) {
                xenos::LoadLevel(memory, t, levels[l], face, rows, pitch);
                ctx_->UpdateSubresource(tex.res.Get(), sub, nullptr, rows.data(), pitch, 0);
                g_perf.tex_bytes += rows.size();
                continue;
            }
            uint32_t depth = std::max(t.depth >> l, 1u);
            planes.clear();
            size_t plane = 0;
            for (uint32_t z = 0; z < depth; z++) {
                xenos::LoadLevel(memory, t, levels[l], z, rows, pitch);
                plane = rows.size();
                planes.insert(planes.end(), rows.begin(), rows.end());
            }
            ctx_->UpdateSubresource(tex.res.Get(), sub, nullptr, planes.data(), pitch, UINT(plane));
            g_perf.tex_bytes += planes.size();
        }
    }
}

// the fetch constant's filters, overridden by the instruction's where it sets them
D3D11_SAMPLER_DESC D3D11Backend::SamplerDesc(const TextureBinding& b, const uint32_t fetch[6],
                                             const xenos::TextureFetch& t, uint32_t aniso_level) const {
    uint32_t mag = b.mag != kFilterFromFetch ? b.mag : t.mag_filter;
    uint32_t min = b.min != kFilterFromFetch ? b.min : t.min_filter;
    uint32_t mip = b.mip != kFilterFromFetch ? b.mip : t.mip_filter;
    // the setting, on linear mipped textures only: depth maps and resolves keep their own filter
    bool mipped = t.mip_base && t.mip_max && mip != 2;
    // 0 off, else 2 to 16 as a level of 2 to 5
    uint32_t aniso = (min & 1) && mipped ? aniso_level : 0;
    D3D11_SAMPLER_DESC d{};
    if (aniso > 1) {
        d.Filter = D3D11_FILTER_ANISOTROPIC;
        d.MaxAnisotropy = 1u << (aniso - 1);
    } else {
        d.Filter = D3D11_ENCODE_BASIC_FILTER(min & 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                                             mag & 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT,
                                             mip == 1 ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT, false);
    }
    d.AddressU = AddressMode(t.clamp[0]);
    d.AddressV = AddressMode(t.clamp[1]);
    d.AddressW = AddressMode(t.clamp[2]);
    // fetch dword 5 bits 0 and 1: black, white, then the two YCbCr blacks
    static constexpr float kBorders[4][4] = {{0, 0, 0, 0}, {1, 1, 1, 1}, {0.5f, 0, 0.5f, 0}, {0, 0.5f, 0.5f, 0}};
    const float(&border)[4] = kBorders[fetch[5] & 3];
    std::copy(std::begin(border), std::end(border), d.BorderColor);
    d.MipLODBias = t.lod_bias / 32.0f;
    d.ComparisonFunc = D3D11_COMPARISON_NEVER;
    d.MinLOD = float(t.mip_min);
    // the base map filter samples level mip_min alone
    d.MaxLOD = mip == 2 ? float(t.mip_min) + 0.25f : float(t.mip_max);
    return d;
}

ID3D11SamplerState* D3D11Backend::Sampler(const D3D11_SAMPLER_DESC& d) {
    auto& state = samplers_[Hash64(&d, sizeof(d))];
    if (!state) dev_->CreateSamplerState(&d, &state);
    return state.Get();
}

// a stage's views, samplers and swizzles; a sampler slot textures share takes the first one's
void D3D11Backend::BindTextures(const State& s, const ShaderInfo& info, ShaderStage stage, uint32_t slots) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t used = std::min<uint32_t>(uint32_t(info.textures.size()), slots);
    if (!used) {
        draw_resolves_[side] = {};
        return;
    }
    uint32_t aniso_level = std::min<uint32_t>(std::bit_width(std::max(app::Get().aniso, 1u)), 5);
    TexStageCache& cache = tex_cache_[side];
    bool hit = cache.gen == tex_cache_gen_ && cache.info == &info && cache.aniso == aniso_level;
    if (hit) {
        for (uint32_t i = 0; i < used; i++) {
            if (std::memcmp(cache.raw_fetch[i], s.fetch + info.textures[i].fetch * 24, 24) != 0) {
                hit = false;
                break;
            }
        }
    }
    if (!hit) {
        uint64_t gen = tex_cache_gen_;
        std::fill_n(cache.samplers, kDxbcSamplers, nullptr);
        std::fill_n(cache.swizzles, kPsTextures, 0u);
        cache.sampler_count = 0;
        cache.resolves = {};
        for (uint32_t i = 0; i < used; i++) {
            const TextureBinding& b = info.textures[i];
            const uint8_t* raw = s.fetch + b.fetch * 24;
            std::memcpy(cache.raw_fetch[i], raw, 24);
            uint32_t fetch[6];
            for (uint32_t k = 0; k < 6; k++) fetch[k] = Be32(raw + k * 4);
            xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
            float shift = 0;
            cache.views[i] = TextureView(b, fetch, t, shift);
            cache.swizzles[i] = Swizzle(t);
            D3D11_SAMPLER_DESC d = SamplerDesc(b, fetch, t, aniso_level);
            uint32_t slot = i < info.sampler_slots.size() ? info.sampler_slots[i] : i;
            if (slot < kDxbcSamplers) {
                cache.sampler_count = std::max(cache.sampler_count, slot + 1);
                if (!cache.samplers[slot]) cache.samplers[slot] = Sampler(d);
            }
            if (cache.views[i] && shift > 0) {
                bool point = D3D11_DECODE_MIN_FILTER(d.Filter) == D3D11_FILTER_TYPE_POINT &&
                             D3D11_DECODE_MAG_FILTER(d.Filter) == D3D11_FILTER_TYPE_POINT;
                cache.resolves.slots |= 1u << i;
                if (point) cache.resolves.point |= 1u << i;
                cache.resolves.shift = shift;
            }
        }
        cache.info = &info;
        cache.aniso = aniso_level;
        cache.gen = gen;
    }
    draw_resolves_[side] = cache.resolves;
    Binds& last = binds_;
    if (last.views_set[side] < used ||
        std::memcmp(last.views[side], cache.views, used * sizeof(cache.views[0])) != 0) {
        std::memcpy(last.views[side], cache.views, used * sizeof(cache.views[0]));
        last.views_set[side] = std::max(last.views_set[side], used);
        if (side == 0) {
            ctx_->VSSetShaderResources(0, used, cache.views);
        } else {
            ctx_->PSSetShaderResources(0, used, cache.views);
        }
    }
    if (cache.sampler_count > 0 &&
        (last.samplers_set[side] < cache.sampler_count ||
         std::memcmp(last.samplers[side], cache.samplers, cache.sampler_count * sizeof(cache.samplers[0])) != 0)) {
        std::memcpy(last.samplers[side], cache.samplers, cache.sampler_count * sizeof(cache.samplers[0]));
        last.samplers_set[side] = std::max(last.samplers_set[side], cache.sampler_count);
        if (side == 0) {
            ctx_->VSSetSamplers(0, cache.sampler_count, cache.samplers);
        } else {
            ctx_->PSSetSamplers(0, cache.sampler_count, cache.samplers);
        }
    }
    // every draw: a ring discard loses the bytes the bound offset held, and BindBuffer uploads them again
    BindBuffer(side == 0 ? 1 : 2, kCbSwizzles, cache.swizzles, sizeof(cache.swizzles));
}

// Draws

void D3D11Backend::FillKeyStates(const State& s, float scale, StateKey& k) const {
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
bool D3D11Backend::BindTargets(const State& s, const ShaderInfo& ps, StateKey& k, Bound& b) {
    uint32_t width = TargetWidth(s);
    uint32_t height = TargetHeight(s);
    uint32_t surface_info = s.Reg(kRbSurfaceInfo);
    uint32_t color_mask = s.Reg(kRbColorMask);
    uint32_t ps_exports = ps.exports & 0xFu;
    bool depth_on = Bits(s.Reg(kRbDepthControl), 0, 3) != 0;
    uint32_t depth_info = depth_on ? s.Reg(kRbDepthInfo) : 0u;
    uint32_t color_info[4];
    for (uint32_t i = 0; i < 4; i++) color_info[i] = ColorInfo(s, i);
    if (target_cache_.valid && span_clears_.empty() && target_cache_.width == width &&
        target_cache_.height == height && target_cache_.surface_info == surface_info &&
        target_cache_.color_mask == color_mask && target_cache_.ps_exports == ps_exports &&
        target_cache_.depth_on == depth_on && target_cache_.depth_info == depth_info &&
        std::memcmp(target_cache_.color_info, color_info, sizeof(color_info)) == 0) {
        b = target_cache_.bound;
        bool views = Latch(binds_.rtv, target_cache_.rtv);
        if (Latch(binds_.dsv, target_cache_.dsv) || views) {
            ctx_->OMSetRenderTargets(4, target_cache_.rtv, target_cache_.dsv);
        }
        return true;
    }
    ID3D11RenderTargetView* rtv[4] = {};
    uint32_t count = 0;
    b = {width, height, scale_};
    for (uint32_t i = 0; i < 4; i++) {
        if (!(ps_exports >> i & 1) || !Bits(color_mask, 4 * i, 4)) continue;
        Target* t = ColorTarget(s, i, height);
        if (!t) continue;
        ApplySpanClear(*t);
        if (!b.rt) b.rt = t;
        rtv[i] = t->rtv.Get();
        count = i + 1;
    }
    Target* ds = nullptr;
    if (depth_on) {
        ds = DepthTarget(s, height);
        if (ds) ApplySpanClear(*ds);
    }
    if (!count && !ds) return false;
    b.ds = ds;
    b.scale = b.rt ? b.rt->scale : ds->scale;
    ID3D11DepthStencilView* dsv = ds ? ds->dsv.Get() : nullptr;
    target_cache_.width = width;
    target_cache_.height = height;
    target_cache_.surface_info = surface_info;
    std::memcpy(target_cache_.color_info, color_info, sizeof(color_info));
    target_cache_.color_mask = color_mask;
    target_cache_.ps_exports = ps_exports;
    target_cache_.depth_info = depth_info;
    target_cache_.depth_on = depth_on;
    target_cache_.bound = b;
    std::memcpy(target_cache_.rtv, rtv, sizeof(rtv));
    target_cache_.dsv = dsv;
    target_cache_.valid = true;
    bool views = Latch(binds_.rtv, rtv);
    if (Latch(binds_.dsv, dsv) || views) ctx_->OMSetRenderTargets(4, rtv, dsv);
    return true;
}

// the title's indices straight into the static VRAM cache (when watched) or data ring, byte order fixed
bool D3D11Backend::UploadDirectIndices(const DrawArgs& a, uint32_t& min, uint32_t& max) {
    uint32_t format = uint32_t(a.index32) | a.index_endian << 1;
    DXGI_FORMAT idx_fmt = a.index32 ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT;
    KeptIndices& kept = kept_indices_[KeptSlot(a.indices, a.count, format)];
    bool match = kept.data == a.indices && kept.count == a.count && kept.format == format;
    bool held = match && kept.static_epoch == static_epoch_ && UnwrittenRange(kept);
    bool same = match && kept.epoch == upload_epoch_;
    ID3D11Buffer* buf = data_.buffer.Get();
    uint32_t offset = kept.offset;
    if (a.fenced && held) {
        g_perf.idx_hits++;
        min = kept.min;
        max = kept.max;
        buf = static_data_.Get();
        offset = kept.static_offset;
    } else if (a.fenced && same) {
        g_perf.idx_hits++;
        min = kept.min;
        max = kept.max;
    } else {
        g_perf.idx_misses++;
        uint32_t bytes = a.count * (a.index32 ? 4u : 2u);
        g_perf.idx_bytes += bytes;
        uint32_t rewrites = match ? kept.rewrites : 0;
        xenos::Endian e = xenos::Endian(a.index_endian);
        bool swap16 = e == xenos::Endian::Swap8In16;  // of the swaps only 8 in 16 stays within a 16 bit index
        bool try_static = a.fenced && bytes >= 64 && bytes <= (kStaticData >> 2) && rewrites < kRewritesWatched;
        if (try_static) {
            kept = {a.indices, a.count, format, 0, 0, 0, 0, 0, 0, false, 0, 0, 0, 0, rewrites};
            WatchRange(kept, a.indices, bytes);
        }
        if (try_static && kept.watched) {
            static_idx_tmp_.resize(bytes);
            IndexRange r = a.index32
                               ? CopyIndices32(a.indices, a.count, e, reinterpret_cast<uint32_t*>(static_idx_tmp_.data()))
                               : CopyIndices16Native(a.indices, a.count, swap16,
                                                     reinterpret_cast<uint16_t*>(static_idx_tmp_.data()));
            if (r.min > r.max) return false;
            min = r.min;
            max = r.max;
            uint32_t soff = UploadStatic(static_idx_tmp_.data(), bytes, a.index32 ? 4 : 2);
            kept.static_epoch = static_epoch_;
            kept.static_offset = soff;
            kept.min = min;
            kept.max = max;
            buf = static_data_.Get();
            offset = soff;
        } else {
            Alloc ib = Upload(data_, bytes, 4);
            if (!ib.cpu) return false;
            IndexRange r = a.index32
                               ? CopyIndices32(a.indices, a.count, e, reinterpret_cast<uint32_t*>(ib.cpu))
                               : CopyIndices16Native(a.indices, a.count, swap16, reinterpret_cast<uint16_t*>(ib.cpu));
            if (r.min > r.max) return false;
            min = r.min;
            max = r.max;
            offset = ib.offset;
            if (a.fenced) {
                kept = {a.indices, a.count, format, upload_epoch_, offset, min, max, 0, 0, false, 0, 0, 0, 0, rewrites};
            }
        }
    }
    uint32_t ib_now[2] = {offset, uint32_t(idx_fmt)};
    bool buf_chg = Latch(binds_.index_buf, buf);
    if (Latch(binds_.index_bind, ib_now) || buf_chg) ctx_->IASetIndexBuffer(buf, idx_fmt, offset);
    return true;
}

// indices into the data ring as the host draws them: byte order fixed, fans, quads and loops made lists
bool D3D11Backend::UploadIndices(const DrawArgs& a, D3D_PRIMITIVE_TOPOLOGY& topo, uint32_t& count, uint32_t& min,
                                 uint32_t& max) {
    count = a.count;
    if (a.indices && DirectTopology(a.prim, topo)) return count && UploadDirectIndices(a, min, max);
    std::vector<uint32_t>& src = index_src_;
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
    std::vector<uint32_t>& out = index_out_;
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
            if (!std::exchange(logged, true)) LOGR("D3D11: primitive type %u left out", a.prim);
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
    g_perf.idx_misses++;
    uint32_t bytes = uint32_t(list.size() * 4);
    g_perf.idx_bytes += bytes;
    Alloc ib = Upload(data_, bytes, 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, list.data(), list.size() * 4);
    uint32_t ib_now[2] = {ib.offset, uint32_t(DXGI_FORMAT_R32_UINT)};
    ID3D11Buffer* buf = data_.buffer.Get();
    bool buf_chg = Latch(binds_.index_buf, buf);
    if (Latch(binds_.index_bind, ib_now) || buf_chg) {
        ctx_->IASetIndexBuffer(buf, DXGI_FORMAT_R32_UINT, ib.offset);
    }
    return true;
}

// the vertices the draw reads, copied raw into the static VRAM cache (when watched) or data ring
void D3D11Backend::UploadStreams(const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max) {
    std::vector<VertexFetchConstant>& fetch = stream_consts_;
    fetch.assign(std::max<size_t>(vs.fetches.size(), 1), {});
    auto& copied = stream_copies_;  // stream and stride to buffer offset of vertex 0
    copied.clear();
    // Check if all unique streams in this draw can live in static_data_ (VRAM)
    bool use_static = a.fenced && !vs.fetches.empty();
    if (use_static) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            const StreamFetch& sf = a.streams[k];
            uint32_t stride = std::max(sf.fetch.stride, 4u);
            bool anywhere = false;
            for (size_t j = 0; j < vs.fetches.size(); j++) {
                anywhere = anywhere || (vs.fetches[j].anywhere && a.streams[j].data == sf.data);
            }
            int64_t low = anywhere ? 0 : std::max<int64_t>(int64_t(min) + a.base_vertex, 0);
            int64_t high = anywhere ? UINT32_MAX : std::max<int64_t>(int64_t(max) + a.base_vertex + 1, 0);
            uint64_t first = std::max<uint64_t>(uint64_t(low) * stride, sf.first);
            uint64_t end = std::min<uint64_t>(uint64_t(high) * stride, sf.size);
            uint64_t bytes = end > first ? end - first : 0;
            if (bytes < 64 || bytes > (kStaticData >> 2)) {
                use_static = false;
                break;
            }
            KeptVertices& kept = kept_vertices_[KeptSlot(sf.data, first, end)];
            bool match = kept.data == sf.data && kept.first == first && kept.end == end;
            if (match && kept.rewrites >= kRewritesWatched) {
                use_static = false;
                break;
            }
        }
    }
    if (use_static) {
        for (size_t k = 0; k < vs.fetches.size(); k++) {
            const StreamFetch& sf = a.streams[k];
            VertexFetchConstant c = sf.fetch;
            c.format |= sf.endian << 8;
            uint32_t stride = std::max(c.stride, 4u);
            auto key = std::make_pair(sf.data, stride);
            auto it = std::find_if(copied.begin(), copied.end(), [&](const auto& x) { return x.first == key; });
            if (it == copied.end()) {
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
                KeptVertices& kept = kept_vertices_[KeptSlot(sf.data, first, end)];
                bool match = kept.data == sf.data && kept.first == first && kept.end == end;
                bool held = match && kept.static_epoch == static_epoch_ && UnwrittenRange(kept);
                if (held) {
                    g_perf.vtx_hits++;
                    kept.rewrites = 0;
                    copied.emplace_back(key, uint32_t(kept.static_offset - first));
                } else {
                    uint32_t rewrites = match ? kept.rewrites : 0;
                    kept = {sf.data, first, end, 0, 0, 0, 0, false, 0, 0, 0, 0, rewrites};
                    WatchRange(kept, from, bytes);
                    if (!kept.watched) {
                        use_static = false;
                        copied.clear();
                        break;
                    }
                    g_perf.vtx_misses++;
                    g_perf.vtx_bytes += bytes;
                    uint32_t soff = UploadStatic(from, uint32_t(bytes), 16);
                    kept.static_epoch = static_epoch_;
                    kept.static_offset = soff;
                    copied.emplace_back(key, uint32_t(soff - first));
                }
                it = copied.end() - 1;
            }
            c.address += it->second;
            fetch[k] = c;
        }
    }
    if (!use_static) {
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
                KeptVertices& kept = kept_vertices_[KeptSlot(sf.data, first, end)];
                bool same = kept.epoch == upload_epoch_ && kept.data == sf.data && kept.first == first &&
                            kept.end == end;
                if (a.fenced && same) {
                    g_perf.vtx_hits++;
                    copied.emplace_back(key, uint32_t(kept.offset - first));
                } else {
                    g_perf.vtx_misses++;
                    g_perf.vtx_bytes += bytes;
                    Alloc v = Upload(data_, uint32_t(std::max<uint64_t>(bytes, 16)), 16);
                    if (a.fenced && v.cpu) {
                        uint32_t rewrites = (kept.data == sf.data && kept.first == first && kept.end == end) ? kept.rewrites : 0;
                        kept = {sf.data, first, end, upload_epoch_, v.offset, 0, 0, false, 0, 0, 0, 0, rewrites};
                    }
                    if (bytes && v.cpu) std::memcpy(v.cpu, sf.data + (first - sf.first), size_t(bytes));
                    copied.emplace_back(key, uint32_t(v.offset - first));
                }
                it = copied.end() - 1;
            }
            c.address += it->second;
            fetch[k] = c;
        }
    }
    ID3D11ShaderResourceView* vsrv = use_static ? static_vertices_view_.Get() : vertices_view_.Get();
    if (Latch(binds_.vertex_srv, vsrv)) ctx_->VSSetShaderResources(kDxbcVertexSlot, 1, &vsrv);
    BindBuffer(1, kCbFetch, fetch.data(), uint32_t(fetch.size() * sizeof(VertexFetchConstant)));
}

void D3D11Backend::SetConstantBuffer(ShaderStage stage, uint32_t slot, uint32_t offset, uint32_t size) {
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint32_t now[2] = {offset, size};
    if (!Latch(binds_.cb[side][slot], now)) return;
    UINT first = offset / 16;
    UINT count = size / 16;
    if (side == 0) {
        ctx_->VSSetConstantBuffers1(slot, 1, consts_.buffer.GetAddressOf(), &first, &count);
    } else {
        ctx_->PSSetConstantBuffers1(slot, 1, consts_.buffer.GetAddressOf(), &first, &count);
    }
}

// a small constant buffer for the stages a bit each (1 vertex, 2 pixel): the last upload again while its bytes hold
void D3D11Backend::BindBuffer(uint32_t stages, uint32_t slot, const void* data, uint32_t size) {
    Held& h = held_[slot][stages == 2 ? 1 : 0];
    bool same = h.epoch == consts_.epoch && h.bytes.size() == size && std::memcmp(h.bytes.data(), data, size) == 0;
    if (!same) {
        Alloc a = Upload(consts_, size, kCbAlign);
        if (a.cpu) std::memcpy(a.cpu, data, size);
        auto* p = static_cast<const uint8_t*>(data);
        h.bytes.assign(p, p + size);
        h.offset = a.offset;
        h.epoch = consts_.epoch;
    }
    uint32_t bytes = (size + kCbAlign - 1) / kCbAlign * kCbAlign;
    if (stages & 1) SetConstantBuffer(ShaderStage::Vertex, slot, h.offset, bytes);
    if (stages & 2) SetConstantBuffer(ShaderStage::Pixel, slot, h.offset, bytes);
}

// a stage's float constants: only the blocks its shader reads are compared and swapped into the ring; an upload is
// kept while it holds every block a draw reads. Constants from 0 to the last block read go up, the others unread
void D3D11Backend::BindFloats(ShaderStage stage, const uint8_t* be, const uint64_t (&read)[2]) {
    constexpr uint32_t kBlock = 32;  // two constants, a bit of read
    uint32_t side = stage == ShaderStage::Vertex ? 0 : 1;
    uint64_t(&held)[2] = const_held_[side];
    bool same = const_size_[side] && const_epoch_[side] == consts_.epoch && !(read[0] & ~held[0]) &&
                !(read[1] & ~held[1]);
    for (uint32_t w = 0; w < 2 && same; w++) {
        for (uint64_t m = read[w]; m && same; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
            same = std::memcmp(const_last_[side] + at, be + at, kBlock) == 0;
        }
    }
    if (!same) {
        uint32_t hi = 0;
        if (read[0] | read[1]) hi = read[1] ? 128 - std::countl_zero(read[1]) : 64 - std::countl_zero(read[0]);
        uint32_t end = std::max(hi * kBlock, kBlock);
        Alloc a = Upload(consts_, end, kCbAlign);
        for (uint32_t w = 0; w < 2 && a.cpu; w++) {
            for (uint64_t m = read[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    uint32_t v = Be32(be + at + i);
                    std::memcpy(a.cpu + at + i, &v, 4);
                }
                std::memcpy(const_last_[side] + at, be + at, kBlock);
            }
        }
        held[0] = read[0];
        held[1] = read[1];
        const_offset_[side] = a.offset;
        const_size_[side] = (end + kCbAlign - 1) / kCbAlign * kCbAlign;
        const_epoch_[side] = consts_.epoch;
    }
    SetConstantBuffer(stage, kCbFloats, const_offset_[side], const_size_[side]);
}

// float, bool and loop constants come big endian from the title's banks: swapped as they go up
void D3D11Backend::BindConstants(const State& s, const DrawConstants& c) {
    static const uint64_t kNone[2] = {};
    static const uint64_t kAll[2] = {~0ull, ~0ull};
    bool full = ext_ && ext_->NeedsConstants();
    BindFloats(ShaderStage::Vertex, s.consts, full ? kAll : s.vs->info.constants);
    BindFloats(ShaderStage::Pixel, s.consts + kConstBytes, full ? kAll : (s.ps ? s.ps->info.constants : kNone));
    static_assert(sizeof(FlowConstants) == sizeof(flow_bools_) + sizeof(flow_loops_));
    constexpr uint32_t kFlowBytes = (sizeof(FlowConstants) + kCbAlign - 1) / kCbAlign * kCbAlign;
    bool flow_same = flow_epoch_ == consts_.epoch &&
                     std::memcmp(flow_bools_, s.bools, sizeof(flow_bools_)) == 0 &&
                     std::memcmp(flow_loops_, s.loops, sizeof(flow_loops_)) == 0;
    if (!flow_same) {
        Alloc a = Upload(consts_, sizeof(FlowConstants), kCbAlign);
        if (a.cpu) {
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t v = Be32(s.bools + i * 4);
                std::memcpy(a.cpu + i * 4, &v, 4);
            }
            for (uint32_t i = 0; i < 32; i++) {
                uint32_t v = Be32(s.loops + i * 4);
                std::memcpy(a.cpu + (8 + i) * 4, &v, 4);
            }
            std::memcpy(flow_bools_, s.bools, sizeof(flow_bools_));
            std::memcpy(flow_loops_, s.loops, sizeof(flow_loops_));
            flow_offset_ = a.offset;
            flow_epoch_ = consts_.epoch;
        }
    }
    SetConstantBuffer(ShaderStage::Vertex, kCbFlow, flow_offset_, kFlowBytes);
    SetConstantBuffer(ShaderStage::Pixel, kCbFlow, flow_offset_, kFlowBytes);
    BindBuffer(3, kCbDraw, &c, sizeof(c));
}

// the draw state set since is set again by the next draw
void D3D11Backend::Unbind() { binds_ = {}; }

void D3D11Backend::TexFlags(const State& s, const ShaderInfo& info, ShaderStage, uint8_t flags[32]) {
    for (uint32_t i = 0; i < info.textures.size() && i < 32; i++) {
        uint32_t fetch[6];
        ReadFetch(s, info.textures[i].fetch, fetch);
        xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
        bool resolve = FindResolved(t, info.textures[i]) != nullptr;
        ext_->Sampled(t, resolve, 0, flags[i]);
    }
}

void D3D11Backend::Draw(const State& s, const DrawArgs& a) {
    if (!s.vs || !s.consts || !s.fetch || !a.count) return;
    // a cull of both faces draws nothing
    if (Bits(s.Reg(kPaSuScModeCntl), 0, 2) == 3) return;
    const bool perf = PerfActive();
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
    ID3D11VertexShader* vso = VertexShader(*vs);
    ID3D11PixelShader* pso = ps ? PixelShader(*ps) : nullptr;
    if (!vso || (ps && !pso)) return;
    static const ShaderInfo kNoPixelShader;
    const ShaderInfo& ps_info = ps ? ps->info : kNoPixelShader;

    StateKey k;
    Bound bound;
    if (!BindTargets(s, ps_info, k, bound)) return;
    // saving the last target drew passes over what this draw set
    if (cap_ && bound.rt && CapStep(bound.rt)) BindTargets(s, ps_info, k, bound);
    FillKeyStates(s, bound.scale, k);
    GpuPassMark(bound.rt ? (bound.ds ? GpuPass::Scene : GpuPass::Color) : GpuPass::Shadow,
                uint64_t(uintptr_t(bound.rt)) ^ uint64_t(uintptr_t(bound.ds)) * 31,
                uint32_t(std::ceil(bound.w * bound.scale)), uint32_t(std::ceil(bound.h * bound.scale)));
    if (!bound.ds) k.depth_control = 0;
    // the draw's uploads fit before either ring starts over
    Reserve(data_, kDrawData);
    Reserve(consts_, kDrawConsts);
    if (a.fences != draw_fences_) {
        draw_fences_ = a.fences;
        upload_epoch_++;
        g_perf.fences++;
    }
    D3D_PRIMITIVE_TOPOLOGY topo;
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
    {
        ScopedTimer tex_timer(g_perf.tex_ns, perf);
        BindTextures(s, vs->info, ShaderStage::Vertex, kVsTextures);
        BindTextures(s, ps_info, ShaderStage::Pixel, kPsTextures);
    }
    DrawConstants c{};
    FillDrawConstants(s, bound.w, bound.h, bound.scale, c);
    c.base_vertex = a.base_vertex;
    bool tested = Bits(s.Reg(kRbDepthControl), 0, 2) != 0;
    c.resolved_ps = draw_resolves_[1].slots;
    c.resolve_shift = draw_resolves_[1].shift;
    c.point_ps = tested ? 0 : draw_resolves_[1].point;
    if (ext_ && ext_->NeedsConstants()) ext_->Constants(nullptr, c.ext, nullptr, 0);
    {
        ScopedTimer const_timer(g_perf.const_ns, perf);
        BindConstants(s, c);
    }
    g_perf.draws++;

    float factor[4];
    for (uint32_t i = 0; i < 4; i++) factor[i] = s.RegF(kRbBlendRed + i);
    ID3D11BlendState* blend = BlendState(k);
    bool factor_changed = Latch(binds_.blend_factor, factor);
    if (Latch(binds_.blend, blend) || factor_changed) ctx_->OMSetBlendState(blend, factor, 0xFFFFFFFF);
    ID3D11DepthStencilState* depth = DepthState(k);
    uint32_t stencil_ref = Bits(s.Reg(kRbStencilRefMask), 0, 8);
    bool ref_changed = Latch(binds_.stencil_ref, stencil_ref);
    if (Latch(binds_.depth, depth) || ref_changed) ctx_->OMSetDepthStencilState(depth, stencil_ref);
    ID3D11RasterizerState* raster = RasterState(k);
    if (Latch(binds_.raster, raster)) ctx_->RSSetState(raster);
    D3D11_VIEWPORT vp{0, 0, std::ceil(bound.w * bound.scale), std::ceil(bound.h * bound.scale), 0, 1};
    RECT sc = HostRect(GuestScissor(s, bound.w, bound.h), bound.scale);
    if (Latch(binds_.viewport, vp)) ctx_->RSSetViewports(1, &vp);
    if (Latch(binds_.scissor, sc)) ctx_->RSSetScissorRects(1, &sc);
    if (Latch(binds_.vs, vso)) ctx_->VSSetShader(vso, nullptr, 0);
    if (Latch(binds_.ps, pso)) ctx_->PSSetShader(pso, nullptr, 0);
    if (Latch(binds_.topology, topo)) ctx_->IASetPrimitiveTopology(topo);
    Unmap();
    ctx_->DrawIndexed(count, 0, 0);
    binds_.valid = true;
    if (bound.ds && bound.ds->width >= guest_w_ && bound.ds->height > 0 && (s.Reg(kRbDepthControl) & 0x6) != 0) {
        last_scene_ds_ = bound.ds;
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
void D3D11Backend::Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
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
void D3D11Backend::Resolve(const State& s, const ResolveArgs& r) {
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
            EnsureResolved(ResolvedKey(r.dst_base, 0), resolve_fmt, w, h, src->scale, r.dst_faces, r.dst_cube);
        dst.copied = -1;
        dst.depth = src->depth;
        tex_cache_gen_++;
        if (dst.tex) {
            CopyResolve(*src, dst, r);
            if (src->depth && w >= guest_w_ && h >= guest_h_) last_resolved_depth_ = &dst;
        }
        auto read = cpu_reads_.find(r.dst_base);
        if (read != cpu_reads_.end()) ReadBackResolve(read->second, dst);
    } else if (src) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGR("D3D11: resolve to format %u left out", r.dst_format);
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
    return r.tex && r.format == format && r.width == w && r.height == h && r.faces == faces && r.cube == cube &&
           r.scale == scale;
}

// the host texture read in place of guest memory; an address taking turns between formats or sizes (a depth and a
// colour resolve to one address each frame) keeps its other textures instead of making them every time
Resolved& D3D11Backend::EnsureResolved(uint64_t key, DXGI_FORMAT format, uint32_t w, uint32_t h, float scale,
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
    if (dst.tex) {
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
    D3D11_TEXTURE2D_DESC d{};
    d.Width = std::max(uint32_t(std::ceil(w * scale)), 1u);
    d.Height = std::max(uint32_t(std::ceil(h * scale)), 1u);
    d.MipLevels = 1;
    d.ArraySize = faces;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    d.MiscFlags = cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &dst.tex))) return dst;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = format;
    if (cube) {
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = 1;
    } else {
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
    }
    dev_->CreateShaderResourceView(dst.tex.Get(), &sv, &dst.srv);
    if (faces > 1) {
        D3D11_SHADER_RESOURCE_VIEW_DESC av{};
        av.Format = format;
        av.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        av.Texture2DArray.MipLevels = 1;
        av.Texture2DArray.FirstArraySlice = 0;
        av.Texture2DArray.ArraySize = faces;
        dev_->CreateShaderResourceView(dst.tex.Get(), &av, &dst.array_srv);
    }
    dst.rtv.resize(faces);
    for (uint32_t f = 0; f < faces; f++) {
        D3D11_RENDER_TARGET_VIEW_DESC rv{};
        rv.Format = format;
        rv.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
        rv.Texture2DArray.FirstArraySlice = f;
        rv.Texture2DArray.ArraySize = 1;
        dev_->CreateRenderTargetView(dst.tex.Get(), &rv, &dst.rtv[f]);
    }
    return dst;
}

void D3D11Backend::DropSpare(std::unordered_multimap<uint64_t, Resolved>::iterator it) { spare_resolved_.erase(it); }

// guest memory at base is read again
void D3D11Backend::DropResolved(uint32_t base) {
    std::erase_if(resolved_, [&](auto& entry) {
        if (uint32_t(entry.first) != base) return false;
        if (last_resolved_depth_ == &entry.second) last_resolved_depth_ = nullptr;
        return true;
    });
    std::erase_if(spare_resolved_, [&](auto& entry) { return uint32_t(entry.first) == base; });
    tex_cache_gen_++;
    // a bound view may show the resolve
    Unbind();
}

// D3DX copies through guest memory: a resolve's copy is made here and kept like the resolve, any other copy leaves
// the destination to guest memory
void D3D11Backend::Copy(const CopyArgs& c) {
    xenos::TextureFetch src = xenos::DecodeTextureFetch(c.src);
    xenos::TextureFetch dst = xenos::DecodeTextureFetch(c.dst);
    if (!dst.base) {
        LatchCpuRead(c.src);
        return;
    }
    if (dst.mip_min || src.base == dst.base) return;
    auto from = resolved_.find(ResolvedKey(src.base, 0));
    const xenos::FormatInfo& fi = xenos::Info(dst.format);
    if (src.mip_min || from == resolved_.end() || !from->second.tex || fi.convert == xenos::Convert::Unsupported) {
        DropResolved(dst.base);
        return;
    }
    // a block compressed destination is held uncompressed
    DXGI_FORMAT host = fi.block > 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : fi.host;
    Rect sr = c.src_rect;
    if (sr.x2 <= sr.x1 || sr.y2 <= sr.y1) sr = {0, 0, int32_t(src.width), int32_t(src.height)};
    Rect dr = c.dst_rect;
    if (dr.x2 <= dr.x1 || dr.y2 <= dr.y1) dr = {0, 0, int32_t(dst.width), int32_t(dst.height)};
    Resolved& out = EnsureResolved(ResolvedKey(dst.base, 0), host, dst.width, dst.height, from->second.scale);
    out.copied = int32_t(dst.format);
    out.depth = false;
    tex_cache_gen_++;
    if (out.tex) CopyResolved(resolved_[ResolvedKey(src.base, 0)], out, sr, dr);
}

// from's rect over to's, filtered as D3DX's linear and box filters do
void D3D11Backend::CopyResolved(Resolved& from, Resolved& to, const Rect& src, const Rect& dst) {
    if (!EnsurePass(Pass::Blit)) return;
    float w = float(from.width);
    float h = float(from.height);
    PassConstants c;
    float uv[4] = {src.x1 / w, src.y1 / h, (src.x2 - src.x1) / w, (src.y2 - src.y1) / h};
    std::copy(std::begin(uv), std::end(uv), c.rect);
    c.opts[1] = 1;  // alpha kept
    c.opts[2] = 1;  // one tap
    c.opts[3] = 1;
    float ts = to.scale;
    float x1 = std::floor(dst.x1 * ts);
    float y1 = std::floor(dst.y1 * ts);
    float x2 = std::ceil(dst.x2 * ts);
    float y2 = std::ceil(dst.y2 * ts);
    D3D11_VIEWPORT vp{x1, y1, x2 - x1, y2 - y1, 0, 1};
    RECT sc{0, 0, LONG(std::ceil(to.width * ts)), LONG(std::ceil(to.height * ts))};
    RunPass(Pass::Blit, to.rtv[0].Get(), from.srv.Get(), c, vp, sc);
}

// a lock: resolves to the texture are read back from now on, when the host holds its texels as the guest's bytes
void D3D11Backend::LatchCpuRead(const uint32_t fetch[6]) {
    xenos::TextureFetch t = xenos::DecodeTextureFetch(fetch);
    const xenos::FormatInfo& fi = xenos::Info(t.format);
    bool same_bytes = fi.block == 1 && fi.convert == xenos::Convert::None && fi.host_bytes == fi.bytes;
    if (!t.base || t.mip_min || t.dimension != xenos::Dimension::D2 || !same_bytes) return;
    std::memcpy(cpu_reads_[t.base].fetch, fetch, sizeof(CpuRead::fetch));
}

// a resolve the CPU reads: its host texels into the next staging copy, unless the GPU is a whole ring behind
void D3D11Backend::ReadBackResolve(CpuRead& read, Resolved& from) {
    uint32_t slot = read.next;
    xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
    // another texture took the address
    if (read.pending[slot] || !from.tex || from.faces != 1 || xenos::Info(t.format).host != from.format) return;
    D3D11_TEXTURE2D_DESC d{};
    from.tex->GetDesc(&d);
    ComPtr<ID3D11Texture2D>& staging = read.staging[slot];
    D3D11_TEXTURE2D_DESC have{};
    if (staging) staging->GetDesc(&have);
    if (!staging || have.Width != d.Width || have.Height != d.Height || have.Format != d.Format) {
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        d.MiscFlags = 0;
        staging.Reset();
        if (FAILED(dev_->CreateTexture2D(&d, nullptr, &staging))) return;
    }
    ctx_->CopyResource(staging.Get(), from.tex.Get());
    read.pending[slot] = true;
    read.scale[slot] = from.scale;
    read.next = (slot + 1) % kReadSlots;
}

// copies the GPU finished, oldest first per texture
void D3D11Backend::LandCpuReads() {
    for (auto& [base, read] : cpu_reads_) {
        xenos::TextureFetch t = xenos::DecodeTextureFetch(read.fetch);
        for (uint32_t i = 0; i < kReadSlots; i++) {
            uint32_t slot = (read.next + i) % kReadSlots;
            if (!read.pending[slot]) continue;
            D3D11_MAPPED_SUBRESOURCE m{};
            HRESULT hr = ctx_->Map(read.staging[slot].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
            if (hr == DXGI_ERROR_WAS_STILL_DRAWING) break;
            read.pending[slot] = false;
            if (FAILED(hr)) continue;
            WriteTexels(static_cast<const uint8_t*>(m.pData), m.RowPitch, read.scale[slot], t);
            ctx_->Unmap(read.staging[slot].Get(), 0);
        }
    }
}

bool D3D11Backend::CanMsResolve(DXGI_FORMAT fmt) {
    auto [it, added] = resolve_support_.try_emplace(uint32_t(fmt), false);
    if (added) {
        UINT sup = 0;
        it->second = SUCCEEDED(dev_->CheckFormatSupport(fmt, &sup)) &&
                     (sup & D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE) != 0;
    }
    return it->second;
}

void D3D11Backend::CopyResolve(Target& src, Resolved& dst, const ResolveArgs& r) {
    if (!src.depth && r.exp_bias == 0 && !r.swap && r.dst_x == 0 && r.dst_y == 0 && r.rect.x1 == 0 && r.rect.y1 == 0 &&
        r.rect.x2 == int32_t(src.width) && r.rect.y2 == int32_t(src.height) && dst.width == src.width &&
        dst.height == src.height && src.scale == dst.scale) {
        DXGI_FORMAT src_read_fmt =
            (src.fmt != ColorFormat(src.surface.format)) ? src.fmt : ColorReadFormat(src.surface.format);
        if (src_read_fmt == dst.format) {
            uint32_t face = std::min(r.dst_face, dst.faces - 1);
            if (src.samples > 1) {
                if (CanMsResolve(dst.format)) {
                    ctx_->ResolveSubresource(dst.tex.Get(), face, src.tex.Get(), 0, dst.format);
                    return;
                }
            } else {
                ctx_->CopySubresourceRegion(dst.tex.Get(), face, 0, 0, 0, src.tex.Get(), 0, nullptr);
                return;
            }
        }
    }
    bool ms = src.samples > 1;
    Pass pass = ms ? Pass::ResolveMs : Pass::Resolve;
    if (!EnsurePass(pass)) return;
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
    D3D11_VIEWPORT vp{float(to.left), float(to.top), float(to.right - to.left), float(to.bottom - to.top), 0, 1};
    RECT sc{0, 0, LONG(std::ceil(dst.width * ds)), LONG(std::ceil(dst.height * ds))};
    RunPass(pass, dst.rtv[std::min(r.dst_face, dst.faces - 1)].Get(), src.srv.Get(), c, vp, sc);
}

// Present

bool D3D11Backend::EnsureUiTarget() {
    if (ui_rt_ && ui_rt_w_ == swap_w_ && ui_rt_h_ == swap_h_) return true;
    ui_rt_.Reset();
    ui_rt_rtv_.Reset();
    ui_rt_srv_.Reset();
    D3D11_TEXTURE2D_DESC d{};
    d.Width = std::max(swap_w_, 1u);
    d.Height = std::max(swap_h_, 1u);
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = kSwapFormat;
    d.SampleDesc.Count = 1;
    d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &ui_rt_))) return false;
    if (FAILED(dev_->CreateRenderTargetView(ui_rt_.Get(), nullptr, &ui_rt_rtv_))) return false;
    if (FAILED(dev_->CreateShaderResourceView(ui_rt_.Get(), nullptr, &ui_rt_srv_))) return false;
    ui_rt_w_ = swap_w_;
    ui_rt_h_ = swap_h_;
    return true;
}

bool D3D11Backend::EnsureHdrPass() {
    if (hdr_vs_ && hdr_ps_) return true;
    std::vector<uint8_t> code;
    if (!hdr_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kHdrPresentHlsl, L"vs_5_0", code, ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreateVertexShader(code.data(), code.size(), nullptr, &hdr_vs_))) return false;
    }
    if (!hdr_ps_) {
        if (!CompileHlsl(std::string("#define hdr_present main\n") + kHdrPresentHlsl, L"ps_5_0", code,
                         ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &hdr_ps_))) return false;
    }
    return true;
}

bool D3D11Backend::EnsureFsrTargets(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool need_second) {
    if (fsr_rt_w_ != w || fsr_rt_h_ != h || fsr_rt_fmt_ != fmt) {
        for (int i = 0; i < 2; i++) {
            fsr_rt_[i].Reset();
            fsr_rt_rtv_[i].Reset();
            fsr_rt_srv_[i].Reset();
        }
        fsr_rt_w_ = w;
        fsr_rt_h_ = h;
        fsr_rt_fmt_ = fmt;
    }
    for (int i = 0; i < (need_second ? 2 : 1); i++) {
        if (fsr_rt_[i]) continue;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w;
        d.Height = h;
        d.MipLevels = 1;
        d.ArraySize = 1;
        d.Format = fmt;
        d.SampleDesc.Count = 1;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev_->CreateTexture2D(&d, nullptr, &fsr_rt_[i]))) return false;
        if (FAILED(dev_->CreateRenderTargetView(fsr_rt_[i].Get(), nullptr, &fsr_rt_rtv_[i]))) return false;
        if (FAILED(dev_->CreateShaderResourceView(fsr_rt_[i].Get(), nullptr, &fsr_rt_srv_[i]))) return false;
    }
    return true;
}

bool D3D11Backend::EnsureFsrPass() {
    if (fsr_vs_ && fsr_easu_ps_ && fsr_rcas_ps_) return true;
    std::vector<uint8_t> code;
    if (!fsr_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kFsr1Hlsl, L"vs_5_0", code, ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreateVertexShader(code.data(), code.size(), nullptr, &fsr_vs_))) return false;
    }
    if (!fsr_easu_ps_) {
        if (!CompileHlsl(std::string("#define fsr_easu main\n") + kFsr1Hlsl, L"ps_5_0", code, ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &fsr_easu_ps_))) return false;
    }
    if (!fsr_rcas_ps_) {
        if (!CompileHlsl(std::string("#define fsr_rcas main\n") + kFsr1Hlsl, L"ps_5_0", code, ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &fsr_rcas_ps_))) return false;
    }
    return true;
}

bool D3D11Backend::RunFsr1(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h, uint32_t out_w,
                           uint32_t out_h, bool hdr, uint32_t rcas_vp_x, uint32_t rcas_vp_y,
                           ID3D11RenderTargetView* rcas_rtv, uint32_t rcas_sc_w, uint32_t rcas_sc_h) {
    DXGI_FORMAT inter_fmt = hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    if (!EnsureFsrPass() || !EnsureFsrTargets(out_w, out_h, inter_fmt, hdr)) return false;

    uint32_t tex_w = w, tex_h = h;
    ComPtr<ID3D11Resource> res;
    src->GetResource(&res);
    ComPtr<ID3D11Texture2D> tex2d;
    if (res && SUCCEEDED(res.As(&tex2d))) {
        D3D11_TEXTURE2D_DESC td{};
        tex2d->GetDesc(&td);
        if (td.Width > 0) tex_w = td.Width;
        if (td.Height > 0) tex_h = td.Height;
    }

    auto draw_quad = [&](ID3D11PixelShader* ps, ID3D11RenderTargetView* rtv, ID3D11ShaderResourceView* in_srv,
                         const FsrPassConstants& con, const D3D11_VIEWPORT& vp, const RECT& sc) {
        Reserve(consts_, kDrawConsts);
        Alloc a = Upload(consts_, sizeof(con), kCbAlign);
        if (a.cpu) std::memcpy(a.cpu, &con, sizeof(con));
        Unmap();
        UINT first = a.offset / 16;
        UINT count = kCbAlign / 16;
        ctx_->OMSetRenderTargets(1, &rtv, nullptr);
        ctx_->PSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
        ctx_->VSSetShader(fsr_vs_.Get(), nullptr, 0);
        ctx_->PSSetShader(ps, nullptr, 0);
        ctx_->PSSetShaderResources(0, 1, &in_srv);
        ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
        ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
        ctx_->OMSetDepthStencilState(pass_depth_[0].Get(), 0);
        ctx_->RSSetState(pass_raster_.Get());
        ctx_->RSSetViewports(1, &vp);
        ctx_->RSSetScissorRects(1, &sc);
        ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        ctx_->Draw(4, 0);
        ID3D11ShaderResourceView* none = nullptr;
        ctx_->PSSetShaderResources(0, 1, &none);
    };

    FsrPassConstants con;
    FsrEasuCon(con, float(w), float(h), float(tex_w), float(tex_h), float(out_w), float(out_h), swizzle);
    D3D11_VIEWPORT evp{0, 0, float(out_w), float(out_h), 0, 1};
    RECT esc{0, 0, LONG(out_w), LONG(out_h)};
    draw_quad(fsr_easu_ps_.Get(), fsr_rt_rtv_[0].Get(), src, con, evp, esc);

    uint32_t sp = std::min(app::Get().fsr_sharpness, 120u);
    float stops = (sp <= 100u) ? float(100u - sp) * 0.02f : -float(sp - 100u) * 0.01f;
    FsrRcasCon(con, stops, hdr ? 8.0f : 1.0f);
    con.con1[0] = rcas_vp_x;
    con.con1[1] = rcas_vp_y;
    con.con1[2] = out_w - 1;
    con.con1[3] = out_h - 1;
    D3D11_VIEWPORT rvp{float(rcas_vp_x), float(rcas_vp_y), float(out_w), float(out_h), 0, 1};
    RECT rsc{0, 0, LONG(rcas_sc_w), LONG(rcas_sc_h)};
    draw_quad(fsr_rcas_ps_.Get(), rcas_rtv, fsr_rt_srv_[0].Get(), con, rvp, rsc);
    Unbind();
    return true;
}

bool D3D11Backend::EnsurePostPass(bool msaa_ds) {
    const int slot = msaa_ds ? 1 : 0;
    if (post_vs_ && post_ps_[slot]) return true;
    std::vector<uint8_t> code;
    if (!post_vs_) {
        if (!CompileHlsl(std::string("#define vs main\n") + kPostProcessHlsl, L"vs_5_0", code, ShaderTarget::Dxbc)) {
            return false;
        }
        if (FAILED(dev_->CreateVertexShader(code.data(), code.size(), nullptr, &post_vs_))) return false;
    }
    if (!post_ps_[slot]) {
        std::string src = std::string("#define post_process main\n") +
                          (msaa_ds ? "#define MSAA_DEPTH 1\n" : "") + kPostProcessHlsl;
        if (!CompileHlsl(src, L"ps_5_0", code, ShaderTarget::Dxbc)) return false;
        if (FAILED(dev_->CreatePixelShader(code.data(), code.size(), nullptr, &post_ps_[slot]))) return false;
    }
    return true;
}

void D3D11Backend::RunPreHudPostProcess(Target* rt) {
    if (!rt || !rt->tex || !rt->rtv || rt->samples != 1 || rt->w == 0 || rt->h == 0) return;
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

    Resolved* rd = want_dof ? last_resolved_depth_ : nullptr;
    Target* ds = (want_dof && !rd) ? last_scene_ds_ : nullptr;
    const bool use_resolved = rd && rd->srv;
    const bool use_ds = !use_resolved && ds && ds->srv && ds->w > 0 && ds->h > 0;
    const bool has_depth = use_resolved || use_ds;
    const bool msaa_ds = use_ds && ds->samples > 1;
    const bool reversed_z = !use_resolved;
    uint32_t depth_w = use_resolved ? uint32_t(std::ceil(rd->width * rd->scale)) : (use_ds ? ds->w : rt->w);
    uint32_t depth_h = use_resolved ? uint32_t(std::ceil(rd->height * rd->scale)) : (use_ds ? ds->h : rt->h);
    static bool logged_once = false;
    if (want_dof && !logged_once) {
        logged_once = true;
        LOGR("D3D11: pre-HUD post-process active (rt=%ux%u, has_depth=%d, resolved=%d, depth=%ux%u %ux, mb=%d, dof=%d)",
             rt->w, rt->h, has_depth ? 1 : 0, use_resolved ? 1 : 0, depth_w, depth_h, use_ds ? ds->samples : 1,
             s.motion_blur ? 1 : 0, want_dof ? 1 : 0);
    }
    if (!EnsurePostPass(msaa_ds)) return;

    if (!post_rt_ || post_rt_w_ != rt->w || post_rt_h_ != rt->h || post_rt_fmt_ != rt->fmt) {
        post_rt_.Reset();
        post_rt_srv_.Reset();
        D3D11_TEXTURE2D_DESC d{};
        d.Width = rt->w;
        d.Height = rt->h;
        d.MipLevels = 1;
        d.ArraySize = 1;
        d.Format = rt->fmt;
        d.SampleDesc.Count = 1;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev_->CreateTexture2D(&d, nullptr, &post_rt_))) {
            post_rt_w_ = post_rt_h_ = 0;
            return;
        }
        if (FAILED(dev_->CreateShaderResourceView(post_rt_.Get(), nullptr, &post_rt_srv_))) {
            post_rt_.Reset();
            post_rt_w_ = post_rt_h_ = 0;
            return;
        }
        post_rt_w_ = rt->w;
        post_rt_h_ = rt->h;
        post_rt_fmt_ = rt->fmt;
    }

    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    ctx_->CopyResource(post_rt_.Get(), rt->tex.Get());

    PostProcessConstants ppc;
    FillPostProcessConstants(ppc, rt->w, rt->h, depth_w, depth_h, has_depth, reversed_z, cam_vel_x_, cam_vel_y_,
                             s.motion_blur_strength, s.motion_blur, s.dof_strength, want_dof);
    Reserve(consts_, kDrawConsts);
    Alloc a = Upload(consts_, sizeof(ppc), kCbAlign);
    if (a.cpu) std::memcpy(a.cpu, &ppc, sizeof(ppc));
    Unmap();
    UINT first = a.offset / 16;
    UINT count = kCbAlign / 16;
    ID3D11RenderTargetView* rtv = rt->rtv.Get();
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    ctx_->PSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->VSSetShader(post_vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(post_ps_[msaa_ds ? 1 : 0].Get(), nullptr, 0);
    ID3D11ShaderResourceView* depth_srv = use_resolved ? rd->srv.Get() : (use_ds ? ds->srv.Get() : nullptr);
    ID3D11ShaderResourceView* srvs[2] = {post_rt_srv_.Get(), depth_srv};
    ctx_->PSSetShaderResources(0, 2, srvs);
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(pass_depth_[0].Get(), 0);
    ctx_->RSSetState(pass_raster_.Get());
    D3D11_VIEWPORT vp{0, 0, float(rt->w), float(rt->h), 0, 1};
    RECT sc{0, 0, LONG(rt->w), LONG(rt->h)};
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &sc);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ctx_->Draw(4, 0);
    ID3D11ShaderResourceView* none[2] = {};
    ctx_->PSSetShaderResources(0, 2, none);
    Unbind();
}

void D3D11Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    const ULONGLONG now = GetTickCount64();
    bool setting_changed = app::Get().hdr != hdr_setting_;
    if (setting_changed || now >= hdr_check_ms_) {
        hdr_check_ms_ = now + 1000;
        hdr_setting_ = app::Get().hdr;
        QueryDisplayHdr(hwnd, hdr_display_, hdr_display_max_nits_);
    }
    bool want_hdr = hdr_setting_ && hdr_display_;
    DXGI_FORMAT want_fmt = want_hdr ? DXGI_FORMAT_R10G10B10A2_UNORM : kSwapFormat;
    if (w == swap_w_ && h == swap_h_ && want_fmt == swap_fmt_) {
        if (hdr_active_) UpdateHdrMetadata(false);
        return;
    }
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    bb_rtv_.Reset();
    ui_rt_.Reset();
    ui_rt_rtv_.Reset();
    ui_rt_srv_.Reset();
    for (int i = 0; i < 2; i++) {
        fsr_rt_[i].Reset();
        fsr_rt_rtv_[i].Reset();
        fsr_rt_srv_[i].Reset();
    }
    fsr_rt_w_ = fsr_rt_h_ = 0;
    fsr_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    post_rt_.Reset();
    post_rt_srv_.Reset();
    post_rt_w_ = post_rt_h_ = 0;
    post_rt_fmt_ = DXGI_FORMAT_UNKNOWN;
    ctx_->Flush();
    if (FAILED(swap_->ResizeBuffers(kFrames, w, h, want_fmt, tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0))) {
        want_hdr = false;
        want_fmt = kSwapFormat;
        swap_->ResizeBuffers(kFrames, w, h, want_fmt, tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
    }
    swap_fmt_ = want_fmt;
    ApplySwapColorSpace(want_hdr);
    ComPtr<ID3D11Texture2D> bb;
    swap_->GetBuffer(0, IID_PPV_ARGS(&bb));
    dev_->CreateRenderTargetView(bb.Get(), nullptr, &bb_rtv_);
    swap_w_ = w;
    swap_h_ = h;
    Unbind();
}

// the frame over the window at the console's aspect, bars around it
void D3D11Backend::BlitToSwap(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h) {
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        uint32_t vx = uint32_t(std::max(0L, std::lround((swap_w_ - float(out_w)) * 0.5f)));
        uint32_t vy = uint32_t(std::max(0L, std::lround((swap_h_ - float(out_h)) * 0.5f)));
        if (RunFsr1(src, swizzle, w, h, out_w, out_h, false, vx, vy, bb_rtv_.Get(), swap_w_, swap_h_)) return;
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = 1;
    c.swizzle[0] = swizzle;
    D3D11_VIEWPORT vp{(swap_w_ - vw) / 2, (swap_h_ - vh) / 2, vw, vh, 0, 1};
    RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    RunPass(Pass::ResolveFilter, bb_rtv_.Get(), src, c, vp, sc);
}

void D3D11Backend::BlitToSwapHdr(ID3D11ShaderResourceView* src, uint32_t swizzle, uint32_t w, uint32_t h, bool has_ui) {
    if (!EnsureHdrPass()) return;
    float aspect = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    float vw = std::min(float(swap_w_), swap_h_ * aspect);
    float vh = vw / aspect;
    uint32_t out_w = std::max(1u, uint32_t(std::lround(vw)));
    uint32_t out_h = std::max(1u, uint32_t(std::lround(vh)));
    if (app::Get().fsr && src && w > 0 && h > 0 && w <= out_w && h <= out_h) {
        if (RunFsr1(src, swizzle, w, h, out_w, out_h, true, 0, 0, fsr_rt_rtv_[1].Get(), out_w, out_h)) {
            src = fsr_rt_srv_[1].Get();
            swizzle = kIdentitySwizzle;
            w = out_w;
            h = out_h;
        }
    }
    float vx = (swap_w_ - vw) / 2.0f;
    float vy = (swap_h_ - vh) / 2.0f;
    float uv_sx = 1.0f;
    float uv_sy = 1.0f;
    if (src) {
        ComPtr<ID3D11Resource> res;
        src->GetResource(&res);
        ComPtr<ID3D11Texture2D> tex2d;
        if (res && SUCCEEDED(res.As(&tex2d))) {
            D3D11_TEXTURE2D_DESC td{};
            tex2d->GetDesc(&td);
            if (td.Width > 0) uv_sx = float(w) / float(td.Width);
            if (td.Height > 0) uv_sy = float(h) / float(td.Height);
        }
    }
    const app::Settings& s = app::Get();
    float paper = float(std::clamp(s.hdr_paper_white, 80u, 500u));
    float peak = std::max(float(std::clamp(s.hdr_peak_nits, 300u, 4000u)), paper);
    struct HdrConstants {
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
    Reserve(consts_, kDrawConsts);
    Alloc a = Upload(consts_, sizeof(cb), kCbAlign);
    if (a.cpu) std::memcpy(a.cpu, &cb, sizeof(cb));
    Unmap();
    UINT first = a.offset / 16;
    UINT count = kCbAlign / 16;
    ID3D11RenderTargetView* rtv = bb_rtv_.Get();
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    ctx_->PSSetConstantBuffers1(0, 1, consts_.buffer.GetAddressOf(), &first, &count);
    ctx_->VSSetShader(hdr_vs_.Get(), nullptr, 0);
    ctx_->PSSetShader(hdr_ps_.Get(), nullptr, 0);
    ID3D11ShaderResourceView* srvs[2] = {src, has_ui ? ui_rt_srv_.Get() : nullptr};
    ctx_->PSSetShaderResources(0, 2, srvs);
    ctx_->PSSetSamplers(0, 1, linear_.GetAddressOf());
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(pass_depth_[0].Get(), 0);
    ctx_->RSSetState(pass_raster_.Get());
    D3D11_VIEWPORT vp{0, 0, float(swap_w_), float(swap_h_), 0, 1};
    RECT sc{0, 0, LONG(swap_w_), LONG(swap_h_)};
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &sc);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->Draw(3, 0);
    ID3D11ShaderResourceView* none[2] = {};
    ctx_->PSSetShaderResources(0, 2, none);
    Unbind();
}

void D3D11Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ctx_->OMSetRenderTargets(1, bb_rtv_.GetAddressOf(), nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    Unbind();
}

// the frame and the UI into the back buffer, then shown
void D3D11Backend::ShowFrame(const xenos::TextureFetch& t) {
    GpuPassMark(GpuPass::Present, 0, 0, 0);
    float black[4] = {0, 0, 0, 1};
    if (hdr_active_) {
        bool has_ui = false;
        {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplDX11_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();
            if (app::kGame.ui) app::kGame.ui(fps_);
            ImGui::Render();
            ImDrawData* dd = ImGui::GetDrawData();
            if (dd && dd->TotalVtxCount > 0 && EnsureUiTarget()) {
                float clear[4] = {0, 0, 0, 0};
                ctx_->ClearRenderTargetView(ui_rt_rtv_.Get(), clear);
                ctx_->OMSetRenderTargets(1, ui_rt_rtv_.GetAddressOf(), nullptr);
                D3D11_VIEWPORT uvp{0, 0, float(swap_w_), float(swap_h_), 0, 1};
                RECT usc{0, 0, LONG(swap_w_), LONG(swap_h_)};
                ctx_->RSSetViewports(1, &uvp);
                ctx_->RSSetScissorRects(1, &usc);
                ImGui_ImplDX11_RenderDrawData(dd);
                ctx_->OMSetRenderTargets(0, nullptr, nullptr);
                has_ui = true;
            }
        }
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end() && resolved->second.srv) {
            Resolved& r = resolved->second;
            uint32_t w = uint32_t(std::ceil(r.width * r.scale));
            uint32_t h = uint32_t(std::ceil(r.height * r.scale));
            BlitToSwapHdr(r.srv.Get(), Swizzle(t), w, h, has_ui);
        } else if (Texture* tex = EnsureTexture(t)) {
            if (!tex->views[0]) {
                D3D11_SHADER_RESOURCE_VIEW_DESC v{};
                v.Format = tex->format;
                v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
                v.Texture2D.MipLevels = tex->levels;
                dev_->CreateShaderResourceView(tex->res.Get(), &v, &tex->views[0]);
            }
            BlitToSwapHdr(tex->views[0].Get(), Swizzle(t), t.width, t.height, has_ui);
        } else if (has_ui) {
            BlitToSwapHdr(nullptr, kIdentitySwizzle, 1, 1, true);
        } else {
            ctx_->ClearRenderTargetView(bb_rtv_.Get(), black);
        }
        if (ext_) ext_->Presenting(ext_ctx_);
    } else {
        ctx_->ClearRenderTargetView(bb_rtv_.Get(), black);
        auto resolved = resolved_.find(ResolvedKey(t.base, 0));
        if (resolved != resolved_.end() && resolved->second.srv) {
            Resolved& r = resolved->second;
            uint32_t w = uint32_t(std::ceil(r.width * r.scale));
            uint32_t h = uint32_t(std::ceil(r.height * r.scale));
            BlitToSwap(r.srv.Get(), Swizzle(t), w, h);
        } else if (Texture* tex = EnsureTexture(t)) {
            if (!tex->views[0]) {
                D3D11_SHADER_RESOURCE_VIEW_DESC v{};
                v.Format = tex->format;
                v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
                v.Texture2D.MipLevels = tex->levels;
                dev_->CreateShaderResourceView(tex->res.Get(), &v, &tex->views[0]);
            }
            BlitToSwap(tex->views[0].Get(), Swizzle(t), t.width, t.height);
        }
        if (ext_) ext_->Presenting(ext_ctx_);
        RenderUi();
    }
    bool vsync = app::Get().vsync;
    HRESULT hr;
    {
        ScopedTimer flip_timer(g_perf.flip_ns);
        hr = swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    }
    if (FAILED(hr) && !std::exchange(present_failed_, true)) {
        uint32_t why = uint32_t(dev_->GetDeviceRemovedReason());
        LOGE("D3D11: present failed %08X, device removed for %08X", uint32_t(hr), why);
    }
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) lost_ = true;
    // a flip model swap chain unbinds its back buffer at present
    Unbind();
}

void D3D11Backend::Present(const uint32_t front[6]) {
    static bool was_perf = false;
    const bool perf = PerfActive();
    xenos::TextureFetch t = xenos::DecodeTextureFetch(front);
    if (cap_) {
        FinishCapture(t);
    } else if (g_capture.exchange(false)) {
        StartCapture();
    }
    ResizeSwap();
    Unmap();
    {
        ScopedTimer pres_timer(g_perf.present_ns, perf);
        ShowFrame(t);
    }
    GpuPassEnd();
    uint32_t f = uint32_t(frame_ % kFrames);
    if (fence_ && fence_event_) {
        ctx4_->Signal(fence_.Get(), ++fence_value_);
        frame_fence_[f] = fence_value_;
        latency::Submitted(latency_fence_, fence_value_);
    } else {
        ctx_->End(frame_done_[f].Get());
        frame_issued_[f] = true;
        if (fence_) {
            ctx4_->Signal(fence_.Get(), ++fence_value_);
            latency::Submitted(latency_fence_, fence_value_);
        }
    }
    presents_++;
    frame_++;
    {
        ScopedTimer gpu_timer(g_perf.gpu_wait_ns, perf);
        WaitFrame(uint32_t(frame_ % kFrames));
    }
    GpuFrameBegin();
    {
        ScopedTimer post_timer(g_perf.post_present_ns, perf);
        HashAhead();
        frame_textures_.clear();
        tex_cache_gen_++;
        LandCpuReads();
        if (texturedumper::Update()) ReleasePackTextures();
        latency::Executed();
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
    ApplySettings();
}

// a render scale or MSAA setting changed: every target made again
void D3D11Backend::ApplySettings() {
    float scale = std::min(app::RenderScale(guest_h_), float(max_size_) / float(std::max(guest_w_, guest_h_)));
    bool drop = false;
    if (scale != scale_) {
        drop = true;
        scale_ = scale;
        LOGR("D3D11: render scale %.3f", scale_);
    }
    if (app::Get().msaa != msaa_set_) {
        drop = true;
        msaa_set_ = app::Get().msaa;
        msaa_ = Samples(msaa_set_);
    }
    if (ext_ && ext_->Settings()) drop = true;
    if (drop) {
        DropTargets();
        if (ext_) ext_->Reset(ext_ctx_);
    }
}

// Capture

void D3D11Backend::StartCapture() {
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
void D3D11Backend::FinishCapture(const xenos::TextureFetch& front) {
    CapStep(nullptr);
    auto resolved = resolved_.find(ResolvedKey(front.base, 0));
    if (resolved != resolved_.end() && resolved->second.srv) {
        Resolved& r = resolved->second;
        uint32_t w = uint32_t(std::ceil(r.width * r.scale));
        uint32_t h = uint32_t(std::ceil(r.height * r.scale));
        CapSave(r.srv.Get(), 1, false, w, h, "present");
    }
    std::fclose(cap_);
    cap_ = nullptr;
    LOGR("capture: %u steps saved", cap_i_);
}

// the frame moves to another colour target: save the one it leaves
bool D3D11Backend::CapStep(Target* rt) {
    if (rt == cap_rt_) return false;
    Target* last = std::exchange(cap_rt_, rt);
    if (last) {
        char name[48];
        std::snprintf(name, sizeof(name), "%04u_%u_%ux%u", cap_i_, last->surface.base, last->width, last->height);
        CapSave(*last, name);
    }
    return last != nullptr;
}

void D3D11Backend::CapSave(Target& t, const std::string& name) {
    CapSave(t.srv.Get(), t.samples, t.depth, t.w, t.h, name);
}

// drawn into an 8 bit copy, read back and written as a BMP; waits for the GPU
void D3D11Backend::CapSave(ID3D11ShaderResourceView* srv, uint32_t samples, bool depth, uint32_t w, uint32_t h,
                           const std::string& name) {
    Pass pass = samples > 1 ? Pass::ResolveMs : Pass::Resolve;
    if (!srv || !w || !h || !EnsurePass(pass)) return;
    D3D11_TEXTURE2D_DESC d{w, h, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT,
                           D3D11_BIND_RENDER_TARGET, 0, 0};
    ComPtr<ID3D11Texture2D> copy;
    ComPtr<ID3D11RenderTargetView> rtv;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &copy)) ||
        FAILED(dev_->CreateRenderTargetView(copy.Get(), nullptr, &rtv))) {
        return;
    }
    PassConstants c;
    c.rect[2] = float(w);
    c.rect[3] = float(h);
    c.opts[0] = float(samples);
    c.opts[1] = depth ? 1.0f : 0.0f;
    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    RECT sc{0, 0, LONG(w), LONG(h)};
    RunPass(pass, rtv.Get(), srv, c, vp, sc);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(dev_->CreateTexture2D(&d, nullptr, &staging))) return;
    ctx_->CopyResource(staging.Get(), copy.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return;
    std::vector<uint8_t> px(size_t(w) * h * 4);
    auto* p = static_cast<const uint8_t*>(m.pData);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&px[size_t(y) * w * 4], p + size_t(y) * m.RowPitch, w * 4);
    ctx_->Unmap(staging.Get(), 0);
    WriteBmp(cap_dir_ / (name + ".bmp"), w, h, px);
}

// a shader's HLSL as the draw used it, once per capture in the shaders folder, named by its variant in draws.txt
void D3D11Backend::CapShader(const Shader* sh, const ShaderOptions& opt, const Variant* v) {
    if (!cap_shaders_.insert(v).second) return;
    ShaderInfo info;
    std::string hlsl = TranslateShader(sh->stage, sh->code.data(), sh->code.size(), opt, info, ShaderTarget::Dxbc);
    std::filesystem::path dir = cap_dir_ / "shaders";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[32];
    std::snprintf(name, sizeof(name), "%p.hlsl", static_cast<const void*>(v));
    std::ofstream(dir / name, std::ios::binary) << hlsl;
}

// Queries

void D3D11Backend::BeginQuery(uint32_t q) {
    g_perf.queries++;
    q %= kQuerySlots;
    if (!queries_[q]) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_OCCLUSION, 0};
        if (FAILED(dev_->CreateQuery(&qd, &queries_[q]))) return;
    }
    open_[q] = 1;
    ctx_->Begin(queries_[q].Get());
}

void D3D11Backend::EndQuery(uint32_t q) {
    q %= kQuerySlots;
    if (!open_[q]) return;
    open_[q] = 0;
    ctx_->End(queries_[q].Get());
}

bool D3D11Backend::QueryResult(uint32_t q, uint32_t& samples) {
    q %= kQuerySlots;
    if (open_[q] || !queries_[q]) return false;
    UINT64 count = 0;
    if (ctx_->GetData(queries_[q].Get(), &count, sizeof(count), 0) != S_OK) return false;
    samples = uint32_t(std::min<UINT64>(count, UINT32_MAX));
    return true;
}

}  // namespace

std::unique_ptr<Backend> CreateD3D11Backend() { return std::make_unique<D3D11Backend>(); }

}  // namespace gpu
