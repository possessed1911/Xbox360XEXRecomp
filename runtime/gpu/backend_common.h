#pragma once
// What every renderer shares: register decoding, guest texture spans, index copies and the draw's constants, none of
// it tied to a graphics API
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3dcommon.h>
#include <dxgiformat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/xenos_format.h"
#include "kernel/memory.h"

namespace gpu {

inline uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
inline int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) {
    return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n);
}

inline uint32_t Be32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

// GPU addresses are physical, read through the 4 KB page window
inline const uint8_t* Guest(uint32_t address) { return mem::Base() + mem::VirtualFromPhysical(address); }

// render target formats (RB_COLOR_INFO), held in the closest host format with at least their range
inline DXGI_FORMAT ColorFormat(uint32_t f) {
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

inline DXGI_FORMAT ColorResourceFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_TYPELESS : ColorFormat(f); }

inline DXGI_FORMAT ColorReadFormat(uint32_t f) { return f <= 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : ColorFormat(f); }

inline bool WideColor(uint32_t f) { return f == 5 || f == 7 || f == 15; }

inline uint64_t ResolvedKey(uint32_t base, uint64_t key) { return uint64_t(base) | key << 32; }

// RB_SURFACE_INFO: pitch in pixels, samples 1, 2 or 4
inline uint32_t SurfacePitch(const State& s) { return Bits(s.Reg(kRbSurfaceInfo), 0, 14); }

inline uint32_t SurfaceSamples(const State& s) {
    return 1u << std::min<uint32_t>(Bits(s.Reg(kRbSurfaceInfo), 16, 2), 2);
}

inline uint32_t TargetWidth(const State& s) { return std::max(SurfacePitch(s), s.tiled_width); }

inline uint32_t ColorInfo(const State& s, uint32_t i) { return s.Reg(i == 0 ? kRbColorInfo : kRbColor1Info + i - 1); }

// the _AS_ formats keep the same EDRAM bytes as their base format, so they are one target with it
inline uint32_t EdramColorFormat(uint32_t f) {
    constexpr uint32_t k2_10_10_10_As10_10_10_10 = 10;
    constexpr uint32_t k2_10_10_10_FloatAs16_16_16_16 = 12;
    if (f == k2_10_10_10_As10_10_10_10) return 2;
    if (f == k2_10_10_10_FloatAs16_16_16_16) return 3;
    return f;
}

// RB_DEPTHCONTROL bits the pipeline reads; the unread ones made a pipeline per value
inline uint32_t PipelineDepthControl(uint32_t c) {
    uint32_t used = 0;
    if (Bits(c, 1, 1)) used |= 0x76;
    if (Bits(c, 0, 1)) used |= Bits(c, 7, 1) ? 0xFFFFFF81 : 0x000FFF01;
    return c & used;
}

inline void ReadFetch(const State& s, uint32_t index, uint32_t out[6]) {
    for (uint32_t k = 0; k < 6; k++) out[k] = Be32(s.fetch + (index * 6 + k) * 4);
}

inline bool FlatFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2 && t.depth <= 1;
}

inline bool StackedFetch(const TextureBinding& b, const xenos::TextureFetch& t) {
    return b.dimension == uint8_t(xenos::Dimension::D3) && t.dimension == xenos::Dimension::D2 && t.depth > 1;
}

inline uint32_t PhysicalOf(uint32_t address) { return address & (mem::kPhysicalSize - 1); }

// the title never says how tall a target is: the scissor it draws with is its height
inline uint32_t TargetHeight(const State& s) {
    uint32_t br = s.Reg(kPaScWindowScissorBr);
    return std::max<uint32_t>({Bits(br, 16, 15), s.tiled_height, 1});
}

// a target in EDRAM as a renderer keeps it: key picks another copy of it
inline uint64_t TargetMapKey(uint32_t base, uint32_t format, uint32_t samples, bool depth, uint32_t width,
                             uint64_t key) {
    uint64_t k = uint64_t(base) | uint64_t(format) << 12 | uint64_t(depth) << 16 | uint64_t(samples) << 17 |
                 uint64_t(width) << 24;
    return k ^ key * 0x9E3779B97F4A7C15ull;
}

// a pixel is in the rect when its centre is, as the scaled geometry rasterizes, so tiles meet without a gap
inline RECT HostRect(const Rect& r, float scale) {
    auto edge = [scale](int32_t v) { return LONG(std::ceil(v * scale - 0.5f)); };
    return {edge(r.x1), edge(r.y1), edge(r.x2), edge(r.y2)};
}

struct IndexRange {
    uint32_t min;
    uint32_t max;
};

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

// checks a texture's bytes hold before its pages are watched for writes: well past a 15 fps video even at 2000 fps
constexpr uint32_t kWatchAfter = 240;

// a texture's guest pages: tex holds guest, guest_levels, watched, writes_seen, write_sum and stable
template <class T>
uint64_t PageWrites(const T& tex) {
    uint64_t sum = 0;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        sum += mem::WriteSum(PhysicalOf(address), size);
    });
    return sum;
}

// nothing wrote a watched texture's pages since it was watched; a write ends the watch
template <class T>
bool Unwritten(T& tex) {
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
template <class T>
bool WatchPages(T& tex) {
    tex.writes_seen = mem::Writes();
    tex.write_sum = PageWrites(tex);
    bool ok = true;
    EachSpan(tex.guest, tex.guest_levels, [&](uint32_t address, uint32_t size) {
        ok = ok && mem::Watch(PhysicalOf(address), size);
    });
    tex.watched = ok;
    return ok;
}

constexpr uint32_t kRewritesWatched = 4;

// nothing wrote the kept buffer's watched physical pages since its copy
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

// counts before protection, the copy after: a write landing between them is in the copy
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

// BMP: BITMAPFILEHEADER then BITMAPINFOHEADER, 32 bit top down
constexpr uint32_t kBmpHeaderBytes = 54;
constexpr uint32_t kBmpInfoBytes = 40;

// runs a job over an index range on the workers, with the caller (Run) or in the background (Start, then Wait)
class WorkPool {
public:
    WorkPool() {
        uint32_t workers = std::max(1u, std::thread::hardware_concurrency() / 2) - 1;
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
        Take();
        Wait();
    }
    // job lives until Wait returns
    void Start(size_t count, const std::function<void(size_t)>& job) {
        Wait();
        if (!count) return;
        {
            std::lock_guard lock(lock_);
            job_ = &job;
            count_ = count;
            next_ = 0;
            busy_ = threads_.size();
            generation_++;
        }
        wake_.notify_all();
    }
    void Wait() {
        std::unique_lock lock(lock_);
        done_.wait(lock, [&] { return busy_ == 0; });
    }

private:
    void Take() {
        for (size_t i = next_++; i < count_; i = next_++) (*job_)(i);
    }

    void Work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock lock(lock_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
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
    size_t busy_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

void WriteBmp(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& bgra);
// change detection over large spans
uint64_t SpanHash(const void* data, size_t n, uint64_t seed);
uint64_t GuestHash(const xenos::TextureFetch& t, const std::vector<xenos::Level>& levels);
DXGI_FORMAT HostTextureFormat(const xenos::TextureFetch& t);
// which of the stage's fetches are flat (FlatFetch) or stacked 2D arrays (StackedFetch)
void FlatFetches(const State& s, const ShaderInfo& info, bool flat[32]);
void Classify3DFetches(const State& s, const ShaderInfo& info, bool flat[32], bool stacked[32]);
// the window scissor in the target's pixels, within w x h
Rect GuestScissor(const State& s, uint32_t w, uint32_t h);
// the title's viewport over a w x h target of scale host pixels per title pixel
void FillDrawConstants(const State& s, uint32_t width, uint32_t height, float scale, DrawConstants& c);
// the topology of a primitive type the host draws as the title gives it; false for the ones made lists
bool DirectTopology(uint32_t prim, D3D_PRIMITIVE_TOPOLOGY& topo);
// 16 bit indices widened, a strip cut as the host's 32 bit one; their range without cuts
IndexRange CopyIndices16(const uint8_t* in, uint32_t count, bool swap, uint32_t* out);
IndexRange CopyIndices32(const uint8_t* in, uint32_t count, xenos::Endian e, uint32_t* out);
// a host copy at scale into guest memory as the texture lays it out
void WriteTexels(const uint8_t* p, uint32_t row_pitch, float scale, const xenos::TextureFetch& t);

// F3: draws.txt lines
void CapState(FILE* out, const State& s);
void CapFetch(FILE* out, const uint32_t fetch[6], const xenos::TextureFetch& t);
void CapConstants(FILE* out, const char* stage, const uint8_t* be, const ShaderInfo& info);
void CapStreams(FILE* out, const DrawArgs& a, const ShaderInfo& vs, uint32_t min, uint32_t max);

}  // namespace gpu
