// Direct3D 9 entry points the title calls, implemented on the host renderer, for the XDK builds with a layout.toml.
// State setters, resource creation and locking stay recompiled: they fill the device's own copy of the GPU registers
// and constants, which the draws read. Draws, clears, resolves and swaps never run the library's bodies.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "app/app.h"
#include "core/diag.h"
#include "gpu/backend.h"
#include "gpu/xenos_format.h"
#include "kernel/memory.h"
#include "xdk/hle.h"
#include "xdk/layout.h"

using namespace kernel;

namespace d3d {

namespace {

constexpr uint32_t kTitleWidth = 1280;
constexpr uint32_t kTitleHeight = 720;

// device fields
XDK_VALUE kDevFetch = XDK_Device_FetchConstants;
XDK_VALUE kDevConsts = XDK_Device_VsConstants;  // vertex 256 float4, then pixel 256
XDK_VALUE kDevBools = XDK_Device_BoolConstants;
XDK_VALUE kDevLoops = XDK_Device_LoopConstants;
XDK_VALUE kDevWriteback = XDK_Device_Writeback;  // CPU pointer: [0] the last fence passed
XDK_VALUE kDevFence = XDK_Device_Fence;          // the next fence, two apart
XDK_VALUE kDevGpuFlags = XDK_Device_GpuFlags;
XDK_VALUE kDevDecl = XDK_Device_VertexDeclaration;
XDK_VALUE kDevIndices = XDK_Device_IndexBuffer;
XDK_VALUE kDevTargets = XDK_Device_RenderTargets;  // 4 surfaces
XDK_VALUE kDevDepth = XDK_Device_DepthStencil;
XDK_VALUE kDevStrides = XDK_Device_StreamStrides;  // a byte per stream, in dwords
// builds whose SetStreamSource leaves the fetch constants to the flush host draws skip: its table, 8 bytes per
// stream {offset, vertex buffer}, and the buffer's CPU address and size (fetch type and endian in the low bits)
XDK_VALUE kDevStreams = XDK_Device_Streams;
XDK_VALUE kVbAddress = XDK_VertexBuffer_Address;
XDK_VALUE kVbSize = XDK_VertexBuffer_Size;
XDK_VALUE kDevPixelShader = XDK_Device_PixelShader;
XDK_VALUE kDevClipPlanes = XDK_Device_ClipPlanes;  // SetClipPlane's copies, 16 bytes each
XDK_VALUE kDevVertexShader = XDK_Device_VertexShader;
// shader objects: the block listing their float literals, and the CPU address the list's data offsets count from
XDK_VALUE kPsLiterals = XDK_PixelShader_Literals;
XDK_VALUE kPsLiteralBase = XDK_PixelShader_LiteralBase;
XDK_VALUE kVsLiterals = XDK_VertexShader_Literals;
XDK_VALUE kVsLiteralBase = XDK_VertexShader_LiteralBase;
bool HasLiterals() {
    return kPsLiterals != xdk::kUnknown && kPsLiteralBase != xdk::kUnknown &&
           kVsLiterals != xdk::kUnknown && kVsLiteralBase != xdk::kUnknown;
}
// shader objects: their copy of the container and their microcode, where known read from the object a draw binds
XDK_VALUE kPsContainer = XDK_PixelShader_Container;
XDK_VALUE kPsCode = XDK_PixelShader_Code;
XDK_VALUE kVsContainer = XDK_VertexShader_Container;
XDK_VALUE kVsCode = XDK_VertexShader_Code;
bool HasShaderObjects() {
    return kPsContainer != xdk::kUnknown && kPsCode != xdk::kUnknown &&
           kVsContainer != xdk::kUnknown && kVsCode != xdk::kUnknown;
}
constexpr uint32_t kLastBankRegs = 8;
// the command ring: write pointer, segment end, limit, base, end, segment size, segment start
XDK_VALUE kDevRingWrite = XDK_Device_RingWrite;
XDK_VALUE kDevRingSegmentEnd = XDK_Device_RingSegmentEnd;
XDK_VALUE kDevRingLimit = XDK_Device_RingLimit;
XDK_VALUE kDevRingBase = XDK_Device_RingBase;
XDK_VALUE kDevRingEnd = XDK_Device_RingEnd;
XDK_VALUE kDevRingSegment = XDK_Device_RingSegment;
XDK_VALUE kDevRingSegmentStart = XDK_Device_RingSegmentStart;
constexpr uint32_t kRingReserve = 0xA0;  // bytes the library keeps free at a segment's end
XDK_VALUE kGpuFlagCpuFences = XDK_Device_GpuFlagCpuFences;  // the library writes its own fences
// predicated tiling, as the library's other code reads it
XDK_VALUE kDevTilingFlags = XDK_Device_TilingFlags;
XDK_VALUE kTilingOn = XDK_Device_TilingOn;
XDK_VALUE kDevTileCount = XDK_Device_TileCount;
XDK_VALUE kDevTileRects = XDK_Device_TileRects;
XDK_VALUE kDevTileRectsAligned = XDK_Device_TileRectsAligned;
XDK_VALUE kTileAlignedStride = XDK_Device_TileRectsAlignedStride;  // 16 the whole rect, 8 its top left
XDK_VALUE kDevTilingTargets = XDK_Device_TilingTargets;
XDK_VALUE kDevTilingExtent = XDK_Device_TilingExtent;

// D3DDevice_ClearF flags, and Resolve's
constexpr uint32_t kClearDepth = 0x10;
constexpr uint32_t kClearStencil = 0x20;
constexpr uint32_t kResolveSourceDepth = 4;
constexpr uint32_t kResolveClearTarget = 0x100;
constexpr uint32_t kResolveClearDepth = 0x200;

constexpr uint32_t kQueryOcclusion = 9;
constexpr uint32_t kHrPending = 1;  // S_FALSE

std::recursive_mutex g_lock;
std::unique_ptr<gpu::Backend> g_backend;

// fences pass as the render thread runs past them where the library's waits on one are known
#ifdef SUB_D3D_WaitForGpu
constexpr bool kFencesFollowDraws = true;
#else
constexpr bool kFencesFollowDraws = false;
#endif

// Predicated tiling drawn by the host: every tile is one target, a draw predicated to some tiles is scissored to them
struct Tiling {
    bool on = false;
    std::vector<gpu::Rect> tiles;
    gpu::Rect extent{};  // from 0, 0 to the furthest tile corner
    uint32_t select = 0;  // SetPredication's bits, tile i is 3 << 2i, 0 for every tile
    // addresses resolved one tile at a time, bit i for tile i: each tile's pass reads its own copy
    std::unordered_map<uint32_t, uint32_t> copies;
};
Tiling g_tiling;
// last valid front buffer fetch constant per device, reused when D3DDevice_Suspend's background thread swaps the
// unpopulated device copy
std::unordered_map<uint32_t, std::array<uint32_t, 6>> g_last_front;

void RequireLayout() {
    // names left at 0 are trap stubs, which need no layout
    XDK_REQUIRE("d3d9", XDK_KEY(Device_FetchConstants), XDK_KEY(Device_VsConstants), XDK_KEY(Device_BoolConstants),
                XDK_KEY(Device_LoopConstants), XDK_KEY(Device_Reg2000), XDK_KEY(Device_Reg2080),
                XDK_KEY(Device_Reg2100), XDK_KEY(Device_Reg2180), XDK_KEY(Device_Reg2200), XDK_KEY(Device_Reg2280),
                XDK_KEY(Device_Reg2300), XDK_KEY(Device_Reg2380), XDK_KEY(Device_Writeback), XDK_KEY(Device_Fence),
                XDK_KEY(Device_GpuFlags), XDK_KEY(Device_GpuFlagCpuFences), XDK_KEY(Device_VertexDeclaration),
                XDK_KEY(Device_IndexBuffer), XDK_KEY(Device_RenderTargets), XDK_KEY(Device_DepthStencil),
                XDK_KEY(Device_StreamStrides), XDK_KEY(Device_PixelShader), XDK_KEY(Device_VertexShader),
                XDK_KEY(Device_RingWrite), XDK_KEY(Device_RingSegmentStart), XDK_KEY(Texture_FetchConstant),
                XDK_KEY(VertexDeclaration_Count), XDK_KEY(VertexDeclaration_Elements), XDK_KEY(IndexBuffer_Format),
                XDK_KEY(IndexBuffer_Address), XDK_KEY(Query_Type), XDK_KEY(Shader_Magic), XDK_KEY(Shader_Info),
                XDK_KEY(ShaderInfo_ProgramControl), XDK_KEY(ShaderInfo_ContextMisc), XDK_KEY(ShaderInfo_Interpolators),
                XDK_KEY(PixelInfo_Inputs), XDK_KEY(VertexInfo_Skip), XDK_KEY(VertexInfo_ElementCount),
                XDK_KEY(VertexInfo_Elements));
    // the microcode: placed by the info block, or the whole physical block
    if (XDK_ShaderInfo_Code != xdk::kUnknown) {
        XDK_REQUIRE("d3d9", XDK_KEY(ShaderInfo_CodeSize));
    } else {
        XDK_REQUIRE("d3d9", XDK_KEY(Shader_CodeSize));
    }
    // one ring with a base, or segments allocated as needed
    if (kDevRingBase != xdk::kUnknown) {
        XDK_REQUIRE("d3d9", XDK_KEY(Device_RingSegment), XDK_KEY(Device_RingSegmentEnd), XDK_KEY(Device_RingLimit));
    }
#if HAS_D3DDevice_BeginTiling
    XDK_REQUIRE("d3d9", XDK_KEY(Device_TilingFlags), XDK_KEY(Device_TilingOn), XDK_KEY(Device_TileCount),
                XDK_KEY(Device_TileRects), XDK_KEY(Device_TileRectsAligned),
                XDK_KEY(Device_TileRectsAlignedStride), XDK_KEY(Device_TilingTargets), XDK_KEY(Device_TilingExtent));
#endif
#if HAS_D3D_InterruptHandler
    // a block the vertical blank updates, or a queue of flips
    if (XDK_Device_FlipQueue != xdk::kUnknown) {
        XDK_REQUIRE("d3d9", XDK_KEY(Device_VblankCallback), XDK_KEY(Device_VblankCount), XDK_KEY(Device_Swaps),
                    XDK_KEY(Device_VblankLock));
    } else {
        XDK_REQUIRE("d3d9", XDK_KEY(Device_Vblank));
    }
#endif
#if HAS_D3D_CreateHardwareThreads
    XDK_REQUIRE("d3d9", XDK_KEY(Device_CreateFlags), XDK_KEY(Device_NoHardwareThreads));
#endif
#if HAS_D3DDevice_BeginVertices || HAS_D3DDevice_BeginIndexedVertices
    XDK_REQUIRE("d3d9", XDK_KEY(Device_VerticesEnd));
#endif
#if HAS_D3DDevice_GpuLoadShaderConstantF4
    XDK_REQUIRE("d3d9", XDK_KEY(Device_ConstantsDirty));
#endif
#if HAS_D3DDevice_QueryBufferSpace
    XDK_REQUIRE("d3d9", XDK_KEY(Device_TilingFlags), XDK_KEY(Device_TilingOn), XDK_KEY(Device_RingBase),
                XDK_KEY(Device_RingEnd));
#endif
}

// red, green and blue, 256 entries each
constexpr uint32_t kRampEntries = 3 * 256;

// a ramp value as the console sends it to an HD set: the library's conversion (3215 825DCCD8) reads it as sRGB and
// encodes it as BT.709, VdGetCurrentDisplayGamma's type 2
uint16_t DisplayCurve(uint16_t v) {
    float x = float(v >> 6) / 1023.0f;
    float linear = x > 0.04045f ? std::pow((x + 0.055f) / 1.055f, 2.4f) : x / 12.92f;
    float tv = linear >= 0.018f ? 1.099f * std::pow(linear, 0.45f) - 0.099f : 4.5f * linear;
    int q = std::clamp(int(tv * 1023.0f + 0.5f), 0, 1023);
    // the display's lookup is 10 bit, 1023 is white
    return uint16_t(q * 0xFFFF / 0x3FF);
}

void SendRamp(gpu::Backend* backend, std::array<uint16_t, kRampEntries> ramp) {
    for (uint16_t& v : ramp) v = DisplayCurve(v);
    backend->SetGamma(ramp.data());
}

gpu::Backend* Backend() {
    if (g_backend) return g_backend.get();
    RequireLayout();
    g_backend = gpu::Threaded(app::Get().renderer);
    if (!g_backend->Init(kTitleWidth, kTitleHeight)) gpu::NoRenderer();
    // device creation (3215 825E2370) loads an identity ramp until the title sets its own
    std::array<uint16_t, kRampEntries> identity;
    for (uint32_t i = 0; i < kRampEntries; i++) identity[i] = uint16_t((i % 256 * 0x3FF / 0xFF) << 6);
    SendRamp(g_backend.get(), identity);
    return g_backend.get();
}

// Shaders

// a container's semantic: usage index bits 0 to 3, usage 4 to 7, register 8 to 11
uint32_t Semantic(uint32_t v) { return v & 0xFF; }
uint32_t SemanticReg(uint32_t v) { return v >> 8 & 0xF; }

struct ShaderEntry {
    gpu::Shader* shader = nullptr;
    std::vector<uint32_t> elements;  // vertex: per fetch, address 0 to 11, usage 12 to 15, usage index 16 to 19
    std::vector<uint32_t> outputs;   // vertex exports or pixel inputs, as Semantic and SemanticReg read them
    int8_t vpos = -1;                // pixel: the register given VPOS
    uint32_t serial = 0;             // tells apart entries made at the same object
    uint32_t code = 0;               // the object's microcode it was read from
    // vertex: the pixel shader last linked with it, by serial, and the link
    uint32_t linked_serial = UINT32_MAX;
    gpu::ShaderOptions link;
    // vertex: the declaration last matched to its fetches, its count and element bytes, per fetch its element or -1
    uint32_t decl = 0;
    std::vector<uint8_t> decl_bytes;
    std::vector<int32_t> decl_elements;
};
// g_shaders and their entries; taken after g_lock, never before it. Locks taken every draw are shared_mutex,
// a slim lock, taken whole
std::shared_mutex g_shader_lock;
std::unordered_map<uint32_t, ShaderEntry> g_shaders;  // by the library's shader object
uint32_t g_shader_serial = 0;

struct ShaderCacheSlot {
    uint32_t object = 0;
    uint32_t code = 0;
    ShaderEntry* entry = nullptr;
};
ShaderCacheSlot g_shader_cache[2];  // [0] pixel, [1] vertex, under g_lock

std::vector<uint32_t> ReadWords(uint32_t at, uint32_t n) {
    std::vector<uint32_t> v(n);
    for (uint32_t i = 0; i < n; i++) v[i] = R32(at + i * 4);
    return v;
}

// a shader container: a virtual block (header, constant table, info) then the physical block holding the microcode,
// or that block at object_code where a shader object keeps it; the info's code offset counts from the block either way
bool ReadContainer(uint32_t c, uint32_t object_code, bool vertex, ShaderEntry& e) {
    constexpr uint32_t kMaxBytes = 0x100000;
    uint32_t virtual_size = R32(c + 4);
    if (R32(c) >> 8 != XDK_Shader_Magic || virtual_size > kMaxBytes) return false;
    uint32_t info = c + R32(c + XDK_Shader_Info);
    uint32_t code_at = object_code ? object_code : c + virtual_size;
    uint32_t code_bytes = 0;
    if (XDK_ShaderInfo_Code != xdk::kUnknown) {
        code_at += R32(info + XDK_ShaderInfo_Code);
        code_bytes = R32(info + XDK_ShaderInfo_CodeSize);
    } else {
        code_bytes = R32(c + XDK_Shader_CodeSize);
    }
    if (code_bytes > kMaxBytes) return false;
    std::vector<uint32_t> code = ReadWords(code_at, code_bytes / 4);
    if (vertex) {
        uint32_t elements = info + XDK_VertexInfo_Elements + R32(info + XDK_VertexInfo_Skip) * 4;
        uint32_t count = std::min<uint32_t>(R32(info + XDK_VertexInfo_ElementCount), 64);
        // the exports follow the elements, counted in their own field or the interpolator word
        uint32_t outputs = 0;
        if (XDK_VertexInfo_OutputCount != xdk::kUnknown) {
            outputs = R32(info + XDK_VertexInfo_OutputCount);
        } else {
            outputs = R32(info + XDK_ShaderInfo_Interpolators) >> 5 & 31;
        }
        e.elements = ReadWords(elements, count);
        e.outputs = ReadWords(elements + count * 4, std::min<uint32_t>(outputs, 16));
    } else {
        uint32_t count = R32(info + XDK_ShaderInfo_Interpolators) >> 5 & 31;
        e.outputs = ReadWords(info + XDK_PixelInfo_Inputs, std::min<uint32_t>(count, 16));
        // SQ_PROGRAM_CNTL param_gen, the register from SQ_CONTEXT_MISC
        if (R32(info + XDK_ShaderInfo_ProgramControl) >> 18 & 1) {
            e.vpos = int8_t(R32(info + XDK_ShaderInfo_ContextMisc) >> 8 & 0xFF);
        }
    }
    e.shader = Backend()->CreateShader(vertex ? gpu::ShaderStage::Vertex : gpu::ShaderStage::Pixel, code.data(),
                                       code.size());
    return true;
}

void CreateShader(uint32_t container, uint32_t object, bool vertex) {
    // read from the object at its first draw instead
    if (HasShaderObjects()) return;
    if (!object) return;
    std::lock_guard lock(g_lock);
    std::lock_guard shader_lock(g_shader_lock);
    ShaderEntry e;
    e.serial = ++g_shader_serial;
    if (!ReadContainer(container, 0, vertex, e)) {
        LOGR("d3d: %s shader container %08X not understood", vertex ? "vertex" : "pixel", container);
        return;
    }
    ShaderEntry& kept = g_shaders[object] = std::move(e);
    g_shader_cache[vertex ? 1 : 0] = {object, 0, kept.shader ? &kept : nullptr};
}

// a shader object however the title made it, read again once it holds other microcode
ShaderEntry* ObjectShader(uint32_t object, bool vertex) {
    uint32_t code = R32(object + (vertex ? kVsCode : kPsCode));
    ShaderCacheSlot& slot = g_shader_cache[vertex ? 1 : 0];
    if (slot.object == object && slot.code == code) return slot.entry;
    auto it = g_shaders.find(object);
    if (it != g_shaders.end() && it->second.code == code) {
        ShaderEntry* entry = it->second.shader ? &it->second : nullptr;
        slot = {object, code, entry};
        return entry;
    }
    ShaderEntry e;
    e.serial = ++g_shader_serial;
    e.code = code;
    uint32_t container = object + (vertex ? kVsContainer : kPsContainer);
    if (!ReadContainer(container, code, vertex, e)) {
        LOGR("d3d: %s shader object %08X not understood", vertex ? "vertex" : "pixel", object);
    }
    ShaderEntry& kept = g_shaders[object] = std::move(e);
    ShaderEntry* entry = kept.shader ? &kept : nullptr;
    slot = {object, code, entry};
    return entry;
}

// true when the device's shaders were read before, so reading them makes nothing on the renderer
bool ShadersKnown(uint32_t dev) {
    if (!HasShaderObjects()) return true;
    auto known = [](uint32_t object, bool vertex) {
        if (!object) return true;
        auto it = g_shaders.find(object);
        return it != g_shaders.end() && it->second.code == R32(object + (vertex ? kVsCode : kPsCode));
    };
    return known(R32(dev + kDevVertexShader), true) && known(R32(dev + kDevPixelShader), false);
}

ShaderEntry* FindShader(uint32_t object, bool vertex) {
    if (!object) return nullptr;
    if (HasShaderObjects()) return ObjectShader(object, vertex);
    ShaderCacheSlot& slot = g_shader_cache[vertex ? 1 : 0];
    if (slot.object == object) return slot.entry;
    auto it = g_shaders.find(object);
    ShaderEntry* entry = it != g_shaders.end() && it->second.shader ? &it->second : nullptr;
    slot = {object, 0, entry};
    return entry;
}

// D3D links the pair as the library's linker does (827448F8): both lists sorted by semantic, each pixel input takes
// the first vertex export at or past its semantic, whether equal or not; the rest go to registers nothing reads
void Link(const ShaderEntry& vs, const ShaderEntry* ps, gpu::ShaderOptions& link) {
    bool taken[16] = {};
    bool linked[16] = {};
    link = {};
    if (!ps) return;
    size_t next = 0;
    for (uint32_t in : ps->outputs) {
        while (next < vs.outputs.size() && Semantic(vs.outputs[next]) < Semantic(in)) next++;
        if (next == vs.outputs.size()) break;
        uint32_t out = vs.outputs[next++];
        link.export_map[SemanticReg(out)] = uint8_t(SemanticReg(in));
        linked[SemanticReg(out)] = true;
        taken[SemanticReg(in)] = true;
    }
    uint32_t spare = 15;
    for (uint32_t i = 0; i < 16; i++) {
        if (linked[i] || !taken[i]) continue;
        while (spare > 0 && taken[spare]) spare--;
        link.export_map[i] = uint8_t(spare);
        taken[spare] = true;
    }
    link.vpos_reg = ps->vpos;
}

// the link is made again only when the vertex shader meets another pixel shader
void LinkPair(ShaderEntry& vs, const ShaderEntry* ps, gpu::ShaderOptions& link) {
    uint32_t serial = ps ? ps->serial : 0;
    if (vs.linked_serial != serial) {
        Link(vs, ps, vs.link);
        vs.linked_serial = serial;
    }
    link = vs.link;
}

// Draw state

gpu::Rect ReadRect(uint32_t va) {
    return {int32_t(R32(va)), int32_t(R32(va + 4)), int32_t(R32(va + 8)), int32_t(R32(va + 12))};
}

gpu::Rect Union(const gpu::Rect& a, const gpu::Rect& b) {
    return {std::min(a.x1, b.x1), std::min(a.y1, b.y1), std::max(a.x2, b.x2), std::max(a.y2, b.y2)};
}

// the area of the tiles a predicated draw is for, empty when it is for all of them
gpu::Rect SelectedTiles() {
    gpu::Rect area{};
    bool any = false;
    for (size_t i = 0; i < g_tiling.tiles.size(); i++) {
        if (!(g_tiling.select >> (2 * i) & 3)) continue;
        area = any ? Union(area, g_tiling.tiles[i]) : g_tiling.tiles[i];
        any = true;
    }
    if (!g_tiling.select || !any) return {};
    bool whole = area.x1 <= 0 && area.y1 <= 0 && area.x2 >= g_tiling.extent.x2 && area.y2 >= g_tiling.extent.y2;
    return whole ? gpu::Rect{} : area;
}

// Tile copies: a resolve of exactly one tile runs in that tile's pass on the console, so the draws after it in each
// pass read that tile's copy. The host draws every tile at once, so it keeps a copy per tile and draws each tile apart.
constexpr uint32_t kTileCopyShift = 29;  // above the 512 MB of physical memory, where no guest texture is
constexpr size_t kMaxTileCopies = 7;

uint32_t TileCopyBase(uint32_t base, uint32_t tile) { return base | (tile + 1) << kTileCopyShift; }

bool SameRect(const gpu::Rect& a, const gpu::Rect& b) {
    return a.x1 == b.x1 && a.y1 == b.y1 && a.x2 == b.x2 && a.y2 == b.y2;
}

// the tile a resolve's rect is, -1 when it is none or tiling is off
int TileOf(const gpu::Rect& rect) {
    size_t count = g_tiling.on ? g_tiling.tiles.size() : 0;
    if (count < 2 || count > kMaxTileCopies) return -1;
    for (size_t i = 0; i < count; i++)
        if (SameRect(rect, g_tiling.tiles[i])) return int(i);
    return -1;
}

// a format the renderers keep resolves of, so a tile copy's address is never read from guest memory
bool HeldOnHost(uint32_t format) {
    const xenos::FormatInfo& fi = xenos::Info(xenos::TexFormat(format));
    return fi.block == 1 && fi.convert != xenos::Convert::Unsupported;
}

// raw is s's registers as the guest held them when last read here, guest order; blocks still the same are not read
// again. Null reads every one. Tiling is g_lock's; a recorded draw takes it when it runs
void ReadRegisters(uint32_t dev, gpu::State& s, uint32_t* raw = nullptr, bool tiling = true) {
    constexpr uint32_t kBankRegs = 0x80;
    // the register shadow, a bank per 0x80 registers from 0x2000
    const uint32_t kDevBanks[] = {XDK_Device_Reg2000, XDK_Device_Reg2080, XDK_Device_Reg2100, XDK_Device_Reg2180,
                                  XDK_Device_Reg2200, XDK_Device_Reg2280, XDK_Device_Reg2300, XDK_Device_Reg2380};
    const uint32_t kBanks = uint32_t(std::size(kDevBanks));
    constexpr uint32_t kBlockRegs = 8;  // a bit of State::kept_regs
    for (uint32_t w = 0; w < 2; w++) s.kept_regs[w] = s.changed_regs[w] = 0;
    for (uint32_t b = 0; b < kBanks; b++) {
        uint32_t count = b + 1 < kBanks ? (kDevBanks[b + 1] - kDevBanks[b]) / 4 : kLastBankRegs;
        count = std::min(count, kBankRegs);
        for (uint32_t i = 0; i < count; i += kBlockRegs) {
            uint32_t at = b * kBankRegs + i;
            uint64_t bit = 1ull << (at / kBlockRegs % 64);
            uint32_t word = at / kBlockRegs / 64;
            s.kept_regs[word] |= bit;
            const void* guest = HostPtr(dev + kDevBanks[b] + i * 4);
            // whole blocks compared, past a bank's end too, so the compare stays inline
            if (raw) {
                if (std::memcmp(raw + at, guest, kBlockRegs * 4) == 0) continue;
                std::memcpy(raw + at, guest, kBlockRegs * 4);
            }
            s.changed_regs[word] |= bit;
            uint32_t regs = std::min(kBlockRegs, count - i);
            for (uint32_t k = 0; k < regs; k++) s.regs[at + k] = R32(dev + kDevBanks[b] + (i + k) * 4);
        }
    }
    if (!tiling) return;
    s.tiled_width = g_tiling.on ? uint32_t(g_tiling.extent.x2) : 0;
    s.tiled_height = g_tiling.on ? uint32_t(g_tiling.extent.y2) : 0;
    s.predicated = g_tiling.on ? SelectedTiles() : gpu::Rect{};
    if (kDevClipPlanes != xdk::kUnknown) {
        for (uint32_t i = 0; i < 6; i++) {
            for (uint32_t k = 0; k < 4; k++) s.clip_planes[i][k] = GF(dev + kDevClipPlanes + (i * 4 + k) * 4);
        }
    }
}

// the declaration element a fetch reads: usage and usage index as the shader container names them
struct DeclElement {
    uint32_t stream;
    uint32_t offset;
    uint32_t type;  // format 0 to 5, x/y z/w swap 6 (7 clear), signed 8, integer 9, component selects from 10
};

constexpr uint32_t kElementBytes = 12;

uint32_t ElementCount(uint32_t decl) { return std::min<uint32_t>(R32(decl + XDK_VertexDeclaration_Count), 64); }

DeclElement ReadElement(uint32_t decl, uint32_t i) {
    uint32_t el = decl + XDK_VertexDeclaration_Elements + i * kElementBytes;
    return {R16(el), R16(el + 2), R32(el + 4)};
}

// the element with this usage and usage index, -1 for none
int32_t FindElement(uint32_t decl, uint32_t usage, uint32_t index) {
    uint32_t count = ElementCount(decl);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t el = decl + XDK_VertexDeclaration_Elements + i * kElementBytes;
        if (R8(el + 9) == usage && R8(el + 10) == index) return int32_t(i);
    }
    return -1;
}

// the declaration's bytes are the ones last matched to the vertex shader
bool SameDecl(const ShaderEntry& vs, uint32_t decl) {
    if (vs.decl != decl || vs.decl_bytes.size() < 4) return false;
    const void* count = HostPtr(decl + XDK_VertexDeclaration_Count);
    const void* elements = HostPtr(decl + XDK_VertexDeclaration_Elements);
    return std::memcmp(vs.decl_bytes.data(), count, 4) == 0 &&
           std::memcmp(vs.decl_bytes.data() + 4, elements, vs.decl_bytes.size() - 4) == 0;
}

// each fetch of the vertex shader to the declaration's element for its semantic
void MatchDecl(ShaderEntry& vs, const gpu::ShaderInfo& info, uint32_t decl) {
    uint32_t count = ElementCount(decl);
    vs.decl = decl;
    vs.decl_bytes.resize(4 + count * kElementBytes);
    std::memcpy(vs.decl_bytes.data(), HostPtr(decl + XDK_VertexDeclaration_Count), 4);
    std::memcpy(vs.decl_bytes.data() + 4, HostPtr(decl + XDK_VertexDeclaration_Elements), count * kElementBytes);
    vs.decl_elements.assign(info.fetches.size(), -1);
    for (size_t k = 0; k < info.fetches.size(); k++) {
        auto el = std::find_if(vs.elements.begin(), vs.elements.end(),
                               [&](uint32_t e) { return (e & 0xFFF) == info.fetches[k].address; });
        if (el != vs.elements.end()) vs.decl_elements[k] = FindElement(decl, *el >> 12 & 0xF, *el >> 16 & 0xF);
    }
}

gpu::VertexFetchConstant FetchFromElement(const DeclElement& el, uint32_t stride) {
    gpu::VertexFetchConstant f{};
    f.address = el.offset;
    f.stride = stride;
    f.format = el.type & 0x3F;
    if (el.type >> 8 & 1) f.format |= gpu::kFetchSigned;
    if (el.type >> 9 & 1) f.format |= gpu::kFetchInteger;
    bool swap = (el.type & 0xC0) == 0x40;
    for (uint32_t k = 0; k < 4; k++) {
        uint32_t c = el.type >> (10 + 3 * k) & 7;
        if (swap && c < 4) c ^= 1;
        f.swizzle |= c << (3 * k);
    }
    return f;
}

// fetch constant addresses are physical
const uint8_t* GpuBytes(uint32_t pa) { return static_cast<const uint8_t*>(HostPtr(mem::VirtualFromPhysical(pa))); }

// a stream's bytes from its vertex fetch constant, stream n in slot 95 - n; false without one
bool FetchStream(uint32_t dev, uint32_t stream, gpu::StreamFetch& sf) {
    constexpr uint32_t kSlots = 96;
    uint32_t slot = kSlots - 1 - std::min<uint32_t>(stream, kSlots - 1);
    uint32_t d0 = R32(dev + kDevFetch + slot * 8);
    uint32_t d1 = R32(dev + kDevFetch + slot * 8 + 4);
    sf.data = GpuBytes(d0 & ~3u);
    sf.endian = d1 & 3;
    sf.size = (d1 >> 2 & 0xFFFFFF) * 4;
    return true;
}

// a stream's bytes from SetStreamSource's table; false when no buffer is set
bool TableStream(uint32_t dev, uint32_t stream, gpu::StreamFetch& sf) {
    uint32_t source = dev + kDevStreams + stream * 8;
    uint32_t vb = R32(source + 4);
    if (!vb) return false;
    uint32_t offset = R32(source);
    uint32_t size = R32(vb + kVbSize) - offset;
    sf.data = static_cast<const uint8_t*>(HostPtr((R32(vb + kVbAddress) & ~3u) + offset));
    sf.endian = size & 3;
    sf.size = (size >> 2 & 0xFFFFFF) * 4;
    return true;
}

// where each fetch of the vertex shader reads: the declaration's element for its semantic, from that element's
// stream; up_data and up_stride stand in for stream 0 in DrawVerticesUP and DrawIndexedVerticesUP
void Streams(uint32_t dev, ShaderEntry& vs, uint32_t up_data, uint32_t up_bytes, uint32_t up_stride,
             std::vector<gpu::StreamFetch>& out) {
    auto bytes = [](uint32_t address) { return static_cast<const uint8_t*>(HostPtr(address)); };
    const gpu::ShaderInfo& info = g_backend->Info(vs.shader);
    uint32_t decl = R32(dev + kDevDecl);
    if (decl && !SameDecl(vs, decl)) MatchDecl(vs, info, decl);
    out.assign(info.fetches.size(), {});
    for (size_t k = 0; k < info.fetches.size(); k++) {
        gpu::StreamFetch& sf = out[k];
        sf.fetch.swizzle = 0x688;  // x y z w: no element reads 0, 0, 0, 1
        int32_t element = decl ? vs.decl_elements[k] : -1;
        if (element < 0) continue;
        DeclElement de = ReadElement(decl, uint32_t(element));
        if (up_stride) {
            sf.data = bytes(up_data);
            sf.size = up_bytes;
            sf.endian = 2;  // 8 in 32, as the library's fetch constant for user pointer data
            sf.fetch = FetchFromElement(de, up_stride);
            continue;
        }
        bool found = kDevStreams != xdk::kUnknown ? TableStream(dev, de.stream, sf) : FetchStream(dev, de.stream, sf);
        if (!found) continue;
        sf.fetch = FetchFromElement(de, R8(dev + kDevStrides + de.stream) * 4);
    }
}

// the float constants a shader's compiler fixed, which the library has the GPU load from the shader's data as the
// draw binds it: written over the device's constants, as the GPU's are
void LoadLiterals(uint32_t dev, uint32_t shader, uint32_t block_at, uint32_t base_at) {
    constexpr uint32_t kListAt = 0x14;     // block: offset of the list
    constexpr uint32_t kListBytes = 0x10;  // list: bytes of entries, which follow
    constexpr uint32_t kEntries = 0x14;
    constexpr uint32_t kEntryBytes = 8;
    constexpr uint32_t kConstDwords = 512 * 4;
    if (!shader) return;
    uint32_t block = shader + block_at;
    uint32_t offset = R32(block + kListAt);
    if (!offset) return;
    uint32_t list = block + offset;
    uint32_t end = list + kEntries + R32(list + kListBytes);
    uint32_t base = R32(shader + base_at);
    // first constant, dwords, data offset; no dwords ends the list
    for (uint32_t e = list + kEntries; e + kEntryBytes <= end; e += kEntryBytes) {
        uint32_t first = R16(e);
        uint32_t dwords = R16(e + 2);
        if (!dwords || first * 4 + dwords > kConstDwords) break;
        std::memcpy(HostPtr(dev + kDevConsts + first * 16), HostPtr(base + R32(e + 4)), dwords * 4);
    }
}

// Constants the GPU loads from the title's memory as it runs the draws after the load. The title marks their
// registers clean in the device's dirty bits; one it sets afterwards is dirty again and the device's copy wins.
XDK_VALUE kDevConstDirty = XDK_Device_ConstantsDirty;  // vertex then pixel, a bit per 4 registers, top first
constexpr uint32_t kStageRegs = 256;
constexpr uint32_t kRegBytes = 16;

struct GpuLoad {
    uint32_t first = 0;  // register, vertex 0 to 255 then pixel
    uint32_t count = 0;
    uint32_t address = 0;
};
// by device; the map under g_loads_lock, a device's list only its own thread touches, so loads never wait on g_lock
std::unordered_map<uint32_t, std::vector<GpuLoad>> g_loads;
std::shared_mutex g_loads_lock;
std::atomic<bool> g_has_loads{false};

// the device's loads, null for none; only the device's thread changes them
const std::vector<GpuLoad>* DeviceLoads(uint32_t dev) {
    if (!g_has_loads.load(std::memory_order_acquire)) return nullptr;
    // lists are never erased, so one found stays where it is
    thread_local uint32_t found_dev = 0;
    thread_local const std::vector<GpuLoad>* found = nullptr;
    if (found && dev == found_dev) return found;
    std::lock_guard lock(g_loads_lock);
    auto it = g_loads.find(dev);
    if (it == g_loads.end()) return nullptr;
    found_dev = dev;
    found = &it->second;
    return found;
}

// each register run of l the device has clean, joined to the run before when it carries on from it
void AddCleanRuns(const GpuLoad& l, const uint64_t dirty[2], std::vector<GpuLoad>& out) {
    constexpr uint32_t kGroup = 4;
    uint32_t end = l.first + l.count;
    for (uint32_t r = l.first; r < end;) {
        uint32_t stage = r / kStageRegs;
        uint32_t stage_end = std::min(end, (stage + 1) * kStageRegs);
        uint32_t stage_first = stage * kStageRegs;
        // the dirty bits run from group 0 at the top bit; reversed, bit g is group g
        uint64_t clean = ~__builtin_bitreverse64(dirty[stage]);
        uint32_t last = (stage_end - 1 - stage_first) / kGroup;
        for (uint32_t g = (r - stage_first) / kGroup; g <= last;) {
            uint64_t rest = clean >> g;
            if (!(rest & 1)) {
                g += rest ? uint32_t(std::countr_zero(rest)) : 64;
                continue;
            }
            uint32_t run = uint32_t(std::countr_one(rest));
            uint32_t from = std::max(r, stage_first + g * kGroup);
            uint32_t to = std::min(stage_end, stage_first + (g + run) * kGroup);
            uint32_t address = l.address + (from - l.first) * kRegBytes;
            bool joins = !out.empty() && out.back().first + out.back().count == from &&
                         out.back().address + out.back().count * kRegBytes == address;
            if (joins) {
                out.back().count += to - from;
            } else {
                out.push_back({from, to - from, address});
            }
            g += run;
        }
        r = stage_end;
    }
}

// the loads cut to the registers the device still has clean, in load order
void CleanLoads(uint32_t dev, const std::vector<GpuLoad>* loads, std::vector<GpuLoad>& out) {
    out.clear();
    if (!loads) return;
    const uint64_t dirty[2] = {R64(dev + kDevConstDirty), R64(dev + kDevConstDirty + 8)};
    for (const GpuLoad& l : *loads) AddCleanRuns(l, dirty, out);
}

void LoadsFor(uint32_t dev, std::vector<GpuLoad>& out) { CleanLoads(dev, DeviceLoads(dev), out); }

void ApplyLoads(const std::vector<GpuLoad>& loads, uint8_t* consts) {
    for (const GpuLoad& l : loads) std::memcpy(consts + l.first * kRegBytes, HostPtr(l.address), l.count * kRegBytes);
}

struct RingState {
    uint32_t seg_start = 0;  // last seen Device_RingSegmentStart
    uint32_t read = 0;       // next unread dword address in the ring
    uint32_t pred = 0;       // active predication mask (0 = all tiles)
};
std::unordered_map<uint32_t, RingState> g_rings;  // by device, under g_lock

// Predication mask bits for the tile anchored at (0, 0), defaulting to tile 0 (bits 0..1).
// The host renders all tiles into one full-screen target with zero window offset, so VPOS is
// already in full-screen coordinates and predicated per-tile constants must keep tile 0's values.
uint32_t OriginTileMask() {
    for (size_t i = 0; i < g_tiling.tiles.size() && i < 16; i++) {
        if (g_tiling.tiles[i].x1 == 0 && g_tiling.tiles[i].y1 == 0) return 3u << (2 * i);
    }
    return 3u;
}

// Remove or split any deferred GpuLoadShaderConstantF4 ranges superseded by [first, first + count).
void DropCoveredLoads(uint32_t dev, uint32_t first, uint32_t count) {
    std::lock_guard lock(g_loads_lock);
    auto it = g_loads.find(dev);
    if (it == g_loads.end() || it->second.empty()) return;
    uint32_t end = first + count;
    std::vector<GpuLoad> kept;
    kept.reserve(it->second.size());
    for (const GpuLoad& l : it->second) {
        uint32_t l_end = l.first + l.count;
        if (l_end <= first || l.first >= end) {
            kept.push_back(l);
            continue;
        }
        if (l.first < first) kept.push_back({l.first, first - l.first, l.address});
        if (l_end > end) kept.push_back({end, l_end - end, l.address + (end - l.first) * kRegBytes});
    }
    it->second = std::move(kept);
}

// Reset the read cursor after D3D_MakeSpace rewinds the ring segment; preserve predication mask.
void ResetRing(uint32_t dev, uint32_t seg_start) {
    RingState& rs = g_rings[dev];
    rs.seg_start = seg_start;
    rs.read = seg_start;
}

// Write a Type-2 PM4 NOP at the dummy EndVertices ring slot so BeginVertices/EndVertices advancing
// Device_RingWrite by 4 bytes never leaves stale garbage in the PM4 stream.
void MarkVerticesEndNop(uint32_t dev, uint32_t at) {
    uint32_t seg_start = R32(dev + kDevRingSegmentStart);
    if (!seg_start || (at & 3) || at < seg_start) return;
    if constexpr (kDevRingSegmentEnd != xdk::kUnknown) {
        if (at + 4 > R32(dev + kDevRingSegmentEnd)) return;
    }
    W32(at, 0x80000000u);
}

// Parse any newly written PM4 packets in dev's command ring up to Device_RingWrite, applying inline
// ALU float constants written directly to the ring (e.g. D3DDevice_GpuBeginShaderConstantF4 / PM4_SET_CONSTANT).
// Must be called with g_lock held.
void DrainRing(uint32_t dev) {
    uint32_t seg_start = R32(dev + kDevRingSegmentStart);
    uint32_t ring_write = R32(dev + kDevRingWrite);
    if (!seg_start || !ring_write || (seg_start & 3) || (ring_write & 3)) return;
    uint32_t end = ring_write + 4;  // Device_RingWrite points at the last written dword
    if (end < seg_start) return;
    if constexpr (kDevRingSegmentEnd != xdk::kUnknown) {
        uint32_t seg_end = R32(dev + kDevRingSegmentEnd);
        if (seg_end < seg_start || end > seg_end) return;
    } else {
        if (end - seg_start > 0x400000u) return;
    }
    static uint32_t last_dev = 0;
    static RingState* last_rs = nullptr;
    RingState& rs = (last_dev == dev && last_rs) ? *last_rs : (last_dev = dev, *(last_rs = &g_rings[dev]));
    if (rs.seg_start == seg_start && rs.read == end) return;
    if (rs.seg_start != seg_start || rs.read < seg_start || rs.read > end) {
        rs.seg_start = seg_start;
        rs.read = seg_start;
        rs.pred = g_tiling.select;
    }
    while (rs.read < end) {
        uint32_t hdr = R32(rs.read);
        uint32_t type = hdr >> 30;
        if (type == 2) {
            // Type-2 NOP / alignment filler (1 dword)
            rs.read += 4;
            continue;
        }
        if (type == 0) {
            uint32_t count = ((hdr >> 16) & 0x3FFFu) + 1;
            uint32_t bytes = (1 + count) * 4;
            if (bytes > end - rs.read) {
                rs.read = end;
                break;
            }
            rs.read += bytes;
            continue;
        }
        if (type == 1) {
            if (12 > end - rs.read) {
                rs.read = end;
                break;
            }
            rs.read += 12;
            continue;
        }
        // Type-3 command packet
        uint32_t count = ((hdr >> 16) & 0x3FFFu) + 1;  // body dwords after header
        uint32_t bytes = (1 + count) * 4;
        if (bytes > end - rs.read) {
            rs.read = end;
            break;
        }
        uint32_t opcode = (hdr >> 8) & 0x7Fu;
        bool predicated = (hdr & 1u) != 0;
        if (opcode == 0x60 && count >= 1) {
            // PM4_SET_PREDICATION (emitted by D3DDevice_SetPredication: 0xC0006000, mask; -1 clears)
            uint32_t mask = R32(rs.read + 4);
            rs.pred = (mask == 0xFFFFFFFFu) ? 0u : mask;
        } else if (opcode == 0x2D && count >= 5) {
            // PM4_SET_CONSTANT: body[0] = (type << 16) | (reg_index << 2); type 0 = ALU float4s (0..255 VS, 256..511 PS)
            uint32_t reg_word = R32(rs.read + 4);
            uint32_t data_dwords = count - 1;
            if ((reg_word >> 16) == 0 && (reg_word & 3u) == 0 && (data_dwords & 3u) == 0) {
                uint32_t reg = (reg_word >> 2) & 0x1FFu;
                uint32_t regs = data_dwords / 4;
                if (reg + regs <= 2 * kStageRegs) {
                    uint32_t pred_mask = rs.pred;
                    bool apply = !predicated || !g_tiling.on || pred_mask == 0 || (pred_mask & OriginTileMask()) != 0;
                    if (apply) {
                        std::memcpy(HostPtr(dev + kDevConsts + reg * kRegBytes), HostPtr(rs.read + 8),
                                    regs * kRegBytes);
                        DropCoveredLoads(dev, reg, regs);
                        LOG_FIRST(1, "d3d: applied ring PM4_SET_CONSTANT %s c%u (%u regs, pred=%08X)",
                                  reg >= kStageRegs ? "ps" : "vs", reg % kStageRegs, regs, pred_mask);
                    }
                }
            }
        }
        rs.read += bytes;
    }
}

// a draw's shaders and their link, under g_shader_lock; false when the vertex shader is not known
bool ReadShaders(uint32_t dev, gpu::State& s, ShaderEntry*& vs) {
    vs = FindShader(R32(dev + kDevVertexShader), true);
    if (!vs) return false;
    const ShaderEntry* ps = FindShader(R32(dev + kDevPixelShader), false);
    s.vs = vs->shader;
    s.ps = ps ? ps->shader : nullptr;
    LinkPair(*vs, ps, s.link);
    return true;
}

// the rest of a draw's state, read from the device alone
void ReadDevice(uint32_t dev, gpu::State& s, uint32_t* raw, bool tiling) {
    ReadRegisters(dev, s, raw, tiling);
    if (HasLiterals()) {
        LoadLiterals(dev, R32(dev + kDevVertexShader), kVsLiterals, kVsLiteralBase);
        LoadLiterals(dev, R32(dev + kDevPixelShader), kPsLiterals, kPsLiteralBase);
    }
    s.consts = static_cast<const uint8_t*>(HostPtr(dev + kDevConsts));
    s.bools = static_cast<const uint8_t*>(HostPtr(dev + kDevBools));
    s.loops = static_cast<const uint8_t*>(HostPtr(dev + kDevLoops));
    s.fetch = static_cast<const uint8_t*>(HostPtr(dev + kDevFetch));
}

// a recording thread's registers as last read with their guest bytes, so a draw reads only the blocks that changed
struct KeptRegisters {
    gpu::State state;
    uint32_t raw[gpu::kRegCount] = {};
};
thread_local KeptRegisters t_kept;

// ReadDevice for a recorded draw, whose state starts from another draw's: every kept block counts as read anew
void ReadRecordedDevice(uint32_t dev, gpu::State& s) {
    KeptRegisters& kept = t_kept;
    constexpr uint32_t kBlockRegs = 8;  // a bit of State::kept_regs
    ReadDevice(dev, kept.state, kept.raw, false);
    // registers outside the kept blocks are never written, so they stay 0 in every state
    for (uint32_t w = 0; w < 2; w++) {
        for (uint64_t m = kept.state.kept_regs[w]; m; m &= m - 1) {
            uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlockRegs;
            std::memcpy(s.regs + at, kept.state.regs + at, kBlockRegs * 4);
        }
    }
    std::copy(std::begin(kept.state.kept_regs), std::end(kept.state.kept_regs), s.kept_regs);
    std::copy(std::begin(kept.state.kept_regs), std::end(kept.state.kept_regs), s.changed_regs);
    s.consts = kept.state.consts;
    s.bools = kept.state.bools;
    s.loops = kept.state.loops;
    s.fetch = kept.state.fetch;
}

// Command buffers: the title records them on other threads, each with its own device, and runs them on its own later.
// A recording device's draws, clears and resolves wait in the buffer's list until it runs, as the GPU runs them then.
XDK_VALUE kDevCommandBuffer = XDK_Device_CommandBuffer;  // the buffer being recorded, 0 for none
constexpr size_t kConstBytes = 512 * 16;
constexpr size_t kBoolBytes = 8 * 4;
constexpr size_t kLoopBytes = 32 * 4;
constexpr size_t kFetchBytes = 32 * 6 * 4;

enum class RecordedOp { Draw, Clear, Resolve };

struct Recorded {
    Recorded() {}  // bank_bytes left unset, only CopyBanks fills what is read
    RecordedOp op = RecordedOp::Draw;
    gpu::State state;
    bool banks = false;  // the draw's constants copied below, clears and resolves read none
    std::array<uint8_t, kConstBytes + kBoolBytes + kLoopBytes + kFetchBytes> bank_bytes;
    gpu::DrawArgs draw;
    std::vector<gpu::StreamFetch> streams;
    uint32_t flags = 0;
    float color[4] = {};
    float z = 1;
    uint32_t stencil = 0;
    gpu::Rect rect{};
    bool has_rect = false;
    gpu::ResolveArgs resolve;
    std::vector<uint8_t> vertices;  // a BeginVertices draw's copy of what the title wrote
    std::vector<uint8_t> indices;   // and a BeginIndexedVertices draw's indices
    std::vector<GpuLoad> loads;     // read again each time it runs, as the GPU does

    // as constructed, keeping what the vectors hold allocated
    void Reset() {
        op = RecordedOp::Draw;
        // every path sets the registers the title keeps; recorded draws leave the clip planes alone
        std::fill(&state.clip_planes[0][0], &state.clip_planes[0][0] + 6 * 4, 0.0f);
        banks = false;
        draw = {};
        flags = 0;
        std::fill(std::begin(color), std::end(color), 0.0f);
        z = 1;
        stencil = 0;
        rect = {};
        has_rect = false;
        resolve = {};
        streams.clear();
        vertices.clear();
        indices.clear();
        loads.clear();
    }
};

// a list's commands; slots stay made when a recording starts over, so recording allocates nothing once warm
struct Commands {
    std::vector<Recorded> slots;
    size_t used = 0;

    Recorded& Add() {
        if (used == slots.size()) slots.emplace_back();
        Recorded& r = slots[used++];
        r.Reset();
        return r;
    }
    void DropLast() { used--; }
    void Clear() { used = 0; }
    // a slot later Adds hand out, null when not made yet
    Recorded* Ahead(size_t n) { return used + n < slots.size() ? &slots[used + n] : nullptr; }
    size_t size() const { return used; }
    Recorded& operator[](size_t i) { return slots[i]; }
};

// a command buffer's commands; a run hands the render thread its list, so the next recording takes another
struct RecordedList {
    std::vector<std::shared_ptr<Commands>> lists{std::make_shared<Commands>()};
    size_t at = 0;  // the list recording

    Commands& Now() { return *lists[at]; }
    // a recording starts in a list the render thread is done with, a new one when it holds them all
    void Clear() {
        at = lists.size();
        for (size_t i = 0; i < lists.size() && at == lists.size(); i++) {
            if (lists[i].use_count() == 1) at = i;
        }
        if (at == lists.size()) lists.push_back(std::make_shared<Commands>());
        std::atomic_thread_fence(std::memory_order_acquire);
        Now().Clear();
    }
};

std::unordered_map<uint32_t, RecordedList> g_buffers;  // by command buffer, under g_lock
std::atomic<size_t> g_pending_count = 0;                // g_pending's size, read without g_lock

// a command buffer's list as the recording thread keeps it: entries are never erased and the map keeps its nodes
RecordedList& ListOf(uint32_t buffer) {
    thread_local std::unordered_map<uint32_t, RecordedList*> kept;
    auto it = kept.find(buffer);
    if (it != kept.end()) return *it->second;
    std::lock_guard lock(g_lock);
    RecordedList* list = &g_buffers[buffer];
    kept[buffer] = list;
    return *list;
}

uint32_t RecordingTo(uint32_t dev) {
    if (kDevCommandBuffer == xdk::kUnknown) return 0;
    return R32(dev + kDevCommandBuffer);
}

// the float constants the draw's shaders read, a bit per two, then every bool, loop and fetch constant
void CopyBanks(const gpu::State& s, const uint64_t (&read)[4], Recorded& r) {
    constexpr uint32_t kBlockBytes = 32;
    uint8_t* to = r.bank_bytes.data();
    for (uint32_t w = 0; w < 4; w++) {
        for (uint64_t m = read[w]; m;) {
            uint32_t first = uint32_t(std::countr_zero(m));
            uint32_t run = uint32_t(std::countr_one(m >> first));
            uint32_t at = (w * 64 + first) * kBlockBytes;
            std::memcpy(to + at, s.consts + at, run * kBlockBytes);
            m = run + first < 64 ? m & (~0ull << (first + run)) : 0;
        }
    }
    std::memcpy(to + kConstBytes, s.bools, kBoolBytes);
    std::memcpy(to + kConstBytes + kBoolBytes, s.loops, kLoopBytes);
    std::memcpy(to + kConstBytes + kBoolBytes + kLoopBytes, s.fetch, kFetchBytes);
    r.banks = true;
}

// Slots are cold, last written a frame ago, so the lines a draw touches are fetched a few draws ahead
constexpr size_t kLine = 64;
constexpr uint64_t kNoBlocks[4] = {};
thread_local uint64_t t_read[4] = {};  // the recording thread's last draw's constant blocks, the next ones' guess

void PrefetchRange(const void* from, const void* to) {
    for (const char* p = static_cast<const char*>(from); p < to; p += kLine) __builtin_prefetch(p, 1);
}

// a slot's fields around its banks, its kept register blocks and the constant blocks read
void PrefetchSlot(const Recorded& r, const uint64_t (&kept)[2], const uint64_t (&read)[4]) {
    constexpr uint32_t kBlockRegs = 8;
    constexpr uint32_t kBlockBytes = 32;
    const uint8_t* consts = r.bank_bytes.data();
    __builtin_prefetch(&r, 1);
    PrefetchRange(std::end(r.state.regs), consts);
    PrefetchRange(consts + kConstBytes, &r + 1);
    for (uint32_t w = 0; w < 2; w++) {
        for (uint64_t m = kept[w]; m; m &= m - 1) {
            __builtin_prefetch(r.state.regs + (w * 64 + std::countr_zero(m)) * kBlockRegs, 1);
        }
    }
    for (uint32_t w = 0; w < 4; w++) {
        for (uint64_t m = read[w]; m; m &= m - 1) {
            __builtin_prefetch(consts + (w * 64 + std::countr_zero(m)) * kBlockBytes, 1);
        }
    }
}

// the next slot's vectors, whose headers came with the slot, and the slot after
void PrefetchAhead(Commands& list) {
    if (Recorded* next = list.Ahead(0)) {
        __builtin_prefetch(next->streams.data(), 1);
        __builtin_prefetch(next->loads.data(), 1);
    }
    if (Recorded* later = list.Ahead(1)) PrefetchSlot(*later, t_kept.state.kept_regs, t_read);
}

void PointBanks(Recorded& r) {
    const uint8_t* from = r.bank_bytes.data();
    r.state.consts = from;
    r.state.bools = from + kConstBytes;
    r.state.loops = from + kConstBytes + kBoolBytes;
    r.state.fetch = from + kConstBytes + kBoolBytes + kLoopBytes;
}

// a draw's state read whole as the device has it now; false when its shaders are not known. Only the shaders are
// shared, so the title's recording threads draw side by side as on the console; g_lock only for a shader's first read
bool Snapshot(uint32_t dev, const gpu::DrawArgs& a, uint32_t up_data, uint32_t up_bytes, uint32_t up_stride,
              Recorded& r) {
    uint64_t read[4] = {};  // vertex then pixel, as ShaderInfo::constants
    {
        std::lock_guard lock(g_lock);
        DrainRing(dev);
    }
    auto shaders = [&] {
        gpu::Backend* backend = Backend();
        ShaderEntry* vs = nullptr;
        if (!ReadShaders(dev, r.state, vs)) return false;
        const gpu::ShaderInfo& vs_info = backend->Info(r.state.vs);
        read[0] = vs_info.constants[0];
        read[1] = vs_info.constants[1];
        if (r.state.ps) {
            const gpu::ShaderInfo& ps_info = backend->Info(r.state.ps);
            read[2] = ps_info.constants[0];
            read[3] = ps_info.constants[1];
        }
        Streams(dev, *vs, up_data, up_bytes, up_stride, r.streams);
        return true;
    };
    bool known = false;
    bool ok = false;
    {
        std::lock_guard shader_lock(g_shader_lock);
        known = ShadersKnown(dev);
        if (known) ok = shaders();
    }
    if (!known) {
        // a shader read the first time is made on the renderer, which is g_lock's
        std::lock_guard lock(g_lock);
        std::lock_guard shader_lock(g_shader_lock);
        ok = shaders();
    }
    if (!ok) return false;
    const std::vector<GpuLoad>* loads = DeviceLoads(dev);
    ReadRecordedDevice(dev, r.state);
    CopyBanks(r.state, read, r);
    std::copy(std::begin(read), std::end(read), t_read);
    CleanLoads(dev, loads, r.loads);
    r.draw = a;
    // read where the title keeps it until a fence passes the run, as the GPU reads it; user pointer data is copied
    r.draw.fenced = kFencesFollowDraws && !up_stride;
    return true;
}

void FlushVertices(uint32_t dev);

// user pointer data copied as it is recorded, as the library copies it into the command buffer
void KeepUserData(Recorded& r, uint32_t data, uint32_t bytes) {
    const uint8_t* from = static_cast<const uint8_t*>(HostPtr(data));
    r.vertices.assign(from, from + bytes);
    for (gpu::StreamFetch& sf : r.streams) {
        if (sf.data) sf.data = r.vertices.data();
    }
    if (!r.draw.indices) return;
    size_t index_bytes = size_t(r.draw.count) * (r.draw.index32 ? 4 : 2);
    r.indices.assign(r.draw.indices, r.draw.indices + index_bytes);
    r.draw.indices = r.indices.data();
}

// a draw on a recording device; the buffers it reads stay the title's until the command buffer ran, as on the console.
// Built in its list, as a Recorded is 14 KB; the list is the recording thread's until the buffer runs.
void RecordDraw(uint32_t dev, uint32_t buffer, const gpu::DrawArgs& a, uint32_t up_data, uint32_t up_bytes,
                uint32_t up_stride) {
    if (g_pending_count.load(std::memory_order_acquire)) {
        std::lock_guard lock(g_lock);
        FlushVertices(dev);
    }
    Commands* list = &ListOf(buffer).Now();
    Recorded& r = list->Add();
    PrefetchAhead(*list);
    if (!Snapshot(dev, a, up_data, up_bytes, up_stride, r)) {
        list->DropLast();
        return;
    }
    if (up_stride) KeepUserData(r, up_data, up_bytes);
}

// the device's tiling a recorded command runs in, read under g_lock
struct RunTiling {
    uint32_t width = 0;
    uint32_t height = 0;
    gpu::Rect predicated{};
};

RunTiling TilingNow() {
    if (!g_tiling.on) return {};
    return {uint32_t(g_tiling.extent.x2), uint32_t(g_tiling.extent.y2), SelectedTiles()};
}

// a recorded command's banks, tiling and fences as it runs; its constant loads apart, as a batch's lanes apply them
void ReadyState(Recorded& r, const RunTiling& tiling, uint64_t fences) {
    if (r.banks) PointBanks(r);
    r.state.tiled_width = tiling.width;
    r.state.tiled_height = tiling.height;
    r.state.predicated = tiling.predicated;
    if (r.op != RecordedOp::Draw) return;
    r.draw.streams = r.streams.empty() ? nullptr : r.streams.data();
    r.draw.fences = fences;
}

void Ready(Recorded& r, const RunTiling& tiling, uint64_t fences) {
    ApplyLoads(r.loads, r.bank_bytes.data());
    ReadyState(r, tiling, fences);
}

void RunRecorded(gpu::Backend* backend, Recorded& r, const RunTiling& tiling, uint64_t fences) {
    Ready(r, tiling, fences);
    if (r.op == RecordedOp::Draw) {
        backend->Draw(r.state, r.draw);
    } else if (r.op == RecordedOp::Clear) {
        backend->Clear(r.state, r.flags, r.color, r.z, r.stencil, r.has_rect ? &r.rect : nullptr);
    } else {
        backend->Resolve(r.state, r.resolve);
    }
}

// BeginVertices draws: the title writes the vertices after the call and ends it by setting the ring write pointer
// to Device_VerticesEnd, no call the host sees, so each is drawn at its device's next call in its begin's state
XDK_VALUE kDevVerticesEnd = XDK_Device_VerticesEnd;

struct PendingVertices {
    Recorded draw;
    uint32_t buffer = 0;   // the command buffer recording it, 0 for none
    uint32_t ring_at = 0;  // the ring write pointer at the begin, which the end moves
    uint32_t data = 0;
    uint32_t bytes = 0;
    uint32_t index_data = 0;
    uint32_t index_bytes = 0;
};
std::unordered_map<uint32_t, PendingVertices> g_pending;  // by device, under g_lock

// guest memory a device's title writes its vertices into, one draw at a time
struct VertexRoom {
    uint32_t at = 0;
    uint32_t bytes = 0;
};
std::unordered_map<uint32_t, VertexRoom> g_rooms;  // by device, under g_lock

uint32_t RoomFor(uint32_t dev, uint32_t bytes) {
    constexpr uint32_t kMinRoom = 0x10000;
    VertexRoom& room = g_rooms[dev];
    if (room.bytes < bytes) {
        if (room.at) mem::FreeSystem(room.at);
        room.bytes = std::max(bytes, kMinRoom);
        room.at = mem::AllocSystem(room.bytes);
    }
    return room.at;
}

// the device's last BeginVertices draw, written by now: drawn, or kept by the command buffer recording it
void FlushVertices(uint32_t dev) {
    if (g_pending.empty()) return;
    auto it = g_pending.find(dev);
    if (it == g_pending.end()) return;
    PendingVertices p = std::move(it->second);
    g_pending.erase(it);
    g_pending_count.store(g_pending.size(), std::memory_order_release);
    const uint8_t* from = static_cast<const uint8_t*>(HostPtr(p.data));
    p.draw.vertices.assign(from, from + p.bytes);
    p.draw.draw.fenced = false;  // reads the copy, which goes with the draw
    if (p.index_bytes) {
        const uint8_t* indices = static_cast<const uint8_t*>(HostPtr(p.index_data));
        p.draw.indices.assign(indices, indices + p.index_bytes);
        p.draw.draw.indices = p.draw.indices.data();
    }
    for (gpu::StreamFetch& sf : p.draw.streams) {
        if (sf.data) sf.data = p.draw.vertices.data();
    }
    if (p.buffer) {
        g_buffers[p.buffer].Now().Add() = std::move(p.draw);
    } else {
        RunRecorded(Backend(), p.draw, TilingNow(), 0);
    }
}

// false while the title may still be writing the device's BeginVertices draw
bool VerticesEnded(uint32_t dev) {
    auto it = g_pending.find(dev);
    return it != g_pending.end() && R32(dev + kDevRingWrite) != it->second.ring_at;
}

// a command buffer's list on the render thread, in order, after the BeginVertices draws its recording left; the
// title goes on as the GPU's commands would run behind it
void Replay(uint32_t dev, uint32_t buffer) {
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    std::vector<uint32_t> recording;
    for (auto& [d, p] : g_pending) {
        if (p.buffer == buffer) recording.push_back(d);
    }
    for (uint32_t d : recording) FlushVertices(d);
    auto it = g_buffers.find(buffer);
    if (it == g_buffers.end() || it->second.Now().size() == 0) return;
    std::shared_ptr<Commands> list = it->second.lists[it->second.at];
    size_t size = list->size();
    RunTiling tiling = TilingNow();
    Backend()->Run([list, size, tiling](gpu::Backend& renderer, uint64_t fences) {
        // a run of draws goes as one batch, which the renderer may record on several threads
        for (size_t i = 0; i < size;) {
            size_t end = i;
            while (end < size && (*list)[end].op == RecordedOp::Draw) end++;
            if (end == i) {
                RunRecorded(&renderer, (*list)[i++], tiling, fences);
                continue;
            }
            auto get = [&, first = i](size_t k, const gpu::State*& s, const gpu::DrawArgs*& a) {
                constexpr size_t kReadAhead = 4;
                Recorded& r = (*list)[first + k];
                if (first + k + kReadAhead < end) {
                    PrefetchSlot((*list)[first + k + kReadAhead], r.state.kept_regs, kNoBlocks);
                }
                ReadyState(r, tiling, fences);
                s = &r.state;
                a = &r.draw;
            };
            auto finish = [&, first = i](size_t k) {
                Recorded& r = (*list)[first + k];
                ApplyLoads(r.loads, r.bank_bytes.data());
            };
            renderer.DrawBatch(end - i, get, finish);
            i = end;
        }
    });
}

// fetch dword 1: format and base, big endian in s.fetch
uint32_t FetchWord1(const uint8_t* fetch, uint32_t index) {
    uint32_t d1;
    std::memcpy(&d1, fetch + (index * 6 + 1) * 4, 4);
    return __builtin_bswap32(d1);
}

// the fetch constants a draw's shaders read that hold a tile copied address, a bit each
uint32_t TileCopyFetches(const gpu::State& s) {
    uint32_t found = 0;
    for (const gpu::Shader* shader : {s.vs, s.ps}) {
        if (!shader) continue;
        for (const gpu::TextureBinding& b : shader->info.textures) {
            uint32_t d1 = FetchWord1(s.fetch, b.fetch);
            bool copied = g_tiling.copies.contains(d1 & 0xFFFFF000);
            bool flat = b.dimension <= 1;  // 1D or 2D, as the copies are
            if (copied && flat && HeldOnHost(d1 & 0x3F)) found |= 1u << b.fetch;
        }
    }
    return found;
}

// under g_lock: a draw reading tile copies runs once per tile it covers, scissored to it, with that tile's copies
void DrawTiles(gpu::Backend* backend, gpu::State& s, const gpu::DrawArgs& a) {
    uint32_t fetches = g_tiling.copies.empty() ? 0 : TileCopyFetches(s);
    if (!fetches) {
        backend->Draw(s, a);
        return;
    }
    static uint8_t own[kFetchBytes];
    const uint8_t* guest = s.fetch;
    gpu::Rect selected = s.predicated;
    bool all = selected.x2 <= selected.x1;
    for (size_t i = 0; i < g_tiling.tiles.size(); i++) {
        const gpu::Rect& t = g_tiling.tiles[i];
        gpu::Rect r = t;
        if (!all) r = {std::max(t.x1, selected.x1), std::max(t.y1, selected.y1), std::min(t.x2, selected.x2),
                       std::min(t.y2, selected.y2)};
        if (r.x2 <= r.x1 || r.y2 <= r.y1) continue;
        std::memcpy(own, guest, kFetchBytes);
        for (uint32_t m = fetches; m; m &= m - 1) {
            uint32_t index = uint32_t(std::countr_zero(m));
            uint32_t base = FetchWord1(guest, index) & 0xFFFFF000;
            if (!(g_tiling.copies[base] >> i & 1)) continue;
            uint8_t* d1 = own + (index * 6 + 1) * 4;
            d1[0] = uint8_t(d1[0] | (i + 1) << (kTileCopyShift - 24));
        }
        s.fetch = own;
        s.predicated = r;
        backend->Draw(s, a);
    }
    s.fetch = guest;
    s.predicated = selected;
}

void Draw(uint32_t dev, gpu::DrawArgs& a, uint32_t up_data = 0, uint32_t up_bytes = 0, uint32_t up_stride = 0) {
    if (uint32_t buffer = RecordingTo(dev)) {
        RecordDraw(dev, buffer, a, up_data, up_bytes, up_stride);
        return;
    }
    const bool perf = diag::Perf() || gpu::g_perf_overlay.load(std::memory_order_relaxed);
    struct ScopeTimer {
        std::atomic<uint64_t>& dst;
        bool on;
        std::chrono::steady_clock::time_point t0;
        ~ScopeTimer() {
            if (on) {
                dst.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
            }
        }
    } timer{gpu::g_perf_title_d3d_ns, perf,
            perf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}};
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    DrainRing(dev);
    gpu::Backend* backend = Backend();
    static gpu::State s;  // kept from draw to draw, under g_lock: its 4 KB of registers are cleared once
    static uint32_t raw[gpu::kRegCount];  // s's registers in guest order
    static std::vector<GpuLoad> loads;  // kept from draw to draw, under g_lock
    static std::vector<gpu::StreamFetch> streams;  // kept from draw to draw, under g_lock
    {
        std::lock_guard shader_lock(g_shader_lock);
        ShaderEntry* vs = nullptr;
        if (!ReadShaders(dev, s, vs)) return;
        Streams(dev, *vs, up_data, up_bytes, up_stride, streams);
    }
    ReadDevice(dev, s, raw, true);
    LoadsFor(dev, loads);
    ApplyLoads(loads, static_cast<uint8_t*>(HostPtr(dev + kDevConsts)));
    a.streams = streams.data();
    a.fenced = kFencesFollowDraws && !up_stride;
    DrawTiles(backend, s, a);
}

// the library writes its own fences once the device is in the mode that does not wait on a GPU
void UseCpuFences(uint32_t dev) { W8(dev + kDevGpuFlags, R8(dev + kDevGpuFlags) | kGpuFlagCpuFences); }

std::atomic<uint32_t> g_signals = 0;  // fences queued by PassFence

// the GPU writes a fence once it ran the commands before it; here the render thread does, in their order
void PassFence(uint32_t writeback, uint32_t fence) {
    if (!kFencesFollowDraws || !g_backend) {
        W32(writeback, fence);
        return;
    }
    std::lock_guard lock(g_lock);
    g_backend->Signal(static_cast<uint32_t*>(HostPtr(writeback)), __builtin_bswap32(fence));
    g_signals.fetch_add(1, std::memory_order_release);
}

// D3DCLEAR flags on the bound targets, within rect or the scissor; colour is a guest float4, 0 for black
[[maybe_unused]] void ClearBound(uint32_t dev, uint32_t flags, uint32_t color, float z, uint32_t stencil,
                                 const gpu::Rect* rect) {
    flags &= gpu::kClearColors | kClearDepth | kClearStencil;
    for (uint32_t i = 0; i < 4; i++) {
        if (!R32(dev + kDevTargets + i * 4)) flags &= ~(1u << i);
    }
    if (!R32(dev + kDevDepth)) flags &= ~(kClearDepth | kClearStencil);
    if (!flags) return;
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    DrainRing(dev);
    gpu::State s;
    ReadRegisters(dev, s);
    float rgba[4] = {};
    if (color) {
        for (uint32_t i = 0; i < 4; i++) rgba[i] = GF(color + i * 4);
    }
    if (uint32_t buffer = RecordingTo(dev)) {
        Recorded& r = g_buffers[buffer].Now().Add();
        r.op = RecordedOp::Clear;
        r.state = s;
        r.flags = flags;
        std::memcpy(r.color, rgba, sizeof(rgba));
        r.z = z;
        r.stencil = stencil;
        r.has_rect = rect != nullptr;
        if (rect) r.rect = *rect;
        return;
    }
    Backend()->Clear(s, flags, rgba, z, stencil, rect);
}

// a resolve as the library takes it: the source rect (null for the destination's size), where it lands, then the clear
struct ResolveCall {
    uint32_t flags = 0;
    uint32_t tex = 0;  // the destination texture
    const gpu::Rect* rect = nullptr;
    int32_t dst_x = 0;
    int32_t dst_y = 0;
    uint32_t face = 0;
    uint32_t color = 0;  // the clear's guest float4, 0 for black
    float z = 1;
    uint32_t stencil = 0;
};

void ResolveTo(uint32_t dev, const ResolveCall& c) {
    if (!c.tex) return;
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    DrainRing(dev);
    gpu::State s;
    ReadRegisters(dev, s);
    gpu::ResolveArgs r;
    r.source = c.flags & 7;
    uint32_t f = c.tex + XDK_Texture_FetchConstant;
    uint32_t d1 = R32(f + 4);
    uint32_t d2 = R32(f + 8);
    // the texture header holds a CPU address, draws fetch the GPU address SetTexture makes of it
    r.dst_base = mem::PhysicalFromVirtual(d1 & 0xFFFFF000);
    r.dst_format = d1 & 0x3F;
    // the library sets RB_COPY_DEST_INFO's swap when the destination reads red from z
    r.swap = (R32(f + 12) >> 1 & 7) != 0;
    // the library moves flags bits 26 to 31 into RB_COPY_DEST_INFO's signed exponent bias
    r.exp_bias = int32_t(c.flags) >> 26;
    uint32_t width = (d2 & 0x1FFF) + 1;
    r.dst_height = (d2 >> 13 & 0x1FFF) + 1;
    // the copy spans the texture as its fetch reads it, not the pitch past its width
    r.dst_pitch = width;
    r.rect = c.rect ? *c.rect : gpu::Rect{0, 0, int32_t(width), int32_t(r.dst_height)};
    r.dst_x = c.dst_x;
    r.dst_y = c.dst_y;
    constexpr uint32_t kDimension2D = 1;
    constexpr uint32_t kDimensionCube = 3;  // fetch dword 5 bits 9 to 10
    uint32_t dim = R32(f + 20) >> 9 & 3;
    uint32_t depth = (d2 >> 26 & 0x3F) + 1;
    if (dim == kDimensionCube && width == r.dst_height && c.face < 6) {
        r.dst_faces = 6;
        r.dst_face = c.face;
        r.dst_cube = true;
    } else if (dim == kDimension2D && depth > 1 && c.face < depth) {
        r.dst_faces = depth;
        r.dst_face = c.face;
        r.dst_cube = false;
    }
    if (c.flags & kResolveClearTarget && r.source != kResolveSourceDepth) r.clear |= 1u << r.source;
    if (c.flags & kResolveClearDepth) r.clear |= kClearDepth | kClearStencil;
    if (c.color) {
        for (uint32_t i = 0; i < 4; i++) r.clear_color[i] = GF(c.color + i * 4);
    }
    r.clear_z = c.z;
    r.clear_stencil = c.stencil;
    if (uint32_t buffer = RecordingTo(dev)) {
        Recorded& rec = g_buffers[buffer].Now().Add();
        rec.op = RecordedOp::Resolve;
        rec.state = s;
        rec.resolve = r;
        return;
    }
    int tile = c.rect ? TileOf(*c.rect) : -1;
    if (tile >= 0 && r.dst_faces == 1 && HeldOnHost(r.dst_format)) {
        // before the resolve's own clear
        gpu::ResolveArgs own = r;
        own.dst_base = TileCopyBase(r.dst_base, uint32_t(tile));
        own.clear = 0;
        Backend()->Resolve(s, own);
        g_tiling.copies[r.dst_base] |= 1u << tile;
    }
    Backend()->Resolve(s, r);
}

// SetViewport's whole target viewport, which the library's tiling code sets on its way in and out
[[maybe_unused]] uint32_t WholeViewport() {
    static uint32_t vp = 0;
    if (!vp) {
        constexpr uint32_t kWhole = 0x7FFFFFFF;
        constexpr uint32_t kOne = 0x3F800000;  // 1.0f
        vp = mem::AllocSystem(24);
        const uint32_t v[6] = {0, 0, kWhole, kWhole, 0, kOne};
        for (uint32_t i = 0; i < 6; i++) W32(vp + i * 4, v[i]);
    }
    return vp;
}

// a surface's copy of its texture's fetch constant, mip_min set to its level, with a GPU address
[[maybe_unused]] void SurfaceFetch(uint32_t surface, uint32_t out[6]) {
    for (uint32_t i = 0; i < 6; i++) out[i] = R32(surface + XDK_Texture_FetchConstant + i * 4);
    out[1] = mem::PhysicalFromVirtual(out[1] & 0xFFFFF000) | (out[1] & 0xFFF);
}

}  // namespace

// Shaders: the library makes its object, the host translates the container's microcode as created
#ifdef SUB_D3DDevice_CreateVertexShader
HLE_AFTER(D3DDevice_CreateVertexShader) { CreateShader(a[0], uint32_t(ctx.r[3]), true); }
#endif
#ifdef SUB_D3DDevice_CreatePixelShader
HLE_AFTER(D3DDevice_CreatePixelShader) { CreateShader(a[0], uint32_t(ctx.r[3]), false); }
#endif

// (device, primitive, start vertex, vertex count)
HLE_FUNC(D3DDevice_DrawVertices) {
    gpu::DrawArgs d;
    d.prim = a[1];
    d.start = a[2];
    d.count = a[3];
    Draw(a[0], d);
    return 0;
}

// (device, primitive, base vertex, start index, index count)
HLE_FUNC(D3DDevice_DrawIndexedVertices) {
    uint32_t ib = R32(a[0] + kDevIndices);
    if (!ib) return 0;
    uint32_t format = R32(ib + XDK_IndexBuffer_Format);
    gpu::DrawArgs d;
    d.prim = a[1];
    d.base_vertex = int32_t(a[2]);
    d.count = a[4];
    d.index32 = format >> 31 & 1;
    // the format's endian where the library keeps one, else the index size's
    if (XDK_IndexBuffer_Endian != xdk::kUnknown) {
        d.index_endian = format >> XDK_IndexBuffer_Endian & 3;
    } else {
        d.index_endian = d.index32 ? 2 : 1;
    }
    // the buffer keeps its CPU address, the library converts it for the GPU itself
    uint32_t first = R32(ib + XDK_IndexBuffer_Address) + a[3] * (d.index32 ? 4 : 2);
    d.indices = static_cast<const uint8_t*>(HostPtr(first));
    Draw(a[0], d);
    return 0;
}

// (device, primitive, vertex count, data, stride)
HLE_FUNC(D3DDevice_DrawVerticesUP) {
    gpu::DrawArgs d;
    d.prim = a[1];
    d.count = a[2];
    Draw(a[0], d, a[3], a[2] * a[4], a[4]);
    return 0;
}

// entry points some XDK builds lack
#ifdef SUB_D3DDevice_DrawIndexedVerticesUP
// (device, primitive, min vertex index, vertex count, index count, index data, index format, vertex data, stride)
HLE_FUNC(D3DDevice_DrawIndexedVerticesUP) {
    constexpr uint32_t kIndex32 = 4;  // the format's bit for D3DFMT_INDEX32
    gpu::DrawArgs d;
    d.prim = a[1];
    d.count = a[4];
    if (!a[5]) return 0;
    d.indices = static_cast<const uint8_t*>(HostPtr(a[5]));
    d.index32 = a[6] & kIndex32;
    // the title's own big endian indices
    d.index_endian = d.index32 ? 2 : 1;
    uint32_t stride = a[8];
    Draw(a[0], d, a[7], (a[2] + a[3]) * stride, stride);
    return 0;
}
#endif

#ifdef SUB_D3DDevice_ClearF
// (device, flags, rect, colour float4, f1 z, r8 stencil): flags bits 0 to 3 the colour targets, 0x10 z, 0x20 stencil
HLE_FUNC(D3DDevice_ClearF) {
    gpu::Rect rect{};
    if (a[2]) rect = ReadRect(a[2]);
    ClearBound(a[0], a[1], a[3], float(a.Float(0)), a[5], a[2] ? &rect : nullptr);
    return 0;
}
#endif

// (device, flags, source rect, destination texture, destination point, level, slice, clear colour, f1 clear z,
// clear stencil)
HLE_FUNC(D3DDevice_Resolve) {
    constexpr uint32_t kClearStencilArg = 9;  // after the float's slot
    gpu::Rect rect{};
    if (a[2]) rect = ReadRect(a[2]);
    ResolveCall c;
    c.flags = a[1];
    c.tex = a[3];
    c.rect = a[2] ? &rect : nullptr;
    if (a[4]) {
        c.dst_x = int32_t(R32(a[4]));
        c.dst_y = int32_t(R32(a[4] + 4));
    }
    c.face = a[6];
    c.color = a[7];
    c.z = float(a.Float(0));
    c.stencil = a[kClearStencilArg];
    ResolveTo(a[0], c);
    return 0;
}

#ifdef SUB_D3DTexture_LockRect
// (texture, level, locked rect, rect, flags): the CPU reads level 0 from now on, so its resolves reach guest memory
HLE_AFTER(D3DTexture_LockRect) {
    if (!a[0] || a[1]) return;
    gpu::CopyArgs c;
    SurfaceFetch(a[0], c.src);
    std::lock_guard lock(g_lock);
    Backend()->Copy(c);
}
#endif

#ifdef SUB_D3DXLoadSurfaceFromSurface
// (dst surface, palette, dst rect, src surface, palette, src rect, filter, colour key): D3DX copies guest memory,
// which holds no resolve, so the renderer copies a resolved source too
HLE_AFTER(D3DXLoadSurfaceFromSurface) {
    if (int32_t(ctx.r[3]) < 0 || !a[0] || !a[3]) return;
    gpu::CopyArgs c;
    SurfaceFetch(a[0], c.dst);
    SurfaceFetch(a[3], c.src);
    if (a[2]) c.dst_rect = ReadRect(a[2]);
    if (a[5]) c.src_rect = ReadRect(a[5]);
    std::lock_guard lock(g_lock);
    Backend()->Copy(c);
}
#endif

#ifdef SUB_D3DDevice_BeginTiling
// what the library's own code reads of the tiles: their rects, as given and aligned to 32
void WriteTileRects(uint32_t dev) {
    auto align = [](int32_t v, int32_t round) { return uint32_t((v + round) & ~31); };
    for (size_t i = 0; i < g_tiling.tiles.size(); i++) {
        const gpu::Rect& r = g_tiling.tiles[i];
        uint32_t at = uint32_t(i) * 16;
        const uint32_t exact[4] = {uint32_t(r.x1), uint32_t(r.y1), uint32_t(r.x2), uint32_t(r.y2)};
        const uint32_t aligned[4] = {align(r.x1, 0), align(r.y1, 0), align(r.x2, 31), align(r.y2, 31)};
        for (uint32_t k = 0; k < 4; k++) W32(dev + kDevTileRects + at + k * 4, exact[k]);
        for (uint32_t k = 0; k < kTileAlignedStride / 4; k++)
            W32(dev + kDevTileRectsAligned + uint32_t(i) * kTileAlignedStride + k * 4, aligned[k]);
    }
    W32(dev + kDevTileCount, uint32_t(g_tiling.tiles.size()));
    // SetViewport and SetScissorRect size to the extent while the targets are these
    W32(dev + kDevTilingExtent, uint32_t(g_tiling.extent.x2));
    W32(dev + kDevTilingExtent + 4, uint32_t(g_tiling.extent.y2));
    uint32_t color0 = R32(dev + kDevTargets);
    W32(dev + kDevTilingTargets, color0 ? color0 : R32(dev + kDevDepth));
    for (uint32_t i = 0; i < 4; i++) W32(dev + kDevTilingTargets + 4 + i * 4, R32(dev + kDevTargets + i * 4));
    W32(dev + kDevTilingTargets + 20, R32(dev + kDevDepth));
}

// (device, flags, tile count, tile rects, clear colour, f1 clear z, clear stencil): the tiles become one host target,
// cleared over them unless the flags skip the first tile's clear
HLE_FUNC(D3DDevice_BeginTiling) {
    constexpr uint32_t kSkipFirstClear = 1;
    constexpr uint32_t kMaxTiles = 15;  // the device's rect arrays
    uint32_t dev = a[0];
    uint32_t count = std::min(a[2], kMaxTiles);
    uint32_t color = a[4];
    float z = float(a.Float(0));
    uint32_t stencil = a[6];
    bool clear = false;
    gpu::Rect extent{};
    {
        std::lock_guard lock(g_lock);
        FlushVertices(dev);
        DrainRing(dev);
        g_tiling = {};
        for (uint32_t i = 0; i < count; i++) {
            gpu::Rect r = ReadRect(a[3] + i * 16);
            g_tiling.tiles.push_back(r);
            g_tiling.extent.x2 = std::max(g_tiling.extent.x2, r.x2);
            g_tiling.extent.y2 = std::max(g_tiling.extent.y2, r.y2);
        }
        g_tiling.on = count > 0;
        WriteTileRects(dev);
        if (g_tiling.on) W8(dev + kDevTilingFlags, uint8_t(R8(dev + kDevTilingFlags) | kTilingOn));
        clear = g_tiling.on && !(a[1] & kSkipFirstClear);
        extent = g_tiling.extent;
    }
    CallGuest(ctx, SYM(D3DDevice_SetPredication), {dev, 0});
    // the scissor sized to the extent first: the clear keeps within it, and the last pass's may be smaller
    CallGuest(ctx, SYM(D3DDevice_SetViewport), {dev, WholeViewport()});
    if (clear) ClearBound(dev, gpu::kClearColors | kClearDepth | kClearStencil, color, z, stencil, &extent);
    return 0;
}
#endif

#ifdef SUB_D3DDevice_EndTiling
// (device, resolve flags, resolve rects, destination texture, clear colour, f1 clear z, clear stencil, parameters):
// one resolve over every tile, then the clear the flags ask for
HLE_FUNC(D3DDevice_EndTiling) {
    uint32_t dev = a[0];
    {
        std::lock_guard lock(g_lock);
        FlushVertices(dev);
        DrainRing(dev);
        gpu::Rect area{};
        for (size_t i = 0; i < g_tiling.tiles.size(); i++) {
            gpu::Rect r = a[2] ? ReadRect(a[2] + uint32_t(i) * 16) : g_tiling.tiles[i];
            area = i ? Union(area, r) : r;
        }
        if (!g_tiling.tiles.empty()) {
            ResolveCall c;
            c.flags = a[1];
            c.tex = a[3];
            c.rect = &area;
            c.dst_x = area.x1;
            c.dst_y = area.y1;
            c.color = a[4];
            c.z = float(a.Float(0));
            c.stencil = a[6];
            ResolveTo(dev, c);
        }
        g_tiling = {};
        W8(dev + kDevTilingFlags, uint8_t(R8(dev + kDevTilingFlags) & ~kTilingOn));
        W32(dev + kDevTilingTargets, 0);
    }
    CallGuest(ctx, SYM(D3DDevice_SetPredication), {dev, 0});
    CallGuest(ctx, SYM(D3DDevice_SetViewport), {dev, WholeViewport()});
    return 0;
}
#endif

#ifdef SUB_D3DDevice_QueryBufferSpace
PPC_EXTERN_FUNC(GUEST_ORIG(D3DDevice_QueryBufferSpace));

constexpr uint32_t kRecordedBytes = 0x100;  // about what a recorded command's packets take on the console

// (device, used out, remaining out): while tiling the console counts the ring the GPU has yet to read, and titles skip
// draws when that is short (Saints Row's sky under 64 KB); nothing reads the host's ring, so all of it is free.
// A recording's commands are the host's, so the library sees its command buffer empty; titles that begin a buffer
// again while it reports nothing used would drop what it holds (Saints Row's light jobs, 8218DA88)
PPC_FUNC(GUEST(D3DDevice_QueryBufferSpace)) {
    uint32_t dev = uint32_t(ctx.r[3]);
    uint32_t used = uint32_t(ctx.r[4]);
    uint32_t remaining = uint32_t(ctx.r[5]);
    if (uint32_t buffer = RecordingTo(dev)) {
        GUEST_ORIG(D3DDevice_QueryBufferSpace)(ctx, base);
        uint32_t commands = uint32_t(ListOf(buffer).Now().size());
        W32(used, std::max(R32(used), commands * kRecordedBytes));
        return;
    }
    if (!(R8(dev + kDevTilingFlags) & kTilingOn)) {
        GUEST_ORIG(D3DDevice_QueryBufferSpace)(ctx, base);
        return;
    }
    W32(used, 0);
    W32(remaining, R32(dev + kDevRingEnd) - R32(dev + kDevRingBase));
}
#endif

#ifdef SUB_D3DDevice_SetPredication
PPC_EXTERN_FUNC(GUEST_ORIG(D3DDevice_SetPredication));

// (device, tile bits): tile i is 3 << 2i; the draws that follow cover only the selected tiles. The library keeps its
// own fields of it.
PPC_FUNC(GUEST(D3DDevice_SetPredication)) {
    uint32_t dev = uint32_t(ctx.r[3]);
    uint32_t select = uint32_t(ctx.r[4]);
    {
        std::lock_guard lock(g_lock);
        DrainRing(dev);
    }
    GUEST_ORIG(D3DDevice_SetPredication)(ctx, base);
    std::lock_guard lock(g_lock);
    g_tiling.select = select;
    DrainRing(dev);
    g_rings[dev].pred = select;
}
#endif

#ifdef SUB_D3DDevice_SetGammaRamp
// (device, flags, ramp): the library writes the ramp to the display's lookup through the ring, which nothing reads;
// the renderer applies it, through the display curve, as the frame is shown
HLE_FUNC(D3DDevice_SetGammaRamp) {
    std::array<uint16_t, kRampEntries> ramp;
    for (uint32_t i = 0; i < kRampEntries; i++) ramp[i] = R16(a[2] + i * 2);
    std::lock_guard lock(g_lock);
    SendRamp(Backend(), ramp);
    return 0;
}
#endif

// (device, front buffer texture, parameters)
HLE_FUNC(D3DDevice_Swap) {
    app::WaitWhileUnfocused();
    app::SplashFirstFrame();
    app::HandoverSwap();
    {
        std::lock_guard lock(g_lock);
        // another thread may swap while the title writes them
        if (VerticesEnded(a[0])) FlushVertices(a[0]);
        UseCpuFences(a[0]);
        uint32_t front[6] = {};
        bool has_front = false;
        if (a[1]) {
            for (uint32_t i = 0; i < 6; i++) front[i] = R32(a[1] + XDK_Texture_FetchConstant + i * 4);
            if (uint32_t virt = front[1] & 0xFFFFF000) {
                if (uint32_t phys = mem::PhysicalFromVirtual(virt)) {
                    front[1] = phys | (front[1] & 0xFFF);
                    std::memcpy(g_last_front[a[0]].data(), front, sizeof(front));
                    has_front = true;
                }
            }
        }
        if (!has_front) {
            if (auto it = g_last_front.find(a[0]); it != g_last_front.end()) {
                std::memcpy(front, it->second.data(), sizeof(front));
                has_front = true;
                LOG_FIRST(1, "d3d: swap with empty front buffer, reusing last front %08X", front[1] & 0xFFFFF000);
            }
        }
        if (has_front) Backend()->Present(front);
    }
    app::Pace();
    return 0;
}

// The library asks for room in its command ring. Nothing reads the ring, so it starts over; the fence its kick writes
// passes once the commands before it ran.
HLE_FUNC(D3D_MakeSpace) {
    constexpr uint32_t kScratchRing = 0x10000;
    uint32_t dev = a[0];
    {
        std::lock_guard lock(g_lock);
        DrainRing(dev);
    }
    UseCpuFences(dev);
    if (kDevRingBase != xdk::kUnknown) {
        // a device that only records command buffers has no ring: a scratch one, which nothing reads
        if (!R32(dev + kDevRingBase)) {
            W32(dev + kDevRingBase, mem::AllocSystem(kScratchRing));
            W32(dev + kDevRingSegment, kScratchRing);
        }
        uint32_t ring = R32(dev + kDevRingBase);
        uint32_t segment = R32(dev + kDevRingSegment) & ~3u;
        W32(dev + kDevRingSegmentStart, ring);
        W32(dev + kDevRingWrite, ring - 4);
        W32(dev + kDevRingSegmentEnd, ring + segment);
        W32(dev + kDevRingLimit, ring + segment - kRingReserve);
    } else {
        W32(dev + kDevRingWrite, R32(dev + kDevRingSegmentStart) - 4);
    }
    {
        std::lock_guard lock(g_lock);
        ResetRing(dev, R32(dev + kDevRingSegmentStart));
    }
    // the fence the library's kick would have written
    if (XDK_Device_KickFences == 1) W32(dev + kDevFence, R32(dev + kDevFence) + 2);
    uint32_t writeback = R32(dev + kDevWriteback);
    if (writeback) PassFence(writeback, R32(dev + kDevFence) - 2);
    return R32(dev + kDevRingWrite);
}

#ifdef SUB_D3DDevice_BeginCommandBuffer
PPC_EXTERN_FUNC(GUEST_ORIG(D3DDevice_BeginCommandBuffer));

// (device, command buffer, ...): it records from now, what it held before is gone
PPC_FUNC(GUEST(D3DDevice_BeginCommandBuffer)) {
    uint32_t dev = uint32_t(ctx.r[3]);
    uint32_t buffer = uint32_t(ctx.r[4]);
    {
        std::lock_guard lock(g_lock);
        FlushVertices(dev);
        // a recording starts with every constant dirty
        std::lock_guard loads_lock(g_loads_lock);
        g_loads[dev].clear();
    }
    GUEST_ORIG(D3DDevice_BeginCommandBuffer)(ctx, base);
    std::lock_guard lock(g_lock);
    g_buffers[buffer].Clear();
}
#endif

#ifdef SUB_D3DDevice_RunCommandBuffer
// (device, command buffer): what it recorded runs now; the library's packets for it go nowhere
HLE_FUNC(D3DDevice_RunCommandBuffer) {
    Replay(a[0], a[1]);
    return 0;
}
#endif

#ifdef SUB_D3DDevice_GpuLoadShaderConstantF4
// (device, stage 0 vertex 1 pixel, first register, data, float4 count): the GPU loads the constants from memory as
// it reaches this, so the draws after it read the memory as it is when they run; an older load it covers is gone
HLE_FUNC(D3DDevice_GpuLoadShaderConstantF4) {
    uint32_t first = std::min(a[1] * kStageRegs + a[2], 2 * kStageRegs);
    uint32_t count = std::min(a[4], 2 * kStageRegs - first);
    std::vector<GpuLoad>* list = nullptr;
    {
        std::lock_guard lock(g_loads_lock);
        list = &g_loads[a[0]];
    }
    g_has_loads.store(true, std::memory_order_release);
    std::vector<GpuLoad>& loads = *list;
    std::erase_if(loads, [&](const GpuLoad& l) { return l.first >= first && l.first + l.count <= first + count; });
    loads.push_back({first, count, a[3]});
    return 0;
}
#endif

#ifdef SUB_D3DDevice_BeginVertices
// (device, primitive, vertex count, stride): room the title writes the vertices into, 0 for none
HLE_FUNC(D3DDevice_BeginVertices) {
    uint32_t dev = a[0];
    uint32_t bytes = a[2] * a[3];
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    DrainRing(dev);
    uint32_t room = RoomFor(dev, bytes);
    // the title's own end sets the ring write pointer to this: a dword on, so the end shows
    uint32_t ring_at = R32(dev + kDevRingWrite);
    W32(dev + kDevVerticesEnd, ring_at + 4);
    MarkVerticesEndNop(dev, ring_at + 4);
    PendingVertices p;
    gpu::DrawArgs d;
    d.prim = a[1];
    d.count = a[2];
    if (!Snapshot(dev, d, room, bytes, a[3], p.draw)) return room;
    p.buffer = RecordingTo(dev);
    p.ring_at = ring_at;
    p.data = room;
    p.bytes = bytes;
    g_pending[dev] = std::move(p);
    g_pending_count.store(g_pending.size(), std::memory_order_release);
    return room;
}
#endif

#ifdef SUB_D3DDevice_BeginIndexedVertices
// (device, primitive, base vertex, vertex count, index count, index format, stride, index room out, vertex room out):
// as BeginVertices, the title writing the indices too
HLE_FUNC(D3DDevice_BeginIndexedVertices) {
    constexpr uint32_t kIndex32 = 4;  // the format's bit for D3DFMT_INDEX32
    constexpr uint32_t kIndexAlign = 16;
    uint32_t dev = a[0];
    uint32_t stride = a[6];
    bool index32 = a[5] & kIndex32;
    uint32_t bytes = (a[2] + a[3]) * stride;
    uint32_t index_at = (bytes + kIndexAlign - 1) & ~(kIndexAlign - 1);
    uint32_t index_bytes = a[4] * (index32 ? 4 : 2);
    std::lock_guard lock(g_lock);
    FlushVertices(dev);
    DrainRing(dev);
    uint32_t room = RoomFor(dev, index_at + index_bytes);
    W32(a[7], room + index_at);
    W32(a[8], room);
    uint32_t ring_at = R32(dev + kDevRingWrite);
    W32(dev + kDevVerticesEnd, ring_at + 4);
    MarkVerticesEndNop(dev, ring_at + 4);
    PendingVertices p;
    gpu::DrawArgs d;
    d.prim = a[1];
    d.count = a[4];
    d.base_vertex = int32_t(a[2]);
    d.index32 = index32;
    // the title's own big endian indices
    d.index_endian = index32 ? 2 : 1;
    if (!Snapshot(dev, d, room, bytes, stride, p.draw)) return 0;
    p.buffer = RecordingTo(dev);
    p.ring_at = ring_at;
    p.data = room;
    p.bytes = bytes;
    p.index_data = room + index_at;
    p.index_bytes = index_bytes;
    g_pending[dev] = std::move(p);
    g_pending_count.store(g_pending.size(), std::memory_order_release);
    return 0;
}
#endif

#ifdef SUB_D3D_WaitForGpu
// (wait state): a turn of the library's wait on a fence, which gives up once the GPU looks hung; the fences queued
// pass now, so the wait goes on to see them. A fence not queued yet waits for the thread that kicks it, which a turn
// holding g_lock again and again would starve.
HLE_FUNC(D3D_WaitForGpu) {
    thread_local uint32_t passed = UINT32_MAX;
    uint32_t signals = g_signals.load(std::memory_order_acquire);
    if (signals == passed) return 1;
    std::lock_guard lock(g_lock);
    if (g_backend) g_backend->PassSignals();
    passed = signals;
    return 1;
}
#endif

// Builds whose library reads the GPU's registers itself (2417): the reads go, the rest is the library's

#ifdef SUB_D3D_SubmitIndirect
// (device, buffers, count): a segment handed to the GPU's ring and its write pointer register; nothing reads it
HLE_FUNC(D3D_SubmitIndirect) { return 0; }
#endif

#ifdef SUB_D3D_InterruptHandler
PPC_EXTERN_FUNC(GUEST_ORIG(D3D_InterruptHandler));

namespace {

// the block whose word 1 the presentation wait clears
uint32_t WaitFlag(uint32_t dev) { return R32(dev + kDevWriteback + 4); }

// the title's vertical blank callback with {vertical blanks, swaps, 0}, one interrupt at a time
void CallVblank(PPCContext& ctx, uint32_t fn, uint32_t count, uint32_t swaps) {
    static uint32_t data = mem::AllocSystem(12);
    W32(data, count);
    W32(data + 4, swaps);
    W32(data + 8, 0);
    CallGuest(ctx, fn, {data});
}

// a block of callback, count, count at the swap wait's end, swap wait, swaps (2417 to 3529)
[[maybe_unused]] void BlockVblank(PPCContext& ctx, uint32_t dev) {
    XDK_VALUE kCallback = XDK_Device_Vblank;
    const uint32_t kCount = kCallback + 4;
    const uint32_t kSwapAt = kCallback + 8;
    const uint32_t kWait = kCallback + 12;
    const uint32_t kSwaps = kCallback + 16;
    W32(dev + kCount, R32(dev + kCount) + 1);
    int32_t wait = int32_t(R32(dev + kWait));
    if (wait > 0) {
        W32(dev + kWait, uint32_t(--wait));
        if (!wait) {
            W32(WaitFlag(dev) + 4, 0);
            W32(dev + kSwapAt, R32(dev + kCount));
        }
    }
    if (uint32_t fn = R32(dev + kCallback)) CallVblank(ctx, fn, R32(dev + kCount), R32(dev + kSwaps));
}

// (ordinal, first two arguments): a kernel export as the library calls it, its result
[[maybe_unused]] uint32_t CallExport(PPCContext& ctx, uint8_t* base, uint32_t ordinal, uint32_t a0, uint32_t a1) {
    kernel::ExportFn fn = kernel::FindExport(kernel::Library::Kernel, ordinal);
    if (!fn) return 0;
    ctx.r[3] = a0;
    ctx.r[4] = a1;
    ctx.r[5] = 0;
    fn(ctx, base);
    return uint32_t(ctx.r[3]);
}

// a queue of 16 flips {front address, due count} with its read then write index after it (7978 on): due flips leave
// it, one of no address ends the presentation wait; the display base the others set is the host's present
[[maybe_unused]] void QueueVblank(PPCContext& ctx, uint8_t* base, uint32_t dev) {
    constexpr uint32_t kAcquire = 0xB1;  // KfAcquireSpinLock
    constexpr uint32_t kRelease = 0xB4;  // KfReleaseSpinLock
    constexpr uint32_t kSetEvent = 0x9D;  // KeSetEvent
    constexpr uint32_t kEntries = 16;
    XDK_VALUE kQueue = XDK_Device_FlipQueue;
    const uint32_t kRead = kQueue + kEntries * 8;
    const uint32_t kWrite = kRead + 4;
    XDK_VALUE kCount = XDK_Device_VblankCount;
    const uint32_t kTime = kCount + 4;  // the time base at the count
    XDK_VALUE kSwaps = XDK_Device_Swaps;
    uint32_t lock = dev + XDK_Device_VblankLock;
    uint32_t irql = CallExport(ctx, base, kAcquire, lock, 0);
    uint32_t count = R32(dev + kCount) + 1;
    W32(dev + kCount, count);
    W32(dev + kTime, uint32_t(ppc_timebase()));
    for (uint32_t read = R32(dev + kRead); read != R32(dev + kWrite); W32(dev + kRead, ++read)) {
        uint32_t entry = dev + kQueue + (read % kEntries) * 8;
        if (count < R32(entry + 4)) break;
        W32(dev + kSwaps, R32(dev + kSwaps) + 1);
        if (!R32(entry)) W32(WaitFlag(dev) + 4, 0);
    }
    if (uint32_t fn = R32(dev + XDK_Device_VblankCallback)) CallVblank(ctx, fn, count, R32(dev + kSwaps));
    if (XDK_Device_VblankEvent != xdk::kUnknown) {
        CallExport(ctx, base, kSetEvent, dev + XDK_Device_VblankEvent, 1);
    }
    CallExport(ctx, base, kRelease, lock, irql);
}

}  // namespace

// (source, device): the host's interrupt 0 is always a vertical blank, so the display status register is not read
PPC_FUNC(GUEST(D3D_InterruptHandler)) {
    constexpr uint32_t kVerticalBlank = 0;
    if (uint32_t(ctx.r[3]) != kVerticalBlank) {
        GUEST_ORIG(D3D_InterruptHandler)(ctx, base);
        return;
    }
    uint32_t dev = uint32_t(ctx.r[4]);
    if (XDK_Device_FlipQueue != xdk::kUnknown) {
        QueueVblank(ctx, base, dev);
    } else {
        BlockVblank(ctx, dev);
    }
}
#endif

#ifdef SUB_D3D_CreateHardwareThreads
// (device): the device as made without hardware threads, so the library hands them no work and its threads never
// read the GPU's registers; 1 as the library returns then
HLE_FUNC(D3D_CreateHardwareThreads) {
    uint32_t flags = a[0] + XDK_Device_CreateFlags;
    W32(flags, R32(flags) | XDK_Device_NoHardwareThreads);
    return 1;
}
#endif

#ifdef SUB_D3D_InitializeEngines
// (device): the library's interrupt handler is registered as the library does, the RB register copy starts clear and
// fences are the CPU's from the start
PPC_FUNC(GUEST(D3D_InitializeEngines)) {
    constexpr uint32_t kSetInterruptCallback = 0x1D5;  // VdSetGraphicsInterruptCallback
    constexpr uint32_t kRbShadow = 0x28A0;
    uint32_t dev = uint32_t(ctx.r[3]);
    if (kernel::ExportFn set = kernel::FindExport(kernel::Library::Kernel, kSetInterruptCallback)) {
        ctx.r[3] = SYM(D3D_InterruptHandler);
        ctx.r[4] = dev;
        set(ctx, base);
    }
    W32(dev + kRbShadow, 0);
    UseCpuFences(dev);  // nothing reads the rings, so the library's waits for room end at once
    ctx.r[3] = 1;
}
#endif

#ifdef SUB_D3D_SetDefaultRegisters
// (device): XDK 2417's defaults for the register copy, without its reads of the hardware's and its ring packets
HLE_FUNC(D3D_SetDefaultRegisters) {
    constexpr uint32_t kTextureFetches = 26;
    constexpr uint32_t kTextureStride = 0x18;
    constexpr uint32_t kVertexFetches = 18;
    constexpr uint32_t kVertexStride = 8;
    uint32_t dev = a[0];
    W64(dev + 0x2C98, 0xFFFFFFFFull);
    for (uint32_t i = 0; i < kTextureFetches; i++) {
        uint32_t f = dev + 0x480 + i * kTextureStride;
        W32(f, R32(f) & ~3u);
    }
    for (uint32_t i = 0; i < kVertexFetches; i++) {
        uint32_t f = dev + 0x6F0 + i * kVertexStride;
        W32(f, (R32(f) & ~3u) | 1);
    }
    W32(dev + 0x2CFC, 0x20002000);
    W32(dev + 0x2E14, 0x000FF000);
    W32(dev + 0x2DAC, 8);
    W32(dev + 0x2DC4, 0xE);
    W32(dev + 0x2E50, 0xE);
    W32(dev + 0x2E88, 2);
    W32(dev + 0x2D0C, 0x00FFFFFF);
    W32(dev + 0x2D94, 4);
    W32(dev + 0x2E00, 4);
    W32(dev + 0x2E18, 0x000FF100);
    W32(dev + 0x2E54, 0x10);
    W32(dev + 0x2D84, R32(dev + 0x2D84) | 0x80000);
    W32(dev + 0x2D88, R32(dev + 0x2D88) | 0x10000);
    for (uint32_t dirty = 0x10; dirty <= 0x30; dirty += 8) W64(dev + dirty, ~0ull);
    W32(dev + 0x28A8, 0x100);
    W32(dev + 0x28A0, 0);
    return 0;
}
#endif

// Occlusion queries count on the host; other types stay with the library
namespace {
std::unordered_map<uint32_t, uint32_t> g_queries;  // the library's query to its own host slot, kept for life
}

PPC_EXTERN_FUNC(GUEST_ORIG(D3DQuery_Issue));
PPC_EXTERN_FUNC(GUEST_ORIG(D3DQuery_GetData));

// (query, flags): bit 1 begin, bit 0 end
PPC_FUNC(GUEST(D3DQuery_Issue)) {
    uint32_t query = uint32_t(ctx.r[3]);
    uint32_t flags = uint32_t(ctx.r[4]);
    if (R32(query + XDK_Query_Type) != kQueryOcclusion) {
        GUEST_ORIG(D3DQuery_Issue)(ctx, base);
        return;
    }
    std::lock_guard lock(g_lock);
    gpu::Backend* backend = Backend();
    if (flags & 2) {
        uint32_t slot = g_queries.try_emplace(query, uint32_t(g_queries.size())).first->second;
        backend->BeginQuery(slot);
    }
    auto it = g_queries.find(query);
    if (flags & 1 && it != g_queries.end()) backend->EndQuery(it->second);
}

// (query, data, size, flags): S_FALSE while pending
PPC_FUNC(GUEST(D3DQuery_GetData)) {
    uint32_t query = uint32_t(ctx.r[3]);
    uint32_t data = uint32_t(ctx.r[4]);
    if (R32(query + XDK_Query_Type) != kQueryOcclusion) {
        GUEST_ORIG(D3DQuery_GetData)(ctx, base);
        return;
    }
    std::lock_guard lock(g_lock);
    auto it = g_queries.find(query);
    uint32_t samples = 0;
    bool done = it == g_queries.end() || Backend()->QueryResult(it->second, samples);
    if (done && data) W32(data, samples);
    ctx.r[3] = done ? 0 : kHrPending;
}

}  // namespace d3d
