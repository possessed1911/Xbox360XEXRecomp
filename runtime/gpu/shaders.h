#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Xenos shader microcode to HLSL. Registers the HLSL reads: b0 the stage's float constants, b1 FlowConstants,
// b2 DrawConstants, b3 a VertexFetchConstant per ShaderInfo::fetches, t0 and s0 up a texture and sampler per
// ShaderInfo::textures, t0 space1 the draw's vertex bytes. SPIR-V moves them where Vulkan's sets hold them: the pixel
// stage's floats to kSpirvPixelFloats and the vertex bytes to t0 space0, both in set 0, and each stage's textures and
// samplers into set 1 (vertex) or 2 (pixel)
namespace gpu {

enum class ShaderStage : uint8_t { Vertex, Pixel };
// what a renderer's compiler makes of the HLSL: DXIL for Direct3D 12, DXBC for Direct3D 11, SPIR-V for Vulkan
enum class ShaderTarget : uint8_t { Dxil, Dxbc, Spirv };
constexpr size_t kShaderTargets = 3;
constexpr uint32_t kDxbcSamplers = 16;  // Direct3D 11's sampler slots per stage
constexpr uint32_t kDxbcVertexSlot = 32;  // DXBC: the vertex bytes' texture slot, past every texture
// SPIR-V bindings, as the compiler shifts each register kind: space 0 holds b from binding 0 and t, s and u past them
// (a draw's vertex bytes, a pass's views, samplers and buffers); spaces 1 up hold t from 0 and s from
// kSpirvSamplerBinding
constexpr uint32_t kSpirvPixelFloats = 6;     // the pixel stage's b0
constexpr uint32_t kSpirvVertexBinding = 16;  // t0 space0, the vertex bytes
constexpr uint32_t kSpirvPassTexture = 16;    // t0 space0 of a pass
constexpr uint32_t kSpirvPassSampler = 32;    // s0 space0 of a pass
constexpr uint32_t kSpirvPassStorage = 48;    // u0 space0 of a pass
constexpr uint32_t kSpirvSamplerBinding = 64;  // s0 of spaces 1 up

// the instruction's own filters, else the fetch constant's
inline constexpr uint8_t kFilterFromFetch = 3;
inline constexpr uint8_t kAnisoFromFetch = 7;

// a texture the shader samples: one texture and one sampler slot each
struct TextureBinding {
    uint8_t fetch = 0;      // texture fetch constant
    uint8_t dimension = 0;  // xenos::Dimension
    uint8_t mag = kFilterFromFetch;
    uint8_t min = kFilterFromFetch;
    uint8_t mip = kFilterFromFetch;
    uint8_t aniso = kAnisoFromFetch;
};

// a vertex fetch instruction; the draw fills its VertexFetchConstant from the declaration element naming address
struct VertexFetch {
    uint16_t address = 0;  // instruction index, what the shader container's elements name
    uint8_t fetch = 0;     // vertex fetch constant as compiled
    uint8_t dst = 0;       // register
    bool anywhere = false;  // at an index the shader computed, not its own
};

struct ShaderInfo {
    std::vector<TextureBinding> textures;
    std::vector<VertexFetch> fetches;
    uint32_t exports = 0;  // vertex: interpolators written, pixel: colour targets
    bool writes_depth = false;
    bool kills = false;
    bool memexport = false;  // left out
    bool fetch_anywhere = false;  // vertex: a fetch reads at an index the shader computed, not its own
    uint32_t unknown = 0;    // instructions not understood, translated as zero
    uint64_t constants[2] = {};  // a bit per two float constants read, all when read relative
    uint64_t fetch_blocks = 0;  // a bit per 32-byte block covering each texture fetch constant in textures
    // DXBC: each texture's sampler slot, textures of one fetch constant sharing one past kDxbcSamplers
    std::vector<uint8_t> sampler_slots;
};

struct ShaderOptions {
    // vertex: export register to interpolator, how the pixel shader links its inputs
    uint8_t export_map[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    int8_t vpos_reg = -1;  // pixel: register the shader reads VPOS and VFACE from, -1 none
    bool alpha_test = false;
    uint8_t tex_flags[32] = {};  // per ShaderInfo::textures entry, an extension's (Extension::Sampled)
    bool flat[32] = {};  // per ShaderInfo::textures entry: a 3D or stacked fetch whose texture is 2D, sampled as 2D
    bool stacked[32] = {};  // per ShaderInfo::textures entry: a 3D/stacked fetch whose texture is a 2D array
    bool motion = false;  // also the previous position and a motion vector into colour target kMotionTarget
    bool sampler_heap = false;  // samplers picked from the whole heap by DrawConstants' slots
};
constexpr uint32_t kSamplerHeapSlots = 2048;  // D3D12's most shader visible samplers
constexpr uint32_t kMotionTarget = 4;  // past the title's four


// a pixel shader's set greater (or equal) of one value against a register its last 2D fetches from a flagged texture
// wrote, or of that register against the value, after a getWeights of a flagged texture: a percentage closer filter's
// compare, as ShaderHooks::Compare sees it
struct CompareSite {
    uint32_t texture = 0;  // ShaderInfo::textures index of the fetches
    uint8_t flags = 0;     // ShaderOptions::tex_flags
    std::string sampler;
    std::string coords;  // float3, the last of those fetches' coordinates
    std::string value;   // float, what the fetched values are compared against
    bool flipped = false;  // lit where a fetched value is above value, not at or below it
    bool stacked = false;  // the texture is a Texture2DArray, not a Texture2D
};

// what a renderer extension adds to every translated shader
struct ShaderHooks {
    virtual ~ShaderHooks() = default;
    // the Draw cbuffer's line for DrawConstants::ext
    virtual std::string Constants() const { return "    float4 g_ext;\n"; }
    // pixel shader static declarations before Run()
    virtual std::string Globals() const { return {}; }
    // after a fetch from texture i with the flags Sampled gave it: the result in ft
    virtual std::string Fetched(uint32_t /*i*/, uint8_t /*flags*/) const { return {}; }
    // a float4 in place of a CompareSite's compare, which may read g_pixel; empty keeps it
    virtual std::string Compare(const CompareSite&) const { return {}; }
    // ahead of a shader whose compare Compare replaced
    virtual std::string Helpers() const { return {}; }
    // the vertex position in pos before the host maps it
    virtual std::string Position() const { return {}; }
    // the colours in oC[0..3] before the alpha test
    virtual std::string Output() const { return {}; }
};
inline const ShaderHooks* g_shader_hooks = nullptr;

// DXBC also reads b4, a uint4 per four textures: each texture's swizzle, 3 bits per component as the fetch
// constant numbers them, which Direct3D 11's views can't apply
std::string TranslateShader(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt,
                            ShaderInfo& info, ShaderTarget target = ShaderTarget::Dxil);

// what a pixel shader's first instruction fetches its first texture at: an interpolator and two of its components, reg
// -1 when that instruction is no such fetch. A ray tracer runs a draw's alpha test on that texture alone
struct FirstFetch {
    int8_t reg = -1;
    uint8_t x = 0;
    uint8_t y = 1;
};
FirstFetch FindFirstFetch(const uint32_t* code, size_t dwords);

// b1, shared by both stages: one bool bank of 256 and 32 loop constants (count, start, step bytes)
struct FlowConstants {
    uint32_t bools[8];
    uint32_t loops[32];
};

// b2
struct DrawConstants {
    float ndc_scale[4];   // the title's viewport over the host target, xyz
    float ndc_offset[4];  // times w
    uint32_t alpha_func;  // compare function, 0 never to 7 always
    float alpha_ref;
    float vpos_scale;  // title pixels per host pixel
    uint32_t vtx_fmt;  // PA_CL_VTE_CNTL bits 8 to 10: xy and z already divided by w, w given as w (clear: 1/w)
    float ext[4];      // a renderer extension's, declared by ShaderHooks::Constants
    float clip[6][4];  // the user clip planes PA_CL_CLIP_CNTL enables, 0 for the others
    int32_t base_vertex;  // added to each index before the shader sees it, as on the console
    float input_shift;    // host pixels a pixel shader reads its inputs up and left of its centre
    uint32_t resolved_ps;  // pixel textures that are resolves, a bit each
    float resolve_shift;   // host texels those are sampled back by, so a texel reads where the console's would
    uint32_t vs_samplers[32];  // each texture's sampler in the heap, with ShaderOptions::sampler_heap
    uint32_t ps_samplers[32];
    uint32_t point_ps;  // of resolved_ps, those sampled point filtered
    uint32_t unused[3];  // cbuffer arrays start on 16 bytes
};

// b3, per fetch instruction
struct VertexFetchConstant {
    uint32_t address;  // byte offset of the element in vertex 0
    uint32_t stride;   // bytes
    uint32_t format;   // xenos::TexFormat, kFetchSigned, kFetchInteger, endian from bit 8, exponent adjust from bit 10
    uint32_t swizzle;  // 3 bits per component: 0 to 3 a fetched component, 4 zero, 5 one
};
enum : uint32_t { kFetchSigned = 1 << 6, kFetchInteger = 1 << 7 };

}  // namespace gpu
