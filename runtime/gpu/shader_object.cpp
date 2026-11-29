#include "gpu/shader_object.h"

#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/compiler.h"

namespace gpu {
namespace {

std::vector<std::unique_ptr<Shader>> g_shaders;  // the title's Direct3D makes them under its lock

}  // namespace

Shader* NewShader(ShaderStage stage, const uint32_t* code, size_t dwords, std::string& hlsl) {
    auto s = std::make_unique<Shader>();
    s->stage = stage;
    s->code.assign(code, code + dwords);
    s->hash = Hash64(code, dwords * 4);
    hlsl = TranslateShader(stage, code, dwords, ShaderOptions{}, s->info);
    uint64_t fetch_blocks = 0;
    for (const TextureBinding& t : s->info.textures) {
        uint32_t first = t.fetch * 24;
        for (uint32_t b = first / 32; b <= (first + 23) / 32; b++) fetch_blocks |= 1ull << b;
    }
    s->info.fetch_blocks = fetch_blocks;
    if (s->info.unknown) LOGR("shader: %u instructions not understood", s->info.unknown);
    if (s->info.memexport) LOGR("shader: memory export left out");
    g_shaders.push_back(std::move(s));
    return g_shaders.back().get();
}

const ShaderInfo* GetShaderInfo(const Shader* s) { return s ? &s->info : nullptr; }

void ForEachShader(const std::function<void(Shader&, const std::string& hlsl)>& f) {
    for (const std::unique_ptr<Shader>& s : g_shaders) {
        ShaderInfo info;
        f(*s, TranslateShader(s->stage, s->code.data(), s->code.size(), ShaderOptions{}, info));
    }
}

Shader* Backend::CreateShader(ShaderStage stage, const uint32_t* code, size_t dwords) {
    std::string hlsl;
    Shader* s = NewShader(stage, code, dwords, hlsl);
    Adopt(*s, hlsl);
    return s;
}

}  // namespace gpu
