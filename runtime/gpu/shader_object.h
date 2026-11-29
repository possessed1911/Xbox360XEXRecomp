#pragma once
// The title's shaders outlive the renderer that draws them: a renderer swap keeps every Shader and what each renderer
// built for it
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpu/shaders.h"

namespace gpu {

// a renderer's own data for a shader, its variants among them
struct ShaderHost {
    virtual ~ShaderHost() = default;
};

struct Shader {
    ShaderStage stage;
    std::vector<uint32_t> code;
    uint64_t hash = 0;  // of code
    ShaderInfo info;  // default options: what the title's Direct3D links and fetches by
    std::unique_ptr<ShaderHost> host[kShaderTargets];  // by ShaderTarget, set by the renderer's Adopt
};

// the title's microcode in host order, kept for the title's life; hlsl gets its translation at default options
Shader* NewShader(ShaderStage stage, const uint32_t* code, size_t dwords, std::string& hlsl);
// each shader so far with its translation at default options, for a renderer started after a swap
void ForEachShader(const std::function<void(Shader&, const std::string& hlsl)>& f);

}  // namespace gpu
