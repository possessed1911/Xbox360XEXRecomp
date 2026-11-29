#pragma once
// Pre-HUD post-process effects (Autofocus Background Depth of Field + Camera Motion Blur).
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace gpu {

struct PostProcessConstants {
    float vel_dof[4] = {};     // x: vel_x, y: vel_y, z: dof_strength (0..1), w: near_cutoff
    float size[4] = {};        // x: inv_w, y: inv_h, z: max_dof_px, w: has_depth (0 or 1)
    float depth_size[4] = {};  // x: depth_w, y: depth_h, z: reversed_z (1=ds, 0=resolved), w: 0
};

inline void FillPostProcessConstants(PostProcessConstants& c, uint32_t w, uint32_t h, uint32_t depth_w,
                                     uint32_t depth_h, bool has_depth, bool reversed_z, float vel_x, float vel_y,
                                     uint32_t motion_blur_strength, bool motion_blur, uint32_t dof_strength,
                                     bool dof) {
    float mb = motion_blur ? (float(std::min(motion_blur_strength, 100u)) / 100.0f) : 0.0f;
    float df = dof ? (float(std::min(dof_strength, 100u)) / 100.0f) : 0.0f;
    // Scale camera turn velocity into UV-space blur length, clamped to avoid excessive smearing
    float max_vel = 0.045f * mb;
    float vx = std::clamp(vel_x * 0.025f * mb, -max_vel, max_vel);
    float vy = std::clamp(vel_y * 0.025f * mb, -max_vel, max_vel);
    c.vel_dof[0] = vx;
    c.vel_dof[1] = vy;
    c.vel_dof[2] = df;
    c.vel_dof[3] = 0.992f;  // reversed-Z near cutoff to keep first-person weapon sharp
    c.size[0] = w > 0 ? 1.0f / float(w) : 0.0f;
    c.size[1] = h > 0 ? 1.0f / float(h) : 0.0f;
    c.size[2] = 28.0f * std::max(float(h) / 720.0f, 1.0f);
    c.size[3] = has_depth ? 1.0f : 0.0f;
    c.depth_size[0] = float(depth_w);
    c.depth_size[1] = float(depth_h);
    c.depth_size[2] = reversed_z ? 1.0f : 0.0f;
    c.depth_size[3] = 0.0f;
}

inline constexpr const char* kPostProcessHlsl = R"(
cbuffer P : register(b0) {
    float4 pp_vel_dof;
    float4 pp_size;
    float4 pp_depth_size;
};

Texture2D<float4> pp_color : register(t0);
#ifdef MSAA_DEPTH
Texture2DMS<float> pp_depth : register(t1);
#else
Texture2D<float> pp_depth : register(t1);
#endif
SamplerState pp_ls : register(s0);

struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

VsOut vs(uint id : SV_VertexID) {
    VsOut o;
    float2 uv = float2(id & 1, id >> 1);
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

float SampleDepth(float2 uv) {
    if (pp_size.w < 0.5) return 0.5;
    int2 c = clamp(int2(uv * pp_depth_size.xy), int2(0, 0), int2(pp_depth_size.xy) - 1);
#ifdef MSAA_DEPTH
    float raw = pp_depth.Load(c, 0);
#else
    float raw = pp_depth.Load(int3(c, 0));
#endif
    return (pp_depth_size.z > 0.5) ? raw : (1.0 - raw);
}

float4 post_process(VsOut i) : SV_Target {
    float4 base = pp_color.SampleLevel(pp_ls, i.uv, 0);
    float3 col = base.rgb;
    float d = SampleDepth(i.uv);

    // 1. Camera-rotation directional Motion Blur
    float2 vel = pp_vel_dof.xy;
    if (dot(vel, vel) > 1e-8) {
        if (pp_size.w > 0.5 && d > pp_vel_dof.w) vel *= 0.45;
        float3 mb_acc = 0.0;
        float mb_w = 0.0;
        [unroll]
        for (int k = 0; k < 8; k++) {
            float t = (float(k) / 7.0) - 0.5;
            float w = 1.0 - abs(t);
            float2 tuv = clamp(i.uv + vel * t, float2(0.001, 0.001), float2(0.999, 0.999));
            mb_acc += pp_color.SampleLevel(pp_ls, tuv, 0).rgb * w;
            mb_w += w;
        }
        col = mb_acc / max(mb_w, 1e-4);
    }

    // 2. Consistent ADS Depth of Field (sharp center sight picture, smooth peripheral bokeh blur)
    if (pp_vel_dof.z > 0.001) {
        float2 delta = i.uv - float2(0.5, 0.5);
        delta.x *= 1.25;
        float radial = smoothstep(0.12, 0.42, length(delta));
        float coc = radial * pp_vel_dof.z;
        if (coc > 0.01) {
            static const float2 kDisc[12] = {
                float2(-0.326, -0.406), float2(-0.840, -0.074), float2(-0.696,  0.457),
                float2(-0.203,  0.621), float2( 0.962, -0.195), float2( 0.473, -0.480),
                float2( 0.519,  0.767), float2( 0.185, -0.893), float2( 0.507,  0.064),
                float2( 0.896,  0.412), float2(-0.322, -0.933), float2(-0.792, -0.598)
            };
            float2 radius = coc * pp_size.z * pp_size.xy;
            float3 acc = col;
            float wsum = 1.0;
            [unroll]
            for (int k = 0; k < 12; k++) {
                float2 tuv = clamp(i.uv + kDisc[k] * radius, float2(0.001, 0.001), float2(0.999, 0.999));
                acc += pp_color.SampleLevel(pp_ls, tuv, 0).rgb;
                wsum += 1.0;
            }
            col = acc / wsum;
        }
    }

    return float4(col, base.a);
}
)";

}  // namespace gpu
