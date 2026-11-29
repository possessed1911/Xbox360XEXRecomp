#pragma once
// AMD FidelityFX Super Resolution 1.02 (EASU + RCAS) pixel-shader implementation.
// Works identically across D3D11 (SM 5.0 DXBC), D3D12 (SM 6.0 DXIL), and Vulkan (SM 6.0 SPIR-V).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace gpu {

struct FsrPassConstants {
    uint32_t con0[4] = {};
    uint32_t con1[4] = {};
    uint32_t con2[4] = {};
    uint32_t con3[4] = {};
};

inline uint32_t FsrFloatBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline void FsrEasuCon(FsrPassConstants& c, float in_w, float in_h, float tex_w, float tex_h, float out_w,
                       float out_h, uint32_t swizzle) {
    c.con0[0] = FsrFloatBits(in_w / out_w);
    c.con0[1] = FsrFloatBits(in_h / out_h);
    c.con0[2] = FsrFloatBits(0.5f * in_w / out_w - 0.5f);
    c.con0[3] = FsrFloatBits(0.5f * in_h / out_h - 0.5f);
    c.con1[0] = FsrFloatBits(1.0f / tex_w);
    c.con1[1] = FsrFloatBits(1.0f / tex_h);
    c.con1[2] = FsrFloatBits(1.0f / tex_w);
    c.con1[3] = FsrFloatBits(-1.0f / tex_h);
    c.con2[0] = FsrFloatBits(-1.0f / tex_w);
    c.con2[1] = FsrFloatBits(2.0f / tex_h);
    c.con2[2] = FsrFloatBits(1.0f / tex_w);
    c.con2[3] = FsrFloatBits(2.0f / tex_h);
    c.con3[0] = FsrFloatBits(0.0f / tex_w);
    c.con3[1] = FsrFloatBits(4.0f / tex_h);
    c.con3[2] = swizzle;
    c.con3[3] = 0;
}

inline void FsrRcasCon(FsrPassConstants& c, float sharpness_stops, float max_val) {
    float sharp = std::exp2(-std::clamp(sharpness_stops, -0.2f, 2.0f));
    c.con0[0] = FsrFloatBits(sharp);
    c.con0[1] = FsrFloatBits(max_val);
    c.con0[2] = 0;
    c.con0[3] = 0;
}

inline const char* kFsr1Hlsl = R"(
cbuffer P : register(b0) { uint4 con0; uint4 con1; uint4 con2; uint4 con3; };
Texture2D<float4> img : register(t0);
SamplerState ls : register(s0);

struct O { float4 p : SV_Position; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2(id & 1, id >> 1);
    o.p = float4(t.x * 2.0 - 1.0, 1.0 - t.y * 2.0, 0.0, 1.0);
    return o;
}

float4 FsrSwizzle(float4 v) {
    float c[6] = {v.x, v.y, v.z, v.w, 0.0, 1.0};
    uint m = con3.z;
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}

void FsrEasuTapF(inout float3 aC, inout float aW, float2 off, float2 dir, float2 len, float lob, float clp, float3 c) {
    float2 v;
    v.x = off.x * dir.x + off.y * dir.y;
    v.y = off.x * (-dir.y) + off.y * dir.x;
    v *= len;
    float d2 = min(dot(v, v), clp);
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

void FsrEasuSetF(inout float2 dir, inout float len, float2 pp, bool biS, bool biT, bool biU, bool biV,
                 float lA, float lB, float lC, float lD, float lE) {
    float w = 0.0;
    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
    if (biT) w = pp.x * (1.0 - pp.y);
    if (biU) w = (1.0 - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;
    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = lenX > 0.0 ? rcp(lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX);
    lenX *= lenX;
    len += lenX * w;
    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = lenY > 0.0 ? rcp(lenY) : 0.0;
    float dirY = lE - lC + lC - lA;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY);
    lenY *= lenY;
    len += lenY * w;
}

float4 fsr_easu(O input) : SV_Target {
    float2 pp = input.p.xy * asfloat(con0.xy) + asfloat(con0.zw);
    float2 fp = floor(pp);
    pp -= fp;
    float2 p0 = fp * asfloat(con1.xy) + asfloat(con1.zw);
    float2 p1 = p0 + asfloat(con2.xy);
    float2 p2 = p0 + asfloat(con2.zw);
    float2 p3 = p0 + asfloat(con3.xy);

    float4 bczzR = img.GatherRed(ls, p0);
    float4 bczzG = img.GatherGreen(ls, p0);
    float4 bczzB = img.GatherBlue(ls, p0);
    float4 ijfeR = img.GatherRed(ls, p1);
    float4 ijfeG = img.GatherGreen(ls, p1);
    float4 ijfeB = img.GatherBlue(ls, p1);
    float4 klhgR = img.GatherRed(ls, p2);
    float4 klhgG = img.GatherGreen(ls, p2);
    float4 klhgB = img.GatherBlue(ls, p2);
    float4 zzonR = img.GatherRed(ls, p3);
    float4 zzonG = img.GatherGreen(ls, p3);
    float4 zzonB = img.GatherBlue(ls, p3);

    float4 bczzL = bczzB * 0.5 + (bczzR * 0.5 + bczzG);
    float4 ijfeL = ijfeB * 0.5 + (ijfeR * 0.5 + ijfeG);
    float4 klhgL = klhgB * 0.5 + (klhgR * 0.5 + klhgG);
    float4 zzonL = zzonB * 0.5 + (zzonR * 0.5 + zzonG);

    float bL = bczzL.x, cL = bczzL.y;
    float iL = ijfeL.x, jL = ijfeL.y, fL = ijfeL.z, eL = ijfeL.w;
    float kL = klhgL.x, lL = klhgL.y, hL = klhgL.z, gL = klhgL.w;
    float oL = zzonL.z, nL = zzonL.w;

    float2 dir = float2(0.0, 0.0);
    float len = 0.0;
    FsrEasuSetF(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);
    FsrEasuSetF(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);
    FsrEasuSetF(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);
    FsrEasuSetF(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);

    float2 dir2 = dir * dir;
    float dirR = dir2.x + dir2.y;
    bool zro = dirR < (1.0 / 32768.0);
    dirR = rsqrt(max(dirR, 1.0 / 32768.0));
    dir = zro ? float2(1.0, 0.0) : dir * dirR;
    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) * rcp(max(abs(dir.x), abs(dir.y)));
    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = rcp(lob);

    float3 min4 = min(min(float3(ijfeR.z, ijfeG.z, ijfeB.z), float3(klhgR.w, klhgG.w, klhgB.w)),
                      min(float3(ijfeR.y, ijfeG.y, ijfeB.y), float3(klhgR.x, klhgG.x, klhgB.x)));
    float3 max4 = max(max(float3(ijfeR.z, ijfeG.z, ijfeB.z), float3(klhgR.w, klhgG.w, klhgB.w)),
                      max(float3(ijfeR.y, ijfeG.y, ijfeB.y), float3(klhgR.x, klhgG.x, klhgB.x)));

    float3 aC = float3(0.0, 0.0, 0.0);
    float aW = 0.0;
    FsrEasuTapF(aC, aW, float2( 0.0, -1.0) - pp, dir, len2, lob, clp, float3(bczzR.x, bczzG.x, bczzB.x));
    FsrEasuTapF(aC, aW, float2( 1.0, -1.0) - pp, dir, len2, lob, clp, float3(bczzR.y, bczzG.y, bczzB.y));
    FsrEasuTapF(aC, aW, float2(-1.0,  1.0) - pp, dir, len2, lob, clp, float3(ijfeR.x, ijfeG.x, ijfeB.x));
    FsrEasuTapF(aC, aW, float2( 0.0,  1.0) - pp, dir, len2, lob, clp, float3(ijfeR.y, ijfeG.y, ijfeB.y));
    FsrEasuTapF(aC, aW, float2( 0.0,  0.0) - pp, dir, len2, lob, clp, float3(ijfeR.z, ijfeG.z, ijfeB.z));
    FsrEasuTapF(aC, aW, float2(-1.0,  0.0) - pp, dir, len2, lob, clp, float3(ijfeR.w, ijfeG.w, ijfeB.w));
    FsrEasuTapF(aC, aW, float2( 1.0,  1.0) - pp, dir, len2, lob, clp, float3(klhgR.x, klhgG.x, klhgB.x));
    FsrEasuTapF(aC, aW, float2( 2.0,  1.0) - pp, dir, len2, lob, clp, float3(klhgR.y, klhgG.y, klhgB.y));
    FsrEasuTapF(aC, aW, float2( 2.0,  0.0) - pp, dir, len2, lob, clp, float3(klhgR.z, klhgG.z, klhgB.z));
    FsrEasuTapF(aC, aW, float2( 1.0,  0.0) - pp, dir, len2, lob, clp, float3(klhgR.w, klhgG.w, klhgB.w));
    FsrEasuTapF(aC, aW, float2( 1.0,  2.0) - pp, dir, len2, lob, clp, float3(zzonR.z, zzonG.z, zzonB.z));
    FsrEasuTapF(aC, aW, float2( 0.0,  2.0) - pp, dir, len2, lob, clp, float3(zzonR.w, zzonG.w, zzonB.w));

    float3 pix = clamp(aC * rcp(max(aW, 1e-6)), min4, max4);
    return FsrSwizzle(float4(max(pix, 0.0), 1.0));
}

float4 fsr_rcas(O input) : SV_Target {
    int2 sp = int2(input.p.xy) - int2(con1.xy);
    int2 mx = int2(con1.zw);
    int2 pN = clamp(sp + int2(0, -1), int2(0, 0), mx);
    int2 pW = clamp(sp + int2(-1, 0), int2(0, 0), mx);
    int2 pC = clamp(sp, int2(0, 0), mx);
    int2 pE = clamp(sp + int2(1, 0), int2(0, 0), mx);
    int2 pS = clamp(sp + int2(0, 1), int2(0, 0), mx);

    float3 b = max(img.Load(int3(pN, 0)).rgb, 0.0);
    float3 d = max(img.Load(int3(pW, 0)).rgb, 0.0);
    float3 e = max(img.Load(int3(pC, 0)).rgb, 0.0);
    float3 f = max(img.Load(int3(pE, 0)).rgb, 0.0);
    float3 h = max(img.Load(int3(pS, 0)).rgb, 0.0);

    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);
    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);
    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);
    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);

    float nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL;
    float range = max(max(bL, dL), max(eL, max(fL, hL))) - min(min(bL, dL), min(eL, min(fL, hL)));
    nz = saturate(abs(nz) * rcp(max(range, 1e-5)));
    nz = -0.5 * nz + 1.0;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));
    // FSR 1.02 fix: clip center tap against 4-neighborhood max to prevent isolated-pixel over-sharpening
    float peak = asfloat(con0.y);
    float3 mn4U = min(mn4, e);
    float3 mx4U = max(mx4, e);
    float3 hitMin = min(mn4U, e) * rcp(max(4.0 * mx4U, 1e-5));
    float3 hitMax = (peak - max(mx4U, e)) * rcp(min(4.0 * mn4U - 4.0 * peak, -1e-5));
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * asfloat(con0.x) * nz;
    float rcpL = rcp(4.0 * lobe + 1.0);
    float3 pix = clamp((lobe * (b + d + f + h) + e) * rcpL, 0.0, peak);
    return float4(pix, 1.0);
}
)";

}  // namespace gpu
