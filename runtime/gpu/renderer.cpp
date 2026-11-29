// Which renderer draws: the one the setting names, Direct3D 12 for a title that extends it, and whether the GPU has
// what each one needs
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_1.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <iterator>
#include <mutex>
#include <string>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/ext.h"
#include "gpu/vulkan_api.h"
#include "kernel/kernel.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

constexpr wchar_t kNoRenderer[] =
    L"No renderer could be started. "
    L"Make sure your graphics card supports Direct3D 12, Direct3D 11 or Vulkan and its driver is up to date.";

// a renderer's check: whether it runs, and what was found
struct Check {
    bool ok = false;
    std::string found;
};

// the adapter the renderers ask for first: the dedicated GPU on hybrid laptops; null for a software one
ComPtr<IDXGIAdapter1> HardwareAdapter(std::string& name) {
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f6)))) return nullptr;
    if (FAILED(f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) {
        return nullptr;
    }
    DXGI_ADAPTER_DESC1 ad{};
    adapter->GetDesc1(&ad);
    if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) return nullptr;
    char text[128] = {};
    WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, text, int(sizeof(text)) - 1, nullptr, nullptr);
    name = text;
    return adapter;
}

// what the Direct3D 12 renderer uses: feature level 11_0, DXIL (shader model 6.0), and resource binding tier 2 for
// its tables of 32 samplers per stage
Check CheckD3D12() {
    Check c;
    std::string name;
    ComPtr<IDXGIAdapter1> adapter = HardwareAdapter(name);
    ComPtr<ID3D12Device> dev;
    if (!adapter || FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) {
        c.found = "no feature level 11_0 device";
        return c;
    }
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_0};
    bool dxil = SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                sm.HighestShaderModel >= D3D_SHADER_MODEL_6_0;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o{};
    dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o));
    bool tier = o.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_2;
    c.ok = dxil && tier;
    char text[192];
    std::snprintf(text, sizeof(text), "%s, shader model 6.0 %s, binding tier %d", name.c_str(), dxil ? "yes" : "no",
                  int(o.ResourceBindingTier));
    c.found = text;
    return c;
}

// what the Direct3D 11 renderer uses: feature level 11_0, constant buffers bound by offset and dynamic buffers
// written without overwriting what the GPU reads
Check CheckD3D11() {
    Check c;
    std::string name;
    ComPtr<IDXGIAdapter1> adapter = HardwareAdapter(name);
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    ComPtr<ID3D11Device> dev;
    D3D_DRIVER_TYPE type = adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
    if (FAILED(D3D11CreateDevice(adapter.Get(), type, nullptr, 0, levels, UINT(std::size(levels)), D3D11_SDK_VERSION,
                                 &dev, nullptr, nullptr))) {
        c.found = "no feature level 11_0 device";
        return c;
    }
    D3D11_FEATURE_DATA_D3D11_OPTIONS o{};
    dev->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &o, sizeof(o));
    c.ok = o.ConstantBufferOffsetting && o.MapNoOverwriteOnDynamicConstantBuffer && o.MapNoOverwriteOnDynamicBufferSRV;
    char text[192];
    std::snprintf(text, sizeof(text), "%s, offsets %d, no overwrite maps %d %d", name.c_str(),
                  int(o.ConstantBufferOffsetting), int(o.MapNoOverwriteOnDynamicConstantBuffer),
                  int(o.MapNoOverwriteOnDynamicBufferSRV));
    c.found = text;
    return c;
}

// what the Vulkan renderer uses (VulkanUsable), on the device it would pick
Check CheckVulkan() {
    Check c;
    VkInstance instance = LoadVulkan() ? CreateVulkanInstance() : VK_NULL_HANDLE;
    if (!instance) {
        c.found = "no Vulkan 1.3";
        return c;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance, &n, devices.data());
    int best = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        std::string missing;
        bool usable = VulkanUsable(pd, missing);
        int rank = VulkanDeviceRank(p.deviceType);
        if ((usable && !c.ok) || (usable == c.ok && rank > best)) {
            best = rank;
            c.ok = usable;
            char text[256];
            std::snprintf(text, sizeof(text), "%s, Vulkan %u.%u%s%s", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
                          VK_API_VERSION_MINOR(p.apiVersion), usable ? "" : ", lacks ", missing.c_str());
            c.found = text;
        }
    }
    if (devices.empty()) c.found = "no Vulkan device";
    vkDestroyInstance(instance, nullptr);
    return c;
}

// by app::Renderer
const Check& Checked(app::Renderer r) {
    static Check checks[3];
    static std::once_flag done[3];
    std::call_once(done[uint32_t(r)], [r] {
        if (r == app::Renderer::D3D12) checks[uint32_t(r)] = CheckD3D12();
        if (r == app::Renderer::D3D11) checks[uint32_t(r)] = CheckD3D11();
        if (r == app::Renderer::Vulkan) checks[uint32_t(r)] = CheckVulkan();
    });
    return checks[uint32_t(r)];
}

}  // namespace

bool Supported(app::Renderer r) { return Checked(r).ok; }

void LogSupport() {
    for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
        const Check& c = Checked(r);
        LOGR("Renderer: %s %s (%s)", app::RendererName(r), c.ok ? "supported" : "not supported", c.found.c_str());
    }
}

app::Renderer Renderer(app::Renderer setting) {
    return (g_extension && g_extension->RequiresD3D12()) ? app::Renderer::D3D12 : setting;
}

std::unique_ptr<Backend> CreateRenderer(app::Renderer setting) {
    switch (Renderer(setting)) {
        case app::Renderer::D3D12: return CreateBackend();
        case app::Renderer::D3D11: return CreateD3D11Backend();
        case app::Renderer::Vulkan: return CreateVulkanBackend();
        default: return nullptr;
    }
}

void NoRenderer() {
    LOGE("Renderer: none could be started");
    // no owner window: this runs on the title's thread and the window may already be fullscreen over the box
    MessageBoxW(nullptr, kNoRenderer, app::kGame.short_title, MB_ICONERROR | MB_TOPMOST);
    kernel::Shutdown(1);
}

}  // namespace gpu
