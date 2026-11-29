// the settings file beside the exe
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "core/log.h"
#include "gpu/backend.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
const char* kRenderers[] = {"d3d11", "d3d12", "vulkan"};  // by Renderer

std::filesystem::path File() { return ExeDir() / kGame.settings; }

bool OnWine() { return GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr; }

// "keyboard", "controllerN", both joined by '+', or "none"
std::string PortName(const Port& p) {
    std::string name = p.keyboard ? "keyboard" : "";
    if (p.pad >= 0) name += (name.empty() ? "controller" : "+controller") + std::to_string(p.pad + 1);
    return name.empty() ? "none" : name;
}

// the Windows display language as a console one, English for one the console lacks
uint32_t SystemLanguage() {
    LANGID id = GetUserDefaultUILanguage();
    switch (PRIMARYLANGID(id)) {
        case LANG_JAPANESE: return kJapanese;
        case LANG_GERMAN: return kGerman;
        case LANG_FRENCH: return kFrench;
        case LANG_SPANISH: return kSpanish;
        case LANG_ITALIAN: return kItalian;
        case LANG_KOREAN: return kKorean;
        case LANG_PORTUGUESE: return kPortuguese;
        case LANG_POLISH: return kPolish;
        case LANG_RUSSIAN: return kRussian;
        case LANG_CHINESE: {
            WORD sub = SUBLANGID(id);
            bool simplified = sub == SUBLANG_CHINESE_SIMPLIFIED || sub == SUBLANG_CHINESE_SINGAPORE;
            return simplified ? kChineseSimplified : kChineseTraditional;
        }
        default: return kEnglish;
    }
}

Port ParsePort(const std::string& name, Port fallback) {
    Port p;
    p.keyboard = name.find("keyboard") != std::string::npos;
    if (size_t at = name.find("controller"); at != std::string::npos && at + 10 < name.size()) {
        int n = name[at + 10] - '0';  // the digit after "controller"
        if (n >= 1 && n <= kPorts) p.pad = n - 1;
    }
    return p.keyboard || p.pad >= 0 || name == "none" ? p : fallback;
}

std::string PlayerKey(int port) { return "player" + std::to_string(port + 1); }

// a device sits on one port only, the first that names it; player 1 drives single player, so never empty
void LoadPlayers(const toml::table& t, Settings& s) {
    Port read[kPorts];
    for (int i = 0; i < kPorts; i++) {
        std::string name = t[PlayerKey(i)].value_or(PortName(s.players[i]));
        read[i] = ParsePort(name, s.players[i]);
    }
    for (int i = 0; i < kPorts; i++) {
        for (int j = 0; j < i; j++) {
            if (read[j].keyboard) read[i].keyboard = false;
            if (read[j].pad == read[i].pad) read[i].pad = -1;
        }
    }
    for (int i = 1; i < kPorts && !read[0].keyboard && read[0].pad < 0; i++) std::swap(read[0], read[i]);
    std::copy(std::begin(read), std::end(read), s.players);
}

}  // namespace

Settings& Get() {
    static Settings s;
    return s;
}

Renderer DefaultRenderer() {
    if (OnWine() && gpu::Supported(Renderer::Vulkan)) return Renderer::Vulkan;
    return gpu::Supported(Renderer::D3D12) ? Renderer::D3D12 : Renderer::D3D11;
}

void Load() {
    Settings& s = Get();
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
    for (uint32_t i = 0; i < 3; i++)
        if (mode == kModes[i]) s.display_mode = DisplayMode(i);
    s.width = t["width"].value_or(s.width);
    s.height = t["height"].value_or(s.height);
    s.render_percent = t["render_percent"].value_or(s.render_percent);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.vsync = t["vsync"].value_or(s.vsync);
    s.hdr = t["hdr"].value_or(s.hdr);
    s.hdr_peak_nits = std::clamp(t["hdr_peak_nits"].value_or(s.hdr_peak_nits), 300u, 4000u);
    s.hdr_paper_white = std::clamp(t["hdr_paper_white"].value_or(s.hdr_paper_white), 80u, 500u);
    std::string renderer = t["renderer"].value_or(std::string(kRenderers[uint32_t(s.renderer)]));
    for (uint32_t i = 0; i < 3; i++)
        if (renderer == kRenderers[i]) s.renderer = Renderer(i);
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    s.msaa = t["msaa"].value_or(s.msaa);
    s.fsr = t["fsr"].value_or(s.fsr);
    s.fsr_sharpness = std::min(t["fsr_sharpness"].value_or(s.fsr_sharpness), 120u);
    s.motion_blur = t["motion_blur"].value_or(s.motion_blur);
    s.motion_blur_strength = std::min(t["motion_blur_strength"].value_or(s.motion_blur_strength), 100u);
    s.dof = t["dof"].value_or(s.dof);
    s.dof_strength = std::min(t["dof_strength"].value_or(s.dof_strength), 100u);
    s.async_shaders = t["async_shaders"].value_or(s.async_shaders);
    s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
    s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
    s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
    s.join_ip = t["join_ip"].value_or(s.join_ip);
    s.lan_ip = t["lan_ip"].value_or(s.lan_ip);
    s.gamertag = t["gamertag"].value_or(s.gamertag);
    s.live_signin = t["live_signin"].value_or(s.live_signin);
    s.microphone = t["microphone"].value_or(s.microphone);
    s.push_to_talk = t["push_to_talk"].value_or(s.push_to_talk);
    LoadPlayers(t, s);
    s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
    s.pause_on_focus_loss = t["pause_on_focus_loss"].value_or(s.pause_on_focus_loss);
    s.language = std::min(t["language"].value_or(s.language), uint32_t(kRussian));
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
    audio::SetOutputMode(s.audio_output);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    toml::table t{{"display_mode", kModes[uint32_t(s.display_mode)]},
                  {"width", int64_t(s.width)},
                  {"height", int64_t(s.height)},
                  {"render_percent", int64_t(s.render_percent)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"vsync", s.vsync},
                  {"hdr", s.hdr},
                  {"hdr_peak_nits", int64_t(s.hdr_peak_nits)},
                  {"hdr_paper_white", int64_t(s.hdr_paper_white)},
                  {"renderer", kRenderers[uint32_t(s.renderer)]},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"msaa", int64_t(s.msaa)},
                  {"fsr", s.fsr},
                  {"fsr_sharpness", int64_t(s.fsr_sharpness)},
                  {"motion_blur", s.motion_blur},
                  {"motion_blur_strength", int64_t(s.motion_blur_strength)},
                  {"dof", s.dof},
                  {"dof_strength", int64_t(s.dof_strength)},
                  {"async_shaders", s.async_shaders},
                  {"custom_textures", s.custom_textures},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"join_ip", s.join_ip},
                  {"lan_ip", s.lan_ip},
                  {"gamertag", s.gamertag},
                  {"live_signin", s.live_signin},
                  {"microphone", s.microphone},
                  {"push_to_talk", s.push_to_talk},
                  {"audio_output", int64_t(s.audio_output)},
                  {"pause_on_focus_loss", s.pause_on_focus_loss},
                  {"language", int64_t(s.language)}};
    for (int i = 0; i < kPorts; i++) t.insert(PlayerKey(i), PortName(s.players[i]));
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

namespace {
std::atomic<bool> g_hdr_active{false};
std::atomic<bool> g_hdr_capable{false};
std::atomic<float> g_hdr_max_nits{0.0f};
}  // namespace

HdrInfo GetHdrInfo() {
    return {g_hdr_active.load(std::memory_order_relaxed), g_hdr_capable.load(std::memory_order_relaxed),
            g_hdr_max_nits.load(std::memory_order_relaxed)};
}

void SetHdrInfo(const HdrInfo& info) {
    g_hdr_active.store(info.active, std::memory_order_relaxed);
    g_hdr_capable.store(info.display_capable, std::memory_order_relaxed);
    g_hdr_max_nits.store(info.display_max_nits, std::memory_order_relaxed);
}

void Save() {
    std::ofstream f(File());
    f << Table() << "\n";
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

Mode Desktop() {
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
}

Mode Output() {
    const Settings& s = Get();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

bool Widescreen() {
    // asked per frame and per HUD quad: the desktop mode lookup only runs when the resolution setting changes
    static std::atomic<uint64_t> key{~0ull};
    static std::atomic<bool> wide{true};
    const Settings& s = Get();
    uint64_t k = uint64_t(s.width) << 32 | s.height;
    if (key.exchange(k) != k) {
        Mode m = Output();
        wide = m.width * 2 >= m.height * 3;  // 3:2 or wider
    }
    return wide;
}

// Output for every frame: the desktop mode lookup reads the registry, so it runs again only when the resolution
// setting or the window's monitor changes
Mode CachedOutput() {
    struct Key {
        uint32_t width;
        uint32_t height;
        HMONITOR monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.width, s.height, MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY)};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

float RenderScale(uint32_t guest_height) {
    float h = CachedOutput().height * (Get().render_percent / 100.0f);
    return guest_height ? std::max(h / guest_height, 0.1f) : 1.0f;
}

uint32_t ResolveLanguage(uint32_t setting) {
    uint32_t language = setting ? setting : SystemLanguage();
    const std::vector<uint32_t>& shipped = kGame.languages;
    return std::find(shipped.begin(), shipped.end(), language) != shipped.end() ? language : uint32_t(kEnglish);
}

uint32_t BootLanguage() {
    static const uint32_t language = ResolveLanguage(Get().language);
    return language;
}

namespace {
std::atomic<int32_t> g_cam_vel_x{0};
std::atomic<int32_t> g_cam_vel_y{0};
std::atomic<bool> g_ads_active{false};
constexpr float kVelScale = 10000.0f;
}  // namespace

void AccumCameraVelocity(float vx, float vy) {
    if (vx != 0.0f) g_cam_vel_x.fetch_add(int32_t(std::lround(vx * kVelScale)), std::memory_order_relaxed);
    if (vy != 0.0f) g_cam_vel_y.fetch_add(int32_t(std::lround(vy * kVelScale)), std::memory_order_relaxed);
}

void ConsumeCameraVelocity(float& vx, float& vy) {
    vx = float(g_cam_vel_x.exchange(0, std::memory_order_relaxed)) / kVelScale;
    vy = float(g_cam_vel_y.exchange(0, std::memory_order_relaxed)) / kVelScale;
}

void SetAdsActive(bool active) { g_ads_active.store(active, std::memory_order_relaxed); }

bool IsAdsActive() { return g_ads_active.load(std::memory_order_relaxed); }

}  // namespace app
