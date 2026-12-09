#include "gpu/compiler.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// IUnknown and IStream, which a lean windows.h leaves out
#include <objidl.h>
#include <d3dcompiler.h>
#include <dxcapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

#include "app/app.h"
#include "core/log.h"

namespace gpu {

namespace {

using Microsoft::WRL::ComPtr;

// raise when the translator's output changes for the same microcode
constexpr uint64_t kCacheVersion = 2;
constexpr uint64_t kCheckSeed = 0x5EC0D0C4EC4ull;  // the second source hash, so a key collision is a miss
// by ShaderTarget: 'DXIL', 'DXBC', 'SPRV'
constexpr uint32_t kShaderMagic[kShaderTargets] = {0x4C495844, 0x43425844, 0x56525053};
const wchar_t* const kShaderFiles[kShaderTargets] = {L"shaders.bin", L"shaders_dxbc.bin", L"shaders_spirv.bin"};
constexpr uint64_t kMaxShaderFile = 2ull << 30;  // a bigger file is started over, a whole ReadFile stays under 4 GB

// cache\shaders.bin (shaders_dxbc.bin, shaders_spirv.bin): the header, then a Record and its code per shader as it is
// compiled, by every process sharing the folder; a cut off tail is dropped at the next start
struct FileHeader {
    uint32_t magic;
    uint32_t version;
};
struct Record {
    uint64_t key;
    uint64_t check;
    uint32_t size;
    uint32_t sum;  // low half of Hash64 over the DXIL
};

struct Shaders {
    struct Entry {
        uint64_t check;
        size_t offset;
        uint32_t size;
    };
    std::mutex lock;
    bool opened = false;
    std::vector<uint8_t> data;  // the file's records, then those added this run
    std::unordered_map<uint64_t, Entry> index;
    HANDLE file = INVALID_HANDLE_VALUE;
    ShaderTarget target = ShaderTarget::Dxil;
};

struct Job {
    std::function<void()> run;
    const Wanted* wanted = nullptr;  // a shader build's
    bool later = false;
};

struct Pool {
    std::mutex lock;
    std::condition_variable wake;
    std::deque<Job> first;
    std::deque<Job> jobs;
    bool started = false;
    bool boost_started = false;
    std::atomic<bool> boost_raises{false};  // spare cores: build threads run at normal priority while boosted
    std::atomic<uint64_t> boost_until{0};  // GetTickCount64 the boost ends at
};

// never freed: build threads may still run at exit
Shaders& S(ShaderTarget target) {
    static Shaders* s[kShaderTargets] = {};
    static std::once_flag made;
    std::call_once(made, [] {
        for (size_t i = 0; i < kShaderTargets; i++) {
            s[i] = new Shaders;
            s[i]->target = ShaderTarget(i);
        }
    });
    return *s[size_t(target)];
}
Pool& P() {
    static Pool* p = new Pool;
    return *p;
}

DxcCreateInstanceProc LoadDxc() {
    HMODULE m = LoadLibraryW(L"dxcompiler.dll");
    auto create = m ? reinterpret_cast<DxcCreateInstanceProc>(GetProcAddress(m, "DxcCreateInstance")) : nullptr;
    if (!create) LOGE("dxcompiler.dll was not found beside the exe, shaders cannot be built");
    return create;
}

// one per thread: a compiler is not safe to share
IDxcCompiler3* ThreadCompiler() {
    static DxcCreateInstanceProc create = LoadDxc();
    thread_local ComPtr<IDxcCompiler3> compiler;
    if (!compiler && create) create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler));
    return compiler.Get();
}

bool Compile(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& dxil) {
    IDxcCompiler3* compiler = ThreadCompiler();
    if (!compiler) return false;
    DxcBuffer src{hlsl.data(), hlsl.size(), DXC_CP_UTF8};
    // IEEE strict: no fused or reordered math, so the same microcode rounds the same in every shader, as on the console
    const wchar_t* args[] = {L"-E", L"main", L"-T", profile, L"-HV", L"2021", L"-O3", L"-Gis", L"-Qstrip_debug",
                             L"-Qstrip_reflect"};
    ComPtr<IDxcResult> result;
    if (FAILED(compiler->Compile(&src, args, UINT32(std::size(args)), nullptr, IID_PPV_ARGS(&result)))) {
        return false;
    }
    HRESULT status = E_FAIL;
    result->GetStatus(&status);
    if (FAILED(status)) {
        ComPtr<IDxcBlobUtf8> err;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
        LOGE("shader compile failed: %s", err && err->GetStringLength() ? err->GetStringPointer() : "?");
        return false;
    }
    ComPtr<IDxcBlob> obj;
    result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr);
    if (!obj) return false;
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    dxil.assign(p, p + obj->GetBufferSize());
    return true;
}

// SPIR-V for Vulkan 1.3 with the cbuffers laid out as Direct3D's, SV_Position.w as Direct3D's in pixel shaders, and
// each register kind shifted to where kSpirv* bindings put it
bool CompileSpirv(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& spirv) {
    IDxcCompiler3* compiler = ThreadCompiler();
    if (!compiler) return false;
    DxcBuffer src{hlsl.data(), hlsl.size(), DXC_CP_UTF8};
    std::wstring pass_t = std::to_wstring(kSpirvPassTexture);
    std::wstring pass_s = std::to_wstring(kSpirvPassSampler);
    std::wstring pass_u = std::to_wstring(kSpirvPassStorage);
    std::wstring stage_s = std::to_wstring(kSpirvSamplerBinding);
    const wchar_t* args[] = {L"-spirv", L"-E", L"main", L"-T", profile, L"-HV", L"2021", L"-O3",
                             L"-fspv-target-env=vulkan1.3", L"-fvk-use-dx-layout", L"-fvk-use-dx-position-w",
                             L"-fvk-t-shift", pass_t.c_str(), L"0", L"-fvk-s-shift", pass_s.c_str(), L"0",
                             L"-fvk-u-shift", pass_u.c_str(), L"0", L"-fvk-s-shift", stage_s.c_str(), L"1",
                             L"-fvk-s-shift", stage_s.c_str(), L"2", L"-fvk-s-shift", stage_s.c_str(), L"3"};
    ComPtr<IDxcResult> result;
    if (FAILED(compiler->Compile(&src, args, UINT32(std::size(args)), nullptr, IID_PPV_ARGS(&result)))) {
        return false;
    }
    HRESULT status = E_FAIL;
    result->GetStatus(&status);
    if (FAILED(status)) {
        ComPtr<IDxcBlobUtf8> err;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&err), nullptr);
        LOGE("shader compile failed: %s", err && err->GetStringLength() ? err->GetStringPointer() : "?");
        return false;
    }
    ComPtr<IDxcBlob> obj;
    result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr);
    if (!obj) return false;
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    spirv.assign(p, p + obj->GetBufferSize());
    return true;
}

// FXC at shader model 5 and its default optimization, as level 3 takes far longer on the translated shaders; IEEE
// strict as DXC's -Gis
bool CompileFxc(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& dxbc) {
    char target[16] = {};
    for (size_t i = 0; i + 1 < std::size(target) && profile[i]; i++) target[i] = char(profile[i]);
    UINT flags = D3DCOMPILE_IEEE_STRICTNESS;
    ComPtr<ID3DBlob> obj;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(hlsl.data(), hlsl.size(), nullptr, nullptr, nullptr, "main", target, flags, 0, &obj, &err);
    if (FAILED(hr) || !obj) {
        LOGE("shader compile failed: %s", err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        return false;
    }
    auto* p = static_cast<const uint8_t*>(obj->GetBufferPointer());
    dxbc.assign(p, p + obj->GetBufferSize());
    return true;
}

uint64_t KeyOf(const std::string& hlsl, const wchar_t* profile) {
    uint64_t key = Hash64(hlsl.data(), hlsl.size(), kCacheVersion);
    return Hash64(profile, wcslen(profile) * sizeof(wchar_t), key);
}

uint64_t CheckOf(const std::string& hlsl) { return Hash64(hlsl.data(), hlsl.size(), kCheckSeed); }

bool ReadAll(HANDLE h, std::vector<uint8_t>& out) {
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size) || uint64_t(size.QuadPart) > kMaxShaderFile) return false;
    out.resize(size_t(size.QuadPart));
    DWORD read = 0;
    return out.empty() || (ReadFile(h, out.data(), DWORD(out.size()), &read, nullptr) && read == out.size());
}

// one write at the end of the file, whole, whatever another process appends meanwhile
void Append(HANDLE h, const void* p, size_t n) {
    OVERLAPPED at{};
    at.Offset = at.OffsetHigh = 0xFFFFFFFF;
    DWORD done = 0;
    WriteFile(h, p, DWORD(n), &done, &at);
}

// the good records of s.data indexed; where they end, 0 without a valid header
size_t Index(Shaders& s) {
    FileHeader want{kShaderMagic[size_t(s.target)], uint32_t(kCacheVersion)};
    if (s.data.size() < sizeof(want) || std::memcmp(s.data.data(), &want, sizeof(want)) != 0) return 0;
    size_t good = sizeof(want);
    while (s.data.size() - good >= sizeof(Record)) {
        Record r;
        std::memcpy(&r, s.data.data() + good, sizeof(r));
        size_t at = good + sizeof(r);
        if (r.size > s.data.size() - at || uint32_t(Hash64(s.data.data() + at, r.size)) != r.sum) break;
        s.index[r.key] = {r.check, at, r.size};
        good = at + r.size;
    }
    return good;
}

// under s.lock, at the first look
void Open(Shaders& s) {
    s.opened = true;
    std::filesystem::path path = app::ExeDir() / "cache" / kShaderFiles[size_t(s.target)];
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    s.file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (s.file == INVALID_HANDLE_VALUE) {
        LOGE("shader cache: %s cannot be opened (%lu)", path.string().c_str(), GetLastError());
        return;
    }
    size_t good = ReadAll(s.file, s.data) ? Index(s) : 0;
    if (good < s.data.size() || !good) {
        LARGE_INTEGER end;
        end.QuadPart = LONGLONG(good);
        SetFilePointerEx(s.file, end, nullptr, FILE_BEGIN);
        SetEndOfFile(s.file);
        s.data.resize(good);
    }
    if (!good) {
        s.index.clear();
        FileHeader fh{kShaderMagic[size_t(s.target)], uint32_t(kCacheVersion)};
        Append(s.file, &fh, sizeof(fh));
    }
    LOGR("shader cache %ls: %zu shaders, %.1f MB", kShaderFiles[size_t(s.target)], s.index.size(), good / 1048576.0);
}

void Add(ShaderTarget target, uint64_t key, uint64_t check, const std::vector<uint8_t>& dxil) {
    Record r{key, check, uint32_t(dxil.size()), uint32_t(Hash64(dxil.data(), dxil.size()))};
    Shaders& s = S(target);
    std::lock_guard lock(s.lock);
    size_t at = s.data.size();
    s.data.resize(at + sizeof(r) + r.size);
    std::memcpy(&s.data[at], &r, sizeof(r));
    std::memcpy(&s.data[at + sizeof(r)], dxil.data(), r.size);
    s.index[key] = {check, at + sizeof(r), r.size};
    if (s.file != INVALID_HANDLE_VALUE) Append(s.file, &s.data[at], sizeof(r) + r.size);
}

// shaders before plain jobs, motion variants after the other shaders, then the one a draw asked for last
std::pair<int, uint64_t> Rank(const Job& j) {
    if (!j.wanted) return {0, 0};
    return {j.later ? 1 : 2, j.wanted->load(std::memory_order_relaxed)};
}

// under p.lock
std::function<void()> Take(Pool& p) {
    bool first = !p.first.empty();
    std::deque<Job>& from = first ? p.first : p.jobs;
    auto best = from.begin();
    if (!first) {
        for (auto it = from.begin(); it != from.end(); ++it) {
            if (Rank(*it) > Rank(*best)) best = it;
        }
    }
    std::function<void()> job = std::move(best->run);
    from.erase(best);
    return job;
}

// Pipelines: the thread kept for pipelines, so they never wait behind a shader compile; Boost: one that builds only
// while a title waits on its builds
enum class Builder { Shaders, Pipelines, Boost };

bool Boosted(const Pool& p) { return GetTickCount64() < p.boost_until.load(std::memory_order_relaxed); }

// boosted with cores to spare: every build thread at normal priority, the pipeline thread on shaders too
bool Raised(const Pool& p) { return Boosted(p) && p.boost_raises.load(std::memory_order_relaxed); }

// under p.lock
bool HasWork(const Pool& p, Builder kind) {
    if (kind == Builder::Boost && !Boosted(p)) return false;
    return !p.first.empty() || ((kind != Builder::Pipelines || Raised(p)) && !p.jobs.empty());
}

void Run(Builder kind) {
    SetThreadDescription(GetCurrentThread(), kind == Builder::Pipelines ? L"pipeline build" : L"shader build");
    Pool& p = P();
    int priority = THREAD_PRIORITY_ERROR_RETURN;
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lock(p.lock);
            p.wake.wait(lock, [&] { return HasWork(p, kind); });
            job = Take(p);
        }
        // the game's threads come first: builds only take what they leave, unless the game waits on them
        int want = Raised(p) ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_BELOW_NORMAL;
        if (want != priority) SetThreadPriority(GetCurrentThread(), want);
        priority = want;
        job();
    }
}

// a core in two, past the title's busiest threads; more made the game stutter at full CPU
int BuildThreads() { return std::clamp(int(std::thread::hardware_concurrency()) / 2 - 2, 1, 6); }

constexpr uint64_t kBuildBytes = 256ull << 20;  // a DXC compile's peak memory, with room to spare

// build threads while the title waits: cores past the title's (two on four threads or fewer, so its screen keeps
// moving), no more than free memory holds
int BoostedThreads() {
    int cores = int(std::thread::hardware_concurrency());
    int title_cores = cores <= 4 ? 2 : 1;
    MEMORYSTATUSEX m{sizeof(m)};
    uint64_t by_memory = GlobalMemoryStatusEx(&m) ? m.ullAvailPhys / kBuildBytes : 0;
    return int(std::min<uint64_t>(uint64_t(std::max(cores - title_cores, 0)), by_memory));
}

void Queue(Job job, bool first) {
    Pool& p = P();
    {
        std::lock_guard lock(p.lock);
        if (first) p.first.push_front(std::move(job));
        else p.jobs.push_back(std::move(job));
        if (!p.started) {
            p.started = true;
            int n = BuildThreads();
            for (int i = 0; i < n; i++) std::thread(Run, Builder::Shaders).detach();
            std::thread(Run, Builder::Pipelines).detach();
            LOGR("shader build threads: %d, plus one for pipelines", n);
        }
    }
    // the pipeline thread may be the one woken, so a shader wakes every thread
    p.wake.notify_all();
}

}  // namespace

uint64_t Hash64(const void* data, size_t n, uint64_t seed) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * kMul);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * kMul;
        h ^= h >> 29;
    }
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h = (h ^ tail) * kMul;
    return h ^ (h >> 32);
}

HlslKey KeyHlsl(const std::string& hlsl, const wchar_t* profile) { return {KeyOf(hlsl, profile), CheckOf(hlsl)}; }

bool FindHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code, ShaderTarget target) {
    return FindDxil(KeyHlsl(hlsl, profile), code, target);
}

bool FindDxil(const HlslKey& k, std::vector<uint8_t>& code, ShaderTarget target) {
    Shaders& s = S(target);
    std::lock_guard lock(s.lock);
    if (!s.opened) Open(s);
    auto it = s.index.find(k.key);
    if (it == s.index.end() || it->second.check != k.check) return false;
    const uint8_t* p = s.data.data() + it->second.offset;
    code.assign(p, p + it->second.size);
    return true;
}

bool CompileHlsl(const std::string& hlsl, const wchar_t* profile, std::vector<uint8_t>& code, ShaderTarget target) {
    if (FindHlsl(hlsl, profile, code, target)) return true;
    bool made = false;
    if (target == ShaderTarget::Dxbc) made = CompileFxc(hlsl, profile, code);
    if (target == ShaderTarget::Dxil) made = Compile(hlsl, profile, code);
    if (target == ShaderTarget::Spirv) made = CompileSpirv(hlsl, profile, code);
    if (!made) return false;
    Add(target, KeyOf(hlsl, profile), CheckOf(hlsl), code);
    return true;
}

void Post(std::function<void()> job, bool first) { Queue(Job{std::move(job)}, first); }

void Want(Wanted& wanted) {
    uint64_t now = GetTickCount64();
    if (wanted.load(std::memory_order_relaxed) != now) wanted.store(now, std::memory_order_relaxed);
}

void PostShader(std::function<void()> job, const Wanted& wanted, bool later) {
    Queue(Job{std::move(job), &wanted, later}, false);
}

void BoostBuilds(uint32_t ms) {
    Pool& p = P();
    bool waking = false;
    {
        std::lock_guard lock(p.lock);
        waking = !Boosted(p);
        p.boost_until = GetTickCount64() + ms;
        if (!p.boost_started) {
            p.boost_started = true;
            // the shader threads and the pipeline thread already run
            int boosted = BoostedThreads();
            int extra = std::max(boosted - BuildThreads() - 1, 0);
            p.boost_raises = boosted >= BuildThreads() + 1;
            for (int i = 0; i < extra; i++) std::thread(Run, Builder::Boost).detach();
            LOGR("shader build threads: %d more while the title waits on its builds%s", extra,
                 p.boost_raises ? ", at normal priority" : "");
        }
    }
    if (waking) p.wake.notify_all();
}

}  // namespace gpu
