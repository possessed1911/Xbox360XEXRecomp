#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "app/app.h"
#include "gpu/shader_object.h"
#include "gpu/state.h"

namespace gpu {

constexpr uint32_t kQuerySlots = 4096;  // occlusion query numbers wrap at this

// what the title's Direct3D hands the renderer: CreateShader and Info on the title's thread, the rest in order on the
// render thread once Threaded wraps it; calls other than Info come one at a time
class Backend {
public:
    virtual ~Backend() = default;
    // the title's back buffer size, the output window may differ
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    // the title's microcode in host order, kept for the title's life whichever renderer draws it; State::ps may be
    // null for depth only draws
    Shader* CreateShader(ShaderStage stage, const uint32_t* code, size_t dwords);
    const ShaderInfo& Info(const Shader* s) const { return s->info; }
    // each shader CreateShader made, with its HLSL at default options: the renderer sets its ShaderHost
    virtual void Adopt(Shader& /*s*/, const std::string& /*hlsl*/) {}
    virtual void Draw(const State& s, const DrawArgs& a) = 0;
    // count draws in order, which the renderer may record on several threads; get fills draw i, once each, in order.
    // finish, when given, completes draw i's own state on whichever thread draws it, right before it
    using DrawSource = std::function<void(size_t, const State*&, const DrawArgs*&)>;
    using DrawFinish = std::function<void(size_t)>;
    // whether DrawBatch records on several threads now, so gathering draws for it pays
    virtual bool BatchesDraws() const { return false; }
    virtual void DrawBatch(size_t count, const DrawSource& get, const DrawFinish& finish = {}) {
        for (size_t i = 0; i < count; i++) {
            const State* s = nullptr;
            const DrawArgs* a = nullptr;
            get(i, s, a);
            if (finish) finish(i);
            Draw(*s, *a);
        }
    }
    // Multi-lane draw batch where the caller steps per-lane state instead of materializing all count States upfront.
    // DrawBatchLanes returns the worker lane count (>= 2 to use DrawBatchRun, else 1).
    virtual size_t DrawBatchLanes(size_t /*count*/) const { return 1; }
    virtual void DrawBatchRun(size_t count, size_t /*lanes*/,
                              const std::function<const State*(size_t)>& prepare_state,
                              const std::function<void(size_t lane, size_t first, size_t end)>& record_lane) {
        (void)prepare_state;
        record_lane(0, 0, count);
    }
    // flags kClear*; rect in the target's pixels, null for the whole target, either within the scissor
    virtual void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
                       const Rect* rect) = 0;
    virtual void Resolve(const State& s, const ResolveArgs& r) = 0;
    // the title copies a texture through guest memory, which holds no resolve the renderer keeps; with no destination
    // the title's CPU reads src from now on, so resolves to it land in guest memory
    virtual void Copy(const CopyArgs&) {}
    // front: the frame buffer's texture fetch constant, host order
    virtual void Present(const uint32_t front[6]) = 0;
    // the title's gamma ramp for the frames presented from now: red, green, blue, 256 entries each, host order
    virtual void SetGamma(const uint16_t* /*ramp*/) {}
    // occlusion: pixels passing between Begin and End, false while the GPU is not past them; the caller numbers them
    virtual void BeginQuery(uint32_t query) = 0;
    virtual void EndQuery(uint32_t query) = 0;
    virtual bool QueryResult(uint32_t query, uint32_t& samples) = 0;
    // a big endian fence stored at where once the commands before have run, as the GPU writes one; never lowered
    virtual void Signal(uint32_t* where, uint32_t value) { *where = value; }
    // the title waits on a fence: every one signalled so far passes now
    virtual void PassSignals() {}
    // job runs on the renderer after the commands before it, with the fences passed by then; it may read the title's
    // fenced buffers, so a fence wait waits for it
    virtual void Run(std::function<void(Backend&, uint64_t)> job) { job(*this, 0); }
    // the GPU was removed, hung or reset: nothing drawn shows again; any thread
    virtual bool Lost() { return false; }
};

std::unique_ptr<Backend> CreateBackend();  // Direct3D 12
std::unique_ptr<Backend> CreateD3D11Backend();
std::unique_ptr<Backend> CreateVulkanBackend();
// the renderer a setting gets: always Direct3D 12 with an extension, which is written for it
app::Renderer Renderer(app::Renderer setting);
// the GPU has what the renderer needs; checked once, any thread
bool Supported(app::Renderer r);
// each renderer's checks and result, at a run's start
void LogSupport();
// Renderer(setting)'s backend, null for one this build lacks
std::unique_ptr<Backend> CreateRenderer(app::Renderer setting);
// records on the title's thread and runs the renderer on a render thread (threaded.cpp); a present that finds the
// setting naming another renderer swaps to it, and one that fails to start or loses the GPU gives way to the first of
// the others that starts
std::unique_ptr<Backend> Threaded(app::Renderer renderer);
// tells the player no renderer starts on this PC, then quits
[[noreturn]] void NoRenderer();

// F3: save the next frame, every draw and target, under diag::CaptureDir
inline std::atomic<bool> g_capture{false};

struct PerfStats {
    double fps = 0;
    double frame_ms = 0;
    double title_wait_ms = 0;   // title thread waiting in Present() + PassSignals()
    double title_d3d_ms = 0;    // title thread time inside d3d9 Draw()
    double render_idle_ms = 0;  // render thread waiting in ThreadedBackend::Run()
    double gpu_wait_ms = 0;     // render thread waiting in WaitFence(next.fence)
    double present_ms = 0;      // ShowFrame() (blit + UI + swap->Present)
    double flip_ms = 0;         // swap_->Present() alone inside ShowFrame()
    double draw_ms = 0;         // total D3D12Backend::Draw()
    double idx_ms = 0;          // UploadIndices
    double vtx_ms = 0;          // UploadStreams
    double tex_ms = 0;          // BindViews / BindTextures
    double const_ms = 0;        // BindConstants
    double prepare_ms = 0;      // DrawBatch Prepare()
    double resolve_ms = 0;      // Resolve() + Clear()
    double post_present_ms = 0; // Present() outside ShowFrame/WaitFence
    double apply_ms = 0;        // ThreadedBackend state materialization
    double draws = 0;
    double batch_draws = 0;     // draws recorded via multi-lane DrawBatch
    double queries = 0;
    double query_stalls = 0;    // Submit(true) stalls inside QueryResult()
    double max_draw_run = 0;    // longest consecutive Op::Draw run per frame
    double fences = 0;          // mid-frame a.fences bumps (upload_epoch resets)
    double chunks = 0;          // upload ring chunks per frame
    double upload_mb = 0;
    double vtx_mb = 0;
    double idx_mb = 0;
    double vtx_hits = 0;
    double vtx_misses = 0;
    double idx_hits = 0;
    double idx_misses = 0;
    double tex_uploads = 0;
    double tex_mb = 0;
};

inline std::atomic<bool> g_perf_overlay{false};
inline std::atomic<uint64_t> g_perf_title_wait_ns{0};
inline std::atomic<uint64_t> g_perf_title_d3d_ns{0};
inline std::atomic<uint64_t> g_perf_render_idle_ns{0};
inline std::atomic<uint64_t> g_perf_apply_ns{0};
inline std::atomic<uint64_t> g_perf_max_draw_run_sum{0};
PerfStats GetPerfStats();
void PublishPerfStats(const PerfStats& s);

}  // namespace gpu
