// The title's thread records what it draws and a render thread runs it on the renderer, one frame in flight as the
// console's back buffer allows. A draw's indices and vertices are read when it runs where fences keep them, copied when
// the title waits on a fence before then, else copied as recorded since the title may rewrite them at once; its
// registers and constants travel as the blocks that changed; textures are read when drawn. The renderer is swapped
// at a present with nothing left to run, when the setting names another or the GPU was lost.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <immintrin.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/xenos_format.h"
#include "kernel/kernel.h"

namespace gpu {

namespace {

bool PerfActive() { return diag::Perf() || g_perf_overlay.load(std::memory_order_relaxed); }

// State's banks
constexpr size_t kConstBytes = 512 * 16;
constexpr size_t kBoolBytes = 8 * 4;
constexpr size_t kLoopBytes = 32 * 4;
constexpr size_t kFetchBytes = 32 * 6 * 4;

constexpr uint64_t kNotEnded = UINT64_MAX;
// a renderer leaving answers its queries within this, and counts the rest as all seen
constexpr std::chrono::seconds kAnswerWait{1};
constexpr uint32_t kAllSeen = 1u << 24;  // more samples than any title target holds

// a State's banks in one place: regs, then the four from guest memory; they travel as the blocks that changed
enum : uint32_t { kRegs, kConsts, kBools, kLoops, kFetch, kBankCount };
constexpr uint32_t kRegBytes = sizeof(State::regs);
constexpr uint32_t kBankBytes[kBankCount] = {kRegBytes, kConstBytes, kBoolBytes, kLoopBytes, kFetchBytes};
constexpr uint32_t kBankAt[kBankCount] = {0, kRegBytes, kRegBytes + kConstBytes, kRegBytes + kConstBytes + kBoolBytes,
                                          kRegBytes + kConstBytes + kBoolBytes + kLoopBytes};
constexpr uint32_t kBankTotal = kBankAt[kFetch] + kFetchBytes;
constexpr uint32_t kBlock = 32;
static_assert(kBankTotal <= UINT16_MAX && kBoolBytes % kBlock == 0 && kRegBytes == 128 * kBlock);
static_assert(kConstBytes == 256 * kBlock && kFetchBytes <= 64 * kBlock);
static_assert(std::is_trivially_copyable_v<State>);

constexpr uint64_t kNoConstants[4] = {};  // clears and resolves read none
constexpr uint64_t kNoFetches[1] = {};
constexpr uint32_t kFetchConstBytes = 6 * 4;

struct Change {
    uint16_t at;  // in the banks
    uint8_t bytes[kBlock];
};

// draws, clears and signals go to the render thread this many at a time; every other command at once
constexpr size_t kWakeBatch = 32;
constexpr size_t kRunBatch = 32;  // commands the render thread takes per lock
constexpr size_t kBatchDraws = 512;  // draws in a row it takes past that for a renderer recording them side by side
constexpr uint32_t kSpins = 4096;  // pauses before a fence wait yields, about what a batch takes

enum class Op { Draw, Clear, Resolve, Copy, Present, BeginQuery, EndQuery, Poll, Signal, Job };

struct RawBytes {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    RawBytes() = default;
    ~RawBytes() { std::free(ptr); }
    RawBytes(const RawBytes&) = delete;
    RawBytes& operator=(const RawBytes&) = delete;
    uint8_t* data() const { return ptr; }
    void resize(size_t n) {
        if (n > cap) {
            size_t next = std::max(n, cap * 2);
            auto* p = static_cast<uint8_t*>(std::realloc(ptr, next));
            if (!p) std::abort();
            ptr = p;
            cap = next;
        }
    }
};

struct Command {
    Op op = Op::Draw;
    uint64_t seq = 0;
    StateRest state;              // all but regs and the banks
    uint32_t banks = 0;           // bit per bank the state has
    std::vector<Change> changes;  // the banks' blocks that differ from the command before
    DrawArgs draw;
    std::vector<StreamFetch> streams;
    RawBytes data;  // indices, then each stream's vertices
    ResolveArgs resolve;
    CopyArgs copy;
    uint32_t flags = 0;
    float color[4] = {};
    float z = 1;
    uint32_t stencil = 0;
    Rect rect{};
    bool has_rect = false;
    uint32_t front[6] = {};
    uint32_t query = 0;
    uint64_t ended = 0;  // Poll: the EndQuery it asks about
    uint32_t* where = nullptr;  // Signal
    uint32_t value = 0;
    std::function<void(Backend&, uint64_t)> job;
};

const uint8_t* Bank(const State& s, uint32_t b) {
    const uint8_t* regs = reinterpret_cast<const uint8_t*>(s.regs);
    const uint8_t* from[kBankCount] = {regs, s.consts, s.bools, s.loops, s.fetch};
    return from[b];
}

// the banks of a State in one place, as each side of the queue last saw them
class Banks {
public:
    // the title's side: s's blocks that differ from the last recorded, kept as the new last; of the float constants
    // and fetch constants only the blocks in consts (a bit each, vertex then pixel) and fetches, as the renderer reads
    // only what the shaders read
    void Record(const State& s, Command& c, const uint64_t (&consts)[4], const uint64_t (&fetches)[1]) {
        c.state = s;
        c.banks |= 1u << kRegs;
        // recorded last, s left its unchanged blocks as they are here
        const uint64_t(&regs)[2] = &s == last_ ? s.changed_regs : s.kept_regs;
        last_ = &s;
        TakeBlocks(Bank(s, kRegs), kBankAt[kRegs], regs, c);
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            const uint8_t* from = Bank(s, b);
            if (!from) continue;
            c.banks |= 1u << b;
            if (b == kConsts) {
                TakeBlocks(from, kBankAt[b], consts, c);
                continue;
            }
            if (b == kFetch) {
                TakeBlocks(from, kBankAt[b], fetches, c);
                continue;
            }
            if (std::memcmp(from, bytes_ + kBankAt[b], kBankBytes[b]) == 0) continue;
            for (uint32_t i = 0; i < kBankBytes[b]; i += kBlock) Take(from + i, kBankAt[b] + i, c);
        }
    }
    // the render thread's side: c's changes applied, its state in s with the banks pointing here
    void Apply(const Command& c, State& s) {
        // s is the state the command before left: of its registers only the changed blocks are copied
        uint8_t* regs = reinterpret_cast<uint8_t*>(s.regs);
        for (const Change& ch : c.changes) {
            std::memcpy(bytes_ + ch.at, ch.bytes, kBlock);
            if (ch.at < sizeof(s.regs)) std::memcpy(regs + ch.at, ch.bytes, kBlock);
        }
        static_cast<StateRest&>(s) = c.state;
        const uint8_t** to[kBankCount] = {nullptr, &s.consts, &s.bools, &s.loops, &s.fetch};
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            bool carried = c.banks >> b & 1;
            *to[b] = carried ? bytes_ + kBankAt[b] : nullptr;
        }
    }

private:
    // the blocks of a bank with their bit set in mask
    template <size_t N>
    void TakeBlocks(const uint8_t* from, uint32_t bank_at, const uint64_t (&mask)[N], Command& c) {
        for (uint32_t w = 0; w < N; w++) {
            // a whole span read, as a relative read takes them, mostly matches: one compare first
            uint32_t span = w * 64 * kBlock;
            if (mask[w] == ~0ull && std::memcmp(from + span, bytes_ + bank_at + span, 64 * kBlock) == 0) continue;
            for (uint64_t m = mask[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                Take(from + at, bank_at + at, c);
            }
        }
    }
    // the block at in the banks, when it differs from the last recorded
    void Take(const uint8_t* from, uint32_t at, Command& c) {
        uint8_t* last = bytes_ + at;
        if (std::memcmp(from, last, kBlock) == 0) return;
        std::memcpy(last, from, kBlock);
        Change& ch = c.changes.emplace_back();
        ch.at = uint16_t(at);
        std::memcpy(ch.bytes, last, kBlock);
    }

    alignas(64) uint8_t bytes_[kBankTotal] = {};
    const State* last_ = nullptr;  // the State recorded last
};

// a 32 bit index in host order; the swaps of xenos::SwapEndian, inline
uint32_t SwapIndex32(uint32_t v, xenos::Endian e) {
    switch (e) {
        case xenos::Endian::Swap8In16: return (v & 0xFF00FF00u) >> 8 | (v & 0x00FF00FFu) << 8;
        case xenos::Endian::Swap8In32: return __builtin_bswap32(v);
        case xenos::Endian::Swap16In32: return v >> 16 | v << 16;
        default: return v;
    }
}

// the vertices a draw reads, strip cuts left out; false for none
bool VertexRange(const DrawArgs& a, int64_t& low, int64_t& high) {
    if (!a.indices) {
        low = a.start;
        high = int64_t(a.start) + a.count;
        return a.count != 0;
    }
    uint32_t min = UINT32_MAX;
    uint32_t max = 0;
    auto take = [&](uint32_t v) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) return;
        min = std::min(min, v);
        max = std::max(max, v);
    };
    xenos::Endian e = xenos::Endian(a.index_endian);
    if (a.index32) {
        for (uint32_t i = 0; i < a.count; i++) {
            uint32_t v;
            std::memcpy(&v, a.indices + i * 4, 4);
            take(SwapIndex32(v, e));
        }
    } else {
        // of the swaps only 8 in 16 stays within a 16 bit index; a cut (0xFFFF) never lowers the minimum and counts
        // as 0 for the maximum, which keeps the loop free of branches
        bool swap = e == xenos::Endian::Swap8In16;
        uint16_t lo = 0xFFFF;
        uint16_t hi = 0;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            v = swap ? __builtin_bswap16(v) : v;
            lo = std::min(lo, v);
            hi = std::max(hi, uint16_t(v == 0xFFFF ? 0 : v));
        }
        min = lo;
        max = hi;
    }
    low = int64_t(min) + a.base_vertex;
    high = int64_t(max) + a.base_vertex + 1;
    return min <= max;
}

// the bytes of each stream the draw reads, once per stream and stride
void CopyDraw(const DrawArgs& a, size_t stream_count, bool whole, Command& c) {
    c.draw = a;
    c.streams.assign(a.streams, a.streams + (a.streams ? stream_count : 0));
    c.draw.streams = c.streams.empty() ? nullptr : c.streams.data();
    // read as the draw runs, before the render thread signals a fence past it
    if (a.fenced) return;
    int64_t low = 0;
    int64_t high = UINT32_MAX;
    // a shader computing its fetch indices may read any vertex of a stream
    bool any = whole || VertexRange(a, low, high);
    size_t index_bytes = a.indices ? size_t(a.count) * (a.index32 ? 4 : 2) : 0;

    // a draw has a few streams: a linear search, in memory kept from draw to draw
    struct Span {
        const uint8_t* data;
        uint32_t stride;
        uint32_t first, end;
        size_t at;
    };
    static thread_local std::vector<Span> spans;
    spans.clear();
    auto find = [&](const StreamFetch& sf) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        auto same = [&](const Span& p) { return p.data == sf.data && p.stride == stride; };
        return std::find_if(spans.begin(), spans.end(), same);
    };
    size_t total = index_bytes;
    for (const StreamFetch& sf : c.streams) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        if (find(sf) != spans.end()) continue;
        Span& span = spans.emplace_back();
        uint64_t first = std::max<uint64_t>(uint64_t(std::max<int64_t>(low, 0)) * stride, sf.first);
        uint64_t end = std::min<uint64_t>(uint64_t(std::max<int64_t>(high, 0)) * stride, sf.size);
        if (!sf.data || !any || end <= first) first = end = sf.first;
        span = {sf.data, stride, uint32_t(first), uint32_t(end), total};
        total += end - first;
    }

    c.data.resize(total);
    if (index_bytes) {
        std::memcpy(c.data.data(), a.indices, index_bytes);
        c.draw.indices = c.data.data();
    }
    for (StreamFetch& sf : c.streams) {
        const Span& span = *find(sf);
        uint8_t* to = c.data.data() + span.at;
        if (span.end > span.first) std::memcpy(to, sf.data + (span.first - sf.first), span.end - span.first);
        sf.data = to;
        sf.first = span.first;
        sf.size = span.end;
    }
}

// the 32 byte blocks of mask, a bit each, from one bank into another
void CopyBlocks(const uint8_t* from, uint8_t* to, const uint64_t (&mask)[4]) {
    for (uint32_t w = 0; w < 4; w++) {
        for (uint64_t m = mask[w]; m;) {
            uint32_t first = uint32_t(std::countr_zero(m));
            uint32_t run = uint32_t(std::countr_one(m >> first));
            uint32_t at = (w * 64 + first) * kBlock;
            std::memcpy(to + at, from + at, run * kBlock);
            m = first + run < 64 ? m & (~0ull << (first + run)) : 0;
        }
    }
}

// a queued draw's buffers copied into it, as for a draw whose buffers the title may rewrite at once
void Detach(Command& c, bool whole) {
    static thread_local std::vector<StreamFetch> streams;
    streams = c.streams;
    DrawArgs a = c.draw;
    a.streams = streams.empty() ? nullptr : streams.data();
    a.fenced = false;
    CopyDraw(a, streams.size(), whole, c);
}

// a big endian fence stored at where, unless a later one is there already
void PassFence(uint32_t* where, uint32_t value) {
    std::atomic_ref<uint32_t> at(*where);
    uint32_t now = at.load(std::memory_order_relaxed);
    auto later = [&] { return int32_t(__builtin_bswap32(value) - __builtin_bswap32(now)) > 0; };
    while (later() && !at.compare_exchange_weak(now, value, std::memory_order_release)) {
    }
}

class ThreadedBackend final : public Backend {
public:
    explicit ThreadedBackend(app::Renderer renderer) : renderer_(renderer) {
        std::fill(std::begin(answered_), std::end(answered_), kNotEnded);
        std::fill(std::begin(polled_), std::end(polled_), kNotEnded);
    }
    ~ThreadedBackend() override {
        {
            std::lock_guard lock(queue_lock_);
            stop_ = true;
        }
        ready_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    bool Init(uint32_t width, uint32_t height) override {
        width_ = width;
        height_ = height;
        LogSupport();
        if (!Start(renderer_) && !StartOther(renderer_)) return false;
        thread_ = std::thread([this] {
            kernel::UseHostCores();
            Run();
        });
        return true;
    }
    void Adopt(Shader& s, const std::string& hlsl) override { inner_->Adopt(s, hlsl); }

    void Draw(const State& s, const DrawArgs& a) override {
        if (!s.vs) return;
        std::unique_ptr<Command> c = New(Op::Draw);
        const ShaderInfo& vs = inner_->Info(s.vs);
        uint64_t consts[4] = {vs.constants[0], vs.constants[1]};
        uint64_t fetches[1] = {vs.fetch_blocks | (s.ps ? inner_->Info(s.ps).fetch_blocks : 0)};
        if (s.ps) {
            const ShaderInfo& ps = inner_->Info(s.ps);
            consts[2] = ps.constants[0];
            consts[3] = ps.constants[1];
        }
        recorded_banks_.Record(s, *c, consts, fetches);
        CopyDraw(a, vs.fetches.size(), vs.fetch_anywhere, *c);
        Push(std::move(c));
    }
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override {
        std::unique_ptr<Command> c = New(Op::Clear);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->flags = flags;
        std::memcpy(c->color, color, sizeof(c->color));
        c->z = z;
        c->stencil = stencil;
        c->has_rect = rect != nullptr;
        if (rect) c->rect = *rect;
        Push(std::move(c));
    }
    void Resolve(const State& s, const ResolveArgs& r) override {
        std::unique_ptr<Command> c = New(Op::Resolve);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->resolve = r;
        Push(std::move(c));
    }
    void Copy(const CopyArgs& a) override {
        std::unique_ptr<Command> c = New(Op::Copy);
        c->copy = a;
        Push(std::move(c));
    }
    void Present(const uint32_t front[6]) override {
        std::unique_ptr<Command> c = New(Op::Present);
        std::memcpy(c->front, front, sizeof(c->front));
        Push(std::move(c));
        {
            std::unique_lock lock(queue_lock_);
            queued_presents_++;
            if (PerfActive()) {
                auto t0 = std::chrono::steady_clock::now();
                presented_.wait(lock, [&] { return presents_ + 1 >= queued_presents_; });
                auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                              .count();
                g_perf_title_wait_ns.fetch_add(uint64_t(dt), std::memory_order_relaxed);
            } else {
                presented_.wait(lock, [&] { return presents_ + 1 >= queued_presents_; });
            }
        }
        if (inner_->Lost()) {
            Recover();
        } else if (Renderer(app::Get().renderer) != renderer_) {
            Swap();
        }
    }
    void SetGamma(const uint16_t* ramp) override {
        constexpr size_t kEntries = 3 * 256;
        ramp_.assign(ramp, ramp + kEntries);
        Run([ramp = ramp_](Backend& b, uint64_t) { b.SetGamma(ramp.data()); });
    }
    void BeginQuery(uint32_t query) override {
        {
            std::lock_guard lock(queue_lock_);
            uint32_t slot = query % kQuerySlots;
            ended_[slot] = kNotEnded;
            open_[slot] = true;
            queries_[slot] = query;
            carried_[slot] = 0;
        }
        std::unique_ptr<Command> c = New(Op::BeginQuery);
        c->query = query;
        Push(std::move(c));
    }
    void EndQuery(uint32_t query) override {
        std::unique_ptr<Command> c = New(Op::EndQuery);
        c->query = query;
        uint64_t seq = Push(std::move(c));
        std::lock_guard lock(queue_lock_);
        ended_[query % kQuerySlots] = seq;
        open_[query % kQuerySlots] = false;
    }
    // pending until the render thread answered a poll of the ended query, which the title queues and never waits on;
    // a title polling again without drawing still gets its end and poll run
    bool QueryResult(uint32_t query, uint32_t& samples) override {
        uint32_t slot = query % kQuerySlots;
        uint64_t ended;
        bool queued;
        {
            std::lock_guard lock(queue_lock_);
            ended = ended_[slot];
            queued = ended > ran_ || polled_[slot] == ended;
            if (!queued) {
                if (answered_[slot] == ended) {
                    samples = answers_[slot];
                    return true;
                }
                polled_[slot] = ended;
            }
        }
        if (queued) {
            Flush();
            return false;
        }
        std::unique_ptr<Command> c = New(Op::Poll);
        c->query = query;
        c->ended = ended;
        Push(std::move(c));
        return false;
    }
    void Signal(uint32_t* where, uint32_t value) override {
        std::unique_ptr<Command> c = New(Op::Signal);
        c->where = where;
        c->value = value;
        {
            std::lock_guard lock(queue_lock_);
            signal_where_ = where;
            signal_value_ = value;
        }
        Push(std::move(c));
    }
    void Run(std::function<void(Backend&, uint64_t)> job) override {
        std::unique_ptr<Command> c = New(Op::Job);
        c->job = std::move(job);
        Push(std::move(c));
    }
    // queued draws copy what they read now, so the title never waits on the render thread behind it; a queued job
    // can't, so it is waited for
    void PassSignals() override {
        uint32_t* where;
        uint32_t value;
        uint64_t reading;
        Flush();
        {
            std::lock_guard lock(queue_lock_);
            if (!signal_where_) return;
            uint64_t job = 0;
            for (std::unique_ptr<Command>& c : queue_) {
                if (c->op == Op::Draw && c->draw.fenced) Detach(*c, c->state.vs->info.fetch_anywhere);
                if (c->op == Op::Job) job = c->seq;
            }
            where = signal_where_;
            value = signal_value_;
            reading = std::max(reading_, job);
        }
        // the running batch ends sooner than a sleep and its wake would
        auto wait_start = PerfActive() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (uint32_t spins = 0; ran_.load(std::memory_order_acquire) < reading; spins++) {
            if (spins < kSpins) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
        if (wait_start != std::chrono::steady_clock::time_point{}) {
            auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - wait_start)
                          .count();
            g_perf_title_wait_ns.fetch_add(uint64_t(dt), std::memory_order_relaxed);
        }
        fences_.fetch_add(1, std::memory_order_release);
        PassFence(where, value);
    }

private:
    // inner_ made and started, given every shader and the open queries; on the title's thread with the render thread
    // idle
    bool Start(app::Renderer r) {
        inner_ = CreateRenderer(r);
        if (!inner_ || !inner_->Init(width_, height_)) {
            LOGE("Renderer: %s could not be started", app::RendererName(r));
            inner_.reset();
            return false;
        }
        renderer_ = r;
        LOGR("Renderer: %s", app::RendererName(r));
        ForEachShader([&](Shader& s, const std::string& hlsl) { inner_->Adopt(s, hlsl); });
        if (!ramp_.empty()) inner_->SetGamma(ramp_.data());
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++)
            if (open_[slot]) inner_->BeginQuery(queries_[slot]);
        return true;
    }

    // the first renderer in order that starts, skip aside, and none an extension rules out; the settings keep it
    bool StartOther(app::Renderer skip) {
        for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
            if (r == skip || Renderer(r) != r || !Start(r)) continue;
            LOGR("Renderer: %s in place of %s", app::RendererName(r), app::RendererName(skip));
            app::Get().renderer = r;
            app::Save();
            return true;
        }
        return false;
    }

    // every command run and every query the title may poll answered, then the renderer gone; the title's other
    // threads stay out, as d3d9 holds its lock through Present
    void Stop() {
        std::promise<void> ran;
        Run([&ran](Backend&, uint64_t) { ran.set_value(); });
        ran.get_future().wait();
        AnswerQueries();
        inner_.reset();
    }

    // the leaving renderer answers each ended query not answered yet and counts what each open one saw so far; one it
    // can't answer in time counts as all seen
    void AnswerQueries() {
        auto until = std::chrono::steady_clock::now() + kAnswerWait;
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++) {
            bool ended = ended_[slot] && ended_[slot] != kNotEnded && answered_[slot] != ended_[slot];
            if (!open_[slot] && !ended) continue;
            if (open_[slot]) inner_->EndQuery(queries_[slot]);
            uint32_t samples = 0;
            bool done = inner_->QueryResult(queries_[slot], samples);
            while (!done && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
                done = inner_->QueryResult(queries_[slot], samples);
            }
            if (!done) samples = kAllSeen;
            if (open_[slot]) {
                carried_[slot] = samples;
                continue;
            }
            answered_[slot] = ended_[slot];
            answers_[slot] = samples + carried_[slot];
            polled_[slot] = kNotEnded;
        }
    }

    void Swap() {
        app::Renderer want = Renderer(app::Get().renderer);
        app::Renderer was = renderer_;
        LOGR("Renderer: %s to %s", app::RendererName(was), app::RendererName(want));
        Stop();
        if (Start(want)) return;
        app::Get().renderer = was;
        if (Start(was)) {
            app::Save();
        } else if (!StartOther(was)) {
            NoRenderer();
        }
    }

    // the same renderer again only when none of the others starts
    void Recover() {
        app::Renderer lost = renderer_;
        LOGE("Renderer: %s lost the GPU", app::RendererName(lost));
        Stop();
        if (!StartOther(lost) && !Start(lost)) NoRenderer();
    }

    // spare_ refills with every command the render thread finished, in one lock
    std::unique_ptr<Command> New(Op op) {
        if (spare_.empty()) {
            std::lock_guard lock(queue_lock_);
            std::swap(spare_, free_);
        }
        std::unique_ptr<Command> c;
        if (!spare_.empty()) {
            c = std::move(spare_.back());
            spare_.pop_back();
        }
        // the next one, which the render thread read last, is in this core's cache by the next draw
        if (!spare_.empty()) {
            const char* next = reinterpret_cast<const char*>(spare_.back().get());
            for (size_t at = 0; at < sizeof(Command); at += 64) __builtin_prefetch(next + at, 1);
        }
        if (!c) c = std::make_unique<Command>();
        c->op = op;
        c->banks = 0;
        c->changes.clear();
        return c;
    }

    // a lock and a wake per draw cost the title more than the render thread waits for a batch; whatever the title
    // may wait on next (present, resolve, copy, job) goes at once, a query's result only when polled again
    uint64_t Push(std::unique_ptr<Command> c) {
        constexpr Op kBatched[] = {Op::Draw, Op::Clear, Op::Signal, Op::BeginQuery, Op::EndQuery, Op::Poll};
        bool now = std::find(std::begin(kBatched), std::end(kBatched), c->op) == std::end(kBatched);
        uint64_t seq = c->seq = ++recorded_;
        pending_.push_back(std::move(c));
        if (now || pending_.size() >= kWakeBatch) Flush();
        return seq;
    }

    void Flush() {
        if (pending_.empty()) return;
        {
            std::lock_guard lock(queue_lock_);
            for (std::unique_ptr<Command>& c : pending_) queue_.push_back(std::move(c));
        }
        pending_.clear();
        ready_.notify_one();
    }

    void Execute(Command& c) {
        if (c.banks) {
            if (PerfActive()) {
                auto t0 = std::chrono::steady_clock::now();
                ran_banks_.Apply(c, state_);
                auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
                g_perf_apply_ns.fetch_add(uint64_t(dt), std::memory_order_relaxed);
            } else {
                ran_banks_.Apply(c, state_);
            }
        }
        switch (c.op) {
            case Op::Draw:
                cur_draw_run_++;
                max_draw_run_ = std::max(max_draw_run_, cur_draw_run_);
                c.draw.fences = fences_.load(std::memory_order_acquire);
                inner_->Draw(state_, c.draw);
                break;
            case Op::Clear:
                cur_draw_run_ = 0;
                inner_->Clear(state_, c.flags, c.color, c.z, c.stencil, c.has_rect ? &c.rect : nullptr);
                break;
            case Op::Resolve:
                cur_draw_run_ = 0;
                inner_->Resolve(state_, c.resolve);
                break;
            case Op::Copy:
                cur_draw_run_ = 0;
                inner_->Copy(c.copy);
                break;
            case Op::Present:
                if (PerfActive()) g_perf_max_draw_run_sum.fetch_add(max_draw_run_, std::memory_order_relaxed);
                cur_draw_run_ = 0;
                max_draw_run_ = 0;
                inner_->Present(c.front);
                break;
            case Op::BeginQuery:
                cur_draw_run_ = 0;
                inner_->BeginQuery(c.query);
                break;
            case Op::EndQuery:
                cur_draw_run_ = 0;
                inner_->EndQuery(c.query);
                break;
            case Op::Poll: Answer(c); break;
            case Op::Signal:
                cur_draw_run_ = 0;
                fences_.fetch_add(1, std::memory_order_release);
                PassFence(c.where, c.value);
                break;
            case Op::Job:
                cur_draw_run_ = 0;
                c.job(*inner_, fences_.load(std::memory_order_acquire));
                c.job = nullptr;  // what it holds is the title's again
                break;
        }
    }

    // a draw with the state it runs in, kept for the renderer to record with the draws around it; of the float
    // constants only the blocks its shaders read
    void Keep(Command& c) {
        Kept& k = kept_[kept_count_++];
        std::memcpy(&k.state, &state_, sizeof(State));
        const ShaderInfo& vs = inner_->Info(state_.vs);
        uint64_t read[4] = {vs.constants[0], vs.constants[1]};
        if (state_.ps) {
            const ShaderInfo& ps = inner_->Info(state_.ps);
            read[2] = ps.constants[0];
            read[3] = ps.constants[1];
        }
        uint8_t* banks = k.banks;
        if (state_.consts) {
            CopyBlocks(state_.consts, banks, read);
            k.state.consts = banks;
        }
        auto keep = [&](const uint8_t* from, const uint8_t*& to, uint32_t bank) {
            if (!from) return;
            uint8_t* at = banks + kBankAt[bank] - kRegBytes;
            std::memcpy(at, from, kBankBytes[bank]);
            to = at;
        };
        keep(state_.bools, k.state.bools, kBools);
        keep(state_.loops, k.state.loops, kLoops);
        keep(state_.fetch, k.state.fetch, kFetch);
        k.draw = &c.draw;
        kept_last_ = c.seq;
    }

    // the kept draws recorded, then counted as run
    void DrawKept() {
        if (!kept_count_) return;
        inner_->DrawBatch(kept_count_, [&](size_t i, const State*& s, const DrawArgs*& a) {
            s = &kept_[i].state;
            a = kept_[i].draw;
        });
        kept_count_ = 0;
        ran_.store(kept_last_, std::memory_order_release);
    }

    // the renderer's result of a poll, kept for the title unless the query began again since
    void Answer(const Command& c) {
        uint32_t samples = 0;
        bool done = inner_->QueryResult(c.query, samples);
        uint32_t slot = c.query % kQuerySlots;
        std::lock_guard lock(queue_lock_);
        if (ended_[slot] != c.ended) return;
        polled_[slot] = kNotEnded;
        if (!done) return;
        answered_[slot] = c.ended;
        answers_[slot] = samples + carried_[slot];
    }

    // one lock per batch: the last one finished, the next one taken
    void Run() {
        std::vector<std::unique_ptr<Command>> batch;
        bool gather = inner_->BatchesDraws();
        for (;;) {
            {
                std::unique_lock lock(queue_lock_);
                Retire(batch);
                if (PerfActive()) {
                    auto t0 = std::chrono::steady_clock::now();
                    ready_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                    auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
                    g_perf_render_idle_ns.fetch_add(uint64_t(dt), std::memory_order_relaxed);
                } else {
                    ready_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                }
                if (queue_.empty()) return;
                Take(batch, gather);
            }
            // draws in a row go to the renderer together, the rest in order between them
            for (std::unique_ptr<Command>& c : batch) {
                if (c->op == Op::Draw && gather && kept_count_ < kBatchDraws) {
                    if (c->banks) ran_banks_.Apply(*c, state_);
                    c->draw.fences = fences_.load(std::memory_order_acquire);
                    Keep(*c);
                    continue;
                }
                DrawKept();
                Execute(*c);
                ran_.store(c->seq, std::memory_order_release);
                gather = inner_->BatchesDraws();
            }
            DrawKept();
            gather = inner_->BatchesDraws();
        }
    }

    // under queue_lock_; a present ends the batch, the title waits on it; with gather draws in a row run on past
    // kRunBatch
    void Take(std::vector<std::unique_ptr<Command>>& batch, bool gather) {
        reading_ = 0;
        auto more = [&] {
            if (queue_.empty()) return false;
            if (batch.size() < kRunBatch) return true;
            return gather && batch.size() < kBatchDraws && queue_.front()->op == Op::Draw;
        };
        while (more()) {
            std::unique_ptr<Command>& c = batch.emplace_back(std::move(queue_.front()));
            queue_.pop_front();
            if ((c->op == Op::Draw && c->draw.fenced) || c->op == Op::Job) reading_ = c->seq;
            if (c->op == Op::Present) return;
        }
    }

    // under queue_lock_
    void Retire(std::vector<std::unique_ptr<Command>>& batch) {
        for (std::unique_ptr<Command>& c : batch) {
            if (c->op == Op::Present) {
                presents_++;
                presented_.notify_all();
            }
            free_.push_back(std::move(c));
        }
        batch.clear();
    }

    std::unique_ptr<Backend> inner_;
    app::Renderer renderer_;  // inner_'s
    uint32_t width_ = 0;      // the title's back buffer, for a renderer started later
    uint32_t height_ = 0;
    std::vector<uint16_t> ramp_;  // the title's gamma ramp, given again to each renderer started
    Banks recorded_banks_;  // as the title last recorded them
    Banks ran_banks_;       // as the render thread last ran them, for state_
    State state_;           // the command running
    // draws in a row kept with their state for DrawBatch, each its own banks as kBankAt lays them out past regs
    struct Kept {
        State state;
        alignas(64) uint8_t banks[kBankTotal - kRegBytes];
        const DrawArgs* draw = nullptr;
    };
    std::vector<Kept> kept_ = std::vector<Kept>(kBatchDraws);
    size_t kept_count_ = 0;
    uint64_t kept_last_ = 0;  // seq of the last kept draw
    std::thread thread_;
    std::mutex queue_lock_;  // the rest below
    std::condition_variable ready_;
    std::condition_variable presented_;
    std::deque<std::unique_ptr<Command>> queue_;
    std::vector<std::unique_ptr<Command>> free_;
    // recording's own, outside the lock: the caller records from one thread at a time
    std::vector<std::unique_ptr<Command>> spare_;
    std::vector<std::unique_ptr<Command>> pending_;  // recorded, not queued yet
    uint64_t recorded_ = 0;
    uint64_t ended_[kQuerySlots] = {};  // the command that ends each query
    uint64_t answered_[kQuerySlots];    // the EndQuery each answer is for
    uint32_t answers_[kQuerySlots] = {};
    uint64_t polled_[kQuerySlots];  // the EndQuery a queued poll asks about
    bool open_[kQuerySlots] = {};       // begun, not ended
    uint32_t queries_[kQuerySlots] = {};  // the title's number, by slot
    uint32_t carried_[kQuerySlots] = {};  // samples a renderer swapped out counted before the query ended
    std::atomic<uint64_t> ran_{0};
    std::atomic<uint64_t> fences_{0};  // passed, by either thread
    uint64_t queued_presents_ = 0;
    uint64_t presents_ = 0;
    uint32_t* signal_where_ = nullptr;  // the last Signal's
    uint32_t signal_value_ = 0;
    uint64_t reading_ = 0;  // the last command of the running batch that reads the title's buffers
    uint32_t cur_draw_run_ = 0;
    uint32_t max_draw_run_ = 0;
    bool stop_ = false;
};

}  // namespace

std::unique_ptr<Backend> Threaded(app::Renderer renderer) {
    return std::make_unique<ThreadedBackend>(Renderer(renderer));
}

}  // namespace gpu
