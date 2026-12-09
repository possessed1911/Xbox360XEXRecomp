// XAudio (the XDK's audio engine) entry points the title calls, implemented on a host mixer that plays through
// XAudio2. The library's own engine programs the audio hardware, so none of it runs: voices, packets, submixes and
// the reverb live here, a frame of 256 samples at 48 kHz at a time, as the console mixes. Effects a title registers
// are its own code and run as such.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "audio/xaudio2.h"
#include "audio/xma_decoder.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "kernel/memory.h"
#include "xdk/hle.h"
#include "xdk/layout.h"
#include "xdk/xaudio.h"

// a title with no XAudio named leaves the engine out
#ifdef SUB_XAudioInitialize

using namespace kernel;

namespace xaudio {

namespace {

constexpr uint32_t kRate = audio::kOutputRate;
constexpr uint32_t kFrame = 256;        // samples per channel the engine mixes at a time
constexpr uint32_t kMasterChannels = 6;  // front left, front right, centre, LFE, back left, back right
constexpr uint32_t kMaxChannels = 8;
constexpr uint32_t kHandleBytes = 0x100;
constexpr uint32_t kSourcePartAt = 0x80;  // the source methods' object, inside the voice's block
constexpr uint32_t kVtableBytes = 0x80;
constexpr uint32_t kOk = 0;
constexpr uint32_t kFail = 0x80004005;        // E_FAIL
constexpr uint32_t kInvalidArg = 0x80070057;  // E_INVALIDARG
constexpr uint32_t kQueueMin = 3;              // host buffers of a frame kept queued, grown on a starve
constexpr uint32_t kQueueMax = 10;
constexpr uint32_t kXmaPacketBytes = audio::XmaDecoder::kPacketBytes;
constexpr uint32_t kXmaPacketsPerFrame = 16;  // a working stream needs one or two
constexpr uint8_t kReverbEffect = 3;  // the id of the library's reverb in its effect table

// a title's effect: registered as 12 bytes {u8 id out, GetSize, Create}, its object's vtable has Release at 4 and
// Process(this, buffer context, 0) at 0x18
constexpr uint32_t kRegisteredCreate = 0x08;
constexpr uint32_t kEffectRelease = 0x04;
constexpr uint32_t kEffectGetParam = 0x0C;
constexpr uint32_t kEffectSetParam = 0x10;
constexpr uint32_t kEffectProcess = 0x18;
// the library's effect buffer: effects get the address 8 bytes in, samples are planar floats, 256 per channel
constexpr uint32_t kBufferContext = 0x08;
constexpr uint32_t kBufferRefs = 0x04;
constexpr uint32_t kBufferFormatChannels = 0x0D;
constexpr uint32_t kBufferFormatRate = 0x10;
constexpr uint32_t kBufferChannels = 0x15;
constexpr uint32_t kBufferRate = 0x18;
constexpr uint32_t kBufferSamples = 0x1C;
constexpr uint32_t kBufferHeader = 0x80;  // the samples follow, 128 byte aligned

// source voice init: type, then PCM channels and rate, or the XMA streams of 8 bytes {rate, u8 channels}
constexpr uint32_t kSourceType = 0x00;
constexpr uint32_t kPcmChannels = 0x04;
constexpr uint32_t kPcmRate = 0x08;
constexpr uint32_t kXmaStreams = 0x04;
constexpr uint32_t kXmaStream = 0x08;
constexpr uint32_t kXmaStreamBytes = 8;
constexpr uint32_t kXmaStreamChannels = 0x04;
constexpr uint32_t kSourceEffects = 0x44;
// packet done callback fn({context, packet context, status}) and its context
XDK_VALUE kSourceDoneCallback = XDK_XAudio_SourceDoneCallback;
XDK_VALUE kSourceDoneContext = XDK_XAudio_SourceDoneContext;
constexpr uint32_t kDoneInfoBytes = 12;
constexpr uint32_t kAborted = 0x80004004;  // E_ABORT, a flushed packet's status
// 16 bit PCM is 1 in every build, the other numbers move between builds
constexpr uint32_t kTypePcm = 1;
XDK_VALUE kTypePcm8 = XDK_XAudio_SourcePcm8;
XDK_VALUE kTypeFloat = XDK_XAudio_SourceFloat;
XDK_VALUE kTypeXma = XDK_XAudio_SourceXma;
// submix voice init: its input format {u8 type, u8 channels, u32 rate}, then the channels its effects put out
constexpr uint32_t kSubmixChannels = 0x01;
constexpr uint32_t kSubmixRate = 0x04;
constexpr uint32_t kSubmixEffectChannels = 0x09;  // 6 when zero
constexpr uint32_t kSubmixEffects = 0x0C;
constexpr uint32_t kSubmixOutput = 0x10;
// packet: buffer, bytes, loop count, loop start and length in bytes (0 to the end)
constexpr uint32_t kPacketBuffer = 0x00;
constexpr uint32_t kPacketBytes = 0x04;
constexpr uint32_t kPacketLoops = 0x08;
constexpr uint32_t kPacketLoopStart = 0x0C;
constexpr uint32_t kPacketLoopLength = 0x10;
XDK_VALUE kPacketContext = XDK_XAudio_PacketContext;
// the source part's 8 word packet: loop start and end, then where play starts and ends, in frames
constexpr uint32_t kBufferLoopEnd = 0x10;
constexpr uint32_t kBufferPlayBegin = 0x14;  // XACT seeks a stream here, the frames into its first buffer
constexpr uint32_t kBufferPlayEnd = 0x18;    // 0 to the end
constexpr uint32_t kBufferPacketContext = 0x1C;
constexpr uint32_t kLoopForever = 0xFFFFFFFF;
constexpr uint32_t kMaxLoops = 0xFF;
// GetVoiceState: started, and running with packets
constexpr uint8_t kStatePlaying = 0x01;
constexpr uint8_t kStateStarted = 0x40;
constexpr uint32_t kStartDeferred = 0x1;  // Start waits for XAudioStartDeferredVoices
constexpr uint32_t kSubmitLast = 0x1;     // Submit: no packets follow this one

struct Voice;

struct MapEntry {
    uint8_t in;
    uint8_t out;
    float volume;
};

struct Output {
    Voice* dest = nullptr;  // null: the master
    std::vector<MapEntry> map;
};

struct Packet {
    uint32_t buffer = 0;
    uint32_t bytes = 0;
    uint32_t loops = 0;
    uint32_t loop_start = 0;  // frames
    uint32_t loop_end = 0;
    uint32_t play_begin = 0;  // frames
    uint32_t play_end = 0;
    uint32_t context = 0;
};

// the library's reverb, run as the host's
struct Reverb {
    std::unique_ptr<audio::Reverb> host;
    uint32_t index = 0;  // in the voice's effect chain
    bool enabled = true;
    std::array<uint8_t, 0x30> raw{};  // last I3DL2 parameter block written by SetEffectParam
    std::vector<float> in;
    std::vector<float> out;
};

// a title's own effect, made by its Create and run by its Process on the mixer thread
struct GuestEffect {
    uint32_t object = 0;  // zero once released
    uint32_t buffer = 0;
    uint32_t index = 0;
    std::atomic<bool> enabled = true;
    ~GuestEffect() {
        if (buffer) mem::FreeSystem(buffer);
    }
};

struct Voice {
    uint32_t handle = 0;
    uint32_t refs = 1;
    bool source = false;
    uint8_t type = 0;
    uint32_t channels = 1;
    uint32_t rate = kRate;
    float volume = 1;
    float pitch = 0;  // octaves
    std::vector<Output> outputs;
    std::vector<float> mix;  // a submix's input this frame
    uint32_t effect_channels = kMasterChannels;
    std::unique_ptr<Reverb> reverb;
    std::vector<std::shared_ptr<GuestEffect>> effects;
    // source
    std::deque<Packet> packets;
    double frame = 0;   // in the current packet, or in the XMA samples decoded
    double played = 0;  // source frames since the voice was made
    bool started = false;
    bool pending = false;  // a deferred Start
    bool ending = false;   // Discontinuity: stops once its packets are played
    uint32_t done_callback = 0;
    uint32_t done_context = 0;
    std::unique_ptr<audio::XmaDecoder> xma;
    std::vector<int16_t> pcm;  // XMA decoded, interleaved
    uint32_t xma_packet = 0;   // next XMA packet in the current buffer
    uint32_t xma_budget = 0;   // XMA packets it may still decode this frame
};

struct Callback {
    uint32_t fn;
    uint32_t context;
};

struct Done {
    uint32_t fn;
    uint32_t context;
    uint32_t packet;
    uint32_t status;
};

std::recursive_mutex g_lock;
std::unordered_map<uint32_t, std::unique_ptr<Voice>> g_voices;  // by the handle the title holds
std::vector<Voice*> g_order;                                     // creation order, submixes mix in it
Voice* g_master = nullptr;                                       // made when a title first asks for it
std::unordered_map<uint32_t, Callback> g_callbacks;
std::vector<Done> g_done;  // packets the mixer finished, their callbacks run outside g_lock
uint32_t g_next_callback = 1;
uint32_t g_engine_refs = 0;
uint32_t g_next_effect = 0x80;
uint32_t g_master_effect_chain = 0;
std::unordered_map<uint8_t, uint32_t> g_effect_create;  // registered id to its Create
std::recursive_mutex g_effect_lock;  // held while effect code runs, never together with g_lock
thread_local uint32_t tl_spin_depth = 0;
thread_local uint32_t tl_cs_depth = 0;
std::once_flag g_started;

// the voice itself, or its source methods' object
Voice* Find(uint32_t handle) {
    auto it = g_voices.find(handle);
    if (it == g_voices.end()) it = g_voices.find(handle - kSourcePartAt);
    return it != g_voices.end() ? it->second.get() : nullptr;
}

uint32_t Virtual(uint32_t address) {
    return address && address < mem::kPhysicalSize ? mem::VirtualFromPhysical(address) : address;
}

// Graph

std::vector<MapEntry> ReadMap(uint32_t map) {
    std::vector<MapEntry> v;
    if (!map) return v;
    uint32_t n = R8(map);
    uint32_t e = R32(map + 4);
    for (uint32_t i = 0; i < n && e; i++) v.push_back({R8(e + i * 8), R8(e + i * 8 + 1), GF(e + i * 8 + 4)});
    return v;
}

// {u8 count, entries of {voice, channel map}}
std::vector<Output> ReadOutputs(uint32_t output) {
    std::vector<Output> v;
    if (!output) return v;
    uint32_t n = R8(output);
    uint32_t e = R32(output + 4);
    for (uint32_t i = 0; i < n && e; i++) {
        uint32_t dest = R32(e + i * 8);
        Voice* to = dest ? Find(dest) : nullptr;
        if (dest && !to) continue;
        v.push_back({to == g_master ? nullptr : to, ReadMap(R32(e + i * 8 + 4))});
    }
    return v;
}

// the console's default: channel to channel, mono to both fronts
std::vector<Output> DefaultOutputs(uint32_t channels) {
    Output o;
    if (channels == 1) o.map = {{0, 0, 1.0f}, {0, 1, 1.0f}};
    for (uint32_t c = 0; channels > 1 && c < channels && c < kMasterChannels; c++)
        o.map.push_back({uint8_t(c), uint8_t(c), 1.0f});
    return {o};
}

std::unique_ptr<Reverb> MakeReverb(uint32_t in, uint32_t out) {
    auto r = std::make_unique<Reverb>();
    r->host = audio::MakeReverb(in, out, kFrame);
    if (!r->host) return nullptr;
    r->in.resize(size_t(kFrame) * r->host->InChannels());
    r->out.resize(size_t(kFrame) * r->host->OutChannels());
    return r;
}

void PF(uint32_t va, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    W32(va, v);
}

// the allocator object Create takes: alloc(this, size) at 0x14, the other slots do nothing
void AllocatorAlloc(PPCContext& ctx, uint8_t*) { ctx.r[3] = mem::AllocSystem(uint32_t(ctx.r[4]), 128); }
void AllocatorNothing(PPCContext& ctx, uint8_t*) { ctx.r[3] = 0; }

uint32_t Allocator() {
    constexpr uint32_t kSlots = 8;
    constexpr uint32_t kAllocSlot = 0x14 / 4;
    static const uint32_t object = [] {
        uint32_t o = mem::AllocSystem(4 + kSlots * 4);
        W32(o, o + 4);
        for (uint32_t i = 0; i < kSlots; i++)
            W32(o + 4 + i * 4, dispatch::HostThunk(i == kAllocSlot ? AllocatorAlloc : AllocatorNothing));
        return o;
    }();
    return object;
}

uint32_t NewEffectBuffer(uint32_t channels) {
    uint32_t b = mem::AllocSystem(kBufferHeader + kMaxChannels * kFrame * 4, 128);
    std::memset(HostPtr(b), 0, kBufferHeader);
    W32(b + kBufferRefs, 1);
    W8(b + kBufferFormatChannels, uint8_t(channels));
    W32(b + kBufferFormatRate, kRate);
    W8(b + kBufferChannels, uint8_t(channels));
    W32(b + kBufferRate, kRate);
    W32(b + kBufferSamples, b + kBufferHeader);
    return b;
}

std::shared_ptr<GuestEffect> MakeGuestEffect(PPCContext& ctx, uint32_t create, uint32_t init, uint32_t channels) {
    uint32_t out = mem::AllocSystem(4);
    W32(out, 0);
    uint32_t hr = uint32_t(CallGuest(ctx, create, {init, Allocator(), out}));
    uint32_t object = R32(out);
    mem::FreeSystem(out);
    if (hr || !object) {
        LOGR("xaudio: effect %u failed to create (%08X), the voice plays dry", R8(init), hr);
        return nullptr;
    }
    auto e = std::make_shared<GuestEffect>();
    e->object = object;
    e->buffer = NewEffectBuffer(channels);
    return e;
}

uint32_t RegisteredCreate(uint8_t id) {
    std::lock_guard lock(g_lock);
    auto it = g_effect_create.find(id);
    return it != g_effect_create.end() ? it->second : 0;
}

// {u8 count, entries of pointers to {u8 effect id, init}}: the library's reverb runs as the host's, a title's own
// effect as its guest code; called without g_lock
void ReadEffects(PPCContext& ctx, Voice& v, uint32_t chain) {
    if (!chain) return;
    uint32_t n = R8(chain);
    uint32_t e = R32(chain + 4);
    for (uint32_t i = 0; i < n && e; i++) {
        uint32_t init = R32(e + i * 4);
        uint8_t id = R8(init);
        uint32_t create = RegisteredCreate(id);
        if (id == kReverbEffect && !v.reverb) {
            v.reverb = MakeReverb(v.channels, v.effect_channels);
            if (v.reverb) v.reverb->index = i;
        } else if (create) {
            if (auto ge = MakeGuestEffect(ctx, create, init, v.channels)) {
                ge->index = i;
                v.effects.push_back(std::move(ge));
            }
        } else {
            LOGR("xaudio: effect %u not run, the voice plays dry", id);
        }
    }
}

std::shared_ptr<GuestEffect> FindEffect(const Voice& v, uint32_t index) {
    for (const auto& e : v.effects)
        if (e && e->index == index) return e;
    return nullptr;
}

// a frame through the effect, in place; with g_effect_lock held
void RunEffect(PPCContext& ctx, GuestEffect& e, std::vector<float>& samples, uint32_t channels) {
    if (!channels || channels > kMaxChannels) return;
    W8(e.buffer + kBufferFormatChannels, uint8_t(channels));
    W8(e.buffer + kBufferChannels, uint8_t(channels));
    uint32_t planar = e.buffer + kBufferHeader;
    for (uint32_t c = 0; c < channels; c++)
        for (uint32_t s = 0; s < kFrame; s++) PF(planar + (c * kFrame + s) * 4, samples[s * channels + c]);
    uint32_t process = R32(R32(e.object) + kEffectProcess);
    CallGuest(ctx, process, {e.object, e.buffer + kBufferContext, 0});
    for (uint32_t c = 0; c < channels; c++)
        for (uint32_t s = 0; s < kFrame; s++) samples[s * channels + c] = GF(planar + (c * kFrame + s) * 4);
}

void ReleaseEffect(PPCContext& ctx, GuestEffect& e) {
    std::lock_guard lock(g_effect_lock);
    CallGuest(ctx, R32(R32(e.object) + kEffectRelease), {e.object});
    e.object = 0;
}

// the library's reverb parameters: I3DL2, 12 words
void SetReverb(Reverb& r, uint32_t p) {
    for (uint32_t i = 0; i < r.raw.size(); i++) r.raw[i] = R8(p + i);
    auto i32 = [](uint32_t va) { return int32_t(R32(va)); };
    r.host->Set({i32(p), i32(p + 4), GF(p + 8), GF(p + 12), GF(p + 16), i32(p + 20), GF(p + 24), i32(p + 28),
                 GF(p + 32), GF(p + 36), GF(p + 40), GF(p + 44)});
}

// Sources

uint32_t BlockAlign(const Voice& v) {
    if (v.type == kTypePcm8) return v.channels;
    if (v.type == kTypeFloat) return v.channels * 4;
    return v.channels * 2;
}

void DropPackets(Voice& v, uint32_t status, std::vector<Done>& done) {
    if (v.done_callback)
        for (const Packet& p : v.packets) done.push_back({v.done_callback, v.done_context, p.context, status});
    v.packets.clear();
}

// the voice's current packet loops back, or the next one starts; false once the queue is empty
bool NextPacket(Voice& v) {
    Packet& p = v.packets.front();
    // a loop's XMA is decoded already, from the buffer's start
    if (p.loops) {
        if (p.loops != kLoopForever) p.loops--;
        v.frame = p.loop_start;
        return true;
    }
    if (v.done_callback) g_done.push_back({v.done_callback, v.done_context, p.context, kOk});
    v.packets.pop_front();
    v.frame = v.packets.empty() ? 0 : v.packets.front().play_begin;
    v.xma_packet = 0;
    v.pcm.clear();
    return !v.packets.empty();
}

// a frame of the source at position f, channel c, from PCM in guest memory or decoded XMA
float SourceSample(Voice& v, uint32_t f, uint32_t c) {
    if (v.type == kTypeXma) return v.pcm[size_t(f) * v.channels + c] / 32768.0f;
    const Packet& p = v.packets.front();
    if (v.type == kTypePcm8) return (int(R8(p.buffer + f * BlockAlign(v) + c)) - 128) / 128.0f;
    if (v.type == kTypeFloat) return GF(p.buffer + f * BlockAlign(v) + c * 4);
    return int16_t(R16(p.buffer + f * BlockAlign(v) + c * 2)) / 32768.0f;
}

// decoded XMA up to frame f of the current buffer; false past its end
bool XmaReady(Voice& v, uint32_t f) {
    const Packet& p = v.packets.front();
    uint32_t packets = p.bytes / kXmaPacketBytes;
    if (p.play_end && f >= p.play_end) return false;
    while (v.pcm.size() / v.channels <= f) {
        if (v.xma_packet >= packets || !v.xma_budget) return false;
        v.xma_budget--;
        v.xma->Packet(static_cast<const uint8_t*>(HostPtr(p.buffer + v.xma_packet++ * kXmaPacketBytes)), v.pcm);
    }
    return true;
}

// the frames the current packet plays to; XMA's own end is where its decoding runs out
uint32_t PacketEnd(Voice& v) {
    const Packet& p = v.packets.front();
    uint32_t end = v.type == kTypeXma ? ~0u : p.bytes / BlockAlign(v);
    if (p.play_end) end = std::min(end, p.play_end);
    return p.loops && p.loop_end ? std::min(p.loop_end, end) : end;
}

bool FrameReady(Voice& v, uint32_t f) { return f < PacketEnd(v) && (v.type != kTypeXma || XmaReady(v, f)); }

// decoding stops for the frame and picks up on the next, so the engine never waits on it
void ReportXmaStall(const Voice& v) {
    static bool logged = false;
    if (std::exchange(logged, true)) return;
    LOGR("xaudio: XMA voice at %u Hz, %u channels, pitch %.2f decodes %u packets a frame without enough samples", v.rate,
         v.channels, v.pitch, kXmaPacketsPerFrame);
}

// one output frame of the voice into out (channels interleaved), resampled by its rate and pitch
void RenderSource(Voice& v, float* out) {
    double step = double(v.rate) / kRate * std::exp2(v.pitch);
    constexpr uint32_t kMaxTurns = 64;  // packets or loops that play nothing
    uint32_t s = 0;
    uint32_t turns = 0;
    v.xma_budget = kXmaPacketsPerFrame;
    while (s < kFrame && !v.packets.empty()) {
        uint32_t f = uint32_t(v.frame);
        if (!FrameReady(v, f)) {
            if (v.type == kTypeXma && !v.xma_budget && f < PacketEnd(v)) {
                ReportXmaStall(v);
                break;
            }
            if (++turns > kMaxTurns) {
                DropPackets(v, kOk, g_done);
                break;
            }
            NextPacket(v);
            continue;
        }
        uint32_t g = FrameReady(v, f + 1) ? f + 1 : f;
        double t = v.frame - f;
        for (uint32_t c = 0; c < v.channels; c++) {
            float a = SourceSample(v, f, c);
            out[s * v.channels + c] = float(a + (SourceSample(v, g, c) - a) * t) * v.volume;
        }
        v.frame += step;
        v.played += step;
        s++;
    }
}

// Mixing

float* Destination(Voice* dest, std::vector<float>& master, uint32_t& channels) {
    if (!dest) {
        channels = kMasterChannels;
        return master.data();
    }
    channels = dest->channels;
    return dest->mix.data();
}

// in holds the voice's frame at in_channels; map entries past the destination's channels are dropped
void Route(const Voice& v, const float* in, uint32_t in_channels, std::vector<float>& master) {
    for (const Output& o : v.outputs) {
        uint32_t channels = 0;
        float* dst = Destination(o.dest, master, channels);
        for (const MapEntry& m : o.map) {
            if (m.in >= in_channels || m.out >= channels) continue;
            for (uint32_t s = 0; s < kFrame; s++) dst[s * channels + m.out] += in[s * in_channels + m.in] * m.volume;
        }
    }
}

// buf comes back holding the reverb's output, the channel count returned
uint32_t RunReverb(Voice& v, std::vector<float>& buf) {
    Reverb& r = *v.reverb;
    uint32_t in = r.host->InChannels();
    uint32_t out = r.host->OutChannels();
    for (uint32_t s = 0; s < kFrame; s++) {
        for (uint32_t c = 0; c < in; c++) {
            float sum = 0;
            for (uint32_t k = c; k < v.channels; k += in) sum += buf[s * v.channels + k];
            r.in[s * in + c] = sum;
        }
    }
    r.host->Process(r.in.data(), r.out.data(), kFrame);
    buf = r.out;
    return out;
}

// a source voice's frame, rendered under g_lock and run through its effects outside it
struct Rendered {
    uint32_t handle;
    uint32_t channels;
    std::vector<std::shared_ptr<GuestEffect>> effects;
    std::vector<float> samples;
};

// a frame of the whole graph into the 5.1 master; effect code runs without g_lock, as it may wait on title locks whose
// holders call the engine
void MixFrame(PPCContext& ctx, float* out) {
    std::vector<Rendered> sources;
    {
        std::lock_guard lock(g_lock);
        for (Voice* v : g_order) {
            if (v->ending && v->packets.empty()) {
                v->started = false;
                v->ending = false;
            }
            if (!v->source || !v->started || v->packets.empty()) continue;
            Rendered r{v->handle, v->channels, v->effects, std::vector<float>(size_t(kFrame) * v->channels, 0.0f)};
            RenderSource(*v, r.samples.data());
            sources.push_back(std::move(r));
        }
    }
    {
        std::lock_guard lock(g_effect_lock);
        for (Rendered& r : sources) {
            for (auto& e : r.effects)
                if (e && e->enabled && e->object) RunEffect(ctx, *e, r.samples, r.channels);
        }
    }
    std::vector<float> master(size_t(kFrame) * kMasterChannels, 0.0f);
    std::vector<uint32_t> submix_handles;
    {
        std::lock_guard lock(g_lock);
        for (Voice* v : g_order) {
            if (!v->source) {
                std::fill(v->mix.begin(), v->mix.end(), 0.0f);
                submix_handles.push_back(v->handle);
            }
        }
        for (const Rendered& r : sources)
            if (Voice* v = Find(r.handle)) Route(*v, r.samples.data(), r.channels, master);
    }
    for (uint32_t h : submix_handles) {
        std::vector<float> buf;
        uint32_t channels = 0;
        std::vector<std::shared_ptr<GuestEffect>> effects;
        bool has_reverb = false;
        uint32_t reverb_idx = ~0u;
        {
            std::lock_guard lock(g_lock);
            Voice* v = Find(h);
            if (!v || v->source) continue;
            buf = v->mix;
            channels = v->channels;
            effects = v->effects;
            if (v->reverb && v->reverb->enabled) {
                has_reverb = true;
                reverb_idx = v->reverb->index;
            }
        }
        if (!effects.empty()) {
            std::lock_guard lock(g_effect_lock);
            for (auto& e : effects)
                if (e && e->index < reverb_idx && e->enabled && e->object) RunEffect(ctx, *e, buf, channels);
        }
        if (has_reverb) {
            std::lock_guard lock(g_lock);
            Voice* v = Find(h);
            if (v && v->reverb && v->reverb->enabled) channels = RunReverb(*v, buf);
        }
        if (has_reverb && !effects.empty()) {
            std::lock_guard lock(g_effect_lock);
            for (auto& e : effects)
                if (e && e->index > reverb_idx && e->enabled && e->object) RunEffect(ctx, *e, buf, channels);
        }
        {
            std::lock_guard lock(g_lock);
            Voice* v = Find(h);
            if (!v) continue;
            for (float& x : buf) x *= v->volume;
            Route(*v, buf.data(), channels, master);
        }
    }
    std::vector<std::shared_ptr<GuestEffect>> master_effects;
    float master_vol = 1.0f;
    {
        std::lock_guard lock(g_lock);
        if (g_master) {
            master_effects = g_master->effects;
            master_vol = g_master->volume;
        }
    }
    if (!master_effects.empty()) {
        std::lock_guard lock(g_effect_lock);
        for (auto& e : master_effects)
            if (e && e->enabled && e->object) RunEffect(ctx, *e, master, kMasterChannels);
    }
    for (float& x : master) x *= master_vol;
    std::copy(master.begin(), master.end(), out);
}

void RunDone(PPCContext& ctx, const std::vector<Done>& done) {
    if (done.empty()) return;
    uint32_t info = mem::AllocSystem(kDoneInfoBytes);
    for (const Done& d : done) {
        W32(info, d.context);
        W32(info + 4, d.packet);
        W32(info + 8, d.status);
        CallGuest(ctx, d.fn, {info});
    }
    mem::FreeSystem(info);
}

void RunCallbacks(PPCContext& ctx) {
    std::vector<Callback> list;
    {
        std::lock_guard lock(g_lock);
        for (auto& [h, c] : g_callbacks) list.push_back(c);
    }
    for (const Callback& c : list) CallGuest(ctx, c.fn, {c.context});
}

// the host side: a frame at a time into the host's voice, keeping a few frames queued; the clock paces it without
// a device
void StartMixer() {
    StartHostThread("xaudio", [](PPCContext& ctx) {
        bool host = audio::OpenOutput();
        static_assert(kMasterChannels == audio::kChannels);
        std::vector<float> frame(size_t(kFrame) * kMasterChannels);
        uint32_t target = kQueueMin;
        auto deadline = std::chrono::steady_clock::now();
        for (;;) {
            if (host) {
                uint32_t queued = audio::QueuedBuffers();
                if (queued == 0 && target < kQueueMax) target++;
                if (queued >= target) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
            } else {
                deadline += std::chrono::microseconds(1000000ull * kFrame / kRate);
                std::this_thread::sleep_until(deadline);
            }
            RunCallbacks(ctx);
            MixFrame(ctx, frame.data());
            std::vector<Done> done;
            {
                std::lock_guard lock(g_lock);
                done.swap(g_done);
            }
            RunDone(ctx, done);
            audio::Submit(frame.data(), kFrame);
        }
    });
}

// every stream's channels; libavcodec splits the packets between streams of two channels, an odd one last
uint32_t XmaChannels(uint32_t init) {
    uint32_t streams = R8(init + kXmaStreams);
    uint32_t total = 0;
    for (uint32_t i = 0; i < streams; i++) {
        uint32_t channels = R8(init + kXmaStream + i * kXmaStreamBytes + kXmaStreamChannels);
        if (channels == 1 && i + 1 < streams) LOGR("xaudio: XMA voice with a mono stream before its last one");
        total += channels;
    }
    return total;
}

// Voices are guest objects shaped like the library's: titles that inline a wrapper call the voice's methods through
// its vtables, which hold the wrappers the host replaces

struct Slot {
    uint32_t offset;
    uint32_t fn;
};

uint32_t MakeVtable(const std::vector<Slot>& slots) {
    uint32_t vt = mem::AllocSystem(kVtableBytes);
    std::memset(HostPtr(vt), 0, kVtableBytes);
    for (const Slot& s : slots)
        if (s.offset < kVtableBytes) W32(vt + s.offset, s.fn);
    return vt;
}

void GetEffectStateMethod(PPCContext& ctx, uint8_t*);
void SetEffectStateMethod(PPCContext& ctx, uint8_t*);
void GetEffectParamMethod(PPCContext& ctx, uint8_t*);
void GetFormatMethod(PPCContext& ctx, uint8_t*);
void SubmitBufferMethod(PPCContext& ctx, uint8_t*);

std::vector<Slot> VoiceSlots() {
    std::vector<Slot> s;
#ifdef SUB_XAudioVoice_AddRef
    s.push_back({XDK_XAudioVoiceSlot_AddRef, SYM(XAudioVoice_AddRef)});
#endif
#ifdef SUB_XAudioVoice_Release
    s.push_back({XDK_XAudioVoiceSlot_Release, SYM(XAudioVoice_Release)});
#endif
    if constexpr (XDK_XAudioVoiceSlot_GetEffectState != xdk::kUnknown) {
#ifdef SUB_XAudioVoice_GetEffectState
        s.push_back({XDK_XAudioVoiceSlot_GetEffectState, SYM(XAudioVoice_GetEffectState)});
#else
        s.push_back({XDK_XAudioVoiceSlot_GetEffectState, dispatch::HostThunk(GetEffectStateMethod)});
#endif
    }
    // titles that inline it leave no wrapper to point at
    s.push_back({XDK_XAudioVoiceSlot_SetEffectState, dispatch::HostThunk(SetEffectStateMethod)});
    if constexpr (XDK_XAudioVoiceSlot_GetEffectParam != xdk::kUnknown) {
#ifdef SUB_XAudioVoice_GetEffectParam
        s.push_back({XDK_XAudioVoiceSlot_GetEffectParam, SYM(XAudioVoice_GetEffectParam)});
#else
        s.push_back({XDK_XAudioVoiceSlot_GetEffectParam, dispatch::HostThunk(GetEffectParamMethod)});
#endif
    }
    s.push_back({XDK_XAudioVoiceSlot_GetFormat, dispatch::HostThunk(GetFormatMethod)});
#ifdef SUB_XAudioVoice_SetEffectParam
    s.push_back({XDK_XAudioVoiceSlot_SetEffectParam, SYM(XAudioVoice_SetEffectParam)});
#endif
#ifdef SUB_XAudioVoice_SetVoiceOutput
    s.push_back({XDK_XAudioVoiceSlot_SetVoiceOutput, SYM(XAudioVoice_SetVoiceOutput)});
#endif
#ifdef SUB_XAudioVoice_SetVoiceOutputVolume
    s.push_back({XDK_XAudioVoiceSlot_SetVoiceOutputVolume, SYM(XAudioVoice_SetVoiceOutputVolume)});
#endif
#ifdef SUB_XAudioVoice_GetVoiceState
    s.push_back({XDK_XAudioVoiceSlot_GetVoiceState, SYM(XAudioVoice_GetVoiceState)});
#endif
#ifdef SUB_XAudioVoice_Stop
    s.push_back({XDK_XAudioVoiceSlot_Stop, SYM(XAudioVoice_Stop)});
#endif
#ifdef SUB_XAudioVoice_SetVolume
    s.push_back({XDK_XAudioVoiceSlot_SetVolume, SYM(XAudioVoice_SetVolume)});
#endif
    return s;
}

std::vector<Slot> SourceSlots() {
    std::vector<Slot> s;
#ifdef SUB_XAudioSourceVoice_SubmitPacket
    s.push_back({XDK_XAudioSourceSlot_SubmitPacket, SYM(XAudioSourceVoice_SubmitPacket)});
#endif
    s.push_back({XDK_XAudioSourceSlot_SubmitBuffer, dispatch::HostThunk(SubmitBufferMethod)});
#ifdef SUB_XAudioSourceVoice_Discontinuity
    s.push_back({XDK_XAudioSourceSlot_Discontinuity, SYM(XAudioSourceVoice_Discontinuity)});
#endif
#ifdef SUB_XAudioSourceVoice_GetPacketPosition
    s.push_back({XDK_XAudioSourceSlot_GetPacketPosition, SYM(XAudioSourceVoice_GetPacketPosition)});
#endif
#ifdef SUB_XAudioSourceVoice_SetPacketPosition
    s.push_back({XDK_XAudioSourceSlot_SetPacketPosition, SYM(XAudioSourceVoice_SetPacketPosition)});
#endif
#ifdef SUB_XAudioSourceVoice_SetPacketLoopCount
    s.push_back({XDK_XAudioSourceSlot_SetPacketLoopCount, SYM(XAudioSourceVoice_SetPacketLoopCount)});
#endif
#ifdef SUB_XAudioSourceVoice_GetStreamPosition
    s.push_back({XDK_XAudioSourceSlot_GetStreamPosition, SYM(XAudioSourceVoice_GetStreamPosition)});
#endif
#ifdef SUB_XAudioSourceVoice_SetPitch
    s.push_back({XDK_XAudioSourceSlot_SetPitch, SYM(XAudioSourceVoice_SetPitch)});
#endif
    return s;
}

// a build without the source part's place keeps plain handles
void ShapeVoice(uint32_t h) {
    XDK_VALUE kSourcePart = XDK_XAudio_VoiceSourcePart;
    if (kSourcePart == xdk::kUnknown) return;
    static const uint32_t voice_vtable = MakeVtable(VoiceSlots());
    static const uint32_t source_vtable = MakeVtable(SourceSlots());
    W32(h, voice_vtable);
    W32(h + kSourcePart, h + kSourcePartAt);
    W32(h + kSourcePartAt, source_vtable);
}

uint32_t NewHandle() {
    uint32_t h = mem::AllocSystem(kHandleBytes);
    if (!h) return 0;
    std::memset(HostPtr(h), 0, kHandleBytes);
    ShapeVoice(h);
    return h;
}

void Remove(uint32_t handle) {
    Voice* v = Find(handle);
    if (!v) return;
    if (v == g_master) g_master = nullptr;
    uint32_t h = v->handle;
    for (Voice* o : g_order)
        std::erase_if(o->outputs, [v](const Output& out) { return out.dest == v; });
    g_order.erase(std::remove(g_order.begin(), g_order.end(), v), g_order.end());
    g_voices.erase(h);
    mem::FreeSystem(h);
}

template <typename F>
uint64_t WithVoice(uint32_t handle, F f) {
    std::lock_guard lock(g_lock);
    Voice* v = Find(handle);
    return v ? f(*v) : kInvalidArg;
}

// (voice, effect, state out): 1 enabled, 0 bypassed
uint64_t GetEffectState(const kernel::Args& a) {
    uint32_t index = a[1];
    uint32_t out = a[2];
    if (!out) return kInvalidArg;
    return WithVoice(a[0], [&](Voice& v) {
        uint8_t state = 0;
        if (v.reverb && v.reverb->index == index) state = v.reverb->enabled ? 1 : 0;
        if (auto e = FindEffect(v, index)) state = e->enabled ? 1 : 0;
        W8(out, state);
        return kOk;
    });
}

void GetEffectStateMethod(PPCContext& ctx, uint8_t*) { ctx.r[3] = GetEffectState(kernel::Args{ctx}); }

// (voice, effect, state): 0 bypasses it
uint64_t SetEffectState(const kernel::Args& a) {
    uint32_t index = a[1];
    uint32_t state = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        if (v.reverb && v.reverb->index == index) v.reverb->enabled = state != 0;
        if (auto e = FindEffect(v, index)) e->enabled = state != 0;
        return kOk;
    });
}

void SetEffectStateMethod(PPCContext& ctx, uint8_t*) { ctx.r[3] = SetEffectState(kernel::Args{ctx}); }

// (voice, effect, param, type, value)
uint64_t GetEffectParam(PPCContext& ctx, const kernel::Args& a) {
    constexpr uint32_t kTypeFloat = 1;
    constexpr uint32_t kTypeBool = 2;
    constexpr uint32_t kTypeData = 3;
    constexpr uint32_t kReverbBytes = 0x30;
    uint32_t index = a[1];
    uint32_t param = a[2];
    uint32_t type = a[3];
    uint32_t value = a[4];
    std::shared_ptr<GuestEffect> effect;
    bool has_reverb = false;
    std::array<uint8_t, 0x30> reverb_raw{};
    {
        std::lock_guard lock(g_lock);
        Voice* v = Find(a[0]);
        if (!v) return kInvalidArg;
        if (auto e = FindEffect(*v, index); e && e->object) effect = std::move(e);
        if (v->reverb && v->reverb->index == index) {
            has_reverb = true;
            reverb_raw = v->reverb->raw;
        }
    }
    if (effect) {
        std::lock_guard lock(g_effect_lock);
        if (effect->object) {
            uint32_t fn = R32(R32(effect->object) + kEffectGetParam);
            if (fn) return CallGuest(ctx, fn, {effect->object, param, type, value});
        }
    }
    if (!value) return kInvalidArg;
    if (type == kTypeData) {
        uint32_t ptr = R32(value);
        uint32_t bytes = R32(value + 4);
        if (!ptr) return kInvalidArg;
        if (has_reverb && bytes == kReverbBytes) {
            for (uint32_t i = 0; i < kReverbBytes; i++) W8(ptr + i, reverb_raw[i]);
        } else {
            uint32_t n = std::min<uint32_t>(bytes, 0x1000);
            for (uint32_t i = 0; i < n; i++) W8(ptr + i, 0);
        }
        return kOk;
    }
    if (type == kTypeFloat || type == kTypeBool) W32(value, 0);
    return kOk;
}

void GetEffectParamMethod(PPCContext& ctx, uint8_t*) { ctx.r[3] = GetEffectParam(ctx, kernel::Args{ctx}); }

// (voice, 8 bytes out): {u8 type, u8 channels, u16 0, u32 rate}
void GetFormatMethod(PPCContext& ctx, uint8_t*) {
    uint32_t out = uint32_t(ctx.r[4]);
    ctx.r[3] = WithVoice(uint32_t(ctx.r[3]), [&](Voice& v) {
        W8(out, v.type);
        W8(out + 1, uint8_t(v.channels));
        W16(out + 2, 0);
        W32(out + 4, v.rate);
        return kOk;
    });
}

// (source part, {buffer, bytes, loops, loop start, loop end, ...}, flags)
void SubmitBufferMethod(PPCContext& ctx, uint8_t*) {
    uint32_t p = uint32_t(ctx.r[4]);
    uint32_t flags = uint32_t(ctx.r[5]);
    ctx.r[3] = WithVoice(uint32_t(ctx.r[3]), [&](Voice& v) {
        Packet k;
        k.buffer = Virtual(R32(p + kPacketBuffer));
        k.bytes = R32(p + kPacketBytes);
        k.loops = R32(p + kPacketLoops);
        if (k.loops > kMaxLoops) k.loops = kLoopForever;
        k.loop_start = R32(p + kPacketLoopStart);
        k.loop_end = R32(p + kBufferLoopEnd);
        k.play_begin = R32(p + kBufferPlayBegin);
        k.play_end = R32(p + kBufferPlayEnd);
        k.context = R32(p + kBufferPacketContext);
        if (!k.buffer || !k.bytes) return kInvalidArg;
        if (v.packets.empty()) v.frame = k.play_begin;
        v.packets.push_back(k);
        v.ending = (flags & kSubmitLast) != 0;
        return kOk;
    });
}

// (voice, flags): one already playing stays as it is; a title without the deferred start call starts at once
uint64_t Start(uint32_t handle, uint32_t flags) {
#ifndef SUB_XAudioStartDeferredVoices
    flags &= ~kStartDeferred;
#endif
    return WithVoice(handle, [&](Voice& v) {
        v.ending = false;
        if (v.started) return kOk;
        v.pending = (flags & kStartDeferred) != 0;
        v.started = !v.pending;
        return kOk;
    });
}

}  // namespace

// Engine

// (init, flags): reads pEffectTable (custom effects > Reverb) and pMasteringVoiceInit; the host mixer owns reverb
HLE_FUNC(XAudioInitialize) {
    uint32_t init = a[0];
    uint32_t master_chain = 0;
    bool make_master = false;
    {
        std::lock_guard lock(g_lock);
        if (init) {
            uint32_t table = R32(init + 0x04);
            if (table) {
                uint32_t n = R8(table);
                uint32_t e = R32(table + 0x04);
                for (uint32_t i = 0; i < n && e; i++) {
                    uint32_t entry = e + i * 12;
                    uint8_t id = R8(entry);
                    uint32_t create = R32(entry + kRegisteredCreate);
                    if (id > kReverbEffect && create) g_effect_create[id] = create;
                }
            }
            uint32_t master_init = R32(init + 0x08);
            if (master_init) g_master_effect_chain = R32(master_init);
        }
        g_engine_refs++;
        master_chain = g_master_effect_chain;
        make_master = !g_master && master_chain != 0;
    }
    if (make_master) {
        auto v = std::make_unique<Voice>();
        v->channels = kMasterChannels;
        ReadEffects(ctx, *v, master_chain);
        std::lock_guard lock(g_lock);
        if (!g_master) {
            uint32_t h = NewHandle();
            if (h) {
                v->handle = h;
                g_master = v.get();
                g_voices[h] = std::move(v);
            }
        } else {
            for (auto& e : v->effects)
                if (e && e->object) ReleaseEffect(ctx, *e);
        }
    }
    std::call_once(g_started, StartMixer);
    return kOk;
}

#ifdef SUB_XAudioShutDown
HLE_FUNC(XAudioShutDown) {
    std::lock_guard lock(g_lock);
    if (g_engine_refs) g_engine_refs--;
    return kOk;
}
#endif

#ifdef SUB_XAudioGetMasteringVoice
// (voice out): a guest object for its methods, what reaches it is the master mix
HLE_FUNC(XAudioGetMasteringVoice) {
    uint32_t master_chain = 0;
    {
        std::lock_guard lock(g_lock);
        if (!g_engine_refs) return kFail;
        if (g_master) {
            W32(a[0], g_master->handle);
            return kOk;
        }
        master_chain = g_master_effect_chain;
    }
    auto v = std::make_unique<Voice>();
    v->channels = kMasterChannels;
    if (master_chain) ReadEffects(ctx, *v, master_chain);
    std::lock_guard lock(g_lock);
    if (!g_engine_refs) {
        for (auto& e : v->effects)
            if (e && e->object) ReleaseEffect(ctx, *e);
        return kFail;
    }
    if (!g_master) {
        uint32_t h = NewHandle();
        if (!h) {
            for (auto& e : v->effects)
                if (e && e->object) ReleaseEffect(ctx, *e);
            return kFail;
        }
        v->handle = h;
        g_master = v.get();
        g_voices[h] = std::move(v);
    } else {
        for (auto& e : v->effects)
            if (e && e->object) ReleaseEffect(ctx, *e);
    }
    W32(a[0], g_master->handle);
    return kOk;
}
#endif

#ifdef SUB_XAudioStartDeferredVoices
HLE_FUNC(XAudioStartDeferredVoices) {
    std::lock_guard lock(g_lock);
    for (Voice* v : g_order) {
        v->started = v->started || v->pending;
        v->pending = false;
    }
    return kOk;
}
#endif

#ifdef SUB_XAudioRegisterRenderCallback
// (flags, fn, context, handle out): fn(context) each frame before it mixes
HLE_FUNC(XAudioRegisterRenderCallback) {
    std::lock_guard lock(g_lock);
    uint32_t h = g_next_callback++;
    g_callbacks[h] = {a[1], a[2]};
    if (a[3]) W32(a[3], h);
    return kOk;
}
#endif

#ifdef SUB_XAudioUnregisterRenderCallback
HLE_FUNC(XAudioUnregisterRenderCallback) {
    std::lock_guard lock(g_lock);
    g_callbacks.erase(a[0]);
    return kOk;
}
#endif

#ifdef SUB_XAudioRegisterEffects
// ({u8 count, entries of 12 bytes {u8 id out, size, create}}): ids from 0x80 as the library hands them out
HLE_FUNC(XAudioRegisterEffects) {
    if (!a[0]) return kInvalidArg;
    std::lock_guard lock(g_lock);
    uint32_t n = R8(a[0]);
    uint32_t e = R32(a[0] + 4);
    for (uint32_t i = 0; i < n && e; i++) {
        uint32_t entry = e + i * 12;
        uint8_t id = uint8_t(g_next_effect++);
        W8(entry, id);
        g_effect_create[id] = R32(entry + kRegisteredCreate);
    }
    return kOk;
}
#endif

#ifdef SUB_XAudioUnregisterEffects
HLE_FUNC(XAudioUnregisterEffects) { return kOk; }
#endif

// Voices

#ifdef SUB_XAudioCreateSourceVoice
// (init, voice out)
HLE_FUNC(XAudioCreateSourceVoice) {
    uint32_t init = a[0];
    auto v = std::make_unique<Voice>();
    v->source = true;
    v->type = R8(init + kSourceType);
    if (v->type == kTypePcm || v->type == kTypePcm8 || v->type == kTypeFloat) {
        v->channels = R8(init + kPcmChannels);
        v->rate = R32(init + kPcmRate);
    } else if (v->type == kTypeXma) {
        v->channels = XmaChannels(init);
        v->rate = R32(init + kXmaStream);
        if (!v->channels || v->channels > kMaxChannels) return kInvalidArg;
        v->xma = std::make_unique<audio::XmaDecoder>(v->rate, v->channels);
    } else {
        LOGE("xaudio: source voice type %u not understood", v->type);
        return kInvalidArg;
    }
    if (!v->channels || v->channels > kMaxChannels || !v->rate) return kInvalidArg;
    v->outputs = DefaultOutputs(v->channels);
    ReadEffects(ctx, *v, R32(init + kSourceEffects));
    if (kSourceDoneCallback != xdk::kUnknown && kSourceDoneContext != xdk::kUnknown) {
        v->done_callback = R32(init + kSourceDoneCallback);
        v->done_context = R32(init + kSourceDoneContext);
    }
    std::lock_guard lock(g_lock);
    uint32_t h = NewHandle();
    if (!h) return kFail;
    v->handle = h;
    g_order.push_back(v.get());
    g_voices[h] = std::move(v);
    W32(a[1], h);
    return kOk;
}
#endif

#if defined(SUB_XAudioCreateSubmixVoice) || defined(SUB_XAudioCreateSubmixVoiceInner)
static uint32_t CreateSubmixVoice(PPCContext& ctx, uint32_t init, uint32_t voice_out) {
    auto v = std::make_unique<Voice>();
    v->channels = std::clamp<uint32_t>(R8(init + kSubmixChannels), 1, kMaxChannels);
    v->rate = R32(init + kSubmixRate);
    if (v->rate != kRate) LOGR("xaudio: submix at %u Hz mixes at %u", v->rate, kRate);
    v->mix.assign(size_t(kFrame) * v->channels, 0.0f);
    if (uint32_t effect = R8(init + kSubmixEffectChannels)) v->effect_channels = effect;
    ReadEffects(ctx, *v, R32(init + kSubmixEffects));
    std::lock_guard lock(g_lock);
    uint32_t output = R32(init + kSubmixOutput);
    v->outputs = output ? ReadOutputs(output) : DefaultOutputs(v->channels);
    uint32_t h = NewHandle();
    if (!h) return kFail;
    v->handle = h;
    g_order.push_back(v.get());
    g_voices[h] = std::move(v);
    W32(voice_out, h);
    return kOk;
}
#endif

#ifdef SUB_XAudioCreateSubmixVoice
// (init, voice out)
HLE_FUNC(XAudioCreateSubmixVoice) { return CreateSubmixVoice(ctx, a[0], a[1]); }
#endif

#ifdef SUB_XAudioCreateSubmixVoiceInner
// (init, 0, voice out): the function XAudioCreateSubmixVoice wraps in its lock, called by titles that inline the wrapper
HLE_FUNC(XAudioCreateSubmixVoiceInner) { return CreateSubmixVoice(ctx, a[0], a[2]); }
#endif

#ifdef SUB_XAudioVoice_AddRef
HLE_FUNC(XAudioVoice_AddRef) {
    std::lock_guard lock(g_lock);
    Voice* v = Find(a[0]);
    return v ? ++v->refs : 0;
}
#endif

#ifdef SUB_XAudioVoice_Release
// the count left; the voice goes at 0
HLE_FUNC(XAudioVoice_Release) {
    std::vector<std::shared_ptr<GuestEffect>> effects;
    {
        std::lock_guard lock(g_lock);
        Voice* v = Find(a[0]);
        if (!v) return 0;
        if (--v->refs) return v->refs;
        effects = std::move(v->effects);
        Remove(a[0]);
    }
    for (auto& e : effects)
        if (e && e->object) ReleaseEffect(ctx, *e);
    return 0;
}
#endif

#ifdef SUB_XAudioVoice_GetEffectState
HLE_FUNC(XAudioVoice_GetEffectState) { return GetEffectState(a); }
#endif

#ifdef SUB_XAudioVoice_SetEffectState
HLE_FUNC(XAudioVoice_SetEffectState) { return SetEffectState(a); }
#endif

#ifdef SUB_XAudioVoice_GetEffectParam
HLE_FUNC(XAudioVoice_GetEffectParam) { return GetEffectParam(ctx, a); }
#endif

#ifdef SUB_XAudioVoice_SetEffectParam
// (voice, effect, param, type, value): the reverb's take type 3, {data, bytes}; title effects forward via vtable
HLE_FUNC(XAudioVoice_SetEffectParam) {
    constexpr uint32_t kTypeData = 3;
    constexpr uint32_t kReverbBytes = 0x30;
    uint32_t index = a[1];
    uint32_t param = a[2];
    uint32_t type = a[3];
    uint32_t value = a[4];
    std::shared_ptr<GuestEffect> effect;
    {
        std::lock_guard lock(g_lock);
        Voice* v = Find(a[0]);
        if (!v) return kInvalidArg;
        if (auto e = FindEffect(*v, index); e && e->object) {
            effect = std::move(e);
        } else if (v->reverb && v->reverb->index == index && type == kTypeData && value &&
                   R32(value + 4) == kReverbBytes && R32(value)) {
            SetReverb(*v->reverb, R32(value));
            return kOk;
        } else {
            return kOk;
        }
    }
    std::lock_guard lock(g_effect_lock);
    if (effect->object) {
        uint32_t fn = R32(R32(effect->object) + kEffectSetParam);
        if (fn) return CallGuest(ctx, fn, {effect->object, param, type, value});
    }
    return kOk;
}
#endif

#ifdef SUB_XAudioVoice_SetVoiceOutput
// (voice, output)
HLE_FUNC(XAudioVoice_SetVoiceOutput) {
    uint32_t output = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        v.outputs = output ? ReadOutputs(output) : DefaultOutputs(v.channels);
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioVoice_SetVoiceOutputVolume
// (voice, {u8 count, entries of {u8 output, {u8 count, entries of {u8 map entry, f32 volume}}}})
HLE_FUNC(XAudioVoice_SetVoiceOutputVolume) {
    uint32_t vol = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        uint32_t n = R8(vol);
        uint32_t e = R32(vol + 4);
        for (uint32_t i = 0; i < n && e; i++) {
            uint32_t out = R8(e + i * 8);
            uint32_t channels = R32(e + i * 8 + 4);
            if (out >= v.outputs.size() || !channels) continue;
            std::vector<MapEntry>& map = v.outputs[out].map;
            uint32_t m = R8(channels);
            uint32_t ce = R32(channels + 4);
            for (uint32_t k = 0; k < m && ce; k++) {
                uint32_t idx = R8(ce + k * 8);
                if (idx < map.size()) map[idx].volume = GF(ce + k * 8 + 4);
            }
        }
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioVoice_GetVoiceState
// (voice, u8 state out): a started voice that ran dry still plays, as the console's waits for more packets
HLE_FUNC(XAudioVoice_GetVoiceState) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        uint8_t state = v.pending ? kStateStarted : 0;
        if (v.started) state = kStatePlaying | kStateStarted;
        W8(out, state);
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioVoice_GetVolume
HLE_FUNC(XAudioVoice_GetVolume) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        uint32_t bits;
        std::memcpy(&bits, &v.volume, 4);
        W32(out, bits);
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioVoice_SetVolume
// (voice, f1 volume): linear
HLE_FUNC(XAudioVoice_SetVolume) {
    float volume = float(a.Float(0));
    return WithVoice(a[0], [&](Voice& v) {
        v.volume = volume;
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioVoice_Stop
// (voice, flags): the position stays for a later Start
HLE_FUNC(XAudioVoice_Stop) {
    return WithVoice(a[0], [](Voice& v) {
        v.started = false;
        v.pending = false;
        v.ending = false;
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_Start
// (voice, flags)
HLE_FUNC(XAudioSourceVoice_Start) { return Start(a[0], a[1]); }
#endif

#ifdef SUB_XAudioSourceVoice_StartInner
// (voice, flags): the function Start wraps in its lock, called by titles that inline the wrapper
HLE_FUNC(XAudioSourceVoice_StartInner) { return Start(a[0], a[1]); }
#endif

#ifdef SUB_XAudioSourceVoice_Discontinuity
// no more packets follow: the voice stops when the queued ones are played; an empty queue leaves it as it is
HLE_FUNC(XAudioSourceVoice_Discontinuity) {
    return WithVoice(a[0], [](Voice& v) {
        if (!v.packets.empty()) v.ending = true;
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_SubmitPacket
// (voice, packet, flags)
HLE_FUNC(XAudioSourceVoice_SubmitPacket) {
    uint32_t p = a[1];
    uint32_t flags = a[2];
    return WithVoice(a[0], [&](Voice& v) {
        Packet k;
        k.buffer = Virtual(R32(p + kPacketBuffer));
        k.bytes = R32(p + kPacketBytes);
        k.loops = R32(p + kPacketLoops);
        if (k.loops > kMaxLoops) k.loops = kLoopForever;
        // XMA loops its whole buffer here, this call's region units for it untraced
        if (v.type != kTypeXma) {
            k.loop_start = R32(p + kPacketLoopStart) / BlockAlign(v);
            uint32_t length = R32(p + kPacketLoopLength) / BlockAlign(v);
            k.loop_end = length ? k.loop_start + length : 0;
        }
        if (kPacketContext != xdk::kUnknown) k.context = R32(p + kPacketContext);
        if (!k.buffer || !k.bytes) return kInvalidArg;
        v.packets.push_back(k);
        v.ending = (flags & kSubmitLast) != 0;
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_FlushPackets
// each packet's callback runs in the caller, as the console's does
HLE_FUNC(XAudioSourceVoice_FlushPackets) {
    std::vector<Done> done;
    uint64_t hr = WithVoice(a[0], [&](Voice& v) {
        DropPackets(v, kAborted, done);
        v.frame = 0;
        v.xma_packet = 0;
        v.pcm.clear();
        return kOk;
    });
    RunDone(ctx, done);
    return hr;
}
#endif

#ifdef SUB_XAudioSourceVoice_GetPacketPosition
// (voice, bytes out): into the current packet
HLE_FUNC(XAudioSourceVoice_GetPacketPosition) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        W32(out, uint32_t(v.frame) * BlockAlign(v));
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_SetPacketPosition
HLE_FUNC(XAudioSourceVoice_SetPacketPosition) {
    uint32_t bytes = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        if (v.type != kTypeXma) v.frame = bytes / BlockAlign(v);
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_SetPacketLoopCount
// (voice, count): the current packet's
HLE_FUNC(XAudioSourceVoice_SetPacketLoopCount) {
    uint32_t count = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        if (!v.packets.empty()) v.packets.front().loops = count > kMaxLoops ? kLoopForever : count;
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_GetStreamPosition
// (voice, samples out): since the voice was made
HLE_FUNC(XAudioSourceVoice_GetStreamPosition) {
    uint32_t out = a[1];
    return WithVoice(a[0], [&](Voice& v) {
        W32(out, uint32_t(v.played));
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioSourceVoice_SetPitch
// (voice, f1 pitch): octaves
HLE_FUNC(XAudioSourceVoice_SetPitch) {
    float pitch = float(a.Float(0));
    return WithVoice(a[0], [&](Voice& v) {
        v.pitch = std::clamp(pitch, -4.0f, 4.0f);
        return kOk;
    });
}
#endif

#ifdef SUB_XAudioLock
// (type): 0x10001..0x10003 spinlock lock/trylock/unlock, 0x20001..0x20003 critical section lock/trylock/unlock
HLE_FUNC(XAudioLock) {
    switch (a[0]) {
    case 0x10001:
        g_effect_lock.lock();
        ++tl_spin_depth;
        return kOk;
    case 0x10002:
        if (g_effect_lock.try_lock()) {
            ++tl_spin_depth;
            return kOk;
        }
        return kAborted;
    case 0x10003:
        if (tl_spin_depth > 0) {
            --tl_spin_depth;
            g_effect_lock.unlock();
        }
        return kOk;
    case 0x20001:
        g_effect_lock.lock();
        ++tl_cs_depth;
        return kOk;
    case 0x20002:
        if (g_effect_lock.try_lock()) {
            ++tl_cs_depth;
            return kOk;
        }
        return kAborted;
    case 0x20003:
        if (tl_cs_depth > 0) {
            --tl_cs_depth;
            g_effect_lock.unlock();
        }
        return kOk;
    default:
        return kInvalidArg;
    }
}
#endif

#ifdef SUB_XAudioFrameBuffer_GetInfo
// (frameBuffer, out 12 bytes): reads format, rate, sample pointer from (frameBuffer - kBufferContext) + 0x14..0x1C
HLE_FUNC(XAudioFrameBuffer_GetInfo) {
    uint32_t fb = a[0];
    uint32_t out = a[1];
    if (!fb || !out) return kInvalidArg;
    uint32_t buf = fb - kBufferContext;
    W32(out + 0, R32(buf + 0x14));
    W32(out + 4, R32(buf + 0x18));
    W32(out + 8, R32(buf + 0x1C));
    return kOk;
}
#endif

}  // namespace xaudio

#endif

namespace xaudio {

void RegisterEffect(uint8_t id, uint32_t create) {
#ifdef SUB_XAudioInitialize
    if (id == kReverbEffect || !create) return;
    std::lock_guard lock(g_lock);
    g_effect_create[id] = create;
#else
    (void)id;
    (void)create;
#endif
}

}  // namespace xaudio
