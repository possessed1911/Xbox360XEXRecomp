// XMA packets split into whole frames, each one through libavcodec's WMA Pro decoder in a packet of its own, so nothing
// is held back. FFmpeg's LGPL libraries are loaded at run time, without them XMA plays as silence.
#include "audio/xma_decoder.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

#include "core/log.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mem.h>
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace audio {

namespace {

constexpr uint32_t kFrameSamples = 512;
constexpr uint32_t kPacketBits = XmaDecoder::kPacketBytes * 8;
// XMA packet header: frames 6 bits, bits of the open frame continued here 15, 3 unused, packets to skip 8
constexpr uint32_t kHeaderBits = 32;
constexpr uint32_t kContinuedAt = 6;
constexpr uint32_t kSkipAt = 24;
constexpr uint32_t kSkipBits = 8;
constexpr uint32_t kLengthBits = 15;  // a frame starts with its length in bits
constexpr uint32_t kMaxFrameBits = 1u << kLengthBits;
// WMA Pro packet: sequence 4 bits, 2 unused, continued bits 15, then the frame
constexpr uint32_t kWmaHeaderBits = 21;
constexpr uint32_t kSequenceBits = 4;
constexpr int kWmaPacketBytes = 4095;  // the largest whose frame length field stays 15 bits
// WMA Pro's WAVEFORMATEX extension: bits per sample at 0, coding options at 14
constexpr int kExtraBytes = 18;
constexpr int kDecodeFlagsAt = 14;
constexpr uint16_t kDecodeFlags = 0x10D6;  // the options every XMA stream is coded with

#ifdef _WIN32
const std::string kAvcodec = "avcodec-" + std::to_string(LIBAVCODEC_VERSION_MAJOR) + ".dll";
const std::string kAvutil = "avutil-" + std::to_string(LIBAVUTIL_VERSION_MAJOR) + ".dll";
void* OpenLibrary(const std::string& name) { return LoadLibraryA(name.c_str()); }
void* Symbol(void* lib, const char* name) { return reinterpret_cast<void*>(GetProcAddress(HMODULE(lib), name)); }
#else
const std::string kAvcodec = "libavcodec.so." + std::to_string(LIBAVCODEC_VERSION_MAJOR);
const std::string kAvutil = "libavutil.so." + std::to_string(LIBAVUTIL_VERSION_MAJOR);
void* OpenLibrary(const std::string& name) { return dlopen(name.c_str(), RTLD_NOW); }
void* Symbol(void* lib, const char* name) { return dlsym(lib, name); }
#endif

#define AV_FUNC(f) decltype(&::f) f = nullptr
#define AV_LOAD(lib, f) ok = (f = reinterpret_cast<decltype(f)>(Symbol(lib, #f))) && ok

// the libavcodec and libavutil calls this file makes
struct Av {
    AV_FUNC(avcodec_find_decoder);
    AV_FUNC(avcodec_alloc_context3);
    AV_FUNC(avcodec_open2);
    AV_FUNC(avcodec_free_context);
    AV_FUNC(avcodec_send_packet);
    AV_FUNC(avcodec_receive_frame);
    AV_FUNC(av_packet_alloc);
    AV_FUNC(av_packet_free);
    AV_FUNC(av_new_packet);
    AV_FUNC(av_packet_unref);
    AV_FUNC(av_frame_alloc);
    AV_FUNC(av_frame_free);
    AV_FUNC(av_channel_layout_default);
    AV_FUNC(av_mallocz);

    bool Load() {
        void* codec = OpenLibrary(kAvcodec);
        void* util = OpenLibrary(kAvutil);
        if (!codec || !util) return false;
        bool ok = true;
        AV_LOAD(codec, avcodec_find_decoder);
        AV_LOAD(codec, avcodec_alloc_context3);
        AV_LOAD(codec, avcodec_open2);
        AV_LOAD(codec, avcodec_free_context);
        AV_LOAD(codec, avcodec_send_packet);
        AV_LOAD(codec, avcodec_receive_frame);
        AV_LOAD(codec, av_packet_alloc);
        AV_LOAD(codec, av_packet_free);
        AV_LOAD(codec, av_new_packet);
        AV_LOAD(codec, av_packet_unref);
        AV_LOAD(util, av_frame_alloc);
        AV_LOAD(util, av_frame_free);
        AV_LOAD(util, av_channel_layout_default);
        AV_LOAD(util, av_mallocz);
        return ok;
    }
};

// null when the libraries are missing
const Av* Library() {
    static Av av;
    static bool loaded = false;
    static std::once_flag once;
    std::call_once(once, [] {
        loaded = av.Load();
        if (!loaded) LOGE("XMA: %s or %s is missing, XMA plays as silence", kAvcodec.c_str(), kAvutil.c_str());
    });
    return loaded ? &av : nullptr;
}

// bit strings are most significant bit first
uint32_t Bit(const uint8_t* data, uint32_t at) { return data[at >> 3] >> (7 - (at & 7)) & 1; }

uint32_t ReadBits(const uint8_t* data, uint32_t at, uint32_t count) {
    uint32_t value = 0;
    for (uint32_t i = 0; i < count; i++) value = value << 1 | Bit(data, at + i);
    return value;
}

void WriteBit(uint8_t* data, uint32_t at, uint32_t bit) {
    uint8_t mask = uint8_t(0x80 >> (at & 7));
    data[at >> 3] = bit ? uint8_t(data[at >> 3] | mask) : uint8_t(data[at >> 3] & ~mask);
}

void WriteBits(uint8_t* data, uint32_t at, uint32_t value, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) WriteBit(data, at + i, value >> (count - 1 - i) & 1);
}

void CopyBits(uint8_t* dst, uint32_t to, const uint8_t* src, uint32_t from, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) WriteBit(dst, to + i, Bit(src, from + i));
}

struct Stream {
    AVCodecContext* ctx = nullptr;
    uint32_t channels = 2;
    uint32_t next = 0;      // the packet number its next packet has
    uint32_t sequence = 0;  // of its WMA Pro packets
    std::vector<uint8_t> open = std::vector<uint8_t>(kMaxFrameBits / 8);  // the frame running into the next packet
    uint32_t open_bits = 0;
    std::vector<int16_t> pcm;  // decoded, its channels interleaved
};

// the console decoder has four rates, a stream at another decodes at the next one up
uint32_t DecodeRate(uint32_t rate) {
    if (rate > 44100) return 48000;
    if (rate > 32000) return 44100;
    if (rate > 24000) return 32000;
    return 24000;
}

}  // namespace

struct XmaDecoder::Impl {
    const Av* av = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    std::vector<Stream> streams;
    uint32_t packets = 0;  // seen

    Impl(uint32_t rate, uint32_t channels);
    ~Impl() { Close(); }

    bool Open(Stream& s, uint32_t rate);
    void Close();
    Stream& Owner(uint32_t skip);
    void Walk(Stream& s, const uint8_t* data);
    void Keep(Stream& s, const uint8_t* data, uint32_t from, uint32_t count);
    void Decode(Stream& s, const uint8_t* bits, uint32_t at, uint32_t length);
    void Append(Stream& s) const;
    void Interleave(std::vector<int16_t>& pcm);
};

XmaDecoder::Impl::Impl(uint32_t rate, uint32_t channels) {
    streams.resize((channels + 1) / 2);
    for (uint32_t i = 0; i < streams.size(); i++) {
        streams[i].next = i;  // one packet a stream to begin with
        if (i * 2 + 1 == channels) streams[i].channels = 1;
    }
    av = Library();
    if (!av) return;
    packet = av->av_packet_alloc();
    frame = av->av_frame_alloc();
    bool ok = packet && frame;
    for (Stream& s : streams) ok = ok && Open(s, DecodeRate(rate));
    if (!ok) Close();
}

bool XmaDecoder::Impl::Open(Stream& s, uint32_t rate) {
    const AVCodec* codec = av->avcodec_find_decoder(AV_CODEC_ID_WMAPRO);
    s.ctx = codec ? av->avcodec_alloc_context3(codec) : nullptr;
    if (!s.ctx) return false;
    s.ctx->sample_rate = int(rate);
    av->av_channel_layout_default(&s.ctx->ch_layout, int(s.channels));
    s.ctx->block_align = kWmaPacketBytes;
    s.ctx->extradata = static_cast<uint8_t*>(av->av_mallocz(kExtraBytes + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!s.ctx->extradata) return false;
    s.ctx->extradata_size = kExtraBytes;
    s.ctx->extradata[0] = 16;
    s.ctx->extradata[kDecodeFlagsAt] = uint8_t(kDecodeFlags & 0xFF);
    s.ctx->extradata[kDecodeFlagsAt + 1] = uint8_t(kDecodeFlags >> 8);
    if (av->avcodec_open2(s.ctx, codec, nullptr) < 0) {
        LOGE("XMA: the WMA Pro decoder takes no %u Hz %u channel stream", rate, s.channels);
        return false;
    }
    return true;
}

void XmaDecoder::Impl::Close() {
    if (!av) return;
    for (Stream& s : streams) av->avcodec_free_context(&s.ctx);
    av->av_packet_free(&packet);
    av->av_frame_free(&frame);
    av = nullptr;
}

// each stream's packets follow its first one by the skip counts in their headers
Stream& XmaDecoder::Impl::Owner(uint32_t skip) {
    auto earliest = [](const Stream& a, const Stream& b) { return a.next < b.next; };
    Stream& s = *std::min_element(streams.begin(), streams.end(), earliest);
    s.next = packets + 1 + skip;
    packets++;
    return s;
}

// the rest of the open frame, the frames whole in the packet, then what runs on into the next packet
void XmaDecoder::Impl::Walk(Stream& s, const uint8_t* data) {
    uint32_t continued = ReadBits(data, kContinuedAt, kLengthBits);
    uint32_t taken = std::min(continued, kPacketBits - kHeaderBits);
    uint32_t at = kHeaderBits + taken;
    if (!continued) s.open_bits = 0;
    if (s.open_bits) Keep(s, data, kHeaderBits, taken);
    if (s.open_bits && taken == continued) {
        Decode(s, s.open.data(), 0, s.open_bits);
        s.open_bits = 0;
    }
    while (at < kPacketBits) {
        uint32_t left = kPacketBits - at;
        uint32_t length = left > kLengthBits ? ReadBits(data, at, kLengthBits) : 0;
        if (length <= kLengthBits || length > left) break;
        Decode(s, data, at, length);
        at += length;
    }
    // padding instead when the next packet continues nothing
    Keep(s, data, at, kPacketBits - at);
}

void XmaDecoder::Impl::Keep(Stream& s, const uint8_t* data, uint32_t from, uint32_t count) {
    if (s.open_bits + count > kMaxFrameBits) {
        s.open_bits = 0;
        return;
    }
    CopyBits(s.open.data(), s.open_bits, data, from, count);
    s.open_bits += count;
}

// one whole frame, always 512 samples a channel: silence where libavcodec gives fewer, its first frame or a trimmed end
void XmaDecoder::Impl::Decode(Stream& s, const uint8_t* bits, uint32_t at, uint32_t length) {
    size_t before = s.pcm.size();
    bool fits = kWmaHeaderBits + length <= uint32_t(kWmaPacketBytes) * 8;
    if (av && fits && av->av_new_packet(packet, kWmaPacketBytes) == 0) {
        std::memset(packet->data, 0, kWmaPacketBytes);
        WriteBits(packet->data, 0, s.sequence++, kSequenceBits);
        // the frame's last bit stays 0: no more frames in this packet
        CopyBits(packet->data, kWmaHeaderBits, bits, at, length - 1);
        if (av->avcodec_send_packet(s.ctx, packet) == 0) {
            while (av->avcodec_receive_frame(s.ctx, frame) == 0) Append(s);
        }
        av->av_packet_unref(packet);
    }
    size_t whole = before + size_t(kFrameSamples) * s.channels;
    if (s.pcm.size() < whole) s.pcm.resize(whole);
}

// planar float to interleaved 16 bit
void XmaDecoder::Impl::Append(Stream& s) const {
    if (frame->format != AV_SAMPLE_FMT_FLTP) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGE("XMA: the decoder gave sample format %d", frame->format);
        return;
    }
    int planes = frame->ch_layout.nb_channels;
    size_t at = s.pcm.size();
    s.pcm.resize(at + size_t(frame->nb_samples) * s.channels);
    for (int i = 0; i < frame->nb_samples; i++) {
        for (uint32_t c = 0; c < s.channels; c++) {
            const float* plane = reinterpret_cast<const float*>(frame->extended_data[std::min(int(c), planes - 1)]);
            s.pcm[at++] = int16_t(std::clamp(plane[i], -1.0f, 1.0f) * 32767.0f);
        }
    }
}

// the frames every stream has decoded, channels in stream order
void XmaDecoder::Impl::Interleave(std::vector<int16_t>& pcm) {
    size_t frames = SIZE_MAX;
    for (const Stream& s : streams) frames = std::min(frames, s.pcm.size() / s.channels);
    for (size_t f = 0; f < frames; f++) {
        for (const Stream& s : streams) {
            auto first = s.pcm.begin() + ptrdiff_t(f * s.channels);
            pcm.insert(pcm.end(), first, first + ptrdiff_t(s.channels));
        }
    }
    for (Stream& s : streams) s.pcm.erase(s.pcm.begin(), s.pcm.begin() + ptrdiff_t(frames * s.channels));
}

XmaDecoder::XmaDecoder(uint32_t rate, uint32_t channels) : impl_(std::make_unique<Impl>(rate, channels)) {}
XmaDecoder::~XmaDecoder() = default;

void XmaDecoder::Packet(const uint8_t* data, std::vector<int16_t>& pcm) {
    Impl& d = *impl_;
    d.Walk(d.Owner(ReadBits(data, kSkipAt, kSkipBits)), data);
    d.Interleave(pcm);
}

void XmaDecoder::Jump() {
    for (Stream& s : impl_->streams) s.open_bits = 0;
}

}  // namespace audio
