// xWMA packets through libavcodec's WMA v2 and WMA Pro decoders. xWMA streams carry no codec data, so the decoders
// get the fixed options every xWMA stream is coded with.
#include "audio/wma_decoder.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "audio/libav.h"
#include "core/log.h"

namespace audio {

namespace {

// WMA v2 codec data: 6 bytes, the coding flags at 4
constexpr int kV2ExtraBytes = 6;
constexpr int kV2FlagsAt = 4;
constexpr uint8_t kV2Flags = 31;
// WMA Pro codec data: 18 bytes, bits per sample at 0, channel mask at 2, coding options at 14
constexpr int kProExtraBytes = 18;
constexpr int kProMaskAt = 2;
constexpr int kProFlagsAt = 14;
constexpr uint16_t kProFlags = 0xE0;
constexpr uint8_t kBitsPerSample = 16;

void Put16(uint8_t* at, uint32_t v) {
    at[0] = uint8_t(v);
    at[1] = uint8_t(v >> 8);
}

void Put32(uint8_t* at, uint64_t v) {
    Put16(at, uint32_t(v));
    Put16(at + 2, uint32_t(v >> 16));
}

}  // namespace

struct WmaDecoder::Impl {
    const Av* av = nullptr;
    AVCodecContext* ctx = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    uint32_t channels = 1;
    uint32_t packet_bytes = 0;

    explicit Impl(const Format& f);
    ~Impl() { Close(); }

    bool Open(const Format& f);
    bool SetCodecData(bool pro);
    void Close();
    void Append(std::vector<int16_t>& pcm) const;
};

WmaDecoder::Impl::Impl(const Format& f) : channels(f.channels), packet_bytes(f.packet_bytes) {
    av = Libav();
    if (!av) return;
    packet = av->av_packet_alloc();
    frame = av->av_frame_alloc();
    if (!packet || !frame || !Open(f)) Close();
}

bool WmaDecoder::Impl::Open(const Format& f) {
    const AVCodec* codec = av->avcodec_find_decoder(f.pro ? AV_CODEC_ID_WMAPRO : AV_CODEC_ID_WMAV2);
    ctx = codec ? av->avcodec_alloc_context3(codec) : nullptr;
    if (!ctx) return false;
    ctx->sample_rate = int(f.rate);
    ctx->bit_rate = int64_t(f.bytes_per_second) * 8;
    ctx->block_align = int(f.packet_bytes);
    ctx->bits_per_coded_sample = kBitsPerSample;
    av->av_channel_layout_default(&ctx->ch_layout, int(f.channels));
    if (!SetCodecData(f.pro)) return false;
    if (av->avcodec_open2(ctx, codec, nullptr) < 0) {
        LOGE("WMA: the decoder takes no %u Hz %u channel stream", f.rate, f.channels);
        return false;
    }
    return true;
}

bool WmaDecoder::Impl::SetCodecData(bool pro) {
    int size = pro ? kProExtraBytes : kV2ExtraBytes;
    ctx->extradata = static_cast<uint8_t*>(av->av_mallocz(size_t(size) + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!ctx->extradata) return false;
    ctx->extradata_size = size;
    if (!pro) {
        ctx->extradata[kV2FlagsAt] = kV2Flags;
        return true;
    }
    Put16(ctx->extradata, kBitsPerSample);
    Put32(ctx->extradata + kProMaskAt, ctx->ch_layout.u.mask);
    Put16(ctx->extradata + kProFlagsAt, kProFlags);
    return true;
}

void WmaDecoder::Impl::Close() {
    if (!av) return;
    av->avcodec_free_context(&ctx);
    av->av_packet_free(&packet);
    av->av_frame_free(&frame);
    av = nullptr;
}

// planar float to interleaved 16 bit
void WmaDecoder::Impl::Append(std::vector<int16_t>& pcm) const {
    if (frame->format != AV_SAMPLE_FMT_FLTP) {
        static bool logged = false;
        if (!std::exchange(logged, true)) LOGE("WMA: the decoder gave sample format %d", frame->format);
        return;
    }
    int planes = frame->ch_layout.nb_channels;
    size_t at = pcm.size();
    pcm.resize(at + size_t(frame->nb_samples) * channels);
    for (int i = 0; i < frame->nb_samples; i++) {
        for (uint32_t c = 0; c < channels; c++) {
            const float* plane = reinterpret_cast<const float*>(frame->extended_data[std::min(int(c), planes - 1)]);
            pcm[at++] = int16_t(std::clamp(plane[i], -1.0f, 1.0f) * 32767.0f);
        }
    }
}

WmaDecoder::WmaDecoder(const Format& format) : impl_(std::make_unique<Impl>(format)) {}
WmaDecoder::~WmaDecoder() = default;

void WmaDecoder::Packet(const uint8_t* data, std::vector<int16_t>& pcm) {
    Impl& d = *impl_;
    if (!d.av || d.av->av_new_packet(d.packet, int(d.packet_bytes)) != 0) return;
    std::memcpy(d.packet->data, data, d.packet_bytes);
    if (d.av->avcodec_send_packet(d.ctx, d.packet) == 0) {
        while (d.av->avcodec_receive_frame(d.ctx, d.frame) == 0) d.Append(pcm);
    }
    d.av->av_packet_unref(d.packet);
}

void WmaDecoder::Jump() {
    if (impl_->av) impl_->av->avcodec_flush_buffers(impl_->ctx);
}

}  // namespace audio
