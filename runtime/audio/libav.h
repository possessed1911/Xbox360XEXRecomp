#pragma once
// libavcodec and libavutil from FFmpeg's LGPL shared build, loaded at run time
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mem.h>
}

namespace audio {

#define AV_FUNC(f) decltype(&::f) f = nullptr

// the libavcodec and libavutil calls the decoders make
struct Av {
    AV_FUNC(avcodec_find_decoder);
    AV_FUNC(avcodec_alloc_context3);
    AV_FUNC(avcodec_open2);
    AV_FUNC(avcodec_free_context);
    AV_FUNC(avcodec_send_packet);
    AV_FUNC(avcodec_receive_frame);
    AV_FUNC(avcodec_flush_buffers);
    AV_FUNC(av_packet_alloc);
    AV_FUNC(av_packet_free);
    AV_FUNC(av_new_packet);
    AV_FUNC(av_packet_unref);
    AV_FUNC(av_frame_alloc);
    AV_FUNC(av_frame_free);
    AV_FUNC(av_channel_layout_default);
    AV_FUNC(av_mallocz);

    bool Load();
};

#undef AV_FUNC

// null when the libraries are missing
const Av* Libav();

}  // namespace audio
