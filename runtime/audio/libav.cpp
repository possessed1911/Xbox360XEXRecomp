#include "audio/libav.h"

#include <mutex>
#include <string>

#include "core/log.h"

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

#define AV_LOAD(lib, f) ok = (f = reinterpret_cast<decltype(f)>(Symbol(lib, #f))) && ok

}  // namespace

bool Av::Load() {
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
    AV_LOAD(codec, avcodec_flush_buffers);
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

const Av* Libav() {
    static Av av;
    static bool loaded = false;
    static std::once_flag once;
    std::call_once(once, [] {
        loaded = av.Load();
        if (!loaded) LOGE("audio: %s or %s is missing, XMA and WMA play as silence", kAvcodec.c_str(), kAvutil.c_str());
    });
    return loaded ? &av : nullptr;
}

}  // namespace audio
