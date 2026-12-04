#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace audio {

// xWMA, the WMA v2 and WMA Pro packets XAudio2 takes, to PCM through libavcodec; silence where FFmpeg's libraries
// are missing
class WmaDecoder {
public:
    struct Format {
        bool pro;  // WMA Pro, else WMA v2
        uint32_t channels;
        uint32_t rate;
        uint32_t bytes_per_second;
        uint32_t packet_bytes;
    };

    explicit WmaDecoder(const Format& format);
    ~WmaDecoder();
    // one packet; its samples, 16 bit and interleaved, appended to pcm
    void Packet(const uint8_t* packet, std::vector<int16_t>& pcm);
    // the next packet does not follow the last one
    void Jump();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
