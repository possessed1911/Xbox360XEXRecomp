#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace audio {

// XMA to PCM through libavcodec's WMA Pro decoder, each frame out once it is whole, the stream carried across packets
// as on the console; silence where FFmpeg's libraries are missing
class XmaDecoder {
public:
    static constexpr uint32_t kPacketBytes = 2048;

    // channels in streams of two, an odd one last
    XmaDecoder(uint32_t rate, uint32_t channels);
    ~XmaDecoder();
    // one XMA packet; the frames it completes, 16 bit and interleaved, appended to pcm
    void Packet(const uint8_t* packet, std::vector<int16_t>& pcm);
    // the next packet does not follow the last one: the frame left open is dropped
    void Jump();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
