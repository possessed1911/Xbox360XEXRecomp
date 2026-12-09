#pragma once
// A whole song file played on an XAudio2 voice of its own, decoded by Media Foundation (WMA, MP3, AAC, FLAC, WAV)
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace audio {

// One thread drives it, with COM and Media Foundation started on that thread
class SongPlayer {
public:
    SongPlayer();
    ~SongPlayer();
    // name's extension tells Media Foundation the format; false when the song cannot be decoded or played
    bool Load(const std::vector<uint8_t>& file, const std::wstring& name);
    void Stop();
    // keeps the voice fed; true once, when the song has played to its end
    bool Pump();
    void SetPaused(bool paused);
    void SetVolume(float volume);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace audio
