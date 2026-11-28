#pragma once
#include <cstdint>

namespace xaudio {

// Registers a guest effect constructor outside XAudioRegisterEffects (e.g., XHV's static effect table).
void RegisterEffect(uint8_t id, uint32_t create);

}  // namespace xaudio
