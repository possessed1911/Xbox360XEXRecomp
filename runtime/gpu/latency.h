#pragma once
#include <cstdint>
#include <memory>

// Anti latency: a frame's simulation starts only as early as lets its commands reach the GPU just as the GPU frees up,
// so no frame waits in a queue between reading input and being drawn. Timed by the GPU's fence alone, on any vendor.
namespace gpu::latency {

// a renderer's frame fence: its frames finish in order as its value passes
class FrameFence {
public:
    virtual ~FrameFence() = default;
    // until the GPU passed value; on the anti latency thread
    virtual void Wait(uint64_t value) = 0;
};

// any thread; off by default, and off waits for nothing
void Enable(bool on);
// render thread, before each submit to the GPU
void Executed();
// render thread, once a frame's last commands went: the frame is done when fence passes value
void Submitted(const std::shared_ptr<FrameFence>& fence, uint64_t value);
// the title's thread where a frame's simulation starts, before it reads input
void SimulationStart();

}  // namespace gpu::latency
