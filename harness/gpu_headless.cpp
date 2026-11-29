// the renderer without a GPU: shaders are translated, frames counted
#include <memory>

#include "core/log.h"
#include "gpu/backend.h"
#include "harness.h"
#include "kernel/kernel.h"

namespace gpu {
namespace {

class HeadlessBackend final : public Backend {
public:
    bool Init(uint32_t, uint32_t) override { return true; }
    void Draw(const State&, const DrawArgs&) override {}
    void Clear(const State&, uint32_t, const float*, float, uint32_t, const Rect*) override {}
    void Resolve(const State&, const ResolveArgs&) override {}
    void Present(const uint32_t*) override {
        if (harness::g_frames++ == 0) LOGR("harness: first frame");
    }
    void BeginQuery(uint32_t) override {}
    void EndQuery(uint32_t) override {}
    bool QueryResult(uint32_t, uint32_t& samples) override {
        samples = 0;
        return true;
    }
};

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<HeadlessBackend>(); }
app::Renderer Renderer(app::Renderer setting) { return setting; }
bool Supported(app::Renderer) { return true; }
void LogSupport() {}
std::unique_ptr<Backend> CreateRenderer(app::Renderer) { return CreateBackend(); }

void NoRenderer() {
    LOGE("harness: no renderer");
    kernel::Shutdown(1);
}

}  // namespace gpu
