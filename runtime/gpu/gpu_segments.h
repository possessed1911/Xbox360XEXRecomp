#pragma once
// Per-pass GPU time for the perf log, shared by every renderer. A backend marks where each pass starts with a
// timestamp it writes itself (Mark returns the timestamp index, or kNone when the pass goes on); the closing
// timestamp comes from Close. Once the frame's GPU work is done the backend reads the timestamps back and hands them
// to Collect; Report gives the averages once a second.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace gpu {

enum class GpuPass : uint8_t { Shadow, Scene, Color, Post, Resolve, Present };

class GpuSegments {
public:
    static constexpr uint32_t kMax = 192;            // passes per frame
    static constexpr uint32_t kStamps = kMax + 1;    // timestamps per frame
    static constexpr uint32_t kSlots = 4;
    static constexpr uint32_t kNone = ~0u;

    void BeginFrame(uint32_t slot) {
        Slot& s = slots_[slot % kSlots];
        s.n = 0;
        s.closed = false;
        cur_ = ~0ull;
        epoch_ = 0;
        for (uint32_t& c : counts_) c = 0;
    }

    // the timestamp index a pass starting now writes, kNone while the pass in progress continues
    uint32_t Mark(uint32_t slot, GpuPass p, uint64_t target, uint32_t w, uint32_t h) {
        Slot& s = slots_[slot % kSlots];
        if (s.closed) return kNone;
        bool counted = p == GpuPass::Shadow || p == GpuPass::Scene || p == GpuPass::Color;
        uint64_t key = uint64_t(p) * 0x9E3779B97F4A7C15ull ^ (counted ? target * 0xC2B2AE3D27D4EB4Full + epoch_ : 0);
        if (counted) key ^= (uint64_t(w) << 20 | h) * 0x165667B19E3779F9ull;
        if (s.n && key == cur_) return kNone;
        if (s.n >= kMax) return kNone;
        cur_ = key;
        if (p == GpuPass::Resolve) epoch_++;
        char label[64];
        static const char* const kNames[] = {"shadow", "scene", "color", "post", "resolve", "present"};
        const char* name = kNames[uint32_t(p)];
        if (counted) {
            std::snprintf(label, sizeof(label), "%s#%u %ux%u", name, counts_[uint32_t(p)]++, w, h);
        } else {
            std::snprintf(label, sizeof(label), "%s", name);
        }
        s.labels[s.n] = Intern(label);
        return s.n++;
    }

    // the timestamp that closes the last pass of the frame, kNone when no pass began
    uint32_t Close(uint32_t slot) {
        Slot& s = slots_[slot % kSlots];
        if (s.closed || !s.n) return kNone;
        s.closed = true;
        return s.n;
    }

    // timestamps the frame wrote: Close's index plus one, 0 when it recorded none
    uint32_t Stamps(uint32_t slot) const {
        const Slot& s = slots_[slot % kSlots];
        return s.closed ? s.n + 1 : 0;
    }

    // ticks of the slot's timestamps, in the order they were marked; ms_per_tick turns them into milliseconds
    void Collect(uint32_t slot, const uint64_t* ticks, double ms_per_tick) {
        const Slot& s = slots_[slot % kSlots];
        if (!s.closed) return;
        for (uint32_t i = 0; i < s.n; i++) {
            if (ticks[i + 1] < ticks[i]) return;  // a reset or a torn read: leave the frame out
        }
        for (uint32_t i = 0; i < s.n; i++) {
            Total& t = totals_[s.labels[i]];
            t.ms += double(ticks[i + 1] - ticks[i]) * ms_per_tick;
            t.segments++;
        }
        frames_++;
    }

    // one line of per-frame averages, in the order the passes first came up; empty when nothing was collected
    std::string Report() {
        if (!frames_) return {};
        double sum = 0;
        std::string out;
        char buf[96];
        for (Total& t : totals_) {
            if (!t.segments) continue;
            sum += t.ms / frames_;
        }
        std::snprintf(buf, sizeof(buf), "gpu: %.2f ms", sum);
        out = buf;
        for (size_t i = 0; i < totals_.size(); i++) {
            Total& t = totals_[i];
            if (!t.segments) continue;
            std::snprintf(buf, sizeof(buf), " | %s %.2f", names_[i].c_str(), t.ms / frames_);
            out += buf;
            if (t.segments > frames_ * 1.5) {
                std::snprintf(buf, sizeof(buf), " (x%.0f)", double(t.segments) / frames_);
                out += buf;
            }
        }
        for (Total& t : totals_) t = {};
        frames_ = 0;
        return out;
    }

private:
    struct Slot {
        uint32_t n = 0;
        bool closed = false;
        uint16_t labels[kMax] = {};
    };
    struct Total {
        double ms = 0;
        uint32_t segments = 0;
    };

    uint16_t Intern(const char* label) {
        for (size_t i = 0; i < names_.size(); i++) {
            if (names_[i] == label) return uint16_t(i);
        }
        names_.emplace_back(label);
        totals_.emplace_back();
        return uint16_t(names_.size() - 1);
    }

    Slot slots_[kSlots];
    std::vector<std::string> names_;
    std::vector<Total> totals_;
    uint32_t counts_[6] = {};
    uint32_t epoch_ = 0;
    uint64_t cur_ = ~0ull;
    uint32_t frames_ = 0;
};

}  // namespace gpu
