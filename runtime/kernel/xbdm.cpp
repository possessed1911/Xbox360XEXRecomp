#include "kernel/exports.h"

// the devkit debug monitor; the host has none attached, so every query fails and every walk is empty
namespace kernel {

namespace {

// HRESULTs of facility 0x2DA
constexpr uint32_t kNoError = 0x02DA0000;
constexpr uint32_t kFailed = 0x82DA0000;
constexpr uint32_t kEndOfList = 0x82DA0104;

// (walk in out, module out), then (walk) to close
XBDM_EXPORT(0x33, DmWalkLoadedModules) { return kEndOfList; }
XBDM_EXPORT(0x4, DmCloseLoadedModules) { return kNoError; }

// (walk in out, module name, section out), then (walk) to close
XBDM_EXPORT(0x34, DmWalkModuleSections) { return kEndOfList; }
XBDM_EXPORT(0x5, DmCloseModuleSections) { return kNoError; }

// (name, handle out), (handle, type, data out), (handle)
XBDM_EXPORT(0x1A, DmOpenPerformanceCounter) {
    if (a[1]) W32(a[1], 0);
    return kFailed;
}
XBDM_EXPORT(0x1B, DmQueryPerformanceCounterHandle) { return kFailed; }
XBDM_EXPORT(0x7, DmClosePerformanceCounter) { return kNoError; }

// (name out, size in out): callers use the buffer whatever the result, so it gets an empty name
XBDM_EXPORT(0x11, DmGetXboxName) {
    if (a[0] && a[1] && R32(a[1])) W8(a[0], 0);
    if (a[1]) W32(a[1], 0);
    return kFailed;
}

XBDM_EXPORT(0x15, DmIsDebuggerPresent) { return 0; }

// (frame count, frames out)
XBDM_EXPORT(0x52, DmCaptureStackBackTrace) { return kFailed; }

}  // namespace

}  // namespace kernel
