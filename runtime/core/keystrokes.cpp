// the game window's key messages in order for XInput's keystrokes, the oldest dropped once a title stops reading
#include "core/input.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <deque>
#include <mutex>

namespace input {

namespace {

constexpr size_t kMaxKeystrokes = 32;
constexpr UINT kKeepKeyboardState = 0x4;  // ToUnicode leaves dead key state for the window's own WM_CHAR

std::mutex g_keys_lock;
std::deque<Keystroke> g_keys;

uint16_t Unicode(UINT vk, intptr_t lp) {
    BYTE state[256];
    if (!GetKeyboardState(state)) return 0;
    wchar_t c[2] = {};
    UINT scan = UINT(lp >> 16) & 0xFF;
    return ToUnicode(vk, scan, state, c, 2, kKeepKeyboardState) == 1 ? uint16_t(c[0]) : 0;
}

}  // namespace

void NoteKey(uint32_t msg, uintptr_t wp, intptr_t lp) {
    bool down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
    bool up = msg == WM_KEYUP || msg == WM_SYSKEYUP;
    if (!down && !up) return;
    Keystroke k;
    k.vk = uint16_t(wp);
    k.flags = up ? kKeyUp : kKeyDown;
    if (down && (lp & (1 << 30))) k.flags |= kKeyRepeat;  // held down before this message
    if (down) k.unicode = Unicode(UINT(wp), lp);
    std::lock_guard lock(g_keys_lock);
    if (g_keys.size() == kMaxKeystrokes) g_keys.pop_front();
    g_keys.push_back(k);
}

bool TakeKeystroke(Keystroke& out) {
    std::lock_guard lock(g_keys_lock);
    if (g_keys.empty()) return false;
    out = g_keys.front();
    g_keys.pop_front();
    return true;
}

}  // namespace input
