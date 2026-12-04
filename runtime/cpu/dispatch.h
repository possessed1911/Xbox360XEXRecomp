#pragma once
#include <cstdint>
#include <filesystem>

#include "cpu/ppc_context.h"

// The recompiled code's tables: a function for each code word, the host side of each import, and guest addresses for
// host functions the guest calls through a pointer.
namespace dispatch {

#ifdef _WIN32
bool Load(const std::filesystem::path& dll);  // the game code DLL
#endif
void Init();  // after the kernel and XAM exports registered
uint32_t EntryPoint();
bool InCode(uint32_t va);
PPCFunc* Find(uint32_t guest);
PPCFunc* Body(uint32_t index);  // a recompiled body by its place in the DLL's PPCBodies
uint32_t Symbol(uint32_t index);  // a config symbol's address by its place in the DLL's PPCSymbols
PPCFunc* const* Table();  // for PPCContext::table
PPCFunc* const* Imports();  // for PPCContext::imports
uint32_t HostThunk(PPCFunc* fn);

// [xex] releases: the loaded image's XDK layout values by key, which image_symbols.h's XDK_ names read
constexpr uint32_t kMaxLayoutKeys = 256;
extern uint32_t g_layout[kMaxLayoutKeys];
inline const uint32_t& Layout(uint32_t index) { return g_layout[index]; }

}  // namespace dispatch
