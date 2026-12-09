# Xbox 360 XEX Recomp

A tool for creating unofficial native PC ports of Xbox 360 games. Games are statically recompiled from their PowerPC XEX into native 64 bit Windows executables. The game's PowerPC code is translated to C++ ahead of time. The Xbox 360 kernel, XAM and the XDK libraries are implemented at the API level on Windows. Everything is drawn with a native Direct3D 12, Direct3D 11 or Vulkan renderer and played through XAudio2. 

For original Xbox games, see [Xbox XBE Recomp](https://github.com/TGP482/XboxXBE-Recomp).

This tool was originally created for porting [Far Cry Instincts: Predator](https://github.com/TGP482/FCIP-XEXRecomp) and was later used to port:
- [Saints Row](https://github.com/TGP482/SaintsRow-XEXRecomp)

> [!NOTE]
> This project does not include any game assets. You must provide the files from your own legally acquired copy of the game to install or build.

## Installation

- Put this repository in your game repository as `sdk/`. This can be a copy or a submodule.
- In the game's `CMakeLists.txt`:
   ```cmake
   include(sdk/cmake/XexRecomp.cmake)
   file(GLOB XEX_HOST_SOURCES CONFIGURE_DEPENDS src/*/*.cpp)
   list(FILTER XEX_HOST_SOURCES EXCLUDE REGEX "/src/game/")
   add_xex_image(MyGame default.xex game.toml 64 game)
   ```
- Build with Clang and Ninja (`clang++`, `-fuse-ld=lld`). toml++, Dear ImGui, SDL3 and FFmpeg's LGPL libraries are fetched by CMake.

## Game Setup

1. Copy `templates/game` to a new repository and put this SDK in it as `sdk/`. Set `GAME_TITLE`, `GAME_XEX` and `GAME_EXE` at the top of `build.bat` (`GAME_EXE` in `release.bat` too), and the target and xex in `add_xex_image` in `CMakeLists.txt`.
2. Put the game's XEX and its data folders in the `assets` folder. No game files, keys or generated code belong in any repository. A title update goes in `assets` as its package, as the console downloads it (`TU_...`). The config keeps the base image's addresses: `[[update]]` with `sha1 = "<the package's SHA-1>"` lets the code also be built patched by that update, `[update.addresses]` gives `base = update` for any address the recompiler cannot match, and `[update.data]` gives `name = value` for a `[data]` value the update changed, such as a class field offset. `xex_symbols --image assets\default.xex --update assets\<package> --out image.bin` writes the updated image for Ghidra. Downloadable content packages go in `assets` too.
3. Run `xex_symbols`, which `build.bat` does on the first build:
   ```
   xex_symbols assets\default.xex sdk\xdk --library MyGame.dll --out config\game.toml
   ```
   This prints the XEX's library versions, picks `xdk/<build>/signatures.toml` and finds the XDK functions and data the host replaces, then writes the config: `[xex]` with a partition count and the code sections, the `layout.toml` include, `[symbols]` and `[data]`. Misses and ambiguous names are listed and left at 0, which become trapping stubs. It stops when no `signatures.toml` exists for the XEX's build.
4. Fill in `app::kGame` in `src/common/game_info.cpp`: title, window name, log and settings file names, splash, the xex to exe table, game options, the hooks for loading, the window, drawing and the pads, and the compiler window's colours.
5. Game hooks go in `src/game`. Define `PPC_FUNC(sub_XXXXXXXX)` to replace a recompiled function, and call `__imp__sub_XXXXXXXX` to reach the original. `xex_symbols --image assets\default.xex --out image.bin` then `python sdk/tools/symbols/xex2pe.py config/game.toml image.bin game.exe` writes a flat PE with the recompiled functions as exports for Ghidra.
6. Run `build.bat`. One game repo can build several images, one config and `add_xex_image` each; `--name` sets the config's `generated/<name>`, which is the folder argument of `add_xex_image`.
7. Another release of the same game (a demo, another region) runs on the same executable. List its config in the main one's `[xex] releases`, give it `release_of = "game.toml"` and the same `library`, and write its own addresses under the main config's names; a name it lacks reads 0. Add `{xex, sha1, config, name, folder}` to `app::kGame.releases`; with the game in `assets` too, the player picks one by name. The first start finds that XEX in the release's own folder beside `assets`, or one folder down (a whole disc), and builds the DLL from its config, the layout of its own XDK build read at run time.

A new XDK build needs `xdk/<build>/layout.toml` and signatures made from titles whose configs are complete: `xex_symbols --sign config/a.toml [config/b.toml] --out sdk/xdk/<build>/signatures.toml`. Signatures are lengths and hashes of the functions with addresses masked, never library code.

## Features

### Recompiler
- **Function Discovery** - Finds every function in the XEX from its `.pdata`, then by following direct calls, code pointers and the gaps between known functions.
- **Jump Tables** - Resolves the switch tables the Xbox 360 compiler writes, with `[[switch]]` for any it cannot.
- **PowerPC and VMX128** - Translates the Xenon's integer, floating point, VMX and VMX128 instructions, with its rounding and denormal flushing.
- **Overridable Functions** - Makes every recompiled function replaceable, allowing a game to override any of them without editing generated code.
- **Instruction Hooks** - Adds `[[hook]]`, which calls a game function before or after any instruction, and can return from or jump within the function.
- **Analysis Overrides** - Adds `[[function]]`, `[[switch]]` and `[xex] data_ranges` to add functions, set switch targets and mark data the analysis gets wrong.
- **Incremental Builds** - Only rewrites generated files when their content changes, keeping rebuilds fast.
- **Game Code on the Player's PC** - Builds the recompiled code into `<exe>.dll` on the first start of a release, from the player's own XEX, with the bundled recompiler, Clang and LLD behind a progress window. A release ships no game code.
- **XDK Signatures** - Finds the XDK functions and data in a new game automatically and writes its config.

### CPU and Kernel
- **XEX Loading** - Reads retail XEX2 files, decrypted and decompressed by the tool's own code, with imports by ordinal and TLS.
- **Other Releases** - Runs another release of the game, such as a demo, on the same executable, its code built from its own XEX and config with its own XDK layout and named after the main release's functions.
- **Title Updates** - Applies a title update's delta patch to the XEX as the console's loader does, from its package in the `assets` folder, and mounts its files as `update:`. The game code is rebuilt patched by the update, the config's addresses moved by matching the base and updated code, and rebuilt without it when it is removed, so the game plays with or without it.
- **Downloadable Content** - Installs DLC packages from the `assets` folder on the hard disk when the game starts, as the console downloads them, where every profile lists them.
- **Kernel and XAM** - Implements threads, waits, objects, files, memory, crypto, content and the signed in profile, with game files read from host folders or a disc image.
- **Image Switching** - Starts the matching executable when the game launches another XEX, handing over the last frame so the picture stays on screen.
- **Launch Choice** - Asks the player a question at launch, such as which mode to start, with `app::Choose` from `GameInfo::init`.

### Graphics
- **Direct3D 9** - Implements the XDK's Direct3D draws, clears, resolves, swaps and queries at the API level, found in each game by signatures.
- **Native Direct3D 12, Direct3D 11 and Vulkan Renderers** - Translates the Xenos GPU's shader microcode to HLSL, with rendering on its own thread, reversed depth and the shader and pipeline caches on disk. The `renderer` setting picks one and switches it while the game runs. By default it is the best one for the PC, and one that fails falls back to the others.
- **Renderer Extensions** - Allows a game to change render targets, add passes and add to the generated shaders through `gpu::Extension`, set with `gpu::SetExtension` from `GameInfo::init`.

### Audio
- **XMA** - Decodes XMA through the kernel's XMA functions at the API level, with FFmpeg's libavcodec, including multi stream voices and loop regions.
- **XAudio** - Implements the XDK's XAudio engine at the API level on a host mixer, with PCM and XMA source voices, submix voices, packets and the reverb on XAudio2's own, found in each game by signatures.
- **XAudio2** - Implements the XDK's XAudio2 engine at the API level on a host mixer, with its mastering voice playing through XAudio2, found in each game by signatures.

### Input
- **Controller** - Supports Xbox, PlayStation and Switch controllers through SDL3, with hot plugging and rumble.

### General
- **Disc Images** - Runs the game from an ISO in the `assets` folder, either a whole XGD2 or XGD3 disc dump or the game partition, or from the extracted data files.
- **Crash Dumps** - Writes crash dumps to a `CrashDumps` folder beside the exe.

### Miscellaneous
- **Boot Splash** - Place a `splash.png` (or `.bmp`) beside the exe to display a splash screen at launch.
- **Diagnostics** - Enables the Direct3D 12 debug layer with `XEX_D3D12_DEBUG` and the Vulkan validation layer with `XEX_VULKAN_DEBUG`.
- **Headless Harness** - Builds and runs a game on Linux without a window, GPU, audio or controller, for testing.
- **SDK Sync** - Keeps the `sdk/` copies in game repositories in step with this repository.

## Credits

- [XenonRecomp](https://github.com/hedge-dev/XenonRecomp) for the overridable function layout and instruction hooks this follows.
- [toml++](https://github.com/marzer/tomlplusplus) for the configs, [Dear ImGui](https://github.com/ocornut/imgui) for the settings overlay, [SDL](https://github.com/libsdl-org/SDL) for the window, input and controllers and [FFmpeg](https://ffmpeg.org)'s libavcodec for decoding XMA.

## Fork Additions & Tweaks (`aats-xdk-5632`)

Changes and enhancements added in this fork on top of upstream `Xbox360XEXRecomp`:

### XDK & Recompiler
- **XDK `5632` Support** - Added `xdk/5632/layout.toml` and `xdk/5632/signatures.toml`.
- **Win64 `setjmp`/`longjmp` Fix** - Replaced `__builtin_setjmp`/`__builtin_longjmp` on Win64 (`x86_64`) with a custom naked `ppc_jump_save` / `Win64JumpRestore` implementation in `runtime/xdk/setjmp.cpp` and 16-byte aligned jump buffers in `tools/recomp/codegen_emit.cpp`.
- **Game Code Builder** - Updated `runtime/app/game_code.cpp` and `runtime/app/settings.cpp` for improved recompilation/loading and new host settings.

### Graphics (Direct3D 12, Direct3D 11 & Vulkan)
- **Multi-Lane Draw Batching** - Added `DrawBatchLanes` / `DrawBatchRun` in `runtime/gpu/backend.h`, `runtime/gpu/d3d12.cpp`, and `runtime/gpu/vulkan.cpp` (with parallel primary command buffers and 2-tier `StageSet` descriptor caching) to record draw batches across worker lanes.
- **HDR10 Output** - Added `R10G10B10A2` PQ BT.2020 HDR10 swapchain support across D3D12, D3D11, and Vulkan (`hdr`, `hdr_peak_nits`, `hdr_paper_white` in `app::Settings`, plus `app::GetHdrInfo` / `SetHdrInfo`).
- **AMD FSR 1.02 (EASU + RCAS)** - Added `runtime/gpu/fsr1.h` and integrated FSR 1.02 spatial upscaling and RCAS sharpening (`fsr`, `fsr_sharpness` `0–120%`) across D3D12, D3D11, and Vulkan in both SDR and HDR10.
- **Pre-HUD Post-Processing** - Added `runtime/gpu/postprocess.h` and `Extension::PreHudPostProcess()` for pre-HUD camera-rotation Motion Blur (`motion_blur`, `motion_blur_strength`) and ADS Depth of Field (`dof`, `dof_strength`) across all three backends.
- **Performance Profiler & Optimization** - Added `gpu::PerfStats` and `gpu::g_perf_overlay` across D3D12, D3D11, and Vulkan, D3D11 1-entry state caches, and ThinLTO on recompiled game code (`cmake/XexRecomp.cmake`).
- **Format & D3D9 Coverage** - Expanded Xenos format conversions (`runtime/gpu/xenos_format.cpp`), shader/extension hooks (`runtime/gpu/shaders.cpp`, `runtime/gpu/ext.h`), and D3D9 API handling (`runtime/xdk/d3d9.cpp`).

### Kernel, XAM & Networking
- **Kernel** - Added `SignalAndWait` (`runtime/kernel/objects.cpp`), console defaults in `ExGetXConfigSetting` (`runtime/kernel/xboxkrnl.cpp`), and empty-mask handling in `NtQueryDirectoryFile` (`runtime/kernel/files.cpp`).
- **XAM & Achievements** - Added `XamEnumerate` custom writer support, `XamShowAchievementsUI`, `XamShowMarketplaceUI`, `XamShowMessageComposeUI`, `XamShowCustomPlayerListUI`, `XamShowMessageBoxUI`, and full achievement detail enumeration (`runtime/xam/user.cpp`, `runtime/xam/xam.cpp`).
- **System Link & Profile Settings** - Added `lan_ip` (adapter override for LAN/XLink Kai), `gamertag`, and `live_signin` (`runtime/app/app.h`, `runtime/xam/net.cpp`).

### Audio
- **XAudio & Effect Registration** - Expanded XAudio engine/voice handling (`runtime/xdk/xaudio.cpp`) and added `xaudio::RegisterEffect` (`runtime/xdk/xaudio.h`) for registering external guest effect tables.
