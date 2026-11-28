// The CRT's setjmp and longjmp. A guest context alone can't resume the host frame that called setjmp, so the
// recompiler gives each call to Crt_SetJmp a host buffer in its caller's frame as well. Crt_LongJmp restores the guest
// registers from the guest buffer as the CRT does, then lands in that frame. Frames between hold no host state.
#include <unordered_map>

#include "xdk/hle.h"

namespace {

thread_local std::unordered_map<uint32_t, void**> t_frames;  // guest buffer to the host buffer that took it last

}  // namespace

void ppc_jump_mark(uint32_t buffer, void** frame) { t_frames[buffer] = frame; }

#if defined(_WIN32) && defined(__x86_64__)
// LLVM's Win64 __builtin_setjmp stores (rbp - 0x80) as frame pointer when frames have >128B locals/AVX saves,
// while __builtin_longjmp restores rbp directly to that biased value. Save/restore Win64 non-volatiles directly.
[[gnu::naked]] int ppc_jump_save(void** frame) {
    __asm__ volatile(
        "movq %rbx, 0x00(%rcx)\n"
        "movq %rbp, 0x08(%rcx)\n"
        "movq %rsi, 0x10(%rcx)\n"
        "movq %rdi, 0x18(%rcx)\n"
        "movq %r12, 0x20(%rcx)\n"
        "movq %r13, 0x28(%rcx)\n"
        "movq %r14, 0x30(%rcx)\n"
        "movq %r15, 0x38(%rcx)\n"
        "leaq 8(%rsp), %rax\n"
        "movq %rax, 0x40(%rcx)\n"
        "movq (%rsp), %rax\n"
        "movq %rax, 0x48(%rcx)\n"
        "movdqu %xmm6,  0x50(%rcx)\n"
        "movdqu %xmm7,  0x60(%rcx)\n"
        "movdqu %xmm8,  0x70(%rcx)\n"
        "movdqu %xmm9,  0x80(%rcx)\n"
        "movdqu %xmm10, 0x90(%rcx)\n"
        "movdqu %xmm11, 0xA0(%rcx)\n"
        "movdqu %xmm12, 0xB0(%rcx)\n"
        "movdqu %xmm13, 0xC0(%rcx)\n"
        "movdqu %xmm14, 0xD0(%rcx)\n"
        "movdqu %xmm15, 0xE0(%rcx)\n"
        "xorl %eax, %eax\n"
        "retq\n");
}

namespace {
[[gnu::naked, noreturn]] void Win64JumpRestore(void** frame) {
    __asm__ volatile(
        "movq 0x00(%rcx), %rbx\n"
        "movq 0x08(%rcx), %rbp\n"
        "movq 0x10(%rcx), %rsi\n"
        "movq 0x18(%rcx), %rdi\n"
        "movq 0x20(%rcx), %r12\n"
        "movq 0x28(%rcx), %r13\n"
        "movq 0x30(%rcx), %r14\n"
        "movq 0x38(%rcx), %r15\n"
        "movdqu 0x50(%rcx), %xmm6\n"
        "movdqu 0x60(%rcx), %xmm7\n"
        "movdqu 0x70(%rcx), %xmm8\n"
        "movdqu 0x80(%rcx), %xmm9\n"
        "movdqu 0x90(%rcx), %xmm10\n"
        "movdqu 0xA0(%rcx), %xmm11\n"
        "movdqu 0xB0(%rcx), %xmm12\n"
        "movdqu 0xC0(%rcx), %xmm13\n"
        "movdqu 0xD0(%rcx), %xmm14\n"
        "movdqu 0xE0(%rcx), %xmm15\n"
        "movq 0x40(%rcx), %rsp\n"
        "movl $1, %eax\n"
        "jmpq *0x48(%rcx)\n");
}
}  // namespace
#endif

#if HAS_Crt_LongJmp
PPC_EXTERN_FUNC(GUEST_ORIG(Crt_LongJmp));

// (buffer, value)
PPC_FUNC(GUEST(Crt_LongJmp)) {
    uint32_t buffer = uint32_t(ctx.r[3]);
    GUEST_ORIG(Crt_LongJmp)(ctx, base);
    auto frame = t_frames.find(buffer);
    if (frame == t_frames.end()) ppc_trap(ctx, buffer, "longjmp to a buffer no setjmp took");
#if defined(_WIN32) && defined(__x86_64__)
    Win64JumpRestore(frame->second);
#else
    __builtin_longjmp(frame->second, 1);
#endif
}
#endif
