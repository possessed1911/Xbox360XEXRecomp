// The XMA library a title links beside XAudio2, where it reads the XMA hardware's registers the host has none of
#include "xdk/hle.h"

#ifdef SUB_Xma_LatchContextArray
// a leaf keeping XMA register 0x600, the context array's physical address, in a global the library numbers its
// hardware contexts from; the host's contexts are its own objects with no array, so the global keeps its 0
PPC_FUNC(GUEST(Xma_LatchContextArray)) {
    (void)ctx;
    (void)base;
}
#endif
