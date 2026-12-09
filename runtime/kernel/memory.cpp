#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "core/log.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mem {

static uint8_t* g_base = nullptr;
static std::recursive_mutex g_lock;

constexpr uint64_t kSpace = 1ull << 32;
// a displacement reaches 32 KB past either end of the space, where the console's 32 bit address wraps: below it the
// 4 KB window's last 64 KB show again, above it the first 64 KB stay without access as the allocators never use them
constexpr uint64_t kEdge = kLargePage;
static_assert(kVirtualBase >= kEdge);
constexpr uint32_t k16mbPage = 0x1000000;

// NTSTATUS results
constexpr uint32_t kStatusInvalidParameter = 0xC000000D;
constexpr uint32_t kStatusNoMemory = 0xC0000017;
constexpr uint32_t kStatusConflictingAddresses = 0xC0000018;
constexpr uint32_t kStatusNotCommitted = 0xC000002D;
constexpr uint32_t kStatusMemoryNotAllocated = 0xC00000A0;

uint8_t* Base() { return g_base; }

bool InPhysical(uint32_t va) { return va >= kPhysical64k; }

#ifdef _WIN32
// the last size bytes of the 4 KB window at w: it shows physical memory one page up, its last page wrapping to page 0;
// a view at a page offset needs a placeholder
static bool MapWindowEnd(uint8_t* w, uint64_t size, HANDLE ram) {
    HMODULE kernel = GetModuleHandleW(L"kernelbase.dll");
    auto alloc2 = reinterpret_cast<decltype(&VirtualAlloc2)>(GetProcAddress(kernel, "VirtualAlloc2"));
    auto map3 = reinterpret_cast<decltype(&MapViewOfFile3)>(GetProcAddress(kernel, "MapViewOfFile3"));
    if (!alloc2 || !map3) return false;
    HANDLE self = GetCurrentProcess();
    uint8_t* last = w + size - kPage;
    if (!alloc2(self, w, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0)) return false;
    bool ok = VirtualFree(w, size - kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
    uint64_t first = kPhysicalSize - size + kPage;
    ok = ok && map3(ram, self, w, first, size - kPage, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0);
    return ok && map3(ram, self, last, 0, kPage, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, nullptr, 0);
}

static bool MapSpace(uint8_t* b, HANDLE ram) {
    bool ok = ram && VirtualAlloc(b, kPhysical64k, MEM_RESERVE, PAGE_NOACCESS) == b;
    for (uint32_t w : {kPhysical64k, kPhysical16m})
        ok = ok && MapViewOfFileEx(ram, FILE_MAP_ALL_ACCESS, 0, 0, kPhysicalSize, b + w) == b + w;
    ok = ok && VirtualAlloc(b + kSpace, kEdge, MEM_RESERVE, PAGE_NOACCESS) == b + kSpace;
    return ok && MapWindowEnd(b + kPhysical4k, kPhysicalSize, ram) && MapWindowEnd(b - kEdge, kEdge, ram);
}

static void UnmapSpace(uint8_t* b) {
    VirtualFree(b, 0, MEM_RELEASE);
    VirtualFree(b + kSpace, 0, MEM_RELEASE);
    for (uint32_t w : {kPhysical64k, kPhysical16m}) UnmapViewOfFile(b + w);
    // a 4 KB window piece is a view or a placeholder left unmapped
    for (uint8_t* p : {b + kPhysical4k, b + kPhysical4k + kPhysicalSize - kPage, b - kEdge, b - kPage}) {
        if (!UnmapViewOfFile(p)) VirtualFree(p, 0, MEM_RELEASE);
    }
}

// physical memory is committed as it is handed out, through the 64 KB window, which shows it at its own address
static bool CommitPhysical(uint32_t pa, uint32_t size) {
    return VirtualAlloc(g_base + kPhysical64k + pa, size, MEM_COMMIT, PAGE_READWRITE) != nullptr;
}

static uint8_t* Reserve() {
    HANDLE ram = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_RESERVE, 0, kPhysicalSize,
                                    nullptr);
    // a fixed base keeps crash dumps comparable between runs
    for (uint64_t hint : {0x100000000ull, 0x200000000ull, 0x300000000ull, 0ull}) {
        void* want = hint ? reinterpret_cast<void*>(hint - kEdge) : nullptr;
        void* p = VirtualAlloc(want, kSpace + 2 * kEdge, MEM_RESERVE, PAGE_NOACCESS);
        if (!p) continue;
        VirtualFree(p, 0, MEM_RELEASE);
        auto* b = static_cast<uint8_t*>(p) + kEdge;
        if (MapSpace(b, ram)) return b;
        UnmapSpace(b);
    }
    return nullptr;
}
#else
static bool CommitPhysical(uint32_t, uint32_t) { return true; }

static uint8_t* Reserve() {
    void* p = mmap(reinterpret_cast<void*>(0x100000000ull - kEdge), kSpace + 2 * kEdge, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    auto* b = static_cast<uint8_t*>(p) + kEdge;
    int fd = memfd_create("ram", 0);
    if (fd < 0 || ftruncate(fd, kPhysicalSize)) return nullptr;
    // address, size, physical offset: the 4 KB window one page up, its last page wrapping to page 0, and its last
    // 64 KB again below the space
    const int64_t views[][3] = {{kPhysical64k, kPhysicalSize, 0},
                                {kPhysical16m, kPhysicalSize, 0},
                                {kPhysical4k, kPhysicalSize - kPage, kPage},
                                {kPhysical4k + kPhysicalSize - kPage, kPage, 0},
                                {-int64_t(kEdge), kEdge - kPage, kPhysicalSize - kEdge + kPage},
                                {-int64_t(kPage), kPage, 0}};
    for (const auto& v : views) {
        void* at = mmap(b + v[0], size_t(v[1]), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, off_t(v[2]));
        if (at == MAP_FAILED) return nullptr;
    }
    return b;
}
#endif

#ifdef _WIN32
static LONG CALLBACK OnWatchedWrite(EXCEPTION_POINTERS* e);
#endif

bool Init() {
    g_base = Reserve();
    if (!g_base) {
        LOGE("memory: could not reserve the 4 GB guest space");
        return false;
    }
#ifdef _WIN32
    AddVectoredExceptionHandler(1, OnWatchedWrite);
#endif
    LOGR("memory: guest space at %p", static_cast<void*>(g_base));
    return true;
}

// commit maps, one byte per 4 KB page: the virtual space below the windows, and physical memory
static std::vector<uint8_t> g_committed(kPhysical64k / kPage, 0);
static std::vector<uint8_t> g_physical_committed(kPhysicalSize / kPage, 0);

bool Commit(uint32_t va, uint32_t size) {
    if (!size || InPhysical(va)) return true;
    uint32_t first = va & ~(kPage - 1);
    uint64_t end = (uint64_t(va) + size + kPage - 1) & ~uint64_t(kPage - 1);
    std::lock_guard<std::recursive_mutex> lock(g_lock);
#ifdef _WIN32
    bool ok = VirtualAlloc(g_base + first, size_t(end - first), MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    bool ok = mprotect(g_base + first, size_t(end - first), PROT_READ | PROT_WRITE) == 0;
#endif
    if (!ok) {
        LOGE("memory: commit %08X+%X failed", first, uint32_t(end - first));
        return false;
    }
    for (uint64_t p = first; p < end; p += kPage) g_committed[size_t(p >> 12)] = 1;
    return true;
}

void Decommit(uint32_t va, uint32_t size) {
    if (InPhysical(va)) return;
    uint32_t first = va & ~(kPage - 1);
    uint64_t end = (uint64_t(va) + size + kPage - 1) & ~uint64_t(kPage - 1);
    std::lock_guard<std::recursive_mutex> lock(g_lock);
#ifdef _WIN32
    VirtualFree(g_base + first, size_t(end - first), MEM_DECOMMIT);
#else
    madvise(g_base + first, size_t(end - first), MADV_DONTNEED);
    mprotect(g_base + first, size_t(end - first), PROT_NONE);
#endif
    for (uint64_t p = first; p < end; p += kPage) g_committed[size_t(p >> 12)] = 0;
}

bool IsCommitted(uint32_t va) {
    if (InPhysical(va)) return g_physical_committed[PhysicalFromVirtual(va) >> 12] != 0;
    return g_committed[va >> 12] != 0;
}

// first fit allocator over a guest range
class Ranges {
public:
    void Init(uint32_t start, uint32_t size) { free_[start] = size; }

    // carves a fixed range out of the free list
    void Remove(uint32_t start, uint32_t size) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            uint64_t fs = it->first;
            uint64_t fe = fs + it->second;
            if (start < fs || uint64_t(start) + size > fe) continue;
            free_.erase(it);
            if (start > fs) free_[uint32_t(fs)] = uint32_t(start - fs);
            if (uint64_t(start) + size < fe) free_[start + size] = uint32_t(fe - start - size);
            return;
        }
    }

    uint32_t Alloc(uint32_t size, uint32_t align, uint32_t lo, uint32_t hi, bool top_down) {
        if (!align) align = 1;
        if (top_down) return AllocTop(size, align, lo, hi);
        for (auto& [fs, fz] : free_) {
            uint64_t a = std::max<uint64_t>(fs, lo);
            a = (a + align - 1) & ~uint64_t(align - 1);
            if (a + size <= uint64_t(fs) + fz && a + size - 1 <= hi) {
                Take(uint32_t(a), size);
                return uint32_t(a);
            }
        }
        return 0;
    }

    bool IsFree(uint32_t start, uint32_t size) const {
        auto it = free_.upper_bound(start);
        if (it == free_.begin()) return false;
        --it;
        return uint64_t(start) + size <= uint64_t(it->first) + it->second;
    }

    bool Free(uint32_t a, uint32_t* size_out = nullptr) {
        auto it = used_.find(a);
        if (it == used_.end()) return false;
        uint32_t size = it->second;
        used_bytes_ -= size;
        used_.erase(it);
        if (size_out) *size_out = size;
        Release(a, size);
        return true;
    }

    void Release(uint32_t a, uint32_t size) {
        auto n = free_.emplace(a, size).first;
        auto next = std::next(n);
        if (next != free_.end() && n->first + n->second == next->first) {
            n->second += next->second;
            free_.erase(next);
        }
        if (n == free_.begin()) return;
        auto prev = std::prev(n);
        if (prev->first + prev->second == n->first) {
            prev->second += n->second;
            free_.erase(n);
        }
    }

    void Forget(uint32_t a) {
        auto it = used_.find(a);
        if (it == used_.end()) return;
        used_bytes_ -= it->second;
        used_.erase(it);
    }

    uint32_t SizeOf(uint32_t a) const {
        auto it = used_.find(a);
        return it == used_.end() ? 0 : it->second;
    }

    uint64_t Used() const { return used_bytes_; }

private:
    uint32_t AllocTop(uint32_t size, uint32_t align, uint32_t lo, uint32_t hi) {
        for (auto it = free_.rbegin(); it != free_.rend(); ++it) {
            uint64_t fs = it->first;
            uint64_t e = std::min<uint64_t>(fs + it->second, uint64_t(hi) + 1);
            if (e < size) continue;
            uint64_t a = (e - size) & ~uint64_t(align - 1);
            if (a < fs || a < lo) continue;
            Take(uint32_t(a), size);
            return uint32_t(a);
        }
        return 0;
    }

    void Take(uint32_t a, uint32_t size) {
        Remove(a, size);
        used_[a] = size;
        used_bytes_ += size;
    }

    std::map<uint32_t, uint32_t> free_;
    std::map<uint32_t, uint32_t> used_;
    uint64_t used_bytes_ = 0;  // used_'s sizes summed
};

static Ranges g_physical;  // physical addresses
static Ranges g_system;
static Ranges g_stacks;
static Ranges g_virtual;
static Ranges g_large;
static std::map<uint32_t, uint32_t> g_stack_tops;
static bool g_ranges_ready = false;

struct Reservation {
    uint32_t size;
    uint32_t protect;
    std::vector<uint8_t> commit;  // per page
};
static std::map<uint32_t, Reservation> g_reserved;
static uint64_t g_committed_pages = 0;  // set commit flags over every reservation

// r's commit flags for the pages from first to end set to on, with g_committed_pages in step
static void MarkCommitted(Reservation& r, uint32_t start, uint32_t first, uint32_t end, uint8_t on) {
    for (uint32_t p = first; p < end; p += kPage) {
        uint8_t& c = r.commit[(p - start) / kPage];
        g_committed_pages += on;
        g_committed_pages -= c;
        c = on;
    }
}

static void EnsureRanges() {
    if (g_ranges_ready) return;
    g_ranges_ready = true;
    // physical address 0 stays out: 0 is the allocators' failure
    g_physical.Init(kLargePage, kPhysicalSize - kLargePage);
    g_system.Init(kSystemBase, kSystemEnd - kSystemBase);
    g_stacks.Init(kStackBase, kStackEnd - kStackBase);
    g_virtual.Init(kVirtualBase, kVirtualEnd - kVirtualBase);
    g_large.Init(kLargeBase, kLargeEnd - kLargeBase);
    Commit(kKernelDataBase, kKernelDataSize);
}

static Ranges& SpaceOf(uint32_t va) { return va >= kLargeBase ? g_large : g_virtual; }

// commits and decommits cover whole pages of the space they fall in
static uint32_t PageSize(uint32_t va) { return va >= kLargeBase ? kLargePage : kPage; }

void ReserveImage(uint32_t base, uint32_t size) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    EnsureRanges();
    uint32_t b = base & ~(kLargePage - 1);
    uint32_t e = (base + size + kLargePage - 1) & ~(kLargePage - 1);
    // 4 is PAGE_READWRITE
    Reservation& r = g_reserved[b] = Reservation{e - b, 4, std::vector<uint8_t>((e - b) / kPage, 0)};
    MarkCommitted(r, b, b, e, 1);
    Commit(b, e - b);
}

static Reservation* FindReservation(uint32_t addr, uint32_t* start) {
    auto it = g_reserved.upper_bound(addr);
    if (it == g_reserved.begin()) return nullptr;
    --it;
    if (addr >= it->first + it->second.size) return nullptr;
    *start = it->first;
    return &it->second;
}

static uint32_t ReserveVirtual(uint32_t& base, uint32_t& size, uint32_t type, uint32_t protect) {
    uint32_t a = base & ~(kLargePage - 1);
    uint32_t sz = ((base + size + kLargePage - 1) & ~(kLargePage - 1)) - a;
    if (base) {
        Ranges& space = SpaceOf(a);
        if (!space.IsFree(a, sz)) return kStatusConflictingAddresses;
        space.Remove(a, sz);
    } else {
        Ranges& space = type & kMemLargePages ? g_large : g_virtual;
        uint32_t lo = type & kMemLargePages ? kLargeBase : kVirtualBase;
        uint32_t hi = type & kMemLargePages ? kLargeEnd - 1 : kVirtualEnd - 1;
        a = space.Alloc(sz, kLargePage, lo, hi, type & kMemTopDown);
        if (!a) return kStatusNoMemory;
        space.Forget(a);
    }
    g_reserved[a] = Reservation{sz, protect, std::vector<uint8_t>(sz / kPage, 0)};
    base = a;
    size = sz;
    return 0;
}

static uint32_t CommitVirtual(uint32_t& base, uint32_t& size) {
    uint32_t start;
    Reservation* r = FindReservation(base, &start);
    if (!r) return kStatusNotCommitted;
    uint32_t page = PageSize(base);
    uint32_t first = base & ~(page - 1);
    uint32_t end = (base + size + page - 1) & ~(page - 1);
    if (end > start + r->size) return kStatusConflictingAddresses;
    if (!Commit(first, end - first)) return kStatusNoMemory;
    MarkCommitted(*r, start, first, end, 1);
    base = first;
    size = end - first;
    return 0;
}

uint32_t AllocateVirtual(uint32_t& base, uint32_t& size, uint32_t type, uint32_t protect) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    EnsureRanges();
    if (!size) return kStatusInvalidParameter;
    bool commit = type & kMemCommit;
    bool reserve = (type & kMemReserve) || (!base && commit);
    if (reserve && base >= kLargeEnd) return kStatusInvalidParameter;
    if (reserve)
        if (uint32_t status = ReserveVirtual(base, size, type, protect)) return status;
    if (commit) return CommitVirtual(base, size);
    return 0;
}

uint32_t FreeVirtual(uint32_t& base, uint32_t& size, uint32_t type) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t start;
    Reservation* r = FindReservation(base, &start);
    if (!r) return kStatusMemoryNotAllocated;
    if (type & kMemRelease) {
        uint32_t sz = r->size;
        Decommit(start, sz);
        MarkCommitted(*r, start, start, start + sz, 0);
        g_reserved.erase(start);
        SpaceOf(start).Release(start, sz);
        base = start;
        size = sz;
        return 0;
    }
    uint32_t page = PageSize(base);
    uint32_t first = base & ~(page - 1);
    uint32_t end = start + r->size;
    if (size) end = (base + size + page - 1) & ~(page - 1);
    Decommit(first, end - first);
    MarkCommitted(*r, start, first, end, 0);
    base = first;
    size = end - first;
    return 0;
}

static uint32_t SpaceEnd(uint32_t addr) { return addr >= kLargeBase ? kLargeEnd : kVirtualEnd; }

bool QueryVirtual(uint32_t addr, RegionInfo& out) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    std::memset(&out, 0, sizeof(out));
    uint32_t start;
    Reservation* r = FindReservation(addr, &start);
    if (!r) {
        out.base = addr & ~(kPage - 1);
        auto it = g_reserved.upper_bound(addr);
        uint32_t next = it == g_reserved.end() ? SpaceEnd(addr) : std::min(it->first, SpaceEnd(addr));
        out.size = next > out.base ? next - out.base : kPage;
        out.state = 0x10000;  // MEM_FREE
        out.protect = 1;      // PAGE_NOACCESS
        return addr < kLargeEnd;
    }
    uint32_t page = (addr - start) / kPage;
    uint8_t c = r->commit[page];
    uint32_t n = page;
    while (n < r->commit.size() && r->commit[n] == c) n++;
    out.base = start + page * kPage;
    out.alloc_base = start;
    out.alloc_protect = r->protect;
    out.size = (n - page) * kPage;
    out.state = c ? kMemCommit : kMemReserve;
    out.protect = c ? r->protect : 0;
    out.type = 0x20000;  // MEM_PRIVATE
    return true;
}

// the page size a physical allocation's protect flags ask for, and the window that page size shows in
static uint32_t PhysicalPage(uint32_t protect) {
    if (protect & kMem16mbPages) return k16mbPage;
    if (protect & kMemLargePages) return kLargePage;
    return kPage;
}

// physical pa in the window of a page size; the 4 KB window shows it one page lower
static uint32_t WindowAddress(uint32_t page, uint32_t pa) {
    if (page == k16mbPage) return kPhysical16m + pa;
    if (page == kLargePage) return kPhysical64k + pa;
    return kPhysical4k + pa - kPage;
}

uint32_t AllocPhysical(uint32_t size, uint32_t protect, uint32_t lowest, uint32_t highest, uint32_t align) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    EnsureRanges();
    uint32_t page = PhysicalPage(protect);
    size = std::max((size + page - 1) & ~(page - 1), page);
    align = std::max(align, page);
    uint32_t hi = std::min(highest, kPhysicalSize - 1);
    // highest fit first: low memory stays free for requests limited to it
    uint32_t pa = g_physical.Alloc(size, align, lowest, hi, true);
    // committing again would reset a watched page's protection behind the watch
    if (pa) Unwatch(VirtualFromPhysical(pa), size);
    if (!pa || !CommitPhysical(pa, size)) {
        LOGE("memory: physical allocation of %X bytes failed (%X..%X align %X), %llu KB in use", size, lowest,
             highest, align, (unsigned long long)(g_physical.Used() >> 10));
        if (pa) g_physical.Free(pa);
        return 0;
    }
    for (uint32_t p = pa; p < pa + size; p += kPage) g_physical_committed[p >> 12] = 1;
    uint32_t va = WindowAddress(page, pa);
    std::memset(g_base + va, 0, size);
    return va;
}

void FreePhysical(uint32_t va) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (InPhysical(va)) g_physical.Free(PhysicalFromVirtual(va));
}

uint32_t AllocSystem(uint32_t size, uint32_t align) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    EnsureRanges();
    size = std::max((size + 15) & ~15u, 16u);
    uint32_t a = g_system.Alloc(size, std::max<uint32_t>(align, 16), kSystemBase, kSystemEnd - 1, false);
    if (!a || !Commit(a, size)) return 0;
    std::memset(g_base + a, 0, size);
    return a;
}

void FreeSystem(uint32_t va) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_system.Free(va);
}

uint32_t AllocStack(uint32_t size) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    EnsureRanges();
    size = (size + kLargePage - 1) & ~(kLargePage - 1);
    // one uncommitted 64 KB guard below the stack
    uint32_t a = g_stacks.Alloc(size + kLargePage, kLargePage, kStackBase, kStackEnd - 1, false);
    if (!a) return 0;
    uint32_t bottom = a + kLargePage;
    Commit(bottom, size);
    g_stack_tops[bottom + size] = a;
    return bottom + size;
}

void FreeStack(uint32_t top) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto it = g_stack_tops.find(top);
    if (it == g_stack_tops.end()) return;
    uint32_t size;
    if (g_stacks.Free(it->second, &size)) Decommit(it->second, size);
    g_stack_tops.erase(it);
}

uint32_t AllocationSize(uint32_t va) {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (InPhysical(va)) return g_physical.SizeOf(PhysicalFromVirtual(va));
    if (uint32_t s = g_system.SizeOf(va)) return s;
    uint32_t start;
    if (Reservation* r = FindReservation(va, &start)) return r->size - (va - start);
    return 0;
}

uint32_t PhysicalFromVirtual(uint32_t va) {
    if (va >= kPhysical4k) return (va + kPage) & (kPhysicalSize - 1);
    if (InPhysical(va)) return va & (kPhysicalSize - 1);
    return va;
}

uint32_t VirtualFromPhysical(uint32_t pa) { return kPhysical64k | (pa & (kPhysicalSize - 1)); }

// Write tracking

static std::mutex g_watch_lock;
static std::vector<uint8_t> g_watched(kPhysicalSize / kPage, 0);
static std::vector<std::atomic<uint32_t>> g_page_writes(kPhysicalSize / kPage);
static std::atomic<uint64_t> g_writes{0};

uint64_t Writes() { return g_writes.load(std::memory_order_acquire); }

uint64_t WriteSum(uint32_t pa, uint32_t size) {
    uint64_t sum = 0;
    uint64_t end = std::min<uint64_t>(uint64_t(pa) + size, kPhysicalSize);
    for (uint64_t p = pa / kPage; p < (end + kPage - 1) / kPage; p++) sum += g_page_writes[p].load();
    return sum;
}

#ifdef _WIN32
// the 4 KB window's last 64 KB show again below the space
static void ProtectEdge(uint32_t page, uint32_t count, DWORD protect) {
    DWORD old;
    for (uint32_t p = page; p < page + count; p++) {
        uint64_t va = p ? kPhysical4k + uint64_t(p) * kPage - kPage : kSpace - kPage;
        if (va >= kSpace - kEdge) VirtualProtect(g_base - (kSpace - va), kPage, protect, &old);
    }
}

// a run of physical pages in all three windows; the 4 KB window shows page 0 at its end
static void ProtectPages(uint32_t page, uint32_t count, DWORD protect) {
    DWORD old;
    ProtectEdge(page, count, protect);
    uint32_t pa = page * kPage;
    size_t bytes = size_t(count) * kPage;
    VirtualProtect(g_base + kPhysical64k + pa, bytes, protect, &old);
    VirtualProtect(g_base + kPhysical16m + pa, bytes, protect, &old);
    if (page) {
        VirtualProtect(g_base + kPhysical4k + pa - kPage, bytes, protect, &old);
        return;
    }
    VirtualProtect(g_base + kPhysical4k + kPhysicalSize - kPage, kPage, protect, &old);
    if (count > 1) VirtualProtect(g_base + kPhysical4k, bytes - kPage, protect, &old);
}

// under g_watch_lock
static void Open(uint32_t page) {
    ProtectPages(page, 1, PAGE_READWRITE);
    g_watched[page] = 0;
    g_page_writes[page].fetch_add(1);
    g_writes.fetch_add(1, std::memory_order_release);
}

static LONG CALLBACK OnWatchedWrite(EXCEPTION_POINTERS* e) {
    const EXCEPTION_RECORD& r = *e->ExceptionRecord;
    constexpr ULONG_PTR kWrite = 1;
    if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.ExceptionInformation[0] != kWrite) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    uintptr_t at = r.ExceptionInformation[1];
    uintptr_t base = reinterpret_cast<uintptr_t>(g_base);
    uint64_t va = at - base;
    if (at < base && at >= base - kEdge) va = kSpace - (base - at);
    if (va < kPhysical64k || va >= kSpace) return EXCEPTION_CONTINUE_SEARCH;
    uint32_t page = PhysicalFromVirtual(uint32_t(va)) / kPage;
    std::lock_guard<std::mutex> lock(g_watch_lock);
    if (g_watched[page]) {
        Open(page);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // another thread opened it between the fault and the lock
    MEMORY_BASIC_INFORMATION mi;
    bool open = VirtualQuery(reinterpret_cast<void*>(at), &mi, sizeof(mi)) && mi.Protect == PAGE_READWRITE;
    return open ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

bool Watch(uint32_t pa, uint32_t size) {
    uint64_t end = uint64_t(pa) + size;
    if (!size || end > kPhysicalSize) return false;
    uint32_t first = pa / kPage;
    uint32_t last = uint32_t((end + kPage - 1) / kPage);
    for (uint32_t p = first; p < last; p++)
        if (!g_physical_committed[p]) return false;
    std::lock_guard<std::mutex> lock(g_watch_lock);
    for (uint32_t p = first; p < last;) {
        if (g_watched[p]) {
            p++;
            continue;
        }
        uint32_t start = p;
        while (p < last && !g_watched[p]) g_watched[p++] = 1;
        ProtectPages(start, p - start, PAGE_READONLY);
    }
    return true;
}

void Unwatch(uint32_t va, uint32_t size) {
    if (!size || !InPhysical(va)) return;
    uint64_t end = std::min<uint64_t>(uint64_t(va) + size, kSpace);
    std::lock_guard<std::mutex> lock(g_watch_lock);
    for (uint64_t at = va & ~(kPage - 1); at < end; at += kPage) {
        uint32_t page = PhysicalFromVirtual(uint32_t(at)) / kPage;
        if (g_watched[page]) Open(page);
    }
}
#else
bool Watch(uint32_t, uint32_t) { return false; }
void Unwatch(uint32_t, uint32_t) {}
#endif

Stats Query() {
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Stats s{};
    s.total_pages = kPhysicalSize / kPage;
    uint64_t committed = g_committed_pages;
    s.virtual_committed = uint32_t(committed);
    s.physical_used = uint32_t(g_physical.Used() / kPage);
    s.system_used = uint32_t(g_system.Used() / kPage);
    uint64_t used = committed + s.physical_used + s.system_used;
    s.available_pages = used >= s.total_pages ? 0 : uint32_t(s.total_pages - used);
    return s;
}

}  // namespace mem
