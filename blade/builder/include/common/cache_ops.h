#pragma once

#include <cstddef>
#include <cstdint>

namespace mk::cache {

#if defined(MK_UNIT_TEST_CACHE_HOOK)
extern void record_cache_civac(const void *addr, size_t len);
extern void record_dsb_sy();
extern void record_dmb_sy();
#endif

inline void dsb_sy() {
#if defined(MK_UNIT_TEST_CACHE_HOOK)
    record_dsb_sy();
#elif defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

inline void dmb_sy() {
#if defined(MK_UNIT_TEST_CACHE_HOOK)
    record_dmb_sy();
#elif defined(__aarch64__)
    asm volatile("dmb sy" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

// Clean + invalidate [addr, addr + len) to Point of Coherency and issue dsb sy.
// NOTE: ARMv8 EL0 userspace permits `dc civac` (when SCTLR_EL1.UCI=1), whereas
// `dc ivac` is EL1-privileged and traps with SIGILL at EL0. Use this ONLY on
// buffers AICPU owns after writing OR read-only buffers where AICPU cache lines
// are guaranteed clean (never dirty), followed immediately by dsb_sy().
inline void civac_range(const volatile void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return;
    }
#if defined(MK_UNIT_TEST_CACHE_HOOK)
    record_cache_civac(const_cast<const void *>(addr), len);
#endif
    const uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~static_cast<uintptr_t>(63ULL);
    const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + len;
    for (uintptr_t cl = start; cl < end; cl += 64ULL) {
#if defined(__aarch64__)
        asm volatile("dc civac, %[ptr]" : : [ptr] "r"(cl) : "memory");
#else
        (void)cl;
#endif
    }
    dsb_sy();
}

} // namespace mk::cache
