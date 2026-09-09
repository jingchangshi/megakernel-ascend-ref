#pragma once
#include <cstdint>

namespace mk::scheduler {
enum class CompletionEvent { Early, Complete, CompleteAfterEarly };

inline CompletionEvent consumeCompletion(bool earlyEnabled, uint64_t& pending) {
    if (pending) {
        pending = 0;
        return CompletionEvent::CompleteAfterEarly;
    }
    if (earlyEnabled) {
        pending = 1;
        return CompletionEvent::Early;
    }
    return CompletionEvent::Complete;
}
// Return an idle local bit after the previous selection, wrapping once.
// Unlike ctz(bitmap), a completed low-numbered core cannot starve later cores.
inline uint32_t nextIdleBit(uint64_t bitmap, uint32_t start) {
    if (!bitmap) return 64; // no candidate; callers must not launch this ID
    start &= 63U;
    const uint64_t after = bitmap & (~uint64_t{0} << start);
    return static_cast<uint32_t>(__builtin_ctzll(after ? after : bitmap));
}
} // namespace mk::scheduler
