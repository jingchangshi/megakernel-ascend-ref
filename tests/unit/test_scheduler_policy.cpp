#include "../../blade/runtime/include/scheduler_policy.h"
#include <cassert>
#include <cstdint>
#include <set>

int main() {
    using namespace mk::scheduler;
    assert(nextIdleBit(0, 0) == 64);
    // A low-ID core completing quickly must not repeatedly take work ahead
    // of idle cores which have not yet received a tile in this wave.
    uint32_t cursor = 0;
    std::set<uint32_t> selected;
    for (uint32_t i = 0; i < 32; ++i) {
        const auto bit = nextIdleBit(0xffffffffULL, cursor);
        assert(selected.insert(bit).second);
        cursor = bit + 1;
    }
    assert(nextIdleBit(0xffffffffULL, cursor) == 0);
    assert(nextIdleBit((1ULL << 63) | 1, 63) == 63);
    assert(nextIdleBit((1ULL << 63) | 1, 64) == 0);
    assert(nextIdleBit((1ULL << 5) | 1, 6) == 0);
    // Each owner drains its own idle bitmap. Batch reservations never choose
    // a core twice, including wraparound and nonzero global core bases.
    selected.clear();
    for (uint32_t owner = 0; owner < 2; ++owner) {
        uint64_t idle = 0xffff;
        cursor = 9;
        while (idle) {
            const auto bit = nextIdleBit(idle, cursor);
            assert(selected.insert(owner * 16 + bit).second);
            idle &= ~(1ULL << bit);
            cursor = bit + 1;
        }
    }
    assert(selected.size() == 32);
    // Two queued pre-dispatch tasks: neither early notification frees an
    // execution slot; completion does not emit a duplicate callback.
    uint64_t pending = 0;
    unsigned running = 2, callbacks = 0, completed = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const auto event = consumeCompletion(true, pending);
        if (event != CompletionEvent::CompleteAfterEarly) ++callbacks;
        if (event != CompletionEvent::Early) { --running; ++completed; }
        if (i == 0) assert(running == 2 && completed == 0);
        if (i == 2) assert(running == 1 && completed == 1);
    }
    assert(running == 0 && callbacks == 2 && completed == 2 && pending == 0);
    assert(consumeCompletion(false, pending) == CompletionEvent::Complete);
}
