#include "aicpu_scheduler_core.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Validates collision-free per-thread MixTracker slot allocation across high tileIds,
// large opIds, duplicate/missing completion injection, pre-notify isolation, and repeated replays.
int main() {
    // 1. Verify (opId << 8) + tileId legacy hash assumptions fail on high opId/tileId ranges
    {
        constexpr size_t kLegacyTableSize = 2097152;
        uint32_t h_op0_t256 = (0u << 8) + 256u;
        uint32_t h_op1_t0 = (1u << 8) + 0u;
        assert(h_op0_t256 == h_op1_t0);
        uint32_t h_op8192_t0 = (8192u << 8) + 0u;
        assert(h_op8192_t0 >= kLegacyTableSize);
        (void)h_op0_t256; (void)h_op1_t0; (void)h_op8192_t0; (void)kLegacyTableSize;
    }

    mk::sched::MixTracker tracker;
    tracker.reset(32);

    // 2. Test high tileIds (255, 256, 257, 512) and opIds (0, 1, 8191, 8192, 10000) simultaneously
    struct Case {
        uint16_t opId;
        uint16_t tileId;
        uint16_t groupId;
        uint16_t slot;
    };
    std::vector<Case> cases = {
        {0, 255, 0, 0},
        {0, 256, 1, 0},
        {0, 257, 2, 0},
        {1, 0, 3, 0},   // collides under (opId << 8) + tileId
        {1, 1, 4, 0},   // collides under (opId << 8) + tileId
        {8191, 256, 5, 0}, // exceeds legacy 2M table
        {8192, 0, 6, 0},   // exceeds legacy 2M table
        {10000, 512, 7, 0},
    };
    for (auto &c : cases) {
        c.slot = tracker.allocate(c.opId, c.tileId, 1024, c.groupId, 2);
        assert(c.slot != mk::sched::kInvalidMixSlot);
    }
    assert(tracker.activeCount() == cases.size());

    // Pre-notify across all roles must keep slot active until real completion
    for (const auto &c : cases) {
        assert(tracker.recordPreNotify(c.slot, 0, c.opId, c.tileId) == mk::sched::MixCompletionStatus::Waiting);
        assert(tracker.recordPreNotify(c.slot, 1, c.opId, c.tileId) == mk::sched::MixCompletionStatus::Waiting);
        assert(tracker.recordPreNotify(c.slot, 2, c.opId, c.tileId) == mk::sched::MixCompletionStatus::Completed);
    }
    assert(tracker.activeCount() == cases.size());
    assert(tracker.completedCount() == 0);

    // Partial AIC completions + duplicate role fault injection on case 1 (op=0, tile=256)
    assert(tracker.recordCompletion(cases[1].slot, 0, cases[1].opId, cases[1].tileId) ==
           mk::sched::MixCompletionStatus::Waiting);
    assert(tracker.recordCompletion(cases[1].slot, 0, cases[1].opId, cases[1].tileId) ==
           mk::sched::MixCompletionStatus::DuplicateRole);
    assert(tracker.errorCount() == 1);
    assert(tracker.activeCount() == cases.size()); // Still active, NOT prematurely completed!

    // Wrong opId/tileId mismatch injection
    assert(tracker.recordCompletion(cases[1].slot, 1, 999, 0) ==
           mk::sched::MixCompletionStatus::IdentityMismatch);
    assert(tracker.errorCount() == 2);

    // Finish remaining roles in reverse order across all cases
    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto &c = cases[idx];
        if (idx != 1) {
            assert(tracker.recordCompletion(c.slot, 2, c.opId, c.tileId) ==
                   mk::sched::MixCompletionStatus::Waiting);
            assert(tracker.recordCompletion(c.slot, 0, c.opId, c.tileId) ==
                   mk::sched::MixCompletionStatus::Waiting);
            assert(tracker.recordCompletion(c.slot, 1, c.opId, c.tileId) ==
                   mk::sched::MixCompletionStatus::Completed);
        } else {
            assert(tracker.recordCompletion(c.slot, 2, c.opId, c.tileId) ==
                   mk::sched::MixCompletionStatus::Waiting);
            assert(tracker.recordCompletion(c.slot, 1, c.opId, c.tileId) ==
                   mk::sched::MixCompletionStatus::Completed);
        }
        // Further stray completion on freed slot is rejected as InvalidSlot
        assert(tracker.recordCompletion(c.slot, 0, c.opId, c.tileId) ==
               mk::sched::MixCompletionStatus::InvalidSlot);
    }
    assert(tracker.activeCount() == 0);
    assert(tracker.completedCount() == cases.size());

    // 3. Fault-injected missing completion + replay reset
    uint16_t leakedSlot = tracker.allocate(42, 300, 400, 0, 2);
    assert(tracker.recordCompletion(leakedSlot, 0, 42, 300) ==
           mk::sched::MixCompletionStatus::Waiting);
    assert(tracker.activeCount() == 1); // Missing AIV notices caught cleanly!

    // Replay reset clears all state cleanly for 20 replays * 128 MIX slots (> initialCapacity)
    for (int rep = 0; rep < 20; ++rep) {
        tracker.reset(32);
        assert(tracker.activeCount() == 0);
        std::vector<uint16_t> sids;
        for (uint16_t tid = 0; tid < 128; ++tid) {
            sids.push_back(tracker.allocate(static_cast<uint16_t>(8500 + rep), static_cast<uint16_t>(250 + tid), 512, tid % 28, 2));
        }
        for (uint16_t tid = 0; tid < 128; ++tid) {
            uint16_t op = static_cast<uint16_t>(8500 + rep);
            uint16_t tl = static_cast<uint16_t>(250 + tid);
            assert(tracker.recordCompletion(sids[tid], 0, op, tl) == mk::sched::MixCompletionStatus::Waiting);
            assert(tracker.recordCompletion(sids[tid], 1, op, tl) == mk::sched::MixCompletionStatus::Waiting);
            assert(tracker.recordCompletion(sids[tid], 2, op, tl) == mk::sched::MixCompletionStatus::Completed);
        }
        assert(tracker.activeCount() == 0);
        assert(tracker.completedCount() == 128);
        assert(tracker.errorCount() == 0);
    }

    std::printf("[PASS] test_aicpu_mix_slot_tracker: collision/OOB/pre-notify/duplicate/missing/replay all verified\n");
    return 0;
}
