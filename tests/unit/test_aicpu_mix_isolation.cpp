#include "aicpu_scheduler_core.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

// Simulates core-group occupancy invariants at every tick:
//   - MIX requires 1 AIC + 2 paired AIVs exclusively (0 VEC, 0 CUBE, 0 other MIX)
//   - No sub-core of a mixReserved group may accept a new task until ALL 3 finish
//   - Under ENABLE_PRE_DISPATCH, +1 pre-notify must NOT release mixReserved
static void assertGroupInvariants(const mk::sched::CoreGroupScheduler &sched) {
    for (size_t g = 0; g < sched.groups().size(); ++g) {
        const auto &st = sched.groups()[g];
        if (st.mixReserved) {
            assert(st.aicInFlight <= 1);
            assert(st.aivInFlight[0] <= 1);
            assert(st.aivInFlight[1] <= 1);
        }
    }
}

static void runMixIsolationScenario(uint32_t blockDim, uint32_t aicpuDim, bool injectAsymmetricDelay) {
    const uint32_t vdc = 2;
    const uint32_t perThread = (blockDim + aicpuDim - 1) / aicpuDim;

    for (uint32_t tid = 0; tid < aicpuDim; ++tid) {
        uint32_t startBid = std::min(tid * perThread, blockDim);
        uint32_t endBid = std::min(startBid + perThread, blockDim);
        if (startBid >= endBid) {
            continue;
        }
        mk::sched::MixTracker tracker;
        mk::sched::CoreGroupScheduler sched;
        tracker.reset(64);
        sched.init(startBid, endBid, blockDim, vdc);

        // 1) Initial Launch VEC on all idle AIVs -> AIVs become busy.
        std::vector<uint32_t> activeVecCids;
        while (true) {
            int32_t vc = sched.tryAcquirePureVec(2);
            if (vc < 0) break;
            activeVecCids.push_back(static_cast<uint32_t>(vc));
            assertGroupInvariants(sched);
        }
        assert(activeVecCids.size() == (endBid - startBid) * vdc * 2);

        // While all AIVs are busy with VEC, requesting a MIX task MUST NOT acquire
        // any group and MUST mark 1 draining victim group blocking new VEC entry!
        int32_t mixCid = sched.tryAcquireMixGroup(true);
        assert(mixCid == -1);
        assert(sched.hasDrainingGroup());

        // Drain the VEC tasks cleanly -> as soon as victim group hits 0/0/0,
        // MIX acquires it exclusively even while other groups still have VEC tasks!
        bool mixAcquired = false;
        uint16_t mixSlot = mk::sched::kInvalidMixSlot;
        for (size_t i = 0; i < activeVecCids.size(); ++i) {
            sched.completeSubCore(activeVecCids[i], false, false);
            if (!mixAcquired) {
                mixCid = sched.tryAcquireMixGroup(false);
                if (mixCid >= 0) {
                    mixAcquired = true;
                    mixSlot = tracker.allocate(10, 0, 1, static_cast<uint16_t>(mixCid), vdc);
                    assert(sched.groups()[static_cast<uint32_t>(mixCid) - startBid].mixReserved);
                    // Attempting another MIX on the SAME single group must fail while reserved!
                    if (endBid - startBid == 1) {
                        assert(sched.tryAcquireMixGroup(false) == -1);
                        assert(sched.tryAcquirePureCube(2) == -1);
                        assert(sched.tryAcquirePureVec(2) == -1);
                    }
                }
            }
            assertGroupInvariants(sched);
        }
        assert(mixAcquired);

        // Pre-notify (+1) across all 3 roles must NOT release mixReserved or MixSlot!
        assert(tracker.recordPreNotify(mixSlot, 0, 10, 0) == mk::sched::MixCompletionStatus::Waiting);
        assert(tracker.recordPreNotify(mixSlot, 1, 10, 0) == mk::sched::MixCompletionStatus::Waiting);
        assert(tracker.recordPreNotify(mixSlot, 2, 10, 0) == mk::sched::MixCompletionStatus::Completed);
        assert(tracker.activeCount() == 1);
        assert(sched.groups()[static_cast<uint32_t>(mixCid) - startBid].mixReserved);

        // Asymmetric Asymmetric single-party completion delay on mixCid:
        // Finish AIC first, then AIV1, leaving AIV0 STILL active!
        const uint32_t aiv0 = blockDim + static_cast<uint32_t>(mixCid) * vdc;
        const uint32_t aiv1 = aiv0 + 1;
        auto s0 = tracker.recordCompletion(mixSlot, 0, 10, 0);
        assert(s0 == mk::sched::MixCompletionStatus::Waiting);
        sched.completeSubCore(static_cast<uint32_t>(mixCid), true, false);
        assert(sched.groups()[static_cast<uint32_t>(mixCid) - startBid].mixReserved); // STILL RESERVED!

        if (injectAsymmetricDelay) {
            // Try scheduling VEC or CUBE onto the partially-finished MIX group -> MUST NOT enter!
            for (uint32_t tries = 0; tries < 32; ++tries) {
                int32_t c = sched.tryAcquirePureCube(2);
                if (c >= 0) {
                    assert(c != mixCid);
                    sched.completeSubCore(static_cast<uint32_t>(c), false, false);
                }
                int32_t v = sched.tryAcquirePureVec(2);
                if (v >= 0) {
                    assert(static_cast<uint32_t>(v) != aiv0 && static_cast<uint32_t>(v) != aiv1);
                    sched.completeSubCore(static_cast<uint32_t>(v), false, false);
                }
            }
        }

        // Finish AIV1 -> STILL waiting for AIV0, group MUST stay reserved!
        auto s2 = tracker.recordCompletion(mixSlot, 2, 10, 0);
        assert(s2 == mk::sched::MixCompletionStatus::Waiting);
        sched.completeSubCore(aiv1, true, false);
        assert(sched.groups()[static_cast<uint32_t>(mixCid) - startBid].mixReserved);

        // Even after AIV1 finished early, AIV1 must NOT run another VEC while AIV0 finishes MIX!
        if (endBid - startBid == 1) {
            assert(sched.tryAcquirePureVec(2) == -1);
            assert(sched.tryAcquireMixGroup(false) == -1);
        }

        // Finish AIV0 -> 3rd role completes -> group released ONCE and immediately reusable!
        auto s1 = tracker.recordCompletion(mixSlot, 1, 10, 0);
        assert(s1 == mk::sched::MixCompletionStatus::Completed);
        sched.completeSubCore(aiv0, true, true);
        assert(!sched.groups()[static_cast<uint32_t>(mixCid) - startBid].mixReserved);
        assert(tracker.activeCount() == 0);

        // Consecutive Consecutive MIX wave occupying ALL available groups
        std::vector<std::pair<uint32_t, uint16_t>> activeMixes;
        for (uint32_t g = startBid; g < endBid; ++g) {
            int32_t mc = sched.tryAcquireMixGroup(false);
            assert(mc >= 0);
            uint16_t sl = tracker.allocate(20, static_cast<uint16_t>(g), 28, static_cast<uint16_t>(mc), vdc);
            activeMixes.push_back({static_cast<uint32_t>(mc), sl});
        }
        assert(sched.tryAcquireMixGroup(false) == -1);
        assert(sched.launchableIdleAicCount() == 0);
        assert(sched.launchableIdleAivCount() == 0);
        // Complete in reverse AIV-first order
        for (auto [mc, sl] : activeMixes) {
            const uint32_t va = blockDim + mc * vdc;
            assert(tracker.recordCompletion(sl, 1, 20, static_cast<uint16_t>(mc)) == mk::sched::MixCompletionStatus::Waiting);
            sched.completeSubCore(va, true, false);
            assert(tracker.recordCompletion(sl, 2, 20, static_cast<uint16_t>(mc)) == mk::sched::MixCompletionStatus::Waiting);
            sched.completeSubCore(va + 1, true, false);
            assert(tracker.recordCompletion(sl, 0, 20, static_cast<uint16_t>(mc)) == mk::sched::MixCompletionStatus::Completed);
            sched.completeSubCore(mc, true, true);
        }
        assert(tracker.activeCount() == 0);
        assert(sched.launchableIdleMixCount() == (endBid - startBid));

        // Drain-victim Drain-victim cleanup when another group satisfies pendingMix
        if ((endBid - startBid) >= 2U) {
            mk::sched::CoreGroupScheduler schedD;
            schedD.init(startBid, endBid, blockDim, vdc, mk::sched::LaunchMode::Mix);
            const uint32_t numG = endBid - startBid;
            for (uint32_t g = 0; g < numG; ++g) {
                assert(schedD.tryAcquirePureCube(2) == static_cast<int32_t>(startBid + g));
            }
            // All groups busy -> MIX marks group 0 as draining
            assert(schedD.tryAcquireMixGroup(true) == -1);
            assert(schedD.groups()[0].mixDraining);
            assert(!schedD.groups()[1].mixDraining);
            // Group 1 drains first and satisfies the queued MIX task
            schedD.completeSubCore(startBid + 1U, false, false);
            int32_t mixOnG1 = schedD.tryAcquireMixGroup(true);
            assert(mixOnG1 == static_cast<int32_t>(startBid + 1U));
            // Group 0 still has mixDraining until clearDraining() runs when pendingMix empties
            assert(schedD.groups()[0].mixDraining);
            assert(schedD.hasDrainingGroup());
            schedD.clearDraining();
            assert(!schedD.hasDrainingGroup());
            assert(!schedD.groups()[0].mixDraining);
            assert(schedD.tryAcquirePureVec(2) >= 0);
        }

        // Pre-dispatch Pre-dispatch liveness under pending MIX drain:
        // 1) Pure CUBE/VEC continues queueing up to kTaskRingUsable (15) on open groups.
        // 2) If every non-mixReserved group is marked mixDraining, pure work still
        //    succeeds on that draining group up to kTaskRingUsable so upstream tiles
        //    can unblock pre-dispatched waiters; mixReserved remains strictly excluded.
        {
            mk::sched::CoreGroupScheduler schedE;
            schedE.init(startBid, endBid, blockDim, vdc, mk::sched::LaunchMode::Mix);
            // Occupy every core group with 1 pure VEC task on every AIV subcore, then
            // request MIX so the least-loaded open group is marked draining.
            for (uint32_t v = 0; v < (endBid - startBid) * vdc; ++v) {
                assert(schedE.tryAcquirePureVec(mk::sched::kTaskRingUsable) >= 0);
            }
            assert(schedE.tryAcquireMixGroup(true) == -1);
            assert(schedE.hasDrainingGroup());
            assert(schedE.hasPureCubeCapacity(mk::sched::kTaskRingUsable));
            assert(schedE.hasPureVecCapacity(mk::sched::kTaskRingUsable));

            // Now fill CUBE slots up to kTaskRingUsable across ALL non-reserved groups,
            // including draining fallback when only 1 group exists (endBid - startBid == 1).
            uint32_t launchedCube = 0;
            while (true) {
                int32_t cid = schedE.tryAcquirePureCube(mk::sched::kTaskRingUsable);
                if (cid < 0) break;
                launchedCube++;
            }
            assert(launchedCube == (endBid - startBid) * mk::sched::kTaskRingUsable);
            assert(!schedE.hasPureCubeCapacity(mk::sched::kTaskRingUsable));

            // If we also reserve one group exclusively for MIX (when >= 2 groups exist),
            // pure VEC capacity drops proportionally and NEVER enters the mixReserved group.
            mk::sched::CoreGroupScheduler schedE2;
            schedE2.init(startBid, endBid, blockDim, vdc, mk::sched::LaunchMode::Mix);
            int32_t reservedCid = schedE2.tryAcquireMixGroup(false);
            assert(reservedCid >= 0);
            if (endBid - startBid == 1U) {
                assert(!schedE2.hasPureCubeCapacity(mk::sched::kTaskRingUsable));
                assert(!schedE2.hasPureVecCapacity(mk::sched::kTaskRingUsable));
                assert(schedE2.tryAcquirePureCube(mk::sched::kTaskRingUsable) == -1);
                assert(schedE2.tryAcquirePureVec(mk::sched::kTaskRingUsable) == -1);
            } else {
                // Occupy all remaining non-reserved AIV subcores once so no group is
                // completely idle, mark a draining victim via tryAcquireMixGroup(true),
                // then confirm VEC still fills all non-reserved slots up to kTaskRingUsable
                // without ever entering reservedCid.
                uint32_t vecLaunched = 0;
                const uint32_t expectedTotal = (endBid - startBid - 1U) * vdc * mk::sched::kTaskRingUsable;
                for (uint32_t i = 0; i < (endBid - startBid - 1U) * vdc; ++i) {
                    int32_t vid = schedE2.tryAcquirePureVec(mk::sched::kTaskRingUsable);
                    assert(vid >= 0);
                    const uint32_t ownerCid = (static_cast<uint32_t>(vid) - blockDim) / vdc;
                    assert(ownerCid != static_cast<uint32_t>(reservedCid));
                    vecLaunched++;
                }
                assert(schedE2.tryAcquireMixGroup(true) == -1);
                assert(schedE2.hasDrainingGroup());
                for (uint32_t tries = vecLaunched; tries < expectedTotal; ++tries) {
                    int32_t vid = schedE2.tryAcquirePureVec(mk::sched::kTaskRingUsable);
                    if (vid < 0) break;
                    const uint32_t ownerCid = (static_cast<uint32_t>(vid) - blockDim) / vdc;
                    assert(ownerCid != static_cast<uint32_t>(reservedCid));
                    vecLaunched++;
                    (void)schedE2.tryAcquireMixGroup(true);
                }
                assert(vecLaunched == expectedTotal);
            }
        }
    }
}

int main() {
    // Verify MIX core-group reservation refuses mixed CUBE/VEC occupancy and waits for all 3 roles.

    runMixIsolationScenario(1, 1, true);
    runMixIsolationScenario(28, 1, true);
    runMixIsolationScenario(28, 2, true);
    runMixIsolationScenario(28, 4, true);

    std::printf("[PASS] test_aicpu_mix_isolation: exclusive reservation, pre-notify hold, drain anti-starvation, "
                "asymmetric delay, consecutive MIX (blockDim=1/28, aicpuDim=1/2/4) all verified\n");
    return 0;
}
