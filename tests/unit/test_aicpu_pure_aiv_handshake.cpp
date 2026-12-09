#include "aicpu_scheduler_core.h"
#include "utils.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

#ifdef ENABLE_PLATFORM_A5
static_assert(offsetof(AicpuCtxArgs, regsAddr) + sizeof(((AicpuCtxArgs *)nullptr)->regsAddr) ==
              offsetof(AicpuCtxArgs, condRegion),
              "condRegion must follow regsAddr in AicpuCtxArgs");
#endif
static_assert(offsetof(AicpuCtxArgs, profileCounts) + sizeof(((AicpuCtxArgs *)nullptr)->profileCounts) ==
              offsetof(AicpuCtxArgs, kernel_type),
              "kernel_type must follow profileCounts in AicpuCtxArgs");

int main() {
    constexpr uint32_t AIC_CNT = 28;
    constexpr uint32_t AIV_CNT = 56;
    constexpr uint32_t TOTAL_CNT = AIC_CNT + AIV_CNT; // 84

    // Pure-AIV high grids (48, 56) require AicLocal slots beyond TOTAL_CNT=84
    assert(56u * 2u > TOTAL_CNT);

    // 1. computeLaunchLayout legal/illegal grids across modes
    for (uint32_t bd : {1u, 28u, 48u, 56u}) {
        auto L = mk::sched::computeLaunchLayout(1u, bd, AIC_CNT, AIV_CNT);
        assert(L.valid);
        assert(L.mode == mk::sched::LaunchMode::PureAiv);
        assert(L.vdc == 1u);
        assert(L.hsStart == bd && L.hsEnd == 2u * bd);
        assert(L.expectedParticipants == bd);
    }
    assert(!mk::sched::computeLaunchLayout(1u, 0u, AIC_CNT, AIV_CNT).valid);
    assert(!mk::sched::computeLaunchLayout(1u, 57u, AIC_CNT, AIV_CNT).valid);
    assert(!mk::sched::computeLaunchLayout(2u, 29u, AIC_CNT, AIV_CNT).valid);
    assert(mk::sched::computeLaunchLayout(2u, 28u, AIC_CNT, AIV_CNT).valid);
    assert(mk::sched::computeLaunchLayout(0u, 28u, AIC_CNT, AIV_CNT).valid);
    assert(!mk::sched::computeLaunchLayout(0u, 29u, AIC_CNT, AIV_CNT).valid);

    // 2. Pure-AIV thread partitioning & CoreGroupScheduler across 1/28/48/56 and aicpuDim 1/2/4
    for (uint32_t aicpuDim : {1u, 2u, 4u}) {
        for (uint32_t bd : {1u, 28u, 48u, 56u}) {
            std::set<uint32_t> coveredAivs;
            uint32_t perThread = (bd + aicpuDim - 1u) / aicpuDim;
            for (uint32_t tid = 0; tid < aicpuDim; ++tid) {
                uint32_t start = std::min(tid * perThread, bd);
                uint32_t end = std::min(start + perThread, bd);
                mk::sched::CoreGroupScheduler sched;
                sched.init(start, end, bd, 1u, mk::sched::LaunchMode::PureAiv);
                assert(sched.launchableIdleAicCount() == 0u);
                assert(sched.launchableIdleMixCount() == 0u);
                assert(sched.launchableIdleAivCount() == (end - start));
                assert(sched.tryAcquireMixGroup(true) == -1);
                assert(sched.tryAcquirePureCube(2u) == -1);

                std::vector<uint32_t> picked;
                for (uint32_t k = 0; k < (end - start); ++k) {
                    int32_t cid = sched.tryAcquirePureVec(1u);
                    assert(cid >= static_cast<int32_t>(bd) && cid < static_cast<int32_t>(2u * bd));
                    uint16_t mappedTid = mk::sched::threadIdForGlobalBlock(
                        static_cast<uint16_t>(cid), bd, 1u, aicpuDim, mk::sched::LaunchMode::PureAiv);
                    assert(mappedTid == tid);
                    picked.push_back(static_cast<uint32_t>(cid));
                    coveredAivs.insert(static_cast<uint32_t>(cid));
                }
                // Empty threads must report 0 idle, never poisoning global idle scan!
                if (start == end) {
                    assert(sched.launchableIdleAivCount() == 0u);
                    assert(sched.tryAcquirePureVec(2u) == -1);
                }
                for (uint32_t cid : picked) {
                    sched.completeSubCore(cid, false, false);
                }
                assert(sched.launchableIdleAivCount() == (end - start));
            }
            assert(coveredAivs.size() == bd);
        }
    }

    // 3. Alternating mode transitions: MIX(28) -> AIV(1) -> AIV(56) -> MIX(28)
    mk::sched::CoreGroupScheduler sched;
    sched.init(0, 28, 28, 2, mk::sched::LaunchMode::Mix);
    assert(sched.launchableIdleMixCount() == 28 && sched.launchableIdleAivCount() == 56);
    sched.init(0, 1, 1, 1, mk::sched::LaunchMode::PureAiv);
    assert(sched.launchableIdleMixCount() == 0 && sched.launchableIdleAicCount() == 0 && sched.launchableIdleAivCount() == 1);
    sched.init(0, 56, 56, 1, mk::sched::LaunchMode::PureAiv);
    assert(sched.launchableIdleMixCount() == 0 && sched.launchableIdleAivCount() == 56);
    sched.init(0, 28, 28, 2, mk::sched::LaunchMode::Mix);
    assert(sched.launchableIdleMixCount() == 28 && sched.launchableIdleAivCount() == 56);

    std::printf("[PASS] test_aicpu_pure_aiv_handshake: grids 1/28/48/56, AicpuDim 1/2/4, mode transitions, "
                "and invalid grid rejection all verified\n");
    return 0;
}
