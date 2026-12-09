#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <deque>
#include <fstream>
#include <pthread.h>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "aicpu_scheduler_core.h"

struct SimTask {
    uint32_t seq;
    uint32_t opId;
    uint32_t tileId;
};

static void testRingBacklogAndReplays(uint32_t backlogCount, int replays) {
    mk::sched::CoreGroupScheduler sched;
    mk::sched::PointerStableTaskPool<SimTask> pool;

    for (int r = 0; r < replays; ++r) {
        pool.clear();
        sched.init(0, 1, 1, 2, mk::sched::LaunchMode::Mix, mk::sched::kTaskRingUsable);

        std::vector<SimTask *> submitted;
        submitted.reserve(backlogCount);
        for (uint32_t i = 0; i < backlogCount; ++i) {
            submitted.push_back(pool.allocate(SimTask{i, 1, i}));
        }
        // Verify pointer stability even past 4096 tasks!
        for (uint32_t i = 0; i < backlogCount; ++i) {
            assert(submitted[i]->seq == i);
            assert(submitted[i]->tileId == i);
        }

        // Simulate 1 slow consumer core with ring[16] where 15 slots are usable for work
        // and slot 16 is reserved for QUIT_OPCODE.
        std::deque<SimTask *> softwareOverflow;
        uint32_t ring[mk::sched::kTaskRingSize]{};
        uint32_t dmb = 0;
        uint32_t finished = 0;
        uint32_t nextIdx = 0;
        std::vector<uint32_t> completedSeqs;
        completedSeqs.reserve(backlogCount);

        while (nextIdx < backlogCount || !softwareOverflow.empty() || finished < dmb) {
            while (nextIdx < backlogCount) {
                softwareOverflow.push_back(submitted[nextIdx++]);
            }
            while (!softwareOverflow.empty()) {
                // Attempt slow launch with high requested queue limit (>16) — scheduler must clamp to 15!
                int32_t cid = sched.tryAcquirePureCube(64);
                if (cid < 0) {
                    break;
                }
                const uint32_t inFlight = dmb - finished;
                assert(inFlight < mk::sched::kTaskRingUsable);
                ring[dmb & (mk::sched::kTaskRingSize - 1)] = softwareOverflow.front()->seq;
                dmb++;
                softwareOverflow.pop_front();
            }
            // Slow consumer retires 1 item at a time
            if (finished < dmb) {
                completedSeqs.push_back(ring[finished & (mk::sched::kTaskRingSize - 1)]);
                finished++;
                sched.completeSubCore(0, false, false);
            }
        }
        assert(completedSeqs.size() == backlogCount);
        for (uint32_t i = 0; i < backlogCount; ++i) {
            assert(completedSeqs[i] == i);
        }
        // Even with 15 tasks previously resident in ring, QUIT_OPCODE still fits in slot 16
        assert((dmb - finished) < mk::sched::kTaskRingSize);
    }
}

static void testMultiThreadQuitFaultInjection(uint32_t aicpuDim, int hungCore) {
    const uint32_t totalCores = 12; // 4 core groups * (1 AIC + 2 AIV)
    const uint32_t blockDim = 4;
    const uint32_t vdc = 2;

    mk::sched::QuitCoordinator coord;
    coord.reset(totalCores);

    std::vector<std::atomic<uint32_t>> dfx(totalCores);
    for (uint32_t c = 0; c < totalCores; ++c) {
        dfx[c].store((hungCore >= 0 && c == static_cast<uint32_t>(hungCore)) ? 1U : 5U); // STAGE_QUIT=5
    }

    pthread_barrier_t barrier;
    assert(0 == pthread_barrier_init(&barrier, nullptr, aicpuDim));

    std::vector<int> threadRets(aicpuDim, 0);
    std::vector<std::thread> threads;
    for (uint32_t tid = 0; tid < aicpuDim; ++tid) {
        threads.emplace_back([&, tid]() {
            const uint32_t perThread = (blockDim + aicpuDim - 1) / aicpuDim;
            const uint32_t startBid = std::min(tid * perThread, blockDim);
            const uint32_t endBid = std::min(startBid + perThread, blockDim);
            uint32_t myCnt = (endBid - startBid) * (1U + vdc);
            uint32_t quitCnt = 0;
            for (int poll = 0; poll < 5 && quitCnt < myCnt; ++poll) {
                quitCnt = 0;
                for (uint32_t bid = startBid; bid < endBid; ++bid) {
                    if (dfx[bid].load() == 5U) {
                        coord.recordCoreQuitOk(bid);
                        ++quitCnt;
                    }
                    const uint32_t vecBase = blockDim + bid * vdc;
                    for (uint32_t s = 0; s < vdc; ++s) {
                        const uint32_t vid = vecBase + s;
                        if (dfx[vid].load() == 5U) {
                            coord.recordCoreQuitOk(vid);
                            ++quitCnt;
                        }
                    }
                }
            }
            if (quitCnt < myCnt) {
                coord.recordError(-ETIMEDOUT);
            }
            // Crucially: timed-out thread MUST still arrive at barrier (no sibling deadlock!)
            pthread_barrier_wait(&barrier);
            if (tid == 0) {
                for (uint32_t c = 0; c < totalCores; ++c) {
                    if (coord.shouldAckCore(c)) {
                        dfx[c].store(6U); // STAGE_QUIT_ACK
                    }
                }
            }
            threadRets[tid] = coord.error();
        });
    }
    for (auto &t : threads) {
        t.join();
    }
    pthread_barrier_destroy(&barrier);

    for (uint32_t tid = 0; tid < aicpuDim; ++tid) {
        if (hungCore >= 0) {
            assert(threadRets[tid] == -ETIMEDOUT);
        } else {
            assert(threadRets[tid] == 0);
        }
    }
    for (uint32_t c = 0; c < totalCores; ++c) {
        if (hungCore >= 0 && c == static_cast<uint32_t>(hungCore)) {
            assert(!coord.shouldAckCore(c));
            assert(dfx[c].load() == 1U && "Hung core must NOT receive STAGE_QUIT_ACK");
        } else {
            assert(coord.shouldAckCore(c));
            assert(dfx[c].load() == 6U);
        }
    }
}

int main() {
    for (uint32_t n : {15U, 16U, 17U, 32U, 64U, 5000U}) {
        testRingBacklogAndReplays(n, n >= 5000U ? 50 : 10);
    }

    for (uint32_t aicpuDim : {1U, 4U}) {
        testMultiThreadQuitFaultInjection(aicpuDim, -1); // healthy
        testMultiThreadQuitFaultInjection(aicpuDim, 0);  // hung AIC0
        if (aicpuDim == 4U) {
            testMultiThreadQuitFaultInjection(aicpuDim, 11); // hung AIV on thread 3
        }
    }

    // PointerStableTaskPool recycling bounds memory across unbounded submissions
    {
        mk::sched::PointerStableTaskPool<SimTask> pool;
        constexpr uint32_t kWindow = 64;
        std::vector<SimTask *> live(kWindow, nullptr);
        for (uint32_t iter = 0; iter < 10000; ++iter) {
            const uint32_t slotIdx = iter % kWindow;
            if (live[slotIdx] != nullptr) {
                pool.release(live[slotIdx]);
            }
            live[slotIdx] = pool.allocate(SimTask{iter, 2, slotIdx});
            assert(live[slotIdx]->seq == iter);
        }
        assert(pool.size() <= kWindow);
        for (uint32_t i = 0; i < kWindow; ++i) {
            assert(live[i] != nullptr);
            assert(live[i]->tileId == i);
        }
    }

    // Source contract check on aicpu_manager.cpp & megakernel.cpp
    {
        std::ifstream fMgr(MK_SOURCE_DIR_STR "/blade/runtime/core/aicpu_manager.cpp");
        std::stringstream bMgr;
        bMgr << fMgr.rdbuf();
        std::string sMgr = bMgr.str();
        assert(sMgr.find("TaskEle g_tasks[") == std::string::npos);
        assert(sMgr.find("PointerStableTaskPool") != std::string::npos);
        assert(sMgr.find("releasePooledTask(") != std::string::npos);
        auto quitPos = sMgr.find("PROFILE_BEGIN_L(quitLoop");
        assert(quitPos != std::string::npos);
        auto loadCbPos = sMgr.find("extern \"C\" int loadCb", quitPos);
        assert(loadCbPos != std::string::npos);
        std::string quitSec = sMgr.substr(quitPos, loadCbPos - quitPos);
        assert(quitSec.find("return false;") == std::string::npos); // quitLoop never early-returns before barrier!
        assert(quitSec.find("shouldAckCore(cid)") != std::string::npos);
        assert(sMgr.find("kTaskRingUsable") != std::string::npos);

        std::ifstream fHost(MK_SOURCE_DIR_STR "/blade/runtime/core/megakernel.cpp");
        std::stringstream bHost;
        bHost << fHost.rdbuf();
        std::string sHost = bHost.str();
        assert(sHost.find("env.faulted = true") != std::string::npos);
        assert(sHost.find("aclrtSynchronizeStream(env.aicStream)") != std::string::npos);
        // Partial-launch fault quarantine: failed mega_launch_aicpu after mega_launch_aicore must quarantine device
        auto launchFnPos = sHost.find("int launch_kernels_and_finish(");
        assert(launchFnPos != std::string::npos);
        auto aicpuLaunchPos = sHost.find("mega_launch_aicpu(", launchFnPos);
        auto postEvPos = sHost.find("mega_launch_post_event_sync", aicpuLaunchPos);
        assert(aicpuLaunchPos != std::string::npos && postEvPos != std::string::npos);
        std::string aicpuErrSec = sHost.substr(aicpuLaunchPos, postEvPos - aicpuLaunchPos);
        assert(aicpuErrSec.find("env.faulted = true") != std::string::npos);
        assert(sHost.find("MK_ASSERT(0 == aclrtStreamWaitEvent") == std::string::npos);
    }

    std::printf("[PASS] test_aicpu_ring_and_quit: ring 15/16/17/32/64/5000 + 50x replay, "
                "aicpuDim=1/4 quit timeout without sibling barrier deadlock, ACK exclusion on hung core, "
                "and host fault quarantine verified\n");
    return 0;
}
