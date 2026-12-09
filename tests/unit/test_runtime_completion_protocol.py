"""CPU regression of production completion accounting and serialized launch ABI.

Run: python3 tests/unit/test_runtime_completion_protocol.py
The harness compiles checkComplete verbatim, stubbing device/callback state only.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'blade/runtime/core/aicpu_manager.cpp'

PREFIX = r'''
#include "utils.h"
#include "launch_plan/cb_ctx.h"
#include "aicpu_scheduler_core.h"
#include <cassert>
#include <tuple>
#include <iostream>
#undef mk_err
#define mk_err(...) (++errors)
static int errors = 0;
using TileCallback = void*;
constexpr unsigned SOC_AIC_SC_REG_COND_SPR_0_REG = 0x4C8;
struct HostRingEntry {
    TaskUnionSlot slot;
    uint16_t mixSlot{mk::sched::kInvalidMixSlot};
    uint8_t mixRole{mk::sched::kInvalidMixRole};
    uint8_t reserved{0};
};
struct Core {
    uint64_t ringConsumedIdx = 0, preNotifyPending = 0;
    uint32_t lastDMB = 0;
    int threadID = 0;
    HostRingEntry* hostRing = nullptr;
    void* regBase = nullptr;
};
struct { std::vector<Core> coreInfo; } g_lctx;
static int callbacks = 0;
void processTaskBatch(TileCallback, void*, std::tuple<int, int, std::vector<int>>&,
                      int, const TaskEleSlot&) { ++callbacks; }
'''

SUFFIX = r'''
int main() {
    static_assert(sizeof(mk::HostCounterSyncInfo) == sizeof(CounterSyncInfo));
#define CHECK_FIELD(f) static_assert(offsetof(mk::HostCounterSyncInfo, f) == offsetof(CounterSyncInfo, f))
    CHECK_FIELD(myCount); CHECK_FIELD(myCounter); CHECK_FIELD(depCount);
    CHECK_FIELD(skipPreDispatch); CHECK_FIELD(inlineSync);
    CHECK_FIELD(nextTileSkipPreDispatch); CHECK_FIELD(depListOffset);
    // Serialize builder metadata, then consume it through the runtime layout.
    for (unsigned abi : {0u, 1u}) for (unsigned next : {0u, 1u}) {
        mk::HostCounterSyncInfo host{};
        host.myCount = 3; host.depCount = 7; host.skipPreDispatch = 1;
        host.inlineSync = abi; host.nextTileSkipPreDispatch = next;
        CounterSyncInfo info{};
        std::memcpy(&info, &host, sizeof(info));
        auto meta = packSyncMeta(3, 7, 1, next, abi);
        for (auto unified : {meta, SYNC_META_SENTINEL}) {
            const auto packed = packLaunchMeta(static_cast<MK_KernelType>(0), &info, unified, 0);
            const auto actual = static_cast<uint32_t>(packed >> 32);
#ifdef ENABLE_PRE_DISPATCH
            assert(actual == meta);
#else
            assert(actual == (abi << TASK_SYNC_INLINE_SYNC_SHIFT));
#endif
        }
        auto packed = packLaunchMeta(static_cast<MK_KernelType>(0), nullptr, meta, 0);
        assert(((packed >> (32 + TASK_SYNC_INLINE_SYNC_SHIFT)) & 1) == abi);
    }
    g_lctx.coreInfo.resize(1);
    HostRingEntry ring[TASK_RING_SIZE]{};
    for (auto& entry : ring) entry.slot.eleSlot.opType = 0; // non-MIX
    auto& ci = g_lctx.coreInfo[0];
    ci.hostRing = ring;
    uint64_t registers[256]{};
    ci.regBase = registers;
    uint16_t running[1]{};
    uint32_t finished[1]{};
    int32_t cond = 0;
    uint32_t produced = 0;
    std::tuple<int, int, std::vector<int>> last;
    mk::sched::CoreGroupScheduler sched;
    sched.init(0, 1, 1, 2);
    mk::sched::MixTracker tracker;
    tracker.reset(16);
    auto advance = [&](unsigned amount) {
        produced += amount;
#ifdef ENABLE_PLATFORM_A5
        cond = produced;
#else
        registers[SOC_AIC_SC_REG_COND_SPR_0_REG / sizeof(uint64_t)] = produced;
        cond = 0; // A3 must ignore stale HBM slots.
#endif
        return checkComplete(0, running, finished, &cond, nullptr, nullptr, last, 3, &sched, &tracker);
    };
    for (int replay = 0; replay < 1000; ++replay) {
        // Exercise single tiles and batched observations across many 256-count boundaries.
        for (unsigned batch : {1u, 7u, 16u}) {
            running[0] = batch;
            ci.lastDMB += batch;
            const auto before = callbacks;
#ifdef ENABLE_PRE_DISPATCH
            // Observe first pre-notify alone, then drain mixed notifications.
            auto pre = advance(1);
            assert(pre.callbackTriggered == 1 && pre.realCompleted == 0);
            assert(running[0] == batch && ci.preNotifyPending == 1);
            auto done = advance(2 * batch - 1);
            assert(done.callbackTriggered == batch - 1);
#else
            auto done = advance(batch);
            assert(done.callbackTriggered == batch);
#endif
            assert(done.realCompleted == batch && done.becameIdle);
            assert(running[0] == 0 && ci.preNotifyPending == 0);
            assert(callbacks == before + static_cast<int>(batch));
            assert(ci.ringConsumedIdx == ci.lastDMB);
            auto idle = advance(0);
            assert(!idle.callbackTriggered && !idle.realCompleted);
        }
    }
    // MIX callbacks are released only after Cube and both Vector lanes notify;
    // physical MIX reservation is held across pre-notify until final completion.
    assert(sched.tryAcquireMixGroup(false) == 0);
    const auto beforeMix = callbacks;
    const uint16_t mixSlot = tracker.allocate(0, 0, 1, 0, 2);
    for (unsigned lane = 0; lane < 3; ++lane) {
        const size_t slotIdx = (ci.lastDMB) & (TASK_RING_SIZE - 1);
        ring[slotIdx].slot.eleSlot.opType = OP_TYPE_MIX;
        ring[slotIdx].slot.eleSlot.opId = 0;
        ring[slotIdx].slot.eleSlot.tileId = 0;
        ring[slotIdx].mixSlot = mixSlot;
        ring[slotIdx].mixRole = static_cast<uint8_t>(lane);
        running[0] = 1;
        ++ci.lastDMB;
#ifdef ENABLE_PRE_DISPATCH
        auto pre = advance(1);
        assert(pre.realCompleted == 0);
        assert(sched.groups()[0].mixReserved); // STILL RESERVED across pre-notify!
        auto done = advance(1);
        assert(done.realCompleted == 1 && done.becameIdle);
#else
        auto done = advance(1);
        assert(done.realCompleted == 1 && done.becameIdle);
#endif
        assert(callbacks == beforeMix + (lane == 2));
        assert(sched.groups()[0].mixReserved == (lane < 2));
    }
    assert(tracker.activeCount() == 0);
    assert(errors == 0);
    std::cout << "PASS: layout, ABI flags, 24000 tiles, platform transports and split notifications\n";
}
'''


class CompletionProtocolTest(unittest.TestCase):
    def test_atomic_helper_reuses_fusion_scoreboard(self):
        source = (ROOT / 'blade/runtime/include/mk_sync.h').read_text()
        start = source.index('#ifdef ENABLE_PLATFORM_A5\n#define MK_ATOMIC_ADD_S32')
        macro = source[start:source.index('\ninline __aicore__ void mkSyncWait', start)]
        harness = r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#define __gm__
constexpr int SINGLE_CACHE_LINE = 0, CACHELINE_OUT = 0;
void set_atomic_none() {}
void set_atomic_add() {}
void set_atomic_s32() {}
void dcci(void*, int, int) {}
template <class T> void st_atomic(int32_t value, T* dst) {
    int32_t current;
    std::memcpy(&current, dst, sizeof(current));
    current += static_cast<T>(value);
    std::memcpy(dst, &current, sizeof(current));
}
template <class T> T atomicAdd(T* dst, T value) {
    static_assert(std::is_same_v<T, int32_t>);
    const T previous = *dst;
    *dst += value;
    return previous;
}
'''
        harness += macro + r'''
int main() {
    int32_t scoreboard[] = {77, 0, 99};
    for (int epoch = 0; epoch < 1000; ++epoch) {
        for (int32_t target : {1, 2, 257}) {
            for (int producer = 0; producer < target; ++producer)
                MK_ATOMIC_ADD_S32(scoreboard + 1, 1);
            assert(scoreboard[1] == target);
            MK_ATOMIC_ADD_S32(scoreboard + 1, -target);
            assert(scoreboard[1] == 0);
            assert(scoreboard[0] == 77 && scoreboard[2] == 99);
        }
    }
}
'''
        with tempfile.TemporaryDirectory(prefix='mk_scoreboard_') as tmp:
            src, exe = Path(tmp) / 'scoreboard.cpp', Path(tmp) / 'scoreboard'
            src.write_text(harness)
            for platform in ('A3', 'A5'):
                subprocess.run(['g++', '-std=c++17', '-O2',
                                f'-DENABLE_PLATFORM_{platform}',
                                str(src), '-o', str(exe)], check=True)
                subprocess.run([str(exe)], check=True)

    def test_downstream_notification_keeps_signed_atomic_value(self):
        source = (ROOT / 'blade/runtime/core/aicore_task.h').read_text()
        start = source.index('inline[aicore] void notifyDownstream(')
        body = source[start:source.index('\n}\n', start) + 3]
        body = body.replace('inline[aicore]', 'inline')
        harness = r'''
#include "utils.h"
#include <cassert>
#include <cstring>
#include <type_traits>
constexpr int SINGLE_CACHE_LINE = 0, CACHELINE_OUT = 0;
void set_atomic_none() {}
void set_atomic_add() {}
void set_atomic_s32() {}
void dcci(void*, int, int) {}
// C220's raw-address transport retains the signed value; its configured
// s32 mode defines the counter width. A5 uses typed atomicAdd instead.
template <class T> void st_atomic(int64_t value, T* dst) {
    static_assert(std::is_same_v<T, uint8_t>);
    int32_t current;
    std::memcpy(&current, dst, sizeof(current));
    current += static_cast<int32_t>(value);
    std::memcpy(dst, &current, sizeof(current));
}
template <class T> T atomicAdd(T* dst, T value) {
    static_assert(std::is_same_v<T, int32_t>);
    T previous = *dst;
    *dst += value;
    return previous;
}
'''
        harness += body + r'''
int main() {
    struct Storage { int32_t counts[4]; uint32_t deps[3]; } storage{
        {1, 3, 257, 77}, {0, 4, 8}};
    CounterSyncInfo info{};
    info.depListOffset = offsetof(Storage, deps);
    auto* base = reinterpret_cast<uint8_t*>(&storage);
    notifyDownstream(&info, 3, base);
    assert(storage.counts[0] == 0);
    assert(storage.counts[1] == 2 && storage.counts[2] == 256);
    info.depListOffset += sizeof(uint32_t);
    notifyDownstream(&info, 1, base);
    notifyDownstream(&info, 1, base);
    assert(storage.counts[1] == 0);
    assert(storage.counts[2] == 256 && storage.counts[3] == 77);
}
'''
        with tempfile.TemporaryDirectory(prefix='mk_atomic_') as tmp:
            src, exe = Path(tmp) / 'notify.cpp', Path(tmp) / 'notify'
            src.write_text(harness)
            for platform in ('A3', 'A5'):
                subprocess.run(['g++', '-std=c++17', '-O2',
                                '-I' + str(ROOT / 'blade/runtime/include'),
                                '-I' + str(ROOT / 'blade/builder/include'),
                                f'-DENABLE_PLATFORM_{platform}',
                                str(src), '-o', str(exe)], check=True)
                subprocess.run([str(exe)], check=True)

    def test_platform_and_predispatch_matrix(self):
        source = SOURCE.read_text()
        body = source[source.index('struct CheckCompleteResult {'):
                      source.index('static uint64_t checkCompleteBatch(')]
        with tempfile.TemporaryDirectory(prefix='mk_completion_') as tmp:
            src = Path(tmp) / 'completion.cpp'
            src.write_text(PREFIX + body + SUFFIX)
            for platform in ('A3', 'A5'):
                for predispatch in (False, True):
                    with self.subTest(platform=platform, predispatch=predispatch):
                        exe = Path(tmp) / f'{platform}_{predispatch}'
                        cmd = ['g++', '-std=c++17', '-O2',
                               '-I' + str(ROOT / 'blade/runtime/include'),
                               '-I' + str(ROOT / 'blade/builder/include'),
                               f'-DENABLE_PLATFORM_{platform}']
                        if predispatch:
                            cmd.append('-DENABLE_PRE_DISPATCH')
                        subprocess.run(cmd + [str(src), '-o', str(exe)], check=True)
                        subprocess.run([str(exe)], check=True)



    def test_partial_launch_quarantine(self):
        source = (ROOT / 'blade/runtime/core/megakernel.cpp').read_text()
        setup_start = source.index('int setup_cb_data(DevEnv &env')
        setup_end = source.index('int mega_init_ctx(', setup_start)
        launch_start = source.index('int launch_kernels_and_finish(DevEnv &env')
        launch_end = source.index('\nnamespace {\n', launch_start)
        export_start = source.index('int exportDynamicLaunchProfile(DevEnv &env')
        export_end = source.index('\nint getDynamicDevice(', export_start)
        extracted = (
            source[setup_start:setup_end] + "\n" +
            source[launch_start:launch_end] + "\n" +
            source[export_start:export_end]
        )
        harness = r"""
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstring>
#define mk_err(...) ((void)0)
#define mk_info(...) ((void)0)
#define MK_ASSERT(x) assert(x)
#define ACL_MEM_MALLOC_HUGE_FIRST 0
#define ACL_MEMCPY_HOST_TO_DEVICE 0
#define ACL_ERROR_INVALID_PARAM 100000
#define MEGA_PROFILE_AICPU (1u << 1)
#define MEGA_PROFILE_HOST_EXPORT (1u << 2)
#define MEGA_PROFILE_AICORE (1u << 0)
#define MAX_CPU_DIM 4u
#define HOST_PROF_BEGIN_L(...)
#define HOST_PROF_END_L(...)
using aclrtStream = void*;
using aclrtEvent = void*;
struct OpHandle {};
struct DevEnv {
    uint32_t devId{0};
    uint32_t cbDataCapacity{64};
    bool cbDataCopied{false};
    bool faulted{false};
    void* cbData{nullptr};
    uint64_t cbDependScoreBoardOffset{0};
    uint64_t cbDependScoreBoardSize{0};
    aclrtStream aicStream{nullptr};
    aclrtEvent ev{nullptr};
    aclrtEvent doneEv{nullptr};
    uint32_t profileFlags{0};
    void* aicProfSts{nullptr};
    void* aicpuProfileEvents{nullptr};
    void* aicpuProfileCounts{nullptr};
    long aicDim{1};
    long aivDim{2};
};
static DevEnv g_devEnv[4];
static int g_aicore_rc = 0;
static int g_aicpu_rc = 0;
static int g_sync_rc = 0;
static int g_aicore_calls = 0;
static int g_free_calls = 0;
static int aclrtFree(void*) { ++g_free_calls; return 0; }
static int aclrtMalloc(void** p, size_t, int) { static char buf[256]; *p = buf; return 0; }
static int aclrtMemcpyAsync(void*, size_t, const void*, size_t, int, aclrtStream) { return 0; }
static int aclrtSynchronizeStream(aclrtStream) { return g_sync_rc; }
static int aclrtRecordEvent(aclrtEvent, aclrtStream) { return 0; }
static int aclrtStreamWaitEvent(aclrtStream, aclrtEvent) { return 0; }
static int mega_launch_aicore(const DevEnv&, uint32_t) { ++g_aicore_calls; return g_aicore_rc; }
static int mega_launch_aicpu(DevEnv&, uint32_t, aclrtStream, void*, uint32_t, uint64_t) { return g_aicpu_rc; }
static int dumpProfile(void*, uint32_t, uint32_t, const OpHandle*, size_t, uint64_t, uint32_t, const char*, void*, void*, uint32_t) { return 0; }
""" + extracted + r"""
int main() {
    DevEnv env{};
    char sentinel[64]{};
    env.cbData = sentinel;
    // Invalid profiled aicpuBlockDim must fail BEFORE launching AICore and leave device unfaulted.
    env.profileFlags = MEGA_PROFILE_AICPU;
    int bad_dim_rc = launch_kernels_and_finish(env, 0, 28, 7, nullptr, nullptr, 0, 1ULL);
    assert(bad_dim_rc == ACL_ERROR_INVALID_PARAM);
    assert(g_aicore_calls == 0);
    assert(!env.faulted);

    // Failed profile export synchronization must quarantine the device.
    env.profileFlags = MEGA_PROFILE_HOST_EXPORT;
    g_sync_rc = -99;
    int exp_rc = exportDynamicLaunchProfile(env, 0, 28, 1, nullptr, 0, 1ULL);
    assert(exp_rc == -99);
    assert(env.faulted);

    env.faulted = false;
    env.profileFlags = 0;
    g_sync_rc = 0;
    g_aicore_rc = 0;
    g_aicpu_rc = -42;
    int rc = launch_kernels_and_finish(env, 0, 28, 1, nullptr, nullptr, 0, 1ULL);
    assert(rc == -42);
    assert(env.faulted);
    uint64_t dummyCb[4] = {0, 1, 0, 0};
    int reuse_rc = setup_cb_data(env, dummyCb, 128);
    assert(reuse_rc == -EIO);
    assert(env.cbData == sentinel);
    assert(g_free_calls == 0);
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix='mk_partial_launch_') as tmp:
            src, exe = Path(tmp) / 'partial_launch.cpp', Path(tmp) / 'partial_launch'
            src.write_text(harness)
            subprocess.run(['g++', '-std=c++17', '-O2', str(src), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

if __name__ == '__main__':
    unittest.main()
