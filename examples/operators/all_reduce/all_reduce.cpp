#include "blade.h"
#include "megakernel.h"
#include "register_all_reduce.h"

#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "bfloat16.h"
#include "host/data_plane/shmem_host_cc.h"
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

using bfloat16 = op::bfloat16;

static constexpr size_t BLOCK_SIZE = 100 * 1024 * 1024;
static constexpr uint32_t DEFAULT_MEASURE_ITERS = 20;
static constexpr uint32_t DEFAULT_WARMUP_ITERS = 5;
static constexpr uint32_t MAX_RANK_SIZE = 32;
static void *g_shmemPtr = nullptr;

static bool InitShmem(uint32_t rank, uint32_t rankSize)
{
    shmem_init_attr_t attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = rank;
    attrs.n_pes = rankSize;
    strncpy(attrs.ip_port, "tcp://127.0.0.1:8789", sizeof(attrs.ip_port) - 1);
    attrs.local_mem_size = 1024UL * 1024UL * 1024UL;
    int attrVersion = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attrVersion, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};

    if (aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs) != ACLSHMEM_SUCCESS) {
        return false;
    }

    size_t blockCount = attrs.local_mem_size / BLOCK_SIZE;
    g_shmemPtr = aclshmem_malloc(blockCount * BLOCK_SIZE);
    return g_shmemPtr != nullptr;
}

static float InputValue(uint32_t rank, uint32_t token)
{
    return static_cast<float>(rank + token + 1);
}

// The kernel starts sumBuffer with its local BF16 stage and executes one BF16
// Add per peer.  Mirror that association and per-Add narrowing here: a FP32
// mathematical sum is not a valid golden once the values exceed BF16's unit
// spacing.
static float ExpectedBf16Reduction(
    uint32_t token,
    uint32_t rank,
    uint32_t rankSize)
{
    bfloat16 sum(InputValue(rank, token));
    for (uint32_t peer = 0; peer < rankSize; ++peer) {
        if (peer == rank) {
            continue;
        }
        bfloat16 peerValue(InputValue(peer, token));
        sum = bfloat16(static_cast<float>(sum) + static_cast<float>(peerValue));
    }
    return static_cast<float>(sum);
}

static int Verify(
    const std::vector<bfloat16> &output,
    uint32_t tokenCount,
    uint32_t rowSize,
    uint32_t rank,
    uint32_t rankSize)
{
    int errors = 0;
    for (uint32_t token = 0; token < tokenCount; ++token) {
        const float expected = ExpectedBf16Reduction(token, rank, rankSize);
        for (uint32_t col = 0; col < rowSize; ++col) {
            size_t index = static_cast<size_t>(token) * rowSize + col;
            float actual = static_cast<float>(output[index]);
            if (std::abs(actual - expected) > 1e-2f) {
                if (errors < 5) {
                    std::cerr << "[all_reduce][rank=" << rank
                              << "] mismatch index=" << index
                              << " token=" << token
                              << " col=" << col
                              << " actual=" << actual
                              << " expected_bf16=" << expected
                              << std::endl;
                }
                ++errors;
            }
        }
    }
    if (errors != 0) {
        std::cerr << "[all_reduce][rank=" << rank
                  << "] verification failed: errors=" << errors
                  << "/" << output.size() << std::endl;
    }
    return errors;
}

int main(int argc, char *argv[])
{
    uint32_t deviceId = (argc > 1) ? static_cast<uint32_t>(std::stoi(argv[1])) : 0;
    uint32_t rank = (argc > 2) ? static_cast<uint32_t>(std::stoi(argv[2])) : 0;
    uint32_t rankSize = (argc > 3) ? static_cast<uint32_t>(std::stoi(argv[3])) : 2;
    uint32_t measureIters =
        (argc > 4) ? static_cast<uint32_t>(std::stoul(argv[4])) : DEFAULT_MEASURE_ITERS;
    uint32_t warmupIters =
        (argc > 5) ? static_cast<uint32_t>(std::stoul(argv[5])) : DEFAULT_WARMUP_ITERS;
    if (rankSize == 0 || rankSize > MAX_RANK_SIZE || measureIters == 0 ||
        warmupIters > std::numeric_limits<uint32_t>::max() - measureIters) {
        std::cerr << "invalid rankSize/measureIters/warmupIters" << std::endl;
        return 1;
    }
    const uint32_t totalIters = warmupIters + measureIters;
    uint32_t tokenCount = 8;
    uint32_t rowSize = 6144;
    size_t elemCount = static_cast<size_t>(tokenCount) * rowSize;

    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    if (!InitShmem(rank, rankSize)) {
        std::cerr << "rank " << rank << ": shmem init failed" << std::endl;
        return 1;
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    mk::GraphBuilder graphBuilder;
    auto x = graphBuilder.tensor("x", {tokenCount, rowSize}, mk::DType::BF16)
                 .pool(mk::MemoryPool::Persistent);

    mk::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    auto result = mk::ops::all_reduce(attrs, x);

    auto graph = graphBuilder.buildOpGraph();
    mk::LaunchPlanner compiler;
    mk::CompileOptions options;
    const char *megaKernelHome = std::getenv("MEGA_KERNEL_HOME");
    options.mega_kernel_home = megaKernelHome ? megaKernelHome : "";
    auto plan = compiler.buildLaunchPlan(graph, options);

    mk::BufferManager<> bufferManager(plan);
    bufferManager.setShmemMemory(g_shmemPtr, 10 * BLOCK_SIZE);
    bufferManager.allocate();
    bufferManager.bindOpHandles();

    std::vector<bfloat16> hostX(elemCount);
    std::vector<bfloat16> output(elemCount);

    for (uint32_t token = 0; token < tokenCount; ++token) {
        const float value = InputValue(rank, token);
        for (uint32_t col = 0; col < rowSize; ++col) {
            hostX[static_cast<size_t>(token) * rowSize + col] = bfloat16(value);
        }
    }
    bufferManager.copyToTensor("x", hostX.data());

    // sync_shmem is ios[3]: stage_shmem=ios[2], sync_shmem=ios[3].
    // One launch performs exactly one AllReduce; the host loops for benchmarking
    // and clears the ready-flag region before each launch.
    const size_t syncBytes = static_cast<size_t>(rankSize) *
        ALL_REDUCE_SYNC_FLAG_STRIDE * sizeof(int32_t);
    void *syncShmem = plan.opHandles[0].io[3];

    const char *megaHome = std::getenv("MEGA_KERNEL_HOME");
    std::string callbackPath = megaHome
        ? std::string(megaHome) + "/libdefault_callback.so"
        : "./callbacks/libdefault_callback.so";

    std::vector<double> iterUs;
    iterUs.reserve(measureIters);

    for (uint32_t iter = 0; iter < totalIters; ++iter) {
        // Barrier (A): every rank finished the previous launch, so it is safe to
        // zero the local ready-flag region without corrupting a remote peer that
        // is still reading it.
        aclshmem_barrier_all();

        aclError resetRet = aclrtMemsetAsync(syncShmem, syncBytes, 0, syncBytes, stream);
        if (resetRet != ACL_ERROR_NONE) {
            std::cerr << "rank " << rank << ": sync reset failed, ret=" << resetRet << std::endl;
            return 1;
        }
        aclError preLaunchSyncRet = aclrtSynchronizeStream(stream);
        if (preLaunchSyncRet != ACL_ERROR_NONE) {
            std::cerr << "rank " << rank << ": pre-launch sync failed, ret="
                      << preLaunchSyncRet << std::endl;
            return 1;
        }

        // Barrier (B): every rank's sync region is zeroed, so no launch reads
        // stale ready flags from a peer that has not memset yet.
        aclshmem_barrier_all();

        const auto start = std::chrono::steady_clock::now();
        int ret = aclrtLaunchMega(
            plan.opHandles.data(),
            plan.opHandles.size(),
            24,
            1,
            stream,
            callbackPath.c_str(),
            plan.serializedCbCtx.data(),
            plan.serializedCbCtx.size(),
            0);
        if (ret != 0) {
            std::cerr << "rank " << rank << ": launch failed, ret=" << ret << std::endl;
            return 1;
        }
        aclError syncRet = aclrtSynchronizeStream(stream);
        const auto end = std::chrono::steady_clock::now();
        if (syncRet != ACL_ERROR_NONE) {
            std::cerr << "rank " << rank << ": stream sync failed, ret=" << syncRet << std::endl;
            return 1;
        }

        if (iter >= warmupIters) {
            iterUs.push_back(
                std::chrono::duration<double, std::micro>(end - start).count());
        }
    }

    bufferManager.copyFromTensor(output.data(), result.id());
    const int errors = Verify(output, tokenCount, rowSize, rank, rankSize);
    if (errors != 0) {
        std::cerr << "rank " << rank << ": FAILED, errors=" << errors << std::endl;
        return 1;
    }

    const auto [minIt, maxIt] = std::minmax_element(iterUs.begin(), iterUs.end());
    double sum = 0.0;
    for (double v : iterUs) {
        sum += v;
    }
    const double avgUs = sum / static_cast<double>(iterUs.size());

    std::cout << std::fixed << std::setprecision(2)
              << "ALLREDUCE_HOST rank=" << rank
              << " warmup=" << warmupIters
              << " iters=" << measureIters
              << " bytes=" << elemCount * sizeof(bfloat16)
              << " avg_us=" << avgUs
              << " min_us=" << *minIt
              << " max_us=" << *maxIt
              << " PASSED"
              << std::endl;

    aclrtDestroyStream(stream);
    shmem_finalize();
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
