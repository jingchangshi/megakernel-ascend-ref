#include "blade.h"
#include "megakernel.h"

#include "register_all_reduce.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>

#include "bfloat16.h"

// ── 简易 shmem init（不依赖 Qwen3 通信模块） ──
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

using bfloat16 = op::bfloat16;

static constexpr size_t BLOCK_MB_SIZE = 100 * 1024 * 1024;
static constexpr size_t ALLREDUCE_MB_SIZE = 1024 * 1024;
static void *g_shmemPtr = nullptr;

static bool simple_shmem_init(uint32_t rank, uint32_t nRanks, const std::string &ipport) {
    shmem_init_attr_t attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.my_pe = rank;
    attrs.n_pes = nRanks;
    int ip_len = std::min(ipport.size(), sizeof(attrs.ip_port) - 1);
    strncpy(attrs.ip_port, ipport.c_str(), ip_len);
    attrs.ip_port[ip_len] = '\0';
    attrs.local_mem_size = 1024UL * 1024UL * 1024UL; // 1 GB
    int attr_version = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attrs.option_attr = {attr_version, ACLSHMEM_DATA_OP_MTE, 10000, 10000, 10000};

    auto ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs);
    if (ret != ACLSHMEM_SUCCESS) {
        std::cerr << "  [rank" << rank << "] aclshmemx_init_attr failed: " << ret << std::endl;
        return false;
    }
    size_t localMemBlocks = attrs.local_mem_size / BLOCK_MB_SIZE;
    g_shmemPtr = aclshmem_malloc(localMemBlocks * BLOCK_MB_SIZE);
    std::cout << "  [rank" << rank << "] shmem init OK, ptr=" << g_shmemPtr << std::endl;
    return true;
}

static void simple_shmem_fini() {
    shmem_finalize();
}

// ── 验证函数 ──
static constexpr float RTOL = 1e-2f;
static constexpr float ATOL = 1e-3f;

static int verify_result(const std::vector<bfloat16> &got, const std::vector<bfloat16> &expected, const char *tag) {
    size_t n = got.size();
    int err_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        float a = static_cast<float>(got[i]);
        float e = static_cast<float>(expected[i]);
        float abs_err = std::abs(a - e);
        float rel_err = (e != 0) ? abs_err / std::abs(e) : abs_err;
        if (abs_err > ATOL && rel_err > RTOL) {
            if (err_cnt < 5) {
                std::cout << "  [" << tag << "][" << i << "] got=" << a << " expected=" << e
                          << " abs_err=" << abs_err << std::endl;
            }
            err_cnt++;
        }
    }
    std::cout << "  [" << tag << "] errors=" << err_cnt << "/" << n << std::endl;
    return err_cnt;
}

// ── 单进程 all_reduce 测试 ──
// 由脚本启动多个进程，每个进程对应一个 rank
// 参数: all_reduce_exe <deviceId> <rank> <rankSize>
int main(int argc, char* argv[]) {
    int deviceId = (argc > 1) ? std::stoi(argv[1]) : 10;
    int rank = (argc > 2) ? std::stoi(argv[2]) : 0;
    int rankSize = (argc > 3) ? std::stoi(argv[3]) : 2;

    std::cout << "\n=== all_reduce shmem: rank=" << rank
              << " rankSize=" << rankSize << " deviceId=" << deviceId << " ===" << std::endl;

    aclInit(nullptr);
    aclrtSetDevice(deviceId);

    if (!simple_shmem_init(rank, rankSize, "tcp://127.0.0.1:8789")) {
        return 1;
    }

    using namespace mk;
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ── build graph ──
    GraphBuilder gb;
    int64_t m = 12;
    int64_t n = 2048;
    size_t elem_count = static_cast<size_t>(m * n);
    if (elem_count % rankSize != 0) {
        std::cout << "  [WARN] " << elem_count << " % " << rankSize << " != 0, result may be incorrect" << std::endl;
    }

    // inData 必须在 shmem 上（kernel 中同时用作 shmem 通信基址）
    size_t dataBytes = elem_count * sizeof(uint16_t);
    // y 放在 interData 区域之后
    size_t outDataOffset = dataBytes + rankSize * (dataBytes / rankSize);

    GraphTensor x = gb.tensor("x", {m, n}, DType::BF16).pool(MemoryPool::External)
                        .addr(g_shmemPtr);

    mk::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    attrs.items["use_shmem"] = static_cast<int64_t>(1);

    auto result = ops::all_reduce(attrs, x);
    int y_id = result.id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::cout << "  [rank" << rank << "] plan has " << plan.opHandles.size() << " opHandle(s)" << std::endl;
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "  [rank" << rank << "]   handle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    // ── 准备数据 ──
    // rank0: all 1.0, 其余 rank: all 3.0
    // AllReduce 后: sum = 1.0 + 3.0*(rankSize-1)
    std::vector<bfloat16> hostX(elem_count);
    float val = (rank == 0) ? 1.0f : 3.0f;
    for (size_t i = 0; i < elem_count; i++) {
        hostX[i] = bfloat16(val);
    }

    // ── bufferMgr ──
    size_t localMemBlocks = 1024UL * 1024UL * 1024UL / BLOCK_MB_SIZE; // 1GB / 100MB
    BufferManager<> bufferManager(plan);
    if (g_shmemPtr) {
        bufferManager.setShmemMemory(g_shmemPtr, static_cast<int>(localMemBlocks * BLOCK_MB_SIZE));
    }
    bufferManager.allocate();
    // 设置 y (output) 的 External 地址到 shmem 上的空闲区域
    {
        void *yAddr = static_cast<uint8_t *>(g_shmemPtr) + outDataOffset;
        bufferManager.updateTensorAddress(y_id, yAddr);
    }
    bufferManager.bindOpHandles();

    // ── H2D + 清零 flag 区域 ──
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync(g_shmemPtr, elem_count * sizeof(uint16_t),
                            hostX.data(), elem_count * sizeof(uint16_t),
                            ACL_MEMCPY_HOST_TO_DEVICE, stm));
    // 清零 flag 区域 (99MB~100MB)
    {
        const size_t flagOffset = 99 * ALLREDUCE_MB_SIZE;
        const size_t flagSize = 1 * ALLREDUCE_MB_SIZE;
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemsetAsync(
            static_cast<uint8_t *>(g_shmemPtr) + flagOffset, flagSize, 0, flagSize, stm));
    }
    aclrtSynchronizeStream(stm);

    // ── launch ──
    const char* megaHome = std::getenv("MEGA_KERNEL_HOME");
    std::string cbPath = megaHome ? (std::string(megaHome) + "/libdefault_callback.so") : "./callbacks/libdefault_callback.so";
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm, cbPath.c_str(),
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    std::cout << "  [rank" << rank << "] aclrtLaunchMega returned " << mega_ret << std::endl;
    if (mega_ret != 0) return 1;

    aclrtSynchronizeStream(stm);

    // ── 读取结果 ──
    std::vector<bfloat16> hostY(elem_count);
    bufferManager.copyFromTensor(hostY.data(), y_id);

    std::cout << "  [rank" << rank << "] First 10 output:" << std::endl;
    for (int i = 0; i < 10; i++) {
        std::cout << "    [" << i << "] = " << static_cast<float>(hostY[i]) << std::endl;
    }

    // ── 验证: all reduce → sum = 1.0 + 3.0*(rankSize-1) ──
    // rank0=1.0, 其余 rank=3.0, sum 随 rankSize 变化 (2卡=4, 4卡=10)
    float expected_sum = 1.0f + 3.0f * (rankSize - 1);
    std::vector<bfloat16> expected(elem_count);
    for (size_t i = 0; i < elem_count; i++) {
        expected[i] = bfloat16(1.0f + 3.0f * (rankSize - 1));
    }
    int err = verify_result(hostY, expected, "shmem_allreduce");
    std::cout << "  [rank" << rank << "] " << (err == 0 ? "PASSED" : "FAILED") << std::endl;

    // ── 清理 ──
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    simple_shmem_fini();
    aclFinalize();

    return (err != 0) ? 1 : 0;
}
