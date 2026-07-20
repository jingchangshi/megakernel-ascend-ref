#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_scatter_update.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>

#define TEST_N     1
#define TEST_K     189
#define USE_FLOAT  1  // 1=使用 float, 0=使用 bfloat16

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    const int64_t M = 526592;
    const int64_t N = TEST_N;
    const int64_t K = TEST_K;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

#if USE_FLOAT
    std::cout << "=== ScatterUpdate FLOAT32 INPLACE (update-row split) M=" << M << " N=" << N << " K=" << K << " ===" << std::endl;
    using DataType = float;
    DType dtype = DType::F32;
#else
    std::cout << "=== ScatterUpdate BF16 INPLACE (update-row split) M=" << M << " N=" << N << " K=" << K << " ===" << std::endl;
    using DataType = bfloat16;
    DType dtype = DType::BF16;
#endif

    // ========== 1. 准备 Host 数据 ==========
    std::vector<DataType> hostX(M * N), hostUpdates(K * N);
    for (int64_t i = 0; i < M * N; i++) hostX[i] = static_cast<DataType>(dist(rng));
    for (int64_t i = 0; i < K * N; i++) hostUpdates[i] = static_cast<DataType>(dist(rng));

    std::vector<int32_t> hostIndices(K);
    for (int64_t i = 0; i < K; i++) hostIndices[i] = (i * 2777 + 12345) % M;

    // 保存 Golden 值（用 float 存储）
    std::vector<float> hostGolden(M * N);
    for (int64_t i = 0; i < M * N; i++) hostGolden[i] = static_cast<float>(hostX[i]);
    for (int64_t i = 0; i < K; i++) {
        for (int64_t j = 0; j < N; j++) {
            hostGolden[hostIndices[i] * N + j] = static_cast<float>(hostUpdates[i * N + j]);
        }
    }

    // ========== 2. 分配设备内存 ==========
    size_t dataSize = M * N * sizeof(DataType);
    size_t updatesSize = K * N * sizeof(DataType);
    size_t indicesSize = K * sizeof(int32_t);

    void *dataDevice = nullptr, *indicesDevice = nullptr, *updatesDevice = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&dataDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&indicesDevice, indicesSize, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&updatesDevice, updatesSize, ACL_MEM_MALLOC_HUGE_FIRST));

    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dataDevice, dataSize, hostX.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(indicesDevice, indicesSize, hostIndices.data(), indicesSize, ACL_MEMCPY_HOST_TO_DEVICE));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(updatesDevice, updatesSize, hostUpdates.data(), updatesSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 打印地址信息
    std::cout << "dataDevice: " << dataDevice << std::endl;
    std::cout << "indicesDevice: " << indicesDevice << std::endl;
    std::cout << "updatesDevice: " << updatesDevice << std::endl;
    std::cout << "dataSize: " << dataSize << " bytes" << std::endl;

    // ========== 3. 构建图 ==========
    GraphBuilder gb;
    
    GraphTensor data = gb.tensor("data", {M, N}, dtype)
        .pool(MemoryPool::External)
        .addr(dataDevice);
    
    GraphTensor dataOut = gb.tensor("data_out", {M, N}, dtype)
        .pool(MemoryPool::External)
        .addr(dataDevice);  // 共享内存（原地更新）
    
    GraphTensor indices = gb.tensor("indices", {K, 1}, DType::I32)
        .pool(MemoryPool::External)
        .addr(indicesDevice);
    
    GraphTensor updates = gb.tensor("updates", {K, N}, dtype)
        .pool(MemoryPool::External)
        .addr(updatesDevice);

    OpAttributes attrs;
    auto result = ops::scatter_update(attrs, data, indices, updates);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 打印计划信息
    std::cout << "Plan has " << plan.opHandles.size() << " ops" << std::endl;
    for (size_t i = 0; i < plan.opHandles.size(); ++i) {
        const auto &h = plan.opHandles[i];
        std::cout << "  op[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    // ========== 4. BufferManager 绑定 ==========
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    
    bufferManager.updateTensorAddress("data", dataDevice);
    bufferManager.updateTensorAddress("data_out", dataDevice);
    bufferManager.updateTensorAddress("indices", indicesDevice);
    bufferManager.updateTensorAddress("updates", updatesDevice);
    
    bufferManager.bindOpHandles();

    // ========== 5. 执行 ==========
    std::cout << "Calling aclrtLaunchMega with 24 cores..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    // ========== 6. 读取结果 ==========
    std::vector<DataType> hostResult(M * N);
    bufferManager.copyFromTensor(hostResult.data(), dataOut.id());

    // 也直接从 dataDevice 读取验证
    std::vector<DataType> hostResultDirect(M * N);
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(hostResultDirect.data(), dataSize, dataDevice, dataSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // ========== 7. 验证 ==========
    int err = 0;
    float maxErr = 0.0f;
    float tol = 1e-5f;  // float 精度更高

    for (int64_t i = 0; i < M * N; i++) {
        float actual = static_cast<float>(hostResult[i]);
        float expected = hostGolden[i];
        float absErr = std::abs(actual - expected);
        maxErr = std::max(maxErr, absErr);
        
        if (absErr > tol) {
            if (err < 10) {
                std::cout << "[" << i/N << "," << i%N << "] exp=" << expected << " got=" << actual << " err=" << absErr << std::endl;
            }
            err++;
        }
    }

    std::cout << "Max error: " << maxErr << std::endl;
    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;

    // 打印一些样本值
    std::cout << "Sample output (first 20): ";
    for (int i = 0; i < 20 && i < static_cast<int>(hostResult.size()); i++) {
        std::cout << static_cast<float>(hostResult[i]) << " ";
    }
    std::cout << std::endl;

    // 验证 dataOut 和 dataDevice 是否一致
    bool same = true;
    for (int64_t i = 0; i < M * N; i++) {
        if (static_cast<float>(hostResult[i]) != static_cast<float>(hostResultDirect[i])) {
            same = false;
            break;
        }
    }
    std::cout << "dataOut and dataDevice are " << (same ? "identical" : "different") << std::endl;

    // ========== 8. 清理 ==========
    aclrtFree(dataDevice);
    aclrtFree(indicesDevice);
    aclrtFree(updatesDevice);
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}