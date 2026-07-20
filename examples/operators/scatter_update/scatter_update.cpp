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

// ============ 测试配置 ============
#define TEST_DTYPE 1  // 0=FLOAT32, 1=BF16, 2=FP8
#define TEST_N     128
#define TEST_K     256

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

    const char* dtypeName = (TEST_DTYPE == 0) ? "FLOAT32" : (TEST_DTYPE == 1) ? "BF16" : "FP8";
    std::cout << "=== ScatterUpdate " << dtypeName << " M=" << M << " N=" << N << " K=" << K << " ===" << std::endl;

    GraphBuilder gb;
    DType dtype = (TEST_DTYPE == 0) ? DType::F32 : DType::BF16;
    GraphTensor data    = gb.tensor("data", {M, N}, dtype).pool(MemoryPool::Recyclable);
    GraphTensor indices = gb.tensor("indices", {K, 1}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor updates = gb.tensor("updates", {K, N}, dtype).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    if (TEST_DTYPE == 2) attrs.items["fp8"] = static_cast<int64_t>(1);

    auto result = ops::scatter_update(attrs, data, indices, updates);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<int32_t> hostIndices(K);
    for (int64_t i = 0; i < K; i++) hostIndices[i] = (i * 2777 + 12345) % M;

#if TEST_DTYPE == 2
    // FP8：用 uint16_t 存储（2字节占位，匹配 BF16），低8位有效
    std::vector<uint16_t> hostData(M * N), hostUpdates(K * N), hostY(M * N);
    for (int64_t i = 0; i < M * N; i++) hostData[i] = (uint8_t)(std::abs(dist(rng)) * 10);
    for (int64_t i = 0; i < K * N; i++) hostUpdates[i] = (uint8_t)(std::abs(dist(rng)) * 10);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("data", hostData.data());
    bufferManager.copyToTensor("indices", hostIndices.data());
    bufferManager.copyToTensor("updates", hostUpdates.data());
    bufferManager.bindOpHandles();
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);
    bufferManager.copyFromTensor(hostY.data(), result.id());

    std::vector<uint8_t> hostGolden(M * N);
    for (int64_t i = 0; i < M * N; i++) hostGolden[i] = (uint8_t)hostData[i];
    for (int64_t i = 0; i < K; i++) {
        for (int64_t j = 0; j < N; j++) {
            hostGolden[hostIndices[i] * N + j] = (uint8_t)hostUpdates[i * N + j];
        }
    }

    int err = 0;
    for (int64_t i = 0; i < M * N; i++) {
        if ((uint8_t)hostY[i] != hostGolden[i]) {
            if (err < 5) std::cout << "[" << i/N << "," << i%N << "] exp=" << (int)hostGolden[i] << " got=" << (int)(uint8_t)hostY[i] << std::endl;
            err++;
        }
    }
    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;

#elif TEST_DTYPE == 1
    // BF16
    std::vector<bfloat16> hostData(M * N), hostUpdates(K * N), hostY(M * N);
    for (int64_t i = 0; i < M * N; i++) hostData[i] = bfloat16(dist(rng));
    for (int64_t i = 0; i < K * N; i++) hostUpdates[i] = bfloat16(dist(rng));

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("data", hostData.data());
    bufferManager.copyToTensor("indices", hostIndices.data());
    bufferManager.copyToTensor("updates", hostUpdates.data());
    bufferManager.bindOpHandles();
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);
    bufferManager.copyFromTensor(hostY.data(), result.id());

    std::vector<float> hostGolden(M * N);
    for (int64_t i = 0; i < M * N; i++) hostGolden[i] = (float)hostData[i];
    for (int64_t i = 0; i < K; i++)
        for (int64_t j = 0; j < N; j++) hostGolden[hostIndices[i] * N + j] = (float)hostUpdates[i * N + j];
    int err = 0;
    for (int64_t i = 0; i < M * N; i++) {
        if (std::abs((float)hostY[i] - hostGolden[i]) > 1e-3f) {
            if (err < 5) std::cout << "[" << i/N << "," << i%N << "] exp=" << hostGolden[i] << " got=" << (float)hostY[i] << std::endl;
            err++;
        }
    }
    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;

#else
    // FLOAT32
    std::vector<float> hostData(M * N), hostUpdates(K * N), hostY(M * N);
    for (int64_t i = 0; i < M * N; i++) hostData[i] = dist(rng);
    for (int64_t i = 0; i < K * N; i++) hostUpdates[i] = dist(rng);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("data", hostData.data());
    bufferManager.copyToTensor("indices", hostIndices.data());
    bufferManager.copyToTensor("updates", hostUpdates.data());
    bufferManager.bindOpHandles();
    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);
    bufferManager.copyFromTensor(hostY.data(), result.id());

    std::vector<float> hostGolden = hostData;
    for (int64_t i = 0; i < K; i++) std::memcpy(&hostGolden[hostIndices[i] * N], &hostUpdates[i * N], N * sizeof(float));
    int err = 0;
    for (int64_t i = 0; i < M * N; i++) {
        if (std::abs(hostY[i] - hostGolden[i]) > 1e-5f) {
            if (err < 5) std::cout << "[" << i/N << "," << i%N << "] exp=" << hostGolden[i] << " got=" << hostY[i] << std::endl;
            err++;
        }
    }
    std::cout << (err == 0 ? "PASS!" : "FAILED!") << " errors=" << err << std::endl;
#endif

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}