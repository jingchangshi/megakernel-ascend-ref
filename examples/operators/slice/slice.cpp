#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_slice.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    int64_t M = 256;
    int64_t N = 160;

    // ==================== Test 1: Inplace Slice ====================
    {
        std::cout << "=== Test Inplace Slice [" << M << ", 128] ===" << std::endl;

        GraphBuilder gb;
        GraphTensor x = gb.tensor("x", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
        GraphTensor offsets = gb.tensor("offsets", {2}, DType::I64).pool(MemoryPool::Recyclable);
        GraphTensor size = gb.tensor("size", {2}, DType::I64).pool(MemoryPool::Recyclable);

        auto result = ops::inplace_slice(x, offsets, size);

        OpGraph graph = gb.buildOpGraph();
        LaunchPlanner compiler;
        mk::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
        auto plan = compiler.buildLaunchPlan(graph, compileOpts);

        std::vector<bfloat16> hostX(M * N);
        std::vector<bfloat16> hostY(M * 128);
        for (size_t i = 0; i < hostX.size(); i++) {
            hostX[i] = (bfloat16)((float)(i % 20) / 2.0f + 0.5f);
        }

        std::vector<int64_t> hostOffsets = {0, 0};
        std::vector<int64_t> hostSize = {M, 128};

        BufferManager<> bufferManager(plan);
        bufferManager.allocate();
        bufferManager.copyToTensor("x", hostX.data());
        bufferManager.copyToTensor("offsets", hostOffsets.data());
        bufferManager.copyToTensor("size", hostSize.data());
        bufferManager.bindOpHandles();

        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
            24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
        aclrtSynchronizeStream(stm);
        bufferManager.copyFromTensor(hostY.data(), result.id());

        int err = 0;
        for (int64_t r = 0; r < M; r++) {
            for (int64_t c = 0; c < 128; c++) {
                float actual = (float)hostY[r * 128 + c];
                float expected = (float)hostX[r * N + c];
                if (std::abs(actual - expected) > 1e-3f) {
                    if (err++ < 5) std::cout << "Mismatch at [" << r << "," << c << "]" << std::endl;
                }
            }
        }
        std::cout << (err == 0 ? "Inplace Slice PASS!" : "Inplace Slice FAILED!") << std::endl;
    }

    // ==================== Test 2: Contiguous Slice ====================
    {
        std::cout << "\n=== Test Contiguous Slice [" << M << ", 32] ===" << std::endl;

        GraphBuilder gb;
        GraphTensor x = gb.tensor("x", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
        GraphTensor offsets = gb.tensor("offsets", {2}, DType::I64).pool(MemoryPool::Recyclable);
        GraphTensor size = gb.tensor("size", {2}, DType::I64).pool(MemoryPool::Recyclable);

        auto result = ops::contiguous_slice(x, offsets, size);

        OpGraph graph = gb.buildOpGraph();
        LaunchPlanner compiler;
        mk::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
        auto plan = compiler.buildLaunchPlan(graph, compileOpts);

        std::vector<bfloat16> hostX(M * N);
        std::vector<bfloat16> hostY(M * 32);
        for (size_t i = 0; i < hostX.size(); i++) {
            hostX[i] = (bfloat16)((float)(i % 20) / 2.0f + 0.5f);
        }

        std::vector<int64_t> hostOffsets = {0, 128};
        std::vector<int64_t> hostSize = {M, 32};

        BufferManager<> bufferManager(plan);
        bufferManager.allocate();
        bufferManager.copyToTensor("x", hostX.data());
        bufferManager.copyToTensor("offsets", hostOffsets.data());
        bufferManager.copyToTensor("size", hostSize.data());
        bufferManager.bindOpHandles();

        aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
            24, 1, stm,
            compileOpts.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
        aclrtSynchronizeStream(stm);
        bufferManager.copyFromTensor(hostY.data(), result.id());

        int err = 0;
        for (int64_t r = 0; r < M; r++) {
            for (int64_t c = 0; c < 32; c++) {
                float actual = (float)hostY[r * 32 + c];
                float expected = (float)hostX[r * N + 128 + c];
                if (std::abs(actual - expected) > 1e-3f) {
                    if (err++ < 5) std::cout << "Mismatch at [" << r << "," << c << "]" << std::endl;
                }
            }
        }
        std::cout << (err == 0 ? "Contiguous Slice PASS!" : "Contiguous Slice FAILED!") << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}