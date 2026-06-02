#include "atrt/atrt.h"
#include "core/megakernel.h"
#include "util/logger.h"

namespace mk::operators {
struct AddRmsNormOpArgs;
}

#include "operators/add_rms_norm/register_add_rms_norm.h"

#include <iostream>
#include <vector>
#include <cmath>

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t M = 64;
    int64_t N = 2048;

    GraphTensor x1 = gb.tensor("X1", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, DType::BF16).pool(MemoryPool::Recyclable);

    auto result = ops::add_rms_norm(x1, x2, gamma);
int y_id = result.outputs[0].id();
    int x_id = result.outputs[1].id();
    int rstd_id = result.outputs[2].id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<bfloat16> hostX1(M * N);
    std::vector<bfloat16> hostX2(M * N);
    std::vector<bfloat16> hostGamma(N);
    std::vector<bfloat16> hostY(M * N);
    std::vector<bfloat16> hostX(M * N);
    std::vector<float> hostRstd(M);

    for (size_t i = 0; i < hostX1.size(); i++) {
        float v = (float)((i % 20)) / 2.0f + 0.5f;
        hostX1[i] = bfloat16(v);
        hostX2[i] = bfloat16((float)((i % 15)) / 3.0f + 0.5f);
    }
    for (size_t i = 0; i < hostGamma.size(); i++) {
        hostGamma[i] = bfloat16(1.0f);
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X1", hostX1.data());
    bufferManager.copyToTensor("X2", hostX2.data());
    bufferManager.copyToTensor("gamma", hostGamma.data());
    bufferManager.bindOpHandles();

    // Kernel writes ios[4]=x (residual, same shape as y) and ios[5]=rstd (float per row)
    // Framework only declares 1 output, so ios[4] and ios[5] are null after bindOpHandles.
    // Must allocate scratch buffers for them.
    // void* scratchBuf = nullptr;
    // size_t scratchSize = M * N * sizeof(half) + M * sizeof(float) + 1024;
    // MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&scratchBuf, scratchSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // for (auto& h : plan.opHandles) {
    //     h.io[4] = scratchBuf;                                    // x (residual output)
    //     h.io[5] = (void*)((uintptr_t)scratchBuf + M * N * sizeof(half)); // rstd output
    // }

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.outputs[0].id());
    bufferManager.copyFromTensor(hostX.data(), result.outputs[1].id());
    bufferManager.copyFromTensor(hostRstd.data(), result.outputs[2].id());

    // Golden: y = (x1 + x2) * gamma / sqrt(mean((x1+x2)^2) + epsilon)
    std::vector<float> hostY_expected(M * N);
    const float epsilon = 1e-6f;

    for (int64_t row = 0; row < M; row++) {
        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float x1_val = static_cast<float>(hostX1[row * N + col]);
            float x2_val = static_cast<float>(hostX2[row * N + col]);
            float add_val = x1_val + x2_val;
            sum_sq += add_val * add_val;
        }
        float mean_sq = sum_sq / N;
        float rstd = 1.0f / std::sqrt(mean_sq + epsilon);

        for (int64_t col = 0; col < N; col++) {
            float x1_val = static_cast<float>(hostX1[row * N + col]);
            float x2_val = static_cast<float>(hostX2[row * N + col]);
            float add_val = x1_val + x2_val;
            float gamma_val = static_cast<float>(hostGamma[col]);
            hostY_expected[row * N + col] = add_val * gamma_val * rstd;
        }
    }

    int err_cnt = 0;
    int nan_inf_cnt = 0;
    float max_rel_err = 0.0f;
    const float rtol = 1e-2f;
    const float atol = 1e-3f;

    for (int64_t i = 0; i < M * N; i++) {
        float actual = static_cast<float>(hostY[i]);
        float expected = hostY_expected[i];

        if (std::isnan(actual) || std::isinf(actual)) {
            if (nan_inf_cnt < 5) {
                std::cout << "At " << i << " Invalid value: " << actual << std::endl;
            }
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }

        float abs_err = std::abs(actual - expected);
        float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;
        max_rel_err = std::max(max_rel_err, rel_err);

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected
                          << ", actual=" << actual
                          << ", abs_err=" << abs_err
                          << ", rel_err=" << rel_err << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "=== AddRmsNorm Test Results ===" << std::endl;
    std::cout << "Shape: M=" << M << ", N=" << N << std::endl;
    std::cout << "Max relative error: " << max_rel_err << std::endl;
    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return (nan_inf_cnt || err_cnt) ? 1 : 0;
}
