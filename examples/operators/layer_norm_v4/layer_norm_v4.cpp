#include "blade.h"
#include "megakernel.h"
#include "logger.h"

#include "register_layer_norm_v4.h"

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

    // GLM-5.1 bs=1 LayerNorm shape: [M, hidden_size].
    int64_t M = 4;
    int64_t N = 6144;
    float epsilon = 1e-6f;

    GraphTensor x = gb.tensor("X", {M, N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor normalizedShape = gb.tensor("normalized_shape", {1}, DType::I64).pool(MemoryPool::Recyclable);
    GraphTensor gamma = gb.tensor("gamma", {N}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor beta = gb.tensor("beta", {N}, DType::BF16).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["epsilon"] = static_cast<double>(epsilon);

    auto result = ops::layer_norm_v4(attrs, x, normalizedShape, gamma, beta);
    int y_id = result.outputs[0].id();
    int mean_id = result.outputs[1].id();
    int rstd_id = result.outputs[2].id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<bfloat16> hostX(M * N);
    std::vector<int64_t> hostNormalizedShape = {N};
    std::vector<bfloat16> hostGamma(N);
    std::vector<bfloat16> hostBeta(N);
    std::vector<bfloat16> hostY(M * N);
    std::vector<float> hostMean(M);
    std::vector<float> hostRstd(M);

    for (size_t i = 0; i < hostX.size(); i++) {
        hostX[i] = bfloat16((float)((i % 20)) / 2.0f + 0.5f);
    }
    for (size_t i = 0; i < hostGamma.size(); i++) {
        hostGamma[i] = bfloat16(1.0f);
    }
    for (size_t i = 0; i < hostBeta.size(); i++) {
        hostBeta[i] = bfloat16(0.0f);
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X", hostX.data());
    bufferManager.copyToTensor("normalized_shape", hostNormalizedShape.data());
    bufferManager.copyToTensor("gamma", hostGamma.data());
    bufferManager.copyToTensor("beta", hostBeta.data());
    bufferManager.bindOpHandles();

    // The Common path uses at most AICORE_NUM cores; match blockDim to the
    // number of tiles produced by the tiling function.
    int64_t numBlocks = std::min<int64_t>(M, 24);

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    static_cast<uint32_t>(numBlocks), 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), y_id);
    bufferManager.copyFromTensor(hostMean.data(), mean_id);
    bufferManager.copyFromTensor(hostRstd.data(), rstd_id);

    // Golden
    std::vector<float> hostY_expected(M * N);
    std::vector<float> hostMean_expected(M);
    std::vector<float> hostRstd_expected(M);
    for (int64_t row = 0; row < M; row++) {
        float sum = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            sum += val;
        }
        float mean = sum / N;
        hostMean_expected[row] = mean;

        float sum_sq = 0.0f;
        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            float diff = val - mean;
            sum_sq += diff * diff;
        }
        float var = sum_sq / N;
        if (var < 0.0f) {
            var = 0.0f;
        }
        float rstd = 1.0f / std::sqrt(var + epsilon);
        hostRstd_expected[row] = rstd;

        for (int64_t col = 0; col < N; col++) {
            float val = static_cast<float>(hostX[row * N + col]);
            float gamma_val = static_cast<float>(hostGamma[col]);
            float beta_val = static_cast<float>(hostBeta[col]);
            hostY_expected[row * N + col] = (val - mean) * rstd * gamma_val + beta_val;
        }
    }

    auto check = [&](const char* name, const std::vector<float>& actual,
                     const std::vector<float>& expected, size_t count) {
        int err_cnt = 0;
        int nan_inf_cnt = 0;
        float max_rel_err = 0.0f;
        const float rtol = 1e-2f;
        const float atol = 1e-3f;

        for (size_t i = 0; i < count; i++) {
            float a = actual[i];
            float e = expected[i];

            if (std::isnan(a) || std::isinf(a)) {
                if (nan_inf_cnt < 5) {
                    std::cout << "[" << name << "] At " << i << " Invalid value: " << a << std::endl;
                }
                nan_inf_cnt++;
                continue;
            }

            float abs_err = std::abs(a - e);
            float rel_err = (e != 0) ? abs_err / std::abs(e) : abs_err;
            max_rel_err = std::max(max_rel_err, rel_err);

            if (abs_err > atol && rel_err > rtol) {
                if (err_cnt < 5) {
                    std::cout << "[" << name << "] At " << i << " expected=" << e
                              << ", actual=" << a
                              << ", abs_err=" << abs_err
                              << ", rel_err=" << rel_err << std::endl;
                }
                err_cnt++;
            }
        }

        std::cout << "[" << name << "] Max relative error: " << max_rel_err << std::endl;
        if (!nan_inf_cnt && !err_cnt) {
            std::cout << "[" << name << "] Accuracy verification passed!" << std::endl;
            return 0;
        } else if (nan_inf_cnt) {
            std::cout << "[" << name << "] Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
            return nan_inf_cnt;
        } else {
            std::cout << "[" << name << "] Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
            return err_cnt;
        }
    };

    std::vector<float> hostY_float(M * N);
    for (size_t i = 0; i < hostY.size(); i++) {
        hostY_float[i] = static_cast<float>(hostY[i]);
    }

    std::cout << "=== LayerNormV4 (Common) Test Results ===" << std::endl;
    std::cout << "Shape: M=" << M << ", N=" << N << std::endl;

    int total_err = 0;
    total_err += check("y", hostY_float, hostY_expected, hostY_float.size());
    total_err += check("mean", hostMean, hostMean_expected, hostMean.size());
    total_err += check("rstd", hostRstd, hostRstd_expected, hostRstd.size());

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return total_err > 0 ? 1 : 0;
}
