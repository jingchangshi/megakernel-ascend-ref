#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstdlib>

#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"
#include "fp16_t.h"

#include "register_matmulA5_fp8.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

static float fp8_e4m3_to_float(uint8_t v) {
    if (v == 0x00) return 0.0f;
    if (v == 0x80) return -0.0f;
    int sign = (v & 0x80) ? -1 : 1;
    int exp = (v >> 3) & 0x0F;
    int mant = v & 0x07;
    float value;
    if (exp == 0) {
        value = (mant / 8.0f) * std::pow(2.0f, -6.0f);
    } else if (exp == 15) {
        value = (mant == 0) ? INFINITY : NAN;
    } else {
        value = (1.0f + mant / 8.0f) * std::pow(2.0f, exp - 7.0f);
    }
    return sign * value;
}

static float e8m0_to_float(uint8_t v) {
    if (v == 0) return 1.0f;
    int exp = static_cast<int>(v) - 127;
    float scale = std::pow(2.0f, exp);
    if (std::isnan(scale) || std::isinf(scale) || scale < 1e-20f) scale = 1.0f;
    return scale;
}

static uint8_t quantize_to_fp8_e4m3(float value) {
    float best_dist = INFINITY;
    uint8_t best_code = 0;
    for (int i = 0; i < 256; i++) {
        if ((i & 0x7F) == 0x7F) continue;
        float fp8_val = fp8_e4m3_to_float(i);
        float dist = std::fabs(value - fp8_val);
        if (dist < best_dist) {
            best_dist = dist;
            best_code = i;
        }
    }
    return best_code;
}

static uint8_t encode_e8m0_scale(int exp_val) {
    int biased = exp_val + 127;
    if (biased < 0) biased = 0;
    if (biased > 255) biased = 255;
    return (uint8_t)biased;
}

// ============================================================================
// Golden:
// A: [batchCount, M, K]
// B: [batchCount, N, K]
// scaleA: [batchCount, M, K_blocks]
// scaleB: [batchCount, N, K_blocks]（索引 b*N*K_blocks + n*K_blocks + k_blk）
// ============================================================================
static std::vector<float> computeGolden(
    const std::vector<uint8_t>& a_quant,
    const std::vector<uint8_t>& b_quant,
    const std::vector<uint8_t>& scaleA,
    const std::vector<uint8_t>& scaleB,
    int batchCount, int M, int K, int N, int K_blk, int K_blocks)
{
    std::vector<float> golden((size_t)batchCount * M * N, 0.0f);
    
    for (int b = 0; b < batchCount; b++) {
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    int k_blk = k / K_blk;
                    float a_val = fp8_e4m3_to_float(a_quant[b * M * K + m * K + k]) * 
                                  e8m0_to_float(scaleA[b * M * K_blocks + m * K_blocks + k_blk]);
                    // B: [batch, N, K]，索引 b*N*K + n*K + k
                    float b_val = fp8_e4m3_to_float(b_quant[b * N * K + n * K + k]) * 
                                  e8m0_to_float(scaleB[b * N * K_blocks + n * K_blocks + k_blk]);
                    sum += a_val * b_val;
                }
                golden[b * M * N + m * N + n] = (float)(bfloat16)sum;
            }
        }
    }
    
    return golden;
}

template <class T1, class T2>
std::vector<uint64_t> CompareData(const std::vector<T1>& result, const std::vector<T2>& expect, uint32_t K) {
    const float rtol = (K < 2048) ? (1.0f / 256) : (1.0f / 128);
    const float atol = 1.0f / 16;
    std::vector<uint64_t> errors;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float diff = std::fabs((float)result[i] - (float)expect[i]);
        if (diff > rtol * std::max(1.0f, std::fabs((float)expect[i])) + atol) {
            errors.push_back(i);
        }
    }
    return errors;
}

int main(int argc, char* argv[]) {
    using namespace mk;

    // 默认: batch=1, M=256, K=2048, N=4096
    int batchCount = 1;
    int M = 4, K = 2048, N = 6144;
    if (argc >= 5) {
        batchCount = std::stoi(argv[1]);
        M = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
        N = std::stoi(argv[4]);
    }
    std::cout << "batchCount=" << batchCount << " M=" << M << " K=" << K << " N=" << N << std::endl;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    const int K_blk = 32;
    const int K_blocks = K / K_blk;  // 64

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    std::vector<float> a_fp32((size_t)batchCount * M * K);
    std::vector<float> b_fp32((size_t)batchCount * K * N);
    for (size_t i = 0; i < a_fp32.size(); i++) a_fp32[i] = dist(rng);
    for (size_t i = 0; i < b_fp32.size(); i++) b_fp32[i] = dist(rng);

    // 量化 A: [batch, M, K]
    std::vector<uint8_t> a_quant(a_fp32.size());
    std::vector<uint8_t> scaleA((size_t)batchCount * M * K_blocks);
    for (int b = 0; b < batchCount; b++) {
        for (int m = 0; m < M; m++) {
            for (int k_blk = 0; k_blk < K_blocks; k_blk++) {
                float max_abs = 0.0f;
                for (int kk = 0; kk < K_blk; kk++) {
                    int k = k_blk * K_blk + kk;
                    max_abs = std::max(max_abs, std::fabs(a_fp32[b * M * K + m * K + k]));
                }
                int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
                exp = std::max(-127, std::min(127, exp));
                scaleA[b * M * K_blocks + m * K_blocks + k_blk] = encode_e8m0_scale(exp);
                float scale = std::pow(2.0f, exp);
                if (scale < 1e-20f) scale = 1.0f;
                for (int kk = 0; kk < K_blk; kk++) {
                    int k = k_blk * K_blk + kk;
                    a_quant[b * M * K + m * K + k] = 
                        quantize_to_fp8_e4m3(a_fp32[b * M * K + m * K + k] / scale);
                }
            }
        }
    }

    // 量化 B: [batch, N, K]，scaleB: [batch, N, K_blocks]
    std::vector<uint8_t> b_quant(b_fp32.size());
    std::vector<uint8_t> scaleB((size_t)batchCount * N * K_blocks);
    for (int b = 0; b < batchCount; b++) {
        for (int n = 0; n < N; n++) {
            for (int k_blk = 0; k_blk < K_blocks; k_blk++) {
                float max_abs = 0.0f;
                for (int kk = 0; kk < K_blk; kk++) {
                    int k = k_blk * K_blk + kk;
                    max_abs = std::max(max_abs, std::fabs(b_fp32[b * K * N + k * N + n]));
                }
                int exp = (max_abs > 1e-12f) ? (int)std::floor(std::log2(max_abs)) - 8 : 0;
                exp = std::max(-127, std::min(127, exp));
                scaleB[b * N * K_blocks + n * K_blocks + k_blk] = encode_e8m0_scale(exp);
                float scale = std::pow(2.0f, exp);
                if (scale < 1e-20f) scale = 1.0f;
                for (int kk = 0; kk < K_blk; kk++) {
                    int k = k_blk * K_blk + kk;
                    b_quant[b * K * N + k * N + n] = 
                        quantize_to_fp8_e4m3(b_fp32[b * K * N + k * N + n] / scale);
                }
            }
        }
    }

    // Golden
    std::vector<float> golden = computeGolden(a_quant, b_quant, scaleA, scaleB,
                                               batchCount, M, K, N, K_blk, K_blocks);

    // Device 内存
    size_t sizeA = (size_t)batchCount * M * K;
    size_t sizeB = (size_t)batchCount * K * N;
    size_t sizeScaleA = (size_t)batchCount * M * K_blocks;
    size_t sizeScaleB = (size_t)batchCount * N * K_blocks;
    size_t sizeC = (size_t)batchCount * M * N * sizeof(bfloat16);

    uint8_t *dA, *dB, *dScaleA, *dScaleB, *dC;
    ACL_CHECK(aclrtMalloc((void**)&dA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleA, sizeScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dScaleB, sizeScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dA, sizeA, a_quant.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, b_quant.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleA, sizeScaleA, scaleA.data(), sizeScaleA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScaleB, sizeScaleB, scaleB.data(), sizeScaleB, ACL_MEMCPY_HOST_TO_DEVICE));

    // Graph
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {batchCount, M, K}, DType::FP8_E4M3)
        .pool(MemoryPool::External).addr(dA);
    GraphTensor inputB = gb.tensor("B", {batchCount, N, K}, DType::FP8_E4M3)
        .pool(MemoryPool::External).addr(dB);
    GraphTensor scaleATensor = gb.tensor("scaleA", {batchCount, M, K_blocks / 2, 2}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleA);
    GraphTensor scaleBTensor = gb.tensor("scaleB", {batchCount, N, K_blocks / 2, 2}, DType::FP8_E8M0)
        .pool(MemoryPool::External).addr(dScaleB);

    auto mm = ops::matmulA5_fp8(inputA, inputB, scaleATensor, scaleBTensor);
    mm.pool(MemoryPool::External).addr(dC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.updateTensorAddress("A", dA);
    bufferManager.updateTensorAddress("B", dB);
    bufferManager.updateTensorAddress("scaleA", dScaleA);
    bufferManager.updateTensorAddress("scaleB", dScaleB);
    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        return 1;
    }

    ACL_CHECK(aclrtSynchronizeStream(stm));

    std::vector<bfloat16> hostC((size_t)batchCount * M * N);
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    auto errors = CompareData(hostC, golden, K);

    std::cout << "\n=== NPU vs CPU (First 10) ===" << std::endl;
    for (int i = 0; i < 10 && i < (int)hostC.size(); i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << golden[i] << std::endl;
    }
    std::cout << "\n=== NPU vs CPU (Last 10) ===" << std::endl;
    for (int i = std::max(0, (int)hostC.size() - 10); i < (int)hostC.size(); i++) {
        std::cout << "  [" << i << "] NPU:" << (float)hostC[i] << " CPU:" << golden[i] << std::endl;
    }

    if (errors.empty()) {
        std::cout << "\nCompare success !!!!!" << std::endl;
    } else {
        std::cerr << "\nCompare failed. Error count: " << errors.size() << std::endl;
        for (size_t i = 0; i < std::min(errors.size(), (size_t)10); i++) {
            std::cout << "  [" << errors[i] << "] NPU:" << (float)hostC[errors[i]]
                      << " CPU:" << golden[errors[i]] << std::endl;
        }
    }

    ACL_CHECK(aclrtFree(dA)); ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dScaleA)); ACL_CHECK(aclrtFree(dScaleB));
    ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return errors.empty() ? 0 : 1;
}