#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;

#include "register_add.h"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <algorithm>

#define TEST_DTYPE 3

#define TEST_SCENARIO 2

#if TEST_DTYPE == 1
    using TestType = half;
    #define DTYPE_NAME "FP16"
    #define MK_DTYPE DType::FP16
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return (float)v; }
    inline TestType fromFloat(float v) { return (TestType)v; }
#elif TEST_DTYPE == 2
    using TestType = float;
    #define DTYPE_NAME "FP32"
    #define MK_DTYPE DType::F32
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return v; }
    inline TestType fromFloat(float v) { return v; }
#elif TEST_DTYPE == 3
    using TestType = bfloat16;
    #define DTYPE_NAME "BF16"
    #define MK_DTYPE DType::BF16
    #define IS_INTEGRAL 0
    inline float toFloat(TestType v) { return (float)v; }
    inline TestType fromFloat(float v) { return (TestType)v; }
#elif TEST_DTYPE == 4
    using TestType = int32_t;
    #define DTYPE_NAME "INT32"
    #define MK_DTYPE DType::I32
    #define IS_INTEGRAL 1
    // 整型模式下直接返回原值，或转为 double 确保大数比对不失真
    inline double toDouble(TestType v) { return (double)v; }
    inline TestType fromInt(int64_t v) { return (TestType)v; }
#else
    using TestType = int64_t;
    #define DTYPE_NAME "INT64"
    #define MK_DTYPE DType::I64
    #define IS_INTEGRAL 1
    inline double toDouble(TestType v) { return (double)v; }
    inline TestType fromInt(int64_t v) { return (TestType)v; }
#endif

int main() {
    using namespace mk;

    // 1. 初始化 Ascend 环境与硬件卡
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t M = 256;
    int64_t N = 6144;

    // 根据宏动态设置 X2 的行数
#if TEST_SCENARIO == 1
    int64_t M2 = 1;
    std::cout << ">>> Running SCENARIO 1: Broadcast Mode ([M, N] + [1, N]) | Type: " << DTYPE_NAME << " <<<" << std::endl;
#else
    int64_t M2 = 256;
    std::cout << ">>> Running SCENARIO 2: Same Shape Mode ([M, N] + [M, N]) | Type: " << DTYPE_NAME << " <<<" << std::endl;
#endif

    // 2. 构图表达
    GraphTensor x1 = gb.tensor("X1", {M, N}, MK_DTYPE).pool(MemoryPool::Recyclable);
    GraphTensor x2 = gb.tensor("X2", {M2, N}, MK_DTYPE).pool(MemoryPool::Recyclable);

    auto result = ops::add(x1, x2);

    // 3. 构建编译计划与切分规划
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }
    std::cout << "TileGraph: nodes=" << plan.tileGraph.nodes.size()
              << " edges=" << plan.tileGraph.edges.size() << std::endl;

    // 4. 在 Host 端生成测试数据
    std::vector<TestType> hostX1(M * N);
    std::vector<TestType> hostX2(M2 * N); 
    std::vector<TestType> hostY(M * N);

    for (size_t i = 0; i < hostX1.size(); i++) {
#if IS_INTEGRAL == 1
        hostX1[i] = fromInt((int64_t)(i % 50) + 1); // 整型赋予更明显的整数值
#else
        hostX1[i] = fromFloat((float)((i % 20)) / 2.0f + 0.5f);
#endif
    }
    for (size_t i = 0; i < hostX2.size(); i++) {
#if IS_INTEGRAL == 1
        hostX2[i] = fromInt((int64_t)(i % 30) + 5);
#else
        hostX2[i] = fromFloat((float)((i % 15)) / 3.0f + 0.2f);
#endif
    }

    // 5. 显存申请、绑定并拷贝到 Device
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("X1", hostX1.data());
    bufferManager.copyToTensor("X2", hostX2.data());
    aclrtSynchronizeDevice();  
    bufferManager.bindOpHandles();

    // 6. 调用超核下发接口启动算子
    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    // 同步流，阻塞等待硬件计算完成
    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    // 7. 从 Device 拷贝结果回 Host
    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 8. 计算 CPU 端 Golden 期望值（自适应浮点截断与整型原生计算）
    std::vector<double> hostY_expected(M * N); // 统一用高精度 double 存储期望，防止比对溢出
    for (int64_t row = 0; row < M; row++) {
        for (int64_t col = 0; col < N; col++) {
            int64_t x2RowIdx = (M2 == 1) ? 0 : row;

#if IS_INTEGRAL == 1
            double x1Val = toDouble(hostX1[row * N + col]);
            double x2Val = toDouble(hostX2[x2RowIdx * N + col]);
            hostY_expected[row * N + col] = x1Val + x2Val; // 整型运算无截断误差
#else
            float x1Val = toFloat(hostX1[row * N + col]);
            float x2Val = toFloat(hostX2[x2RowIdx * N + col]); 
            float raw_sum = x1Val + x2Val;
            hostY_expected[row * N + col] = (double)toFloat(fromFloat(raw_sum)); // 浮点模拟硬件截断
#endif
        }
    }

    // 9. 精度比对与校验
    int err_cnt = 0;
    int nan_inf_cnt = 0;
    
    // 根据数据类型调整报错卡点阈值
#if IS_INTEGRAL == 1
    const double rtol = 0.0; // 整型不允许任何相对误差
    const double atol = 0.0; // 整型不允许任何绝对误差
#else
    const double rtol = 1e-3;
    const double atol = 1e-3;
#endif

    std::cout << "=== Verifying Y output (" << DTYPE_NAME << ") ===" << std::endl;
    for (int64_t i = 0; i < M * N; i++) {
        
#if IS_INTEGRAL == 1
        double actual = toDouble(hostY[i]);
#else
        double actual = (double)toFloat(hostY[i]);
        
        // 只有浮点数才做 NaN/Inf 检查，规避整型编译失败问题
        if (std::isnan(actual) || std::isinf(actual)) {
            if (nan_inf_cnt < 5) {
                std::cout << "At " << i << " Invalid value: " << actual << std::endl;
            }
            nan_inf_cnt++;
            if (nan_inf_cnt > 10) break;
            continue;
        }
#endif
        double expected = hostY_expected[i];
        double abs_err = std::abs(actual - expected);
        double rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;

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

    if (!nan_inf_cnt && !err_cnt) {
        std::cout << "Accuracy verification passed for " << DTYPE_NAME << "!" << std::endl;
    } else if (nan_inf_cnt) {
        std::cout << "Failed: " << nan_inf_cnt << " NaN/Inf values" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    // 10. 资源回收
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (nan_inf_cnt || err_cnt) ? 1 : 0;
}
