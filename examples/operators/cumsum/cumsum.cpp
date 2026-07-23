#include "blade.h"
#include "megakernel.h"
#include "register_cumsum.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    using namespace mk;

    // 1. 初始化 Ascend 环境
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // 2. 测试参数
    int64_t N = 256;
    int64_t axis = 0;  // 沿第0维累加
    std::cout << "=== Cumsum INT64 N=" << N << ", axis=" << axis << " ===" << std::endl;

    // 3. 构建计算图
    GraphBuilder gb;
    GraphTensor x = gb.tensor("x", {N}, DType::I64).pool(MemoryPool::Recyclable);
    
    // 方法1: 使用 scalar 常量张量
    // 创建一个标量张量作为 axis 参数
    GraphTensor axisTensor = gb.tensor("axis", {1}, DType::I64);
    // 或者直接使用常量值作为输入
    // 注意：这里 axis 作为输入，需要在运行时提供数据
    
    auto result = ops::cumsum(x, axisTensor);

    std::cout << "Graph built with input shape [" << N << "]" << std::endl;

    // 4. 编译计划
    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    
    std::cout << "Compiling plan..." << std::endl;
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);
    std::cout << "Plan compiled with " << plan.opHandles.size() << " ops" << std::endl;

    // 5. 准备测试数据
    std::vector<int64_t> hostX(N), hostY(N);
    std::vector<int64_t> hostAxis = {axis};  // axis 数据
    
    for (int64_t i = 0; i < N; i++) {
        hostX[i] = (i % 5) + 1;
    }

    // 6. 数据搬运
    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("axis", hostAxis.data());  // 拷贝 axis 数据
    bufferManager.bindOpHandles();

    // 7. 启动算子
    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    1, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    // 8. 同步等待
    aclError sync_ret = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << sync_ret << std::endl;

    // 9. 获取结果
    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 10. 计算 Golden 值
    std::vector<int64_t> golden(N);
    int64_t sum = 0;
    for (int64_t i = 0; i < N; i++) {
        sum += hostX[i];
        golden[i] = sum;
    }

    // 11. 验证
    int err = 0;
    for (int64_t i = 0; i < N; i++) {
        if (hostY[i] != golden[i]) {
            if (err++ < 5) {
                std::cout << "[" << i << "] exp=" << golden[i] 
                          << " got=" << hostY[i] << std::endl;
            }
        }
    }

    if (err == 0) {
        std::cout << "PASS! All " << N << " elements match." << std::endl;
    } else {
        std::cout << "FAILED! " << err << " elements mismatch." << std::endl;
    }

    // 12. 释放资源
    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (err == 0) ? 0 : 1;
}