#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
#include "register_reshape.h"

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

    std::cout << "=== Reshape Test ===" << std::endl;

    GraphBuilder gb;

    // 输入: [2, 3] = 6 个元素
    GraphTensor x = gb.tensor("x", {2, 3}, DType::F32).pool(MemoryPool::Recyclable);

    // 通过 attrs 传入新的 shape: [3, 2]
    OpAttributes attrs;
    attrs.items["shape"] = std::vector<int64_t>{3, 2};

    auto result = ops::reshape(attrs, x);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    // 准备数据: [1, 2, 3, 4, 5, 6]
    std::vector<float> hostX = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<float> hostY(6);

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
        1, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), result.id());

    // 验证: 数据应该完全一样
    int err = 0;
    for (int i = 0; i < 6; i++) {
        if (std::abs(hostY[i] - hostX[i]) > 1e-6f) {
            std::cout << "Mismatch at " << i << ": expected " << hostX[i] << " got " << hostY[i] << std::endl;
            err++;
        }
    }

    std::cout << (err == 0 ? "PASS! Data unchanged" : "FAILED!") << std::endl;

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}