#include <iostream>
#include <stdexcept>
#include <vector>
#include <runtime/runtime/kernel.h>

#include "blade.h"
#include "megakernel.h"

#include "register_add.h"

#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int length = 8 * 1024;
    std::vector<float> hostA(length), hostB(length), hostC(length);
    for(int i = 0; i < length; i++) {
        hostA[i] = -1.0f * i;
        hostB[i] = 2.0f * i;
        hostC[i] = 0.0f;
    }

    GraphBuilder gb;

    auto A = gb.tensor("A", {length}, DType::F32).pool(MemoryPool::Recyclable);
    auto B = gb.tensor("B", {length}, DType::F32).pool(MemoryPool::Recyclable);
    
    auto C = ops::Add(A, B);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存
    bufferManager.copyToTensor("A", hostA.data()); // 提供输入
    bufferManager.copyToTensor("B", hostB.data()); // 提供输入
    bufferManager.bindOpHandles();

    std::cout << compileOpts.mega_kernel_home + "/libdefault_callback.so" << std::endl;
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libdefault_callback.so", 
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    bufferManager.copyFromTensor(hostC.data(), C.id()); // 获取输出

    for(int i = 0; i < length; i++) {
        if(hostC[i] != i) {
            printf("Error, %f != %f\n", (float)hostC[i], (float)i);
        }
    }
}