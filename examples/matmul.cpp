#include "atrt/atrt.h"
#include "core/megakernel.h"
#include <runtime/runtime/kernel.h>

#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#include "operators/matmul/register_matmul.h"
#include "callbacks/print_callback.h"

#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace mk;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // build the graph
    mk::operators::registerMatmulOp();

    GraphBuilder gb;
    TensorDesc a = TensorDesc::rowMajor({128, 256}, DType::F16, MemoryPool::Recyclable);
    TensorDesc b = TensorDesc::rowMajor({256, 128}, DType::F16, MemoryPool::Persistent);

    int aId = gb.addTensor("A", a);
    int bId = gb.addTensor("B", b);

    int mm = gb.addOpAuto("matmul", "mm", {aId, bId});
    int out = gb.opOutput(mm);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    // auto plan = planner.buildLaunchPlan(graph);
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph);

    // 自填充自定义信息
    plan.ctx.totalTiles = 0;

    // DeviceBuffers dev = BufferManager::allocate(plan);
    // BufferManager::bind_op_handles(plan, dev);
    auto *handle = &plan.opHandles[mm];
    auto *ios = handle ? handle->io : nullptr;
    if(!ios) {
        throw std::runtime_error("matmul TileOpArgs are missing");
    }

    // malloc the cpu memory
    std::vector<bfloat16> hostA(128 * 256), hostB(256 * 128), hostC(128 * 128);
    for(int i = 0; i < 128 * 256; i++) {
        hostA[i] = (bfloat16)1.0;
        hostB[i] = (bfloat16)2.0;
    }
    // malloc the npu memory
    void *A, *B, *C;
    size_t size = 128 * 256 * sizeof(uint16_t);
    aclrtMalloc(&A, size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(A, size, hostA.data(), size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&B, size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(B, size, hostB.data(), size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&C, size / 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(C, size / 2, hostC.data(), size / 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE);

    ios[0] = A;
    ios[1] = B;
    ios[2] = C;

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm, 
        "./callbacks/libprint_callback.so", 
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    aclrtMemcpy(hostC.data(), size / 2, C, size / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST);

    int err_cnt = 0;
    for(int i = 0; i < 128 * 128; i++){
        if((float)hostC[i] != 512.0f) {
            // std::cout << "At " << i << " Failed, expected " << 512 << ", got " << (float)hostC[i] << std::endl;
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
