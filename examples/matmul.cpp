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
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    CHECK_ACL(aclrtCreateStream(&stm));

    // build the graph
    // inputA * inputB * weight
    mk::operators::registerMatmulOp();

    GraphBuilder gb;
    TensorDesc inputA = TensorDesc::rowMajor({128, 256}, DType::F16, MemoryPool::Recyclable);
    TensorDesc inputB = TensorDesc::rowMajor({256, 128}, DType::F16, MemoryPool::Recyclable);
    TensorDesc weight = TensorDesc::externalRowMajor({128, 256}, DType::F16);

    int aId = gb.addTensor("A", inputA);
    int bId = gb.addTensor("B", inputB);
    int weightId = gb.addTensor("weight", weight);

    int mm1 = gb.addOpWithShapeInfer("matmul", "mm1", {aId, bId});
    int outId = gb.getOutputFromOpId(mm1);

    int mm2 = gb.addOpWithShapeInfer("matmul", "mm2", {outId, weightId});
    int result = gb.getOutputFromOpId(mm2);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    // auto plan = planner.buildLaunchPlan(graph);
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    mk::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 自填充自定义信息
    plan.ctx.totalTiles = 0;

    // malloc the cpu memory
    std::vector<bfloat16> hostA(128 * 256), hostB(256 * 128), hostWeight(128 * 256), hostResult(128 * 256), hostWeight1(128 * 256);
    for(int i = 0; i < 128 * 256; i++) {
        hostA[i] = (bfloat16)1;
        hostB[i] = (bfloat16)2;
        hostWeight[i] = (bfloat16)1;
        hostWeight1[i] = (bfloat16)0.5;
    }

    // malloc the external npu memory
    void *weightPtr;
    CHECK_ACL(aclrtMalloc(&weightPtr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(weightPtr, 256 * 128 * 2, hostWeight.data(), 256 * 128 * 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    void *weight1Ptr;
    CHECK_ACL(aclrtMalloc(&weight1Ptr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(weight1Ptr, 256 * 128 * 2, hostWeight1.data(), 256 * 128 * 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存
    bufferManager.copyToTensor("A", hostA.data()); // 提供输入
    bufferManager.copyToTensor("B", hostB.data()); // 提供输入
    bufferManager.updateTensorAddress("weight", weightPtr); // 提供外部指针
    bufferManager.bindOpHandles();

    CHECK_ACL(aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm, 
        "./output/libprint_callback.so", 
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));

    CHECK_ACL(aclrtSynchronizeStream(stm));

    bufferManager.copyFromTensor(result, hostResult.data()); // 获取输出

    int err_cnt = 0;
    for(int i = 0; i < 128 * 256; i++){
        if((float)hostResult[i] != 65536.0f) {
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    // update the weight
    bufferManager.updateTensorAddress("weight", weight1Ptr);
    bufferManager.bindOpHandles();

    CHECK_ACL(aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm, 
        "./output/libprint_callback.so", 
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));

    CHECK_ACL(aclrtSynchronizeStream(stm));

    bufferManager.copyFromTensor(result, hostResult.data()); // 获取输出

    err_cnt = 0;
    for(int i = 0; i < 128 * 256; i++){
        if((float)hostResult[i] != 32768.0f) {
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "Successed" << std::endl;
    }
    else{
        std::cout << "The value is " << (float)hostResult[0] << std::endl;
        std::cout << "Total error count is " << err_cnt << std::endl;
    }

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
    return 0;
}
