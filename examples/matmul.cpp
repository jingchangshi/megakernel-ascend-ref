#include "atrt/atrt.h"
#include "core/megakernel.h"
#include <experiment/runtime/runtime/kernel.h>

#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#include "operators/matmul/register_matmul.h"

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
    mk::operators::register_matmul_op();

    GraphBuilder gb;
    TensorDesc a = TensorDesc::row_major({128, 256}, DType::F16, MemoryPool::Recyclable);
    TensorDesc b = TensorDesc::row_major({256, 128}, DType::F16, MemoryPool::Persistent);

    int a_id = gb.add_tensor("A", a);
    int b_id = gb.add_tensor("B", b);

    int mm = gb.add_op_auto("matmul", "mm", {a_id, b_id});
    int out = gb.op_output(mm);

    OpGraph graph = gb.build();
    Compiler compiler;
    LaunchPlan plan = compiler.compile(graph);

    DeviceBuffers dev = BufferManager::allocate(plan);
    BufferManager::bind_op_handles(plan, dev);
    auto *handle = &plan.op_handles[mm];
    auto *args = static_cast<mk::operators::MatmulOpArgs*>(handle ? handle->args : nullptr);
    if(!args) {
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

    args->A = A;
    args->B = B;
    args->C = C;

    std::cout << A << std::endl;
    std::cout << B << std::endl;
    std::cout << C << std::endl;

    aclrtLaunchMega(plan.op_handles.data(), plan.op_handles.size(), 24, 1, stm, 
        "/home/l00944123/megakernel_remote/build/callbacks/libdefault_callback.so", 
        plan.serialized_cb_ctx.data(), plan.serialized_cb_ctx.size(), 0);

    aclrtSynchronizeStream(stm);

    aclrtMemcpy(hostC.data(), size / 2, C, size / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST);

    int err_cnt = 0;
    for(int i = 0; i < 128 * 128; i++){
        if((float)hostC[i] != 512.0f) {
            std::cout << "At " << i << " Failed, expected " << 512 << ", got " << (float)hostC[i] << std::endl;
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
