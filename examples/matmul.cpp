#include "atrt/atrt.h"
#include "core/megakernel.h"
#include <experiment/runtime/runtime/kernel.h>

#include "operators/matmul/register_matmul.h"

#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace mk;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);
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

    DeviceBuffers dev = BufferManager::allocate(plan); // 改为torch侧申请的显存
    BoundTileOpArgs bound = BufferManager::materialize_tile_op_args(plan, dev); // 动态管理显存---
    const auto *handle = bound.op_handle(static_cast<size_t>(mm));
    const auto *args = static_cast<const TileOpArgsBase *>(handle ? handle->args : nullptr);
    if (!args) {
        throw std::runtime_error("matmul TileOpArgs are missing");
    }

    std::cout << "matmul tiles=" << plan.tile_graph.nodes.size()
              << " persistent_bytes=" << plan.memory_plan.pool_bytes_persistent
              << " recyclable_bytes=" << plan.memory_plan.pool_bytes_recyclable
              << " cb_ctx_bytes=" << plan.serialized_cb_ctx.size()
              << " kernel=" << handle->kernel_name
              << " obj=" << handle->obj_name
              << " args_bytes=" << handle->args_size
              << " args_ptr=" << handle->args
              << " tile_args_inputs=" << args->input_count
              << " tile_args_outputs=" << args->output_count
              << " output_bytes=" << graph.tensor(out).desc.bytes() << "\n";

    // malloc the npu memory
    void *A;
    size_t size = 128 * 128 * sizeof(uint16_t);
    aclrtMalloc(&A, size, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtLaunchMega(bound.op_handles.data(), bound.op_handles.size(), 24, 4, stm, 
        "/home/l00944123/megakernel_remote/build/callbacks/libdefault_callback.so", 
        plan.serialized_cb_ctx.data(), plan.serialized_cb_ctx.size(), 0);

    return 0;
}
