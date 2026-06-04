#include "atrt/atrt.h"
#include "core/megakernel.h"

#include "operators/all_reduce/register_all_reduce.h"
#include "operators/all_reduce/op_host/allreduce_tiling.h"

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

    int64_t m = 1;
    int64_t n = 2048;
    uint32_t rank = 0;
    uint32_t rankSize = 1;


    GraphTensor x = gb.tensor("x", {m, n}, DType::BF16).pool(MemoryPool::Recyclable);

    // GraphTensor allreduce_ranks = gb.tensor("allreduce_ranks_tst",
    //         {rankSize}, DType::BF16).pool(MemoryPool::Recyclable);

    mk::OpAttributes attrs;
    attrs.items["rank"] = static_cast<int64_t>(rank);
    attrs.items["rank_size"] = static_cast<int64_t>(rankSize);
    attrs.items["use_shmem"] = static_cast<int64_t>(0);

    auto result = ops::all_reduce(attrs, x);
    int y_id = result.id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = compiler.buildLaunchPlan(graph, compileOpts);

    size_t x_size = static_cast<size_t>(m * n);
    std::vector<bfloat16> hostX(x_size);
    std::vector<bfloat16> hostY(x_size);

    for (size_t i = 0; i < hostX.size(); i++) {
        float val = static_cast<float>((i % 20) + 1) / 2.0f;
        hostX[i] = bfloat16(val);
    }

    BufferManager<> bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.bindOpHandles();

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " object=" << h.objectPath
                  << " type=" << h.type
                  << " tilingDataSize=" << h.tilingDataSize
                  << std::endl;
    }

    std::cout << "Calling aclrtLaunchMega..." << std::endl;
    int mega_ret = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    "./callbacks/libdefault_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    std::cout << "aclrtLaunchMega returned " << mega_ret << std::endl;

    aclrtSynchronizeStream(stm);

    bufferManager.copyFromTensor(hostY.data(), y_id);

    std::vector<float> hostY_expected(x_size);
    for (size_t i = 0; i < x_size; i++) {
        hostY_expected[i] = static_cast<float>(hostX[i]);
    }

    int err_cnt = 0;
    const float rtol = 1e-2f;
    const float atol = 1e-3f;

    std::cout << "=== Verification ===" << std::endl;
    for (size_t i = 0; i < x_size; i++) {
        float expected = hostY_expected[i];
        float actual = static_cast<float>(hostY[i]);

        float abs_err = std::abs(actual - expected);
        float rel_err = (expected != 0) ? abs_err / std::abs(expected) : abs_err;

        if (abs_err > atol && rel_err > rtol) {
            if (err_cnt < 5) {
                std::cout << "At " << i << " expected=" << expected
                          << " actual=" << actual
                          << " abs_err=" << abs_err << std::endl;
            }
            err_cnt++;
        }
    }

    std::cout << "First 10 output values:" << std::endl;
    for (int i = 0; i < 10 && i < static_cast<int>(hostY.size()); i++) {
        std::cout << "  [" << i << "] = " << static_cast<float>(hostY[i])
                  << " (expected " << hostY_expected[i] << ")" << std::endl;
    }

    if (err_cnt == 0) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " values out of tolerance" << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
