#include "atrt/atrt.h"
#include "core/megakernel.h"
#include "util/logger.h"

#include "operators/moe_compute_expert_tokens/register_moe_compute_expert_tokens.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 64;
    int64_t numExperts = 8;
    int64_t k = 2;
    int64_t sortedExpertLen = numTokens * k;


    GraphTensor sorted_experts = gb.tensor("sortedExperts", {sortedExpertLen}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor num_expert = gb.tensor("numExpert", {numExperts}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {16 * 1024 * 1024 / 4}, DType::I32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["num_experts"] = std::vector<int64_t>{numExperts};
    attrs.items["k"] = std::vector<int64_t>{k};
    attrs.items["tile_count"] = std::vector<int64_t>{24};

    auto op_result = gb.addOpWithShapeInfer("moe_compute_expert_tokens", "moe_cet",
        {sorted_experts.id(), num_expert.id(), workspace.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    std::vector<int32_t> hostSortedExperts(sortedExpertLen);
    std::vector<int32_t> hostOut(numTokens * numTokens, 0);

    for (int64_t i = 0; i < sortedExpertLen; i++) {
        hostSortedExperts[i] = static_cast<int32_t>(i / (sortedExpertLen / numExperts));
    }

    std::vector<int32_t> expectedOut(numExperts, 0);
    int32_t prefixSum = 0;
    for (int64_t e = 0; e < numExperts; e++) {
        int32_t count = 0;
        for (int64_t i = 0; i < sortedExpertLen; i++) {
            if (hostSortedExperts[i] == static_cast<int32_t>(e)) {
                count++;
            }
        }
        prefixSum += count;
        expectedOut[e] = prefixSum;
    }

    std::vector<int32_t> hostNumExpert(numExperts, 0);
    std::vector<int32_t> hostWorkspace(16 * 1024 * 1024 / 4, 0);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("sortedExperts", hostSortedExperts.data());
    bufferManager.copyToTensor("numExpert", hostNumExpert.data());
    bufferManager.copyToTensor("workspace", hostWorkspace.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    24, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    int out_id = op_result.output(0);
    bufferManager.copyFromTensor(hostOut.data(), op_result.output(0));

    std::cout << "=== MoeComputeExpertTokens Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << std::endl;

    std::cout << "Expected output (prefix sum of expert token boundaries):" << std::endl;
    for (int64_t e = 0; e < numExperts; e++) {
        std::cout << "  expert[" << e << "] = " << expectedOut[e] << std::endl;
    }

    std::cout << "Actual output:" << std::endl;
    for (int64_t e = 0; e < numExperts; e++) {
        std::cout << "  expert[" << e << "] = " << hostOut[e] << std::endl;
    }

    int err_cnt = 0;
    for (int64_t e = 0; e < numExperts; e++) {
        if (hostOut[e] != expectedOut[e]) {
            std::cout << "MISMATCH at expert " << e << ": expected=" << expectedOut[e]
                      << " actual=" << hostOut[e] << std::endl;
            err_cnt++;
        }
    }

    if (err_cnt == 0) {
        std::cout << "Accuracy verification passed!" << std::endl;
    } else {
        std::cout << "Accuracy failed: " << err_cnt << " experts out of tolerance" << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return err_cnt ? 1 : 0;
}
