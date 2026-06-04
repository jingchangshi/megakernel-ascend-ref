#include "atrt/atrt.h"
#include "core/megakernel.h"
#include "util/logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "operators/grouped_matmul/register_grouped_matmul.h"
#include "operators/grouped_matmul/op_kernel/help_funcs.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    const int M = 16;
    const int K = 128;
    const int N = 256;
    const int numGroups = 4;

    std::cout << "Testing grouped_matmul_up_gate: M=" << M << " N=" << N << " K=" << K
              << " numGroups=" << numGroups << std::endl;

    std::vector<bfloat16> hostA(M * K);
    std::vector<bfloat16> hostBColMajor(numGroups * K * N);
    std::vector<int32_t> hostGroupList(numGroups + 1);
    for (int i = 0; i < M * K; i++) hostA[i] = (bfloat16)(i % 256);
    for (int i = 0; i < numGroups * K * N; i++) hostBColMajor[i] = (bfloat16)0.5f;
    auto groupList = GenerateGroupList<int32_t>(M, numGroups);
    for (int i = 0; i < numGroups; i++) hostGroupList[i] = groupList[i];
    hostGroupList[numGroups] = M;
    std::vector<bfloat16> hostBNZ;
    convertGroupedColMajorBToNZ(hostBColMajor, hostBNZ, N, K, numGroups);
    size_t bNzSizeBytes = hostBNZ.size() * sizeof(bfloat16);
    void* bDevicePtr = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&bDevicePtr, bNzSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(bDevicePtr, bNzSizeBytes, hostBNZ.data(), bNzSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    size_t groupListBytes = hostGroupList.size() * sizeof(int32_t);
    void* groupListDevicePtr = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&groupListDevicePtr, groupListBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(groupListDevicePtr, groupListBytes, hostGroupList.data(), groupListBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {numGroups, K, N}, DType::BF16).pool(MemoryPool::External).addr(bDevicePtr);
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(groupListDevicePtr);


    // Pass N, K, num_experts via attrs since B shape doesn't encode them
    OpAttributes gmmAttrs;
    gmmAttrs.items["N"] = static_cast<int64_t>(N);
    gmmAttrs.items["K"] = static_cast<int64_t>(K);
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);

    auto grouped_mm = mk::ops::tiled_grouped_matmul_up_gate(gmmAttrs, inputA, inputB, groupListTensor);
    int result = grouped_mm.id();

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " object=" << h.objectPath
                  << " type=" << h.type
                  << " tilingDataSize=" << h.tilingDataSize;
        if (h.tilingDataSize > 0) {
            auto* args = h.tilingDataAs<mk::operators::GroupedMatmulOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numGroups=" << args->numGroups << " TN=" << args->TN;
        }
        std::cout << std::endl;
    }

    // Compute golden result
    // Output shape is [numGroups, M, N] - each expert produces M rows of N columns
    size_t outputSize = numGroups * M * N;
    std::vector<bfloat16> hostResult(outputSize);
    std::vector<bfloat16> hostGolden(outputSize, bfloat16(0));
    std::vector<bfloat16> hostGolden2D(M * N, bfloat16(0));
    computeGroupedMatmul(hostA, hostBNZ, hostGolden2D, M, N, K, hostGroupList);
    // Replicate: each expert produces the same result since B is identical
    for (int e = 0; e < numGroups; e++) {
        for (int i = 0; i < M * N; i++) {
            hostGolden[e * M * N + i] = hostGolden2D[i];
        }
    }

    // Debug: check golden values
    std::cout << "groupList values: ";
    for (int i = 0; i <= numGroups; i++) std::cout << hostGroupList[i] << " ";
    std::cout << std::endl;
    std::cout << "hostA[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostA[i] << " ";
    std::cout << std::endl;
    std::cout << "hostGolden[0..4]: ";
    for (int i = 0; i < 5; i++) std::cout << (float)hostGolden[i] << " ";
    std::cout << std::endl;

    BufferManager bufferManager(plan);
    bufferManager.allocate();

    // Copy A (internal tensor, managed by BufferManager)
    bufferManager.copyToTensor("A", hostA.data());

    // B and groupList are External tensors with pre-allocated device memory
    bufferManager.updateTensorAddress("B", bDevicePtr);
    bufferManager.updateTensorAddress("groupList", groupListDevicePtr);

    bufferManager.bindOpHandles();

    std::cout << "Launching aclrtLaunchMega..." << std::endl;
    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        return 1;
    }
    std::cout << "aclrtLaunchMega returned " << launchErr << std::endl;

    aclError syncErr = aclrtSynchronizeStream(stm);
    std::cout << "aclrtSynchronizeStream returned " << syncErr << std::endl;
    if (syncErr != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream FAILED with error: " << syncErr << std::endl;
        return 1;
    }

    bufferManager.copyFromTensor(hostResult.data(), grouped_mm.id());

    auto errorIndices = CompareData(hostResult, hostGolden, outputSize, outputSize);

    std::cout << "First 5 output values: ";
    for (size_t i = 0; i < 5 && i < outputSize; i++) {
        std::cout << (float)hostResult[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "First 5 golden values: ";
    for (size_t i = 0; i < 5 && i < outputSize; i++) {
        std::cout << (float)hostGolden[i] << " ";
    }
    std::cout << std::endl;

    if (errorIndices.empty()) {
        std::cout << "SUCCESS" << std::endl;
    } else {
        std::cout << "FAILED with " << errorIndices.size() << " errors" << std::endl;
        std::cout << "First few error indices: ";
        for (size_t i = 0; i < std::min(size_t(5), errorIndices.size()); i++) {
            std::cout << errorIndices[i] << " ";
        }
        std::cout << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtFree(bDevicePtr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtFree(groupListDevicePtr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return errorIndices.empty() ? 0 : 1;
}
