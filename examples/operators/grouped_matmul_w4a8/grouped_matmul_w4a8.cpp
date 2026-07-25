#include "blade.h"
#include "megakernel.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_grouped_matmul_w4a8.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstdio>
#include <fstream>

#define ACL_CHECK(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);             \
        }                                                                                   \
    } while (0)

// ============================================================================
// Helper: generate an even groupList in cumsum format
// Distributes M rows evenly across numGroups experts
// ============================================================================
static std::vector<int32_t> generateEvenGroupList(int M, int numGroups) {
    std::vector<int32_t> groupList(numGroups);
    int base = M / numGroups;
    int remainder = M % numGroups;
    int cumulative = 0;
    for (int i = 0; i < numGroups; i++) {
        cumulative += base + (i < remainder ? 1 : 0);
        groupList[i] = cumulative;
    }
    return groupList;
}

// ============================================================================
// Golden computation: grouped_matmul_w4a8 Y = A * B in 2D flat layout
// Works for both up_gate and down variants — the math is identical.
// A is row-major [M, K], each expert e uses rows [groupList[e-1]..groupList[e]-1]
// B is column-major [K, N] per expert, stored as [numGroups, K, N]
// Y is row-major [M, N] in 2D flat layout indexed by groupList
// ============================================================================
static void computeGoldenUpGate(
    const std::vector<bfloat16>& hostA,
    const std::vector<bfloat16>& hostBColMajor,
    std::vector<bfloat16>& hostGolden,
    int M, int K, int N, int numGroups,
    const std::vector<int32_t>& hostGroupList)
{
    size_t inGroupOffsetA = 0;
    for (int e = 0; e < numGroups; e++) {
        int32_t currentM = (e == 0) ? hostGroupList[e] : hostGroupList[e] - hostGroupList[e - 1];
        size_t expertOutBase = (e == 0) ? 0 : static_cast<size_t>(hostGroupList[e - 1]) * N;
        for (int i = 0; i < currentM; i++) {
            for (int j = 0; j < N; j++) {
                float accumulator = 0;
                for (int kk = 0; kk < K; kk++) {
                    // B[e] is column-major [K, N]: element (kk, j) at offset j*K + kk
                    accumulator += (float)hostA[inGroupOffsetA + i * K + kk]
                                 * (float)hostBColMajor[e * K * N + j * K + kk];
                }
                hostGolden[expertOutBase + i * N + j] = (bfloat16)accumulator;
            }
        }
        inGroupOffsetA += currentM * K;
    }
}


template <class ElementResult, class ElementCompare>
std::vector<uint64_t> CompareData(
    const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect, uint32_t computeNum)
{
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = computeNum < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < result.size(); ++i) {
        ElementCompare actualValue = static_cast<ElementCompare>(result[i]);
        ElementCompare expectValue = expect[i];
        ElementCompare diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}


/**
 * Function for read file.
 */
inline bool ReadFile(const std::string& filePath, void* buffer, size_t bufferSize)
{
    if (buffer == nullptr) {
        printf("Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }

    // Open file
    std::ifstream fd(filePath, std::ios::binary);
    if (!fd) {
        printf("Open file failed. path = %s.\n", filePath.c_str());
        return false;
    }

    // Load file data in buffer
    std::filebuf* buf = fd.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        printf("File %s size is 0\n", filePath.c_str());
        return false;
    }
    if (size > bufferSize) {
        printf("File %s size is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char*>(buffer), size);
    return true;
}

// ============================================================================
// Run a single grouped_matmul test case
// X is 2D [M, K], W is [numGroups, N, K], groupList is [numGroups+1]
// ============================================================================
static int runGroupedMatmulTest(
    int M, int K, int N, int numGroups, int tileN,
    const std::vector<int32_t>& groupList,
    aclrtStream stream, int deviceId)
{
    using namespace mk;

    std::cout << "\n=== Test (up_gate): M=" << M << " K=" << K << " N=" << N
              << " numGroups=" << numGroups << " tileN=" << tileN << " ===" << std::endl;

    // Print groupList for debugging
    std::cout << "groupList: ";
    for (int i = 0; i < numGroups; i++) std::cout << groupList[i] << " ";
    std::cout << "[" << M << "]" << std::endl;

    // // ---- Prepare host data ----

    uint32_t problemCount = (uint32_t)numGroups;
    uint32_t m = (uint32_t)M;
    uint32_t n = (uint32_t)N;
    uint32_t k = (uint32_t)K;

    static constexpr uint32_t SIZE_MAGNIFICATION = 2;
    using ElementGroupList = int64_t;
    // data size(len * sizeof(element))
    size_t sizeA = m * k;
    size_t sizeB = problemCount * k * n / SIZE_MAGNIFICATION;
    size_t sizeMxScaleA = m * 8;
    size_t sizeMxScaleB = n * 8 * problemCount;
    size_t sizeC = m * n * 2;
    size_t sizeBias = n;
    size_t sizeGroupList = problemCount * sizeof(ElementGroupList);
    // size_t sizeWorkspace;

    // debug code:
    // std::cout<<sizeA<<","<<sizeB<<","<<sizeMxScaleA<<","<<sizeMxScaleB<<","<<sizeC<<","<<sizeBias<<std::endl;
    // 65536,65536,2048,4096,131072,256

    // host
    std::vector<int8_t> hostA(sizeA);
    std::vector<int8_t> hostB(sizeB);
    std::vector<int8_t> hostMxScaleA(sizeMxScaleA);
    std::vector<int8_t> hostMxScaleB(sizeMxScaleB);
    std::vector<int8_t> hostBias(sizeBias);
    std::vector<ElementGroupList> hostGroupList(sizeGroupList);

    std::vector<op::fp16_t> hostC(m * n);

    static const std::string kDataRoot = "../../../examples/operators/grouped_matmul_w4a8/data";

    std::vector<float> hostGolden(m * n);
    std::string outputFileName = kDataRoot + "/golden/expected_data.bin";
    ReadFile(outputFileName, hostGolden.data(), sizeof(float) * hostGolden.size());

    // file read
    if (!ReadFile(kDataRoot + "/input/a_8.bin", hostA.data(), sizeA)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/input/b_4.bin", hostB.data(), sizeB)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/input/a_scale.bin", hostMxScaleA.data(), sizeMxScaleA)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/input/b_scale.bin", hostMxScaleB.data(), sizeMxScaleB)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/input/group_list.bin", hostGroupList.data(), sizeGroupList)) {
        return 1;
    }

    // device
    uint8_t* deviceGroupList{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceGroupList), sizeGroupList, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(
        aclrtMemcpy(deviceGroupList, sizeGroupList, hostGroupList.data(), sizeGroupList, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceMxScaleA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceMxScaleA), sizeMxScaleA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceMxScaleA, sizeMxScaleA, hostMxScaleA.data(), sizeMxScaleA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceMxScaleB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceMxScaleB), sizeMxScaleB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceMxScaleB, sizeMxScaleB, hostMxScaleB.data(), sizeMxScaleB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    
    printf("1deviceA ptr =%p\n", deviceA);
    printf("1deviceB ptr =%p\n", deviceB);
    printf("1deviceGroupList ptr =%p\n", deviceGroupList);
    printf("1deviceMxScaleA ptr =%p\n", deviceMxScaleA);
    printf("1deviceMxScaleB ptr =%p\n", deviceMxScaleB);
    printf("1deviceC ptr =%p\n", deviceC);

    // ---- Build graph ----
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {numGroups, N, K}, DType::BF16).pool(MemoryPool::External).addr(deviceB);
    GraphTensor groupListTensor = gb.tensor("groupList", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(deviceGroupList);
    GraphTensor deviceMxScaleATensor = gb.tensor("deviceMxScaleA", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(deviceMxScaleA);
    GraphTensor deviceMxScaleBTensor = gb.tensor("deviceMxScaleB", {numGroups + 1}, DType::I32).pool(MemoryPool::External).addr(deviceMxScaleB);

    OpAttributes gmmAttrs;
    gmmAttrs.items["num_experts"] = static_cast<int64_t>(numGroups);
    gmmAttrs.items["tile_n"] = static_cast<int64_t>(tileN);

    auto grouped_mm = mk::ops::tiled_grouped_matmul_w4a8(gmmAttrs, inputA, inputB, groupListTensor,deviceMxScaleATensor,deviceMxScaleBTensor);
    grouped_mm.pool(MemoryPool::External).addr(deviceC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan(graph, compileOpts);

    // Print op handle info for debugging
    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize;
        if (h.tilingDataSize > 0) {
            auto* args = h.tilingDataAs<mk::operators::GroupedMatmulOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numGroups=" << args->numGroups ;
        }
        std::cout << std::endl;
    }

    // ---- Buffer management and launch ----
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.updateTensorAddress("B", deviceB);
    bufferManager.updateTensorAddress("groupList", deviceGroupList);
    bufferManager.updateTensorAddress("deviceMxScaleA", deviceMxScaleA);
    bufferManager.updateTensorAddress("deviceMxScaleB", deviceMxScaleB);

    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 2, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        aclrtFree(deviceB);
        aclrtFree(deviceGroupList);
        aclrtFree(deviceMxScaleA);
        aclrtFree(deviceMxScaleB);
        return 1;
    }

    aclError syncErr = aclrtSynchronizeStream(stream);
    if (syncErr != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << syncErr << std::endl;
        aclrtFree(deviceB);
        aclrtFree(deviceGroupList);
        aclrtFree(deviceMxScaleA);
        aclrtFree(deviceMxScaleB);
        return 1;
    }

    // ---- Copy result and compare ----
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, deviceC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<uint64_t> errorIndices = CompareData(hostC, hostGolden, k);
    if (errorIndices.empty()) {
        std::cout << "Compare success !!!!!" << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;

        for (uint32_t i = 0; i < 10; ++i) {
            std::cout << "Index: " << errorIndices[i] << " npu:" << (float)hostC[errorIndices[i]]
                      << " cpu:" << hostGolden[errorIndices[i]] << std::endl;
        }

        std::cout << std::endl;

        for (uint32_t i = 0; i < 20; ++i) {
            std::cout << "Index: " << i << " npu:" << (float)hostC[i] << " cpu:" << hostGolden[i] << std::endl;
        }

        uint32_t* hostAInt = reinterpret_cast<uint32_t*>(hostA.data());
        uint32_t* hostBInt = reinterpret_cast<uint32_t*>(hostB.data());
        uint32_t* hostMxScaleAInt = reinterpret_cast<uint32_t*>(hostMxScaleA.data());
        uint32_t* hostMxScaleBInt = reinterpret_cast<uint32_t*>(hostMxScaleB.data());
        for (uint32_t i = 0; i < 10; ++i) {
            std::cout << "index: " << i << " hostA: " << hostAInt[i] << " hostB: " << hostBInt[i]
                      << " hostMxScaleA: " << hostMxScaleAInt[i] << " hostMxScaleB: " << hostMxScaleBInt[i]
                      << std::endl;
        }
    }
    // bufferManager.copyFromTensor(hostC.data(), grouped_mm.id());

    // // Compare only the valid 2D flat positions [0, M*N-1].
    // // The kernel writes output in 2D flat layout within the 3D tensor buffer.
    // // Positions beyond M*N are unused and may contain uninitialized device memory.

    std::cout << "First 5 output values: ";
    for (size_t i = 0; i < 5; i++) {
        std::cout << (float)hostC[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "First 5 golden values: ";
    for (size_t i = 0; i < 5; i++) {
        std::cout << (float)hostGolden[i] << " ";
    }
    std::cout << std::endl;

    // ---- Cleanup device memory ----
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceGroupList));
    ACL_CHECK(aclrtFree(deviceMxScaleA));
    ACL_CHECK(aclrtFree(deviceMxScaleB));
    return 0;

}


// ============================================================================
// Main: run multiple test cases covering N-splitting scenarios
// ============================================================================
int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    int failures = 0;

    // =======================================================================
    // Section 1: Basic N-splitting scenarios (original tests)
    // =======================================================================

    // -----------------------------------------------------------------------
    // Test 1: No N-split (tileN = N, single N-tile per expert)
    // N=256, tileN=256 -> 1 N-tile per expert, total tiles = numGroups * 1
    // -----------------------------------------------------------------------
    {
        const int M = 256, K = 256, N = 256, numGroups = 2, tileN = 256;
        std::vector<int32_t> groupList = {4, 8};
        failures += runGroupedMatmulTest(M, K, N, numGroups, tileN, groupList, stm, deviceId);
    }


    // ---- Summary ----
    std::cout << "\n============================================" << std::endl;
    if (failures == 0) {
        std::cout << "ALL TESTS PASSED" << std::endl;
    } else {
        std::cout << failures << " TEST(S) FAILED" << std::endl;
    }
    std::cout << "============================================" << std::endl;

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return failures;
}
