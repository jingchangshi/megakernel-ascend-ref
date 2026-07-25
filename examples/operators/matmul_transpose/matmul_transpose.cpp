#include "blade.h"
#include "megakernel.h"
#include "logger.h"

#include "bfloat16.h"
using bfloat16 = op::bfloat16;

#include "register_matmul_transpose.h"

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
// inline bool ReadFile(const std::string& filePath, void* buffer, size_t bufferSize)
// {
//     if (buffer == nullptr) {
//         printf("Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
//         return false;
//     }

//     // Open file
//     std::ifstream fd(filePath, std::ios::binary);
//     if (!fd) {
//         printf("Open file failed. path = %s.\n", filePath.c_str());
//         return false;
//     }

//     // Load file data in buffer
//     std::filebuf* buf = fd.rdbuf();
//     size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
//     if (size == 0) {
//         printf("File %s size is 0\n", filePath.c_str());
//         return false;
//     }
//     if (size > bufferSize) {
//         printf("File %s size is larger than buffer size.\n", filePath.c_str());
//         return false;
//     }
//     buf->pubseekpos(0, std::ios::in);
//     buf->sgetn(static_cast<char*>(buffer), size);
//     return true;
// }

bool ReadFile(const std::string& filePath, void* buffer, size_t bufferSize) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return false;
    }

    std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    // 关键校验：如果文件比 vector 空间还大，绝对不能全读进去！
    if (fileSize > bufferSize) {
        std::cerr << "Error: File size (" << fileSize 
                  << " bytes) exceeds buffer capacity (" << bufferSize << " bytes)!" << std::endl;
        return false; // 或者只读取 bufferSize 字节：fileSize = bufferSize;
    }

    if (!file.read(static_cast<char*>(buffer), fileSize)) {
        std::cerr << "Failed to read file content!" << std::endl;
        return false;
    }

    return true;
}

// ============================================================================
// Run a single grouped_matmul_up_gate test case
// X is 2D [M, K], W is [numGroups, N, K], groupList is [numGroups+1]
// ============================================================================
static int runGroupedMatmulTest(
    int M, int K, int N, int batchCount,
    aclrtStream stream, int deviceId)
{
    using namespace mk;

    std::cout << "\n=== Test : M=" << M << " K=" << K << " N=" << N
              << " batchCount=" << batchCount << " ===" << std::endl;


    // // ---- Prepare host data ----

    uint32_t problemCount = (uint32_t)batchCount;
    uint32_t m = (uint32_t)M;
    uint32_t n = (uint32_t)N;
    uint32_t k = (uint32_t)K;

    static constexpr uint32_t SIZE_MAGNIFICATION = 2;
    using ElementGroupList = int64_t;
    // data size(len * sizeof(element))
    size_t sizeA = problemCount * m * k * 2;
    size_t sizeB = problemCount * k * n * 2;
    size_t sizeC = problemCount * m * n * 2;

    // host
    std::vector<int8_t> hostA(sizeA);
    std::vector<int8_t> hostB(sizeB);

    std::vector<op::fp16_t> hostC(problemCount * m * n);

    static const std::string kDataRoot = "../../../examples/operators/matmul_transpose/data";

    std::cout << " problemCount * m * n is:" << problemCount * m * n << " ";
    std::vector<float> hostGolden(problemCount * m * n);
    std::string outputFileName = kDataRoot + "/golden.bin";
    ReadFile(outputFileName, hostGolden.data(), sizeof(float) * hostGolden.size());

    // file read
    if (!ReadFile(kDataRoot + "/a.bin", hostA.data(), sizeA)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/b.bin", hostB.data(), sizeB)) {
        return 1;
    }

    // device
    uint8_t* deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t* deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    
    printf("1deviceA ptr =%p\n", deviceA);
    printf("1deviceB ptr =%p\n", deviceB);
    printf("1deviceC ptr =%p\n", deviceC);

    // ---- Build graph ----
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", { M, (int)problemCount, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {(int)problemCount, N, K}, DType::BF16).pool(MemoryPool::External).addr(deviceB);

    OpAttributes gmmAttrs;
    auto grouped_mm = mk::ops::tiled_matmul_transpose(gmmAttrs, inputA, inputB);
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
            auto* args = h.tilingDataAs<mk::operators::MatmulTransposeOpArgs>();
            std::cout << " M=" << args->M << " N=" << args->N << " K=" << args->K
                      << " numBatchs=" << args->numBatchs;
        }
        std::cout << std::endl;
    }

    // ---- Buffer management and launch ----
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.updateTensorAddress("B", deviceB);

    bufferManager.bindOpHandles();

    aclError launchErr = aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stream,
        compileOpts.mega_kernel_home + "/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true);

    if (launchErr != ACL_SUCCESS) {
        std::cerr << "aclrtLaunchMega failed: " << launchErr << std::endl;
        aclrtFree(deviceB);
        return 1;
    }

    aclError syncErr = aclrtSynchronizeStream(stream);
    if (syncErr != ACL_SUCCESS) {
        std::cerr << "aclrtSynchronizeStream failed: " << syncErr << std::endl;
        aclrtFree(deviceB);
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
        for (uint32_t i = 0; i < 10; ++i) {
            std::cout << "index: " << i << " hostA: " << hostAInt[i] << " hostB: " << hostBInt[i]
                      << std::endl;
        }
    }
    bufferManager.copyFromTensor(hostC.data(), grouped_mm.id());

    // Compare only the valid 2D flat positions [0, M*N-1].
    // The kernel writes output in 2D flat layout within the 3D tensor buffer.
    // Positions beyond M*N are unused and may contain uninitialized device memory.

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
    std::cout << "\n=========================1===================" << std::endl;
    // ---- Cleanup device memory ----
    ACL_CHECK(aclrtFree(deviceB));
    std::cout << "\n==========================2==================" << std::endl;
    return 0;

}


// ============================================================================
// Main: run multiple test cases covering N-splitting scenarios
// ============================================================================
int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 3;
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
    
    const int M = 256, K = 256, N = 256, batchCount = 2;
    failures += runGroupedMatmulTest(M, K, N, batchCount, stm, deviceId);
    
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
