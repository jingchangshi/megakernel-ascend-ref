#include <iostream>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <runtime/runtime/kernel.h>

#include "blade.h"
#include "megakernel.h"

#include "register_matmulA5_w4a8.h"
#include "print_callback/print_callback.h"

#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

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
        std::cerr << "Failed to open file: " << filePath << std::endl;
        std::cerr << "Error: File size (" << fileSize 
                  << " bytes) exceeds buffer capacity (" << bufferSize << " bytes)!" << std::endl;
        return false; // 或者只读取 bufferSize 字节：fileSize = bufferSize;
    }

    if (!file.read(static_cast<char*>(buffer), fileSize)) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        std::cerr << "Failed to read file content!" << std::endl;
        return false;
    }

    return true;
}

template <uint32_t ALIGN, typename T>
constexpr T RoundUp(const T& val)
{
    static_assert(ALIGN != 0, "ALIGN must not be 0");
    return (val + ALIGN - 1) / ALIGN * ALIGN;
}

int main() {
    using namespace mk;

    // prepare the device
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclrtStream stm = nullptr;

    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    const int M = 256, K = 256, N = 256, batchCount = 5;

    // uint32_t problemCount = (uint32_t)batchCount;
    uint32_t m = (uint32_t)M;
    uint32_t n = (uint32_t)N;
    uint32_t k = (uint32_t)K;

    static constexpr uint32_t SIZE_MAGNIFICATION = 2;

    size_t lenMxScaleA = m * 8 * batchCount;
    size_t lenMxScaleB = n * 8 * batchCount;

    size_t sizeA = batchCount * m * k;//fp8
    size_t sizeB = batchCount * static_cast<size_t>(RoundUp<32>(k)) * static_cast<size_t>(RoundUp<16>(n)) / SIZE_MAGNIFICATION;//fp4
    size_t sizeC = batchCount * m * n * 2;//half
    size_t sizeMxScaleA = lenMxScaleA;
    size_t sizeMxScaleB = lenMxScaleB;

    std::vector<int8_t> hostA(sizeA);
    std::vector<int8_t> hostB(sizeB);
    std::vector<int8_t> hostMxScaleA(lenMxScaleA);
    std::vector<int8_t> hostMxScaleB(lenMxScaleB);
    std::vector<half> hostC(batchCount * m * n);

    static const std::string kDataRoot = "../../../examples/operators/matmulA5_w4a8/data";

    std::cout << " batchCount * m * n is:" << batchCount * m * n << " ";
    std::vector<float> hostGolden(batchCount * m * n);
    std::string outputFileName = kDataRoot + "/expected_data.bin";
    ReadFile(outputFileName, hostGolden.data(), sizeof(float) * hostGolden.size());

    // file read
    if (!ReadFile(kDataRoot + "/a_8.bin", hostA.data(), sizeA)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/b_4.bin", hostB.data(), sizeB)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/a_scale.bin", hostMxScaleA.data(), sizeMxScaleA)) {
        return 1;
    }
    if (!ReadFile(kDataRoot + "/b_scale.bin", hostMxScaleB.data(), sizeMxScaleB)) {
        return 1;
    }

    // malloc the external npu memory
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
    printf("1deviceMxScaleA ptr =%p\n", deviceMxScaleA);
    printf("1deviceMxScaleB ptr =%p\n", deviceMxScaleB);
    printf("deviceC ptr =%p\n", deviceC);

    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {batchCount, M, K}, DType::BF16).pool(MemoryPool::External).addr(deviceA);
    GraphTensor inputB = gb.tensor("B", {batchCount, K, N}, DType::BF16).pool(MemoryPool::External).addr(deviceB);
    GraphTensor deviceMxScaleATensor = gb.tensor("MxScaleA", {(int)lenMxScaleA}, DType::BF16).pool(MemoryPool::External).addr(deviceMxScaleA);
    GraphTensor deviceMxScaleBTensor = gb.tensor("MxScaleB", {(int)lenMxScaleB}, DType::BF16).pool(MemoryPool::External).addr(deviceMxScaleB);


    auto mm1 = ops::matmulA5_w4a8(inputA, inputB, deviceMxScaleATensor, deviceMxScaleBTensor);
    mm1.pool(MemoryPool::External).addr(deviceC);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    // printf("MEGA_KERNEL_HOME = %s\n", compileOpts.mega_kernel_home.c_str());
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph, compileOpts);

    // debug
    TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    mk::dumpTileGraph(plan.tileGraph, std::cout, opts);

    // 自填充自定义信息
    plan.ctx.totalTiles = 0;

    // 显存管理
    BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存

    bufferManager.updateTensorAddress("A", deviceA); // 提供外部指针
    bufferManager.updateTensorAddress("B", deviceB); // 提供外部指针
    bufferManager.updateTensorAddress("MxScaleA", deviceMxScaleA); // 提供外部指针
    bufferManager.updateTensorAddress("MxScaleB", deviceMxScaleB); // 提供外部指针
    bufferManager.bindOpHandles();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        compileOpts.mega_kernel_home + "/libprint_callback.so", 
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true));

    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));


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

        size_t elementsPerBatch = static_cast<size_t>(m) * n;
        std::vector<uint64_t> batchErrorCounts(batchCount, 0);
        for (uint64_t index : errorIndices) {
            size_t batchIdx = index / elementsPerBatch;
            if (batchIdx < batchErrorCounts.size()) {
                ++batchErrorCounts[batchIdx];
            }
        }
        for (uint32_t batchIdx = 0; batchIdx < batchCount; ++batchIdx) {
            std::cerr << "Batch " << batchIdx << " error count: " << batchErrorCounts[batchIdx] << std::endl;
        }
    }

    // bufferManager.copyFromTensor(hostResult.data(), mm1.id()); // 获取输出
    // int err_cnt = 0;
    // for(int i = 0; i < 128 * 256; i++){
    //     if((float)hostResult[i] != 512.0f) {
    //         err_cnt++;
    //     }
    // }

    // if(!err_cnt){
    //     std::cout << "Successed" << std::endl;
    // }
    // else{
    //     std::cout << "The value is " << (float)hostResult[0] << std::endl;
    //     std::cout << "The value is " << (float)hostResult[1] << std::endl;
    //     std::cout << "The value is " << (float)hostResult[2] << std::endl;
    //     std::cout << "The value is " << (float)hostResult[3] << std::endl;
    //     std::cout << "Total error count is " << err_cnt << std::endl;
    // }

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());
    return 0;
}
