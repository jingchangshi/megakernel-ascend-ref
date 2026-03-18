#include <vector>
#include <iostream>
#include <acl/acl.h>
#include "bfloat16.h"
#include "build_tile_graph.h"
#include "utils/help_funcs.h"
#include "../../../include/acl_check.h"
#include "../../../include/kernel_dispatcher.h"
#include "../../../include/utils.h"
#include "../../../include/host_datatype.h"

using bfloat16 = op::bfloat16;

void AllocateSpaceMegapreload_async_grouped_matmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2], problemCnt = shapes[3];

    std::vector<bfloat16> hostA(m * k), hostB(k * n * problemCnt), hostC(m * n);
    // fill matrix with random values
    fill_random<bfloat16>(hostA, -1.0f, 1.0f);
    fill_random<bfloat16>(hostB, -1.0f, 1.0f);
    fill_random<bfloat16>(hostC, 0.0f, 0.0f);
    std::vector<int32_t> hostGroupList = GenerateGroupList<int32_t>(m, problemCnt);

    // malloc gm and perform memcpy
    void *A, *B, *C, *groupList;
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * problemCnt * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * problemCnt * sizeof(uint16_t), hostB.data(),
                          k * n * problemCnt * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&groupList, problemCnt * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(groupList, problemCnt * sizeof(int32_t), hostGroupList.data(),
                          problemCnt * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    hostDatas.emplace_back(std::move(hostA));
    hostDatas.emplace_back(std::move(hostB));
    hostDatas.emplace_back(std::move(hostC));
    hostDatas.emplace_back(std::move(hostGroupList));

    devicePtrs.push_back(A);
    devicePtrs.push_back(B);
    devicePtrs.push_back(groupList);
    devicePtrs.push_back(C);
}

void LaunchMegapreload_async_grouped_matmulbfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes,
    uint32_t testCycleTimes
)
{

    void *A = devicePtrs[0], *B = devicePtrs[1], *groupList = devicePtrs[2], *C = devicePtrs[3];

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2], problemCnt = shapes[3];
    uint64_t tn = n; // 测试1个tile的情况
    
    uint64_t l1m = tileShapes[0], l1n = tileShapes[1], l1k = tileShapes[2];
    uint64_t uintflag = tileShapes[3], shufflek = tileShapes[4];
    uint64_t preloadstages = tileShapes[5];
    uint64_t l1stages = tileShapes[6], l0astages = tileShapes[7], l0bstages = tileShapes[8], l0cstages = tileShapes[9];
    std::string s = "tiled_grouped_matmul_" +
                    std::string("l1m") + std::to_string(l1m) + "_" +
                    std::string("l1n") + std::to_string(l1n) + "_" +
                    std::string("l1k") + std::to_string(l1k) + "_" +
                    std::string("unitflag") + (uintflag == 1 ? "true" : "false") + "_" +
                    std::string("shufflek") + (shufflek == 1 ? "true" : "false") + "_" +
                    std::string("preloadstages") + std::to_string(preloadstages) + "_" +
                    std::string("l1stages") + std::to_string(l1stages) + "_" +
                    std::string("l0astages") + std::to_string(l0astages) + "_" +
                    std::string("l0bstages") + std::to_string(l0bstages) + "_" +
                    std::string("l0cstages") + std::to_string(l0cstages);

    //--- 初始化megakernel上下文 ---//

    std::cout << "kernel name: " << s << std::endl;
    const char *fn = strdup(s.c_str());
    std::string exeDir = GetExecutableDir();
    std::string target_obj = exeDir + "/../examples/grouped_matmul/tiled_grouped_matmul_op.o";

    // prepare args for op and pass to opHandle
    struct GroupedMatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        void* groupList;
        uint64_t tn;
    };
    GroupedMatmulArgs args{A, B, C, m, n, k, groupList, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(problemCnt), int(k), int(n)});

    auto inputGroupListNode = std::make_shared<InputNode>(groupList,
                              std::vector<int>{int(problemCnt)});

    auto groupedMatmulNode = std::make_shared<OpNode>(std::vector<void*>{C}, OpType::GROUPEDMATMUL,
                      std::vector<void*>{A, B, groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
                      int(problemCnt * ((n + tn - 1) / tn)), /* 行方向按照专家维度切分 */
                      fn, target_obj.c_str(),
                      &args, sizeof(GroupedMatmulArgs), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);
    converter.addInputNode(inputGroupListNode);

    converter.addOp(groupedMatmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    auto ctx = converter.buildDepCbCtx();
    // ctx.groupList = groupList;
    void* cbData = ctx.serialize();

    // perform
    std::string libcb_path = exeDir + "/../examples/grouped_matmul/libcb.so";

    void *cleanCacheA, *cleanCacheB, *cleanCacheC, *cleanCacheGroupList;
    CHECK_ACL(aclrtMalloc(&cleanCacheA, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheA, m * k * sizeof(uint16_t), A,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheB,  k * n * problemCnt * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheB, k * n * problemCnt * sizeof(uint16_t), B,
                          k * n * problemCnt * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheC,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(cleanCacheC, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    CHECK_ACL(aclrtMalloc(&cleanCacheGroupList, problemCnt * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheGroupList, problemCnt * sizeof(int32_t), groupList,
                          problemCnt * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    for (uint32_t i = 0; i < testCycleTimes; ++i) {
        // clean the l2 cache
        CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), cleanCacheA,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(B, k * n * problemCnt * sizeof(uint16_t), cleanCacheB,
                          k * n * problemCnt * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), cleanCacheC,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(groupList, problemCnt * sizeof(int32_t), cleanCacheGroupList,
                          problemCnt * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    CHECK_ACL(aclrtFree(cleanCacheA));
    CHECK_ACL(aclrtFree(cleanCacheB));
    CHECK_ACL(aclrtFree(cleanCacheC));
    CHECK_ACL(aclrtFree(cleanCacheGroupList));
}

void CheckResultMegapreload_async_grouped_matmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{

    auto &hostA         = std::get<std::vector<bfloat16>>(hostDatas[0]);
    auto &hostB         = std::get<std::vector<bfloat16>>(hostDatas[1]);
    auto &hostC         = std::get<std::vector<bfloat16>>(hostDatas[2]);
    auto &hostGroupList = std::get<std::vector<int32_t>>(hostDatas[3]);

    void *C = devicePtrs[3];
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> hostGolden(m * n);
    computeGroupedMatmul(hostA, hostB, hostGolden, m, n, k, hostGroupList);

    std::vector<uint64_t> errorIndices = CompareData(hostC, hostGolden, k, m * n);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }
}


bool CheckTileShapeMegapreload_async_grouped_matmulbfloat16(
    const std::vector<uint64_t>& shape,
    const std::vector<uint64_t>& tileShape
)
{
    uint64_t m = shape[0], n = shape[1], k = shape[2];
    uint64_t l1m = tileShape[0], l1n = tileShape[1], l1k = tileShape[2];
    uint64_t uintflag = tileShape[3], shufflek = tileShape[4];
    uint64_t preloadstages = tileShape[5];
    uint64_t l1stages = tileShape[6], l0astages = tileShape[7], l0bstages = tileShape[8], l0cstages = tileShape[9];

    static const std::unordered_map<int, int> L1K_TO_L0K = {
        {2048, 512},
        {1024, 256},
        {768,  192},
        {512,  128},
        {384,  96},
        {256,  64},
        {128,  32},
        {64,   16},
    };

    uint64_t l0m = l1m, l0n = l1n, l0k = L1K_TO_L0K.at(l1k);

    if (preloadstages > l1stages ||
        l1stages*(l1m*l1k+l1k*l1n)*sizeof(uint16_t) > 512 * 1024 ||
        l0astages*l0m*l0k*sizeof(uint16_t) > 64*1024 ||
        l0bstages*l0k*l0n*sizeof(uint16_t) > 64*1024 ||
        l0cstages*l0m*l0n*sizeof(float) > 128*1024 ||
        l1m > m || l1n > n || l1k > k
    ) 
        return false;

    return true;
}

REGISTER_MEGA_KERNEL_FUNCS(preload_async_grouped_matmul, bfloat16);