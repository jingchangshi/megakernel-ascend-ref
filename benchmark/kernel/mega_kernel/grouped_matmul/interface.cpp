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

void AllocateSpaceMegagrouped_matmulbfloat16(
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

void LaunchMegagrouped_matmulbfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes,
    uint32_t testCycleTimes
)
{

    void *A = devicePtrs[0], *B = devicePtrs[1], *groupList = devicePtrs[2], *C = devicePtrs[3];

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2], problemCnt = shapes[3];
    uint64_t tn = tileShapes[0];

    CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    //--- 初始化megakernel上下文 ---//
    const char *fn = "tiled_grouped_matmul";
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

    std::vector<OpHandle> op = converter.generateOpHandles();
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    // perform
    std::string libcb_path = exeDir + "/../examples/grouped_matmul/libcb.so";

    for (uint32_t i = 0; i < testCycleTimes; ++i) {
        CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    
}

void CheckResultMegagrouped_matmulbfloat16(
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

REGISTER_MEGA_KERNEL_FUNCS(grouped_matmul, bfloat16);