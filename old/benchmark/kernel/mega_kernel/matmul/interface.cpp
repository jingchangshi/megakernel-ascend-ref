#include <vector>
#include <unistd.h>
#include <limits.h>
#include <acl/acl.h>
#include "fp16_t.h"
#include "build_tile_graph.h"
#include "prof_utils.h"
#include "../../../include/acl_check.h"
#include "../../../include/kernel_dispatcher.h"
#include "../../../include/utils.h"
#include "../../../include/host_datatype.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

void AllocateSpaceMegamatmulfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    std::vector<fp16_t> hostA(m * k), hostB(k * n), hostC(m * n);
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostB, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);

    void *A, *B, *C;
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), hostB.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    hostDatas.emplace_back(std::move(hostA));
    hostDatas.emplace_back(std::move(hostB));
    hostDatas.emplace_back(std::move(hostC));

    devicePtrs.push_back(A);
    devicePtrs.push_back(B);
    devicePtrs.push_back(C);
}

void LaunchMegamatmulfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes,
    uint32_t testCycleTimes
)
{
    void *A = devicePtrs[0], *B = devicePtrs[1], *C = devicePtrs[2]; 

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];
    uint64_t tm = tileShapes[0], tn = tileShapes[1];

    CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    //--- 初始化megakernel上下文 ---//
    
    std::string s = "tiled_matmul";
    const char *fn = strdup(s.c_str());
    std::string exeDir = GetExecutableDir();
    std::string target_obj = exeDir + "/../examples/matmul/tiled_matmul_op.o";

    struct MatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        uint64_t TM, TN;
    };
    MatmulArgs args{A, B, C, m, n, k, tm, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(k), int(n)});

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B},
                      std::vector<std::vector<int>>{{int(m), int(n)}},
                      ((m + tm - 1) / tm) * ((n + tn - 1) / tn),
                      fn, target_obj.c_str(),
                      &args, sizeof(args), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);

    converter.addOp(matmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    //--- 测试性能 ---//
    std::string libcb_path = exeDir + "/../examples/matmul/libmatmul_cb.so";

    void *cleanCacheA, *cleanCacheB, *cleanCacheC, *cleanCacheGroupList;
    CHECK_ACL(aclrtMalloc(&cleanCacheA, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheA, m * k * sizeof(uint16_t), A,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheB,  k * n  * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheB, k * n * sizeof(uint16_t), B,
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheC,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(cleanCacheC, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    for (uint32_t i = 0; i < testCycleTimes; ++i) {
        // clean the l2 cache
        CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), cleanCacheA,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), cleanCacheB,
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), cleanCacheC,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

        CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    CHECK_ACL(aclrtFree(cleanCacheA));
    CHECK_ACL(aclrtFree(cleanCacheB));
    CHECK_ACL(aclrtFree(cleanCacheC));
}

void CheckResultMegamatmulfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{

    auto &hostA         = std::get<std::vector<fp16_t>>(hostDatas[0]);
    auto &hostB         = std::get<std::vector<fp16_t>>(hostDatas[1]);
    auto &hostC         = std::get<std::vector<fp16_t>>(hostDatas[2]);

    void *C = devicePtrs[2];
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    check_gemm_sampled<fp16_t>(hostA, hostB, hostC, m, n, k);
}

bool CheckTileShapeMegamatmulfloat16(
    const std::vector<uint64_t>& shape,
    const std::vector<uint64_t>& tileShape
)
{
    return true;
}


void AllocateSpaceMegamatmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    std::vector<bfloat16> hostA(m * k), hostB(k * n), hostC(m * n);
    fill_random<bfloat16>(hostA, -5.0f, 5.0f);
    fill_random<bfloat16>(hostB, -5.0f, 5.0f);
    fill_random<bfloat16>(hostC, 0.0f, 0.0f);

    void *A, *B, *C;
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), hostB.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    hostDatas.emplace_back(std::move(hostA));
    hostDatas.emplace_back(std::move(hostB));
    hostDatas.emplace_back(std::move(hostC));

    devicePtrs.push_back(A);
    devicePtrs.push_back(B);
    devicePtrs.push_back(C);
}

void LaunchMegamatmulbfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes,
    uint32_t testCycleTimes
)
{
    void *A = devicePtrs[0], *B = devicePtrs[1], *C = devicePtrs[2]; 

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];
    uint64_t tm = tileShapes[0], tn = tileShapes[1];

    CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    //--- 初始化megakernel上下文 ---//

    std::string s = "tiled_matmul";
    const char *fn = strdup(s.c_str());
    std::string exeDir = GetExecutableDir();
    std::string target_obj = exeDir + "/../examples/matmul/tiled_matmul_op.o";

    struct MatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        uint64_t TM, TN;
    };
    MatmulArgs args{A, B, C, m, n, k, tm, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(k), int(n)});

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B},
                      std::vector<std::vector<int>>{{int(m), int(n)}},
                      ((m + tm - 1) / tm) * ((n + tn - 1) / tn),
                      fn, target_obj.c_str(),
                      &args, sizeof(args), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);

    converter.addOp(matmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    //--- 测试性能 ---//
    std::string libcb_path = exeDir + "/../examples/matmul/libmatmul_cb.so";

    void *cleanCacheA, *cleanCacheB, *cleanCacheC, *cleanCacheGroupList;
    CHECK_ACL(aclrtMalloc(&cleanCacheA, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheA, m * k * sizeof(uint16_t), A,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheB,  k * n  * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCacheB, k * n * sizeof(uint16_t), B,
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCacheC,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(cleanCacheC, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    for (uint32_t i = 0; i < testCycleTimes; ++i) {
        // clean the l2 cache
        CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), cleanCacheA,
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), cleanCacheB,
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), cleanCacheC,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE));

        CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    CHECK_ACL(aclrtFree(cleanCacheA));
    CHECK_ACL(aclrtFree(cleanCacheB));
    CHECK_ACL(aclrtFree(cleanCacheC));
}

void CheckResultMegamatmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{

    auto &hostA         = std::get<std::vector<bfloat16>>(hostDatas[0]);
    auto &hostB         = std::get<std::vector<bfloat16>>(hostDatas[1]);
    auto &hostC         = std::get<std::vector<bfloat16>>(hostDatas[2]);

    void *C = devicePtrs[2];
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    check_gemm_sampled<bfloat16>(hostA, hostB, hostC, m, n, k);
}

bool CheckTileShapeMegamatmulbfloat16(
    const std::vector<uint64_t>& shape,
    const std::vector<uint64_t>& tileShape
)
{
    return true;
}

REGISTER_MEGA_KERNEL_FUNCS(matmul, float16);
REGISTER_MEGA_KERNEL_FUNCS(matmul, bfloat16);