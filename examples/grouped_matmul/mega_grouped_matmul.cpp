#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>

#include "megakernel.h"

#include "build_tile_graph.h"
#include "data_pack.h"

using std::cout;
using std::endl;

#include "help_funcs.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main(int argc, char* argv[])
{
    if (argc != 8) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    const char *fn = "tiled_grouped_matmul";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // prepare input data
    void *A, *B, *C, *groupList;
    uint64_t m = std::stoi(argv[3]), n = std::stoi(argv[4]), k = std::stoi(argv[5]);
    uint64_t problemCnt = std::stoi(argv[6]), tileN = std::stoi(argv[7]);

    std::vector<fp16_t> hostA(m * k), hostB(k * n * problemCnt), hostC(m * n);
    // fill matrix with random values
    fill_random<fp16_t>(hostA, -1.0f, 1.0f);
    fill_random<fp16_t>(hostB, -1.0f, 1.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);
    std::vector<int64_t> hostGroupList = GenerateGroupList<int64_t>(m, problemCnt);

    for (int i = 0; i < problemCnt; ++i) {
        std::cout << hostGroupList[i] << " ";
    }
    std::cout << "\n";

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * problemCnt * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * problemCnt * sizeof(uint16_t), hostB.data(),
                          k * n * problemCnt * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&groupList, problemCnt * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(groupList, problemCnt * sizeof(int64_t), hostGroupList.data(),
                          problemCnt * sizeof(int64_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    struct GroupedMatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        void* groupList;
        uint64_t tileN;
        uint64_t expertNum;
    };
    GroupedMatmulArgs args{A, B, C, m, n, k, groupList, tileN, problemCnt};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(problemCnt), int(k), int(n)});

    auto inputGroupListNode = std::make_shared<InputNode>(groupList,
                              std::vector<int>{int(problemCnt)});

    int averageRowPerTile = int(m) / problemCnt;
    assert(
        m % problemCnt == 0 &&
        "Currently, grouped matmul only supports cases where M is evenly divisible by problemCnt."
    );

    std::cout << "A: " << A << std::endl;
    std::cout << "B: " << B << std::endl;
    std::cout << "C: " << C << std::endl;

    auto groupedMatmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B, groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
                      int(m * ((n + tileN - 1) / tileN)),
                      fn, target_obj.c_str(),
                      &args, sizeof(GroupedMatmulArgs), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);
    converter.addInputNode(inputGroupListNode);

    converter.addOp(groupedMatmulNode);

    converter.process();

    std::vector<OpHandle> op = converter.generateOpHandles();
    auto readyTiles = converter.buildReadyList();
    for(auto tile: readyTiles){
        std::cout << tile << " ";
    }
    std::cout << "\n";
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();
    std::cout << "ready tiles: " << ctx.readyTilesSize << "\n";

    // perform
    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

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

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}