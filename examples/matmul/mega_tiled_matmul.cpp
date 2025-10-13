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

#include "prof_utils.h"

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
    const char *fn = "tiled_matmul";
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
    void *A, *B, *C;
    uint64_t m = std::stoi(argv[3]), n = std::stoi(argv[4]), k = std::stoi(argv[5]);
    uint64_t tm = std::stoi(argv[6]), tn = std::stoi(argv[7]); // the shape of out tile

    // Currently, it can only perform aclrtLaunchMega once
    int warm_up = 1, test_num = 0;

    std::vector<fp16_t> hostA(m * k), hostB(k * n), hostC(m * n);
    // fill matrix with random values
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostB, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * m * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * m * sizeof(uint16_t), hostB.data(),
                          k * m * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    struct MatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        uint64_t TM, TN;
    };
    MatmulArgs args{A, B, C, m, n, m, tm, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(k), int(n)});

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B},
                      std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
                      std::vector<TileInfo>{TileInfo{int(tm), int(tn)}},
                      fn, target_obj.c_str(),
                      &args, sizeof(MatmulArgs), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);

    converter.addOp(matmulNode);

    converter.process();

    std::vector<OpHandle> op = converter.generateOpHandles();
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    // warm up
    for(int i = 0; i < warm_up; i++) {
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        std::cout<<"mega done"<<std::endl;
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "mega sync done" << std::endl;
    }

    // test performance
    for(int i = 0; i < test_num; i++){
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // check result with a stride of 16
    check_gemm_sampled<fp16_t>(hostA, hostB, hostC, m, n, k);

    // report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}