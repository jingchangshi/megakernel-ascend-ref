#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <tuple>

#include "megakernel.h"

#include "build_tile_graph.h"
#include "data_pack.h"

using std::cout;
using std::endl;

#define KB (1ULL << 10)
#define MB (1ULL << 20)
#define GB (1ULL << 30)

#include "prof_utils.h"

#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

using DataType = bfloat16;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

using MatmulShape = std::tuple<int, int, int>;

int main(int argc, char* argv[])
{
    if (argc != 9) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    std::string fn(argv[3]);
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
    void *A, *B, *C, *cleanCache;
    uint64_t m = std::stoi(argv[4]), n = std::stoi(argv[5]), k = std::stoi(argv[6]);
    uint64_t tm = std::stoi(argv[7]), tn = std::stoi(argv[8]); // the shape of out tile

    int warm_up = 3, test_num = 10;

    std::vector<DataType> hostA(m * k), hostB(k * n), hostC(m * n);
    std::vector<uint8_t> hostCleanCache(192 * MB, 1);
    // fill matrix with random values
    fill_random<DataType>(hostA, -5.0f, 5.0f);
    fill_random<DataType>(hostB, -5.0f, 5.0f);
    fill_random<DataType>(hostC, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), hostB.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&cleanCache, 192 * MB, ACL_MEM_MALLOC_HUGE_FIRST));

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

    std::cout << "value: " << ((m + tm - 1) / tm) * ((n + tn - 1) / tn) << std::endl;
    std::cout << "factor: " << ((m + tm - 1) / tm) << std::endl;
    std::cout << "factor: " << ((n + tn - 1) / tn) << std::endl;
    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B},
                      std::vector<std::vector<int>>{{int(m), int(n)}},
                      ((m + tm - 1) / tm) * ((n + tn - 1) / tn),
                      fn.c_str(), target_obj.c_str(),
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

    // warm up
    for(int i = 0; i < warm_up; i++){
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // test
    for(int i = 0; i < test_num; i++){
        std::cout << "In the " << i << "-th process!" << std::endl;
        // clean the cache
        CHECK_ACL(aclrtMemcpy(cleanCache, 192 * MB, hostCleanCache.data(),
                          192 * MB, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // check result with a stride of 16
    check_gemm_sampled<DataType>(hostA, hostB, hostC, m, n, k);

    // report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
