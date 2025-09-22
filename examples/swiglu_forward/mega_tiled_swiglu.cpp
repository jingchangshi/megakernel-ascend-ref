#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <math.h>

#include "megakernel.h"
#include "tiling/swiglu_forward_tiling.h"
#include "tiling/swiglu_forward_backward_common_tiling.h"

using std::cout;
using std::endl;

#include "prof_utils.h"


#include "fp16_t.h"
using fp16_t = op::fp16_t;

#ifndef MatrixM
#define MatrixM 2048
#endif

#ifndef MatrixN
#define MatrixN 2048
#endif

#ifndef MatrixK
#define MatrixK 2048
#endif


#ifndef MatrixTM
#define MatrixTM 256
#endif

#ifndef MatrixTN
#define MatrixTN 512
#endif

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);
using namespace TileOps;

// 前向传播
template <typename TA, typename TB>
void swiglu_forward(
    const std::vector<TA>& input,   // 输入张量指针
    const std::vector<TB>& output,   // 输入张量指针
    int M,
    int N,
    float beta = 1.0f,     // Swish激活参数β，默认为1.0
    float rtol = 1.0f/256.0f,
    int max_report = 10
) {
    const int col = N / 2;
    int reported = 0;
    long long checked = 0;
    auto as_float = [](auto v) { return static_cast<float>(v); };
    // 并行处理所有元素（实际实现中应使用并行化优化）
    for (int i = 0; i < M; i ++) {
        for (int j = 0; j < col; ++j) {
            // 分割输入为A和B两部分
            const TA a = input[i * N + j];
            const TA b = input[i * N + col + j];

            // 计算Swish(A) = A * σ(βA)
            const TA swish_a = as_float(a) * (1.0f / (1.0f + expf(-beta * as_float(a))));

            // 计算输出元素：Swish(A) * B
            float ref = as_float(swish_a) * as_float(b);
            uint32_t idxC = i * col + j;
            float got = as_float( output[idxC] );
            float err = std::abs(got - ref);
            float tol = rtol * std::abs(ref);
            if (err > tol) {
                if (reported < max_report) {
                    std::cout << "[" << "swiglu " << "] Mismatch at ("
                              << i << "," << j << ") idx=" << idxC
                              << "  got=" << got
                              << "  ref=" << ref
                              << "  |diff|=" << err
                              << "  tol=" << tol << "\n";
                }
                ++reported;
            }
            ++checked;
        }
    }
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    const char *fn = "swiglu_forward";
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
    void *data[2];
    uint64_t M = MatrixM, N = MatrixN;
    // Currently, it can only perform aclrtLaunchMega once
    int warm_up = 1, test_num = 1;
    aclrtEvent evStart = nullptr, evStop = nullptr;
    CHECK_ACL(aclrtCreateEvent(&evStart));
    CHECK_ACL(aclrtCreateEvent(&evStop));

    std::vector<fp16_t> hostA(M * N), hostC(M * N / 2);
    // fill matrix with random values
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  M * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[0], M * N * sizeof(uint16_t), hostA.data(),
                          M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&data[1],  M * N * sizeof(uint16_t) / 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[1], M * N * sizeof(uint16_t) / 2, hostC.data(),
                          M * N * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    SwiGluForwardTilingData tilingData;
    std::vector<int64_t> inShape {(int64_t)M, (int64_t)N};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, data[0], data[1], dataType, tilingData, 20, -1);
    std::cout << " in addr " << tilingData.inData << "\n"
              << " out addr " << tilingData.outData << "\n"
              << "tilingData.rowLen " << tilingData.rowLen << "\n"
              << "tilingData.colLen " << tilingData.colLen << "\n"
              << "tilingData.rowLenPerTile " <<tilingData.rowLenPerTile << "\n"
              << "tilingData.colLenPerTile " <<tilingData.colLenPerTile << "\n"
              << "tilingData.tileNumPerLine " <<tilingData.tileNumPerLine << "\n"
              << "tilingData.basicRowLen " <<tilingData.basicRowLen << "\n"
              << "tilingData.basicColLen " <<tilingData.basicColLen << "\n"
              << "tilingData.dataType " <<tilingData.dataType << "\n"
              << std::endl;
    // create opHandle
    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = &tilingData,
                    .args_size = sizeof(tilingData),
                    .type = 1,
            }
    };


    // warm up
    for(int i = 0; i < warm_up; i++) {
        CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, &tilingData, sizeof(tilingData), 0));
        std::cout<<"mega done"<<std::endl;
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "mega sync done" << std::endl;
    }

    // test performance
    std::vector<double> time_list;
    for(int i = 0; i < test_num; i++){
        CHECK_ACL(aclrtRecordEvent(evStart, stm));
        CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, &tilingData, sizeof(tilingData), 0));
        CHECK_ACL(aclrtRecordEvent(evStop, stm));
        CHECK_ACL(aclrtSynchronizeEvent(evStop));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, evStart, evStop));
        time_list.push_back(static_cast<double>(ms));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), M * N * sizeof(uint16_t) / 2, data[1],
                          M * N * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // check result with a stride of 16
    swiglu_forward<fp16_t>(hostA, hostC, M, N);

//    report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyEvent(evStart));
    CHECK_ACL(aclrtDestroyEvent(evStop));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}


