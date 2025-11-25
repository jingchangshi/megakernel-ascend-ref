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

#include "build_tile_graph.h"
#include "data_pack.h"

#include "tiling/swiglu_forward_tiling.h"
#include "tiling/swiglu_forward_backward_common_tiling.h"

using std::cout;
using std::endl;

#include "prof_utils.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                            \
    do {                                                                        \
        aclError __ret = x;                                                     \
        if (__ret != ACL_ERROR_NONE) {                                          \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                       \
    } while (0);
using namespace TileOps;

// 前向传播
template <typename TA, typename TB>
void swiglu_forward(const std::vector<TA> &input,   // 输入张量指针
                    const std::vector<TB> &output,  // 输入张量指针
                    int M, int N,
                    float beta = 1.0f,  // Swish激活参数β，默认为1.0
                    float rtol = 1.0f / 256.0f, int max_report = 10)
{
    const int col = N / 2;
    int reported = 0;
    long long checked = 0;
    auto as_float = [](auto v) {
        return static_cast<float>(v);
    };
    // 并行处理所有元素（实际实现中应使用并行化优化）
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < col; ++j) {
            // 分割输入为A和B两部分
            const TA a = input[i * N + j];
            const TA b = input[i * N + col + j];

            // 计算Swish(A) = A * σ(βA)
            const TA swish_a = as_float(a) * (1.0f / (1.0f + expf(-beta * as_float(a))));

            // 计算输出元素：Swish(A) * B
            float ref = as_float(swish_a) * as_float(b);
            uint32_t idxC = i * col + j;
            float got = as_float(output[idxC]);
            float err = std::abs(got - ref);
            float tol = rtol * std::abs(ref);
            if (err > tol) {
                if (reported < max_report) {
                    std::cout << "["
                              << "swiglu "
                              << "] Mismatch at (" << i << "," << j << ") idx=" << idxC << "  got=" << got
                              << "  ref=" << ref << "  |diff|=" << err << "  tol=" << tol << "\n";
                }
                ++reported;
            }
            ++checked;
        }
    }
}

template <typename T = int32_t>
std::vector<T> GenerateGroupList(uint32_t m, uint32_t problemCnt)
{
    std::vector<T> groupList(problemCnt);
    std::srand(std::time(nullptr));
    for (int i = 0; i < problemCnt - 1; ++i) {
        groupList[i] = rand() % (m + 1);
    }

    // make sure all rows are computed
    groupList[problemCnt - 1] = m;
    std::sort(groupList.begin(), groupList.end());

    return groupList;
}

int main(int argc, char *argv[])
{
    if (argc != 6) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file> m n expertNum\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    int m = std::stoi(argv[3]);
    int n = std::stoi(argv[4]);
    if (n % 2 != 0) {
        fprintf(stderr, "error, col number must be even!\n");
        return EXIT_FAILURE;
    }
    int expertNum = std::stoi(argv[5]);
    const char *fn = "swiglu_forward";
    const char *devIdEnv = std::getenv("DEVICE_ID");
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
    void *inData;
    void *outData;
    void *groupList;

    std::vector<fp16_t> hostInData(m * n);
    std::vector<fp16_t> hostOutData(m * n / 2);
    std::vector<int32_t> hostGroupList = GenerateGroupList(m, expertNum);
    // fill matrix with random values
    fill_random<fp16_t>(hostInData, -5.0f, 5.0f);
    fill_random<fp16_t>(hostOutData, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&inData, m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(inData, m * n * sizeof(uint16_t), hostInData.data(), m * n * sizeof(uint16_t),
                          aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&outData, m * n * sizeof(uint16_t) / 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(outData, m * n * sizeof(uint16_t) / 2, hostOutData.data(), m * n * sizeof(uint16_t) / 2,
                          aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&groupList, expertNum * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(groupList, expertNum * sizeof(uint32_t), hostGroupList.data(), expertNum * sizeof(uint32_t),
                          aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    SwiGluForwardTilingData tilingData;
    std::vector<int64_t> inShape{(int64_t)m, (int64_t)n};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, inData, outData, groupList, dataType, tilingData, 20, -1);
    std::cout << " in addr " << tilingData.inData << "\n"
              << " out addr " << tilingData.outData << "\n"
              << " groupList addr " << tilingData.groupList << "\n"
              << "tilingData.rowLen " << tilingData.rowLen << "\n"
              << "tilingData.colLen " << tilingData.colLen << "\n"
              //   << "tilingData.rowLenPerTile " <<tilingData.rowLenPerTile << "\n"
              << "tilingData.colLenPerTile " << tilingData.colLenPerTile << "\n"
              << "tilingData.tileNumPerLine " << tilingData.tileNumPerLine << "\n"
              << "tilingData.basicRowLen " << tilingData.basicRowLen << "\n"
              << "tilingData.basicColLen " << tilingData.basicColLen << "\n"
              << "tilingData.dataType " << tilingData.dataType << "\n"
              << std::endl;

    auto inputNode = std::make_shared<InputNode>(tilingData.inData,
                                                 std::vector<int>{int(tilingData.rowLen), int(tilingData.colLen)});
    auto groupListNode = std::make_shared<InputNode>(tilingData.groupList,
                                                 std::vector<int>{expertNum});

    auto swigluNode = std::make_shared<OpNode>(std::vector<void *>{tilingData.outData},
                                               std::vector<void *>{tilingData.inData, tilingData.groupList},
                                               std::vector<std::vector<int>>{{int(m), int(n / 2)}}, expertNum, fn,
                                               target_obj.c_str(), &tilingData, sizeof(tilingData), 1);

    OpGraphTileConverter converter;

    converter.addInputNode(inputNode);
    converter.addInputNode(groupListNode);

    converter.addOp(swigluNode);

    converter.process();

    std::vector<OpHandle> op = converter.generateOpHandles();
    auto ctx = converter.buildDepCbCtx();
    void *cbData = ctx.serialize();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    std::cout << "mega done" << std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostOutData.data(), m * n * sizeof(uint16_t) / 2, outData, m * n * sizeof(uint16_t) / 2,
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // check result with a stride of 16
    swiglu_forward<fp16_t>(hostInData, hostOutData, m, n);

    //    report_time_stats(time_list, m, n, K);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
