#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <math.h>
#include <memory>

#include "megakernel.h"
#include "data_pack.h"
#include "build_tile_graph.h"
#include "tiling/moe_compute_expert_tokens_tiling.h"

using std::cout;
using std::endl;
using std::string;

#include "prof_utils.h"


#include "fp16_t.h"
using fp16_t = op::fp16_t;

#ifndef MatrixM
#define MatrixM 8
#endif

#ifndef MatrixN
#define MatrixN 1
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
    const char *fn = "moe_compute_expert_tokens";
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
    void *data[3];
    uint64_t M = 8;
    int inputExpertNum = 128;
    void* ExpertNum = &inputExpertNum;
    // Currently, it can only perform aclrtLaunchMega once
    int warm_up = 1, test_num = 1;
    aclrtEvent evStart = nullptr, evStop = nullptr;
    CHECK_ACL(aclrtCreateEvent(&evStart));
    CHECK_ACL(aclrtCreateEvent(&evStop));

    std::vector<uint32_t> hostA{4,  15,  44,  73,  74,  77, 107, 126};
    std::vector<uint32_t> hostC(128);
    // fill matrix with random values
//    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<uint32_t>(hostC, 0, 0);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  M * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[0], M * sizeof(uint32_t), hostA.data(),
                          M * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&data[1],  128 * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[1], 128 * sizeof(uint32_t), hostC.data(), 128, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    MoeComputeExpertTokensTilingData tilingData;
    std::vector<int64_t> inShape {8};
//    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
//    uint32_t Tiling4MoeComputeExpertTokens(std::vector<uint32_t> inShape,
//                                           int32_t numOfExpert,
//                                           MoeComputeExpertTokensTilingData &tilingData,
//                                           uint32_t tileCount)
    TileOps::Tiling4MoeComputeExpertTokens(inShape, 128, tilingData, 20);
//    std::cout << " in addr " << tilingData.inData << "\n"
//              << " out addr " << tilingData.outData << "\n"
//              << "tilingData.rowLen " << tilingData.rowLen << "\n"
//              << "tilingData.colLen " << tilingData.colLen << "\n"
//              << "tilingData.rowLenPerTile " <<tilingData.rowLenPerTile << "\n"
//              << "tilingData.colLenPerTile " <<tilingData.colLenPerTile << "\n"
//              << "tilingData.tileNumPerLine " <<tilingData.tileNumPerLine << "\n"
//              << "tilingData.basicRowLen " <<tilingData.basicRowLen << "\n"
//              << "tilingData.basicColLen " <<tilingData.basicColLen << "\n"
//              << "tilingData.dataType " <<tilingData.dataType << "\n"
//              << std::endl;
    tilingData.inData = data[0];
    tilingData.outData = data[1];
    CHECK_ACL(aclrtMalloc(&data[2],  tilingData.userWorkspaceSize * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    tilingData.ws = data[2];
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

        // 准备callback的数据
    // 将tiling等信息定义为attribute
    // tensor信息定义为data
    // 依赖构建仅需要data
    auto inputANode = std::make_shared<InputNode>(tilingData.inData,
                      std::vector<int>{int(M)});
    
    // 在debug阶段也可以使用如下构建方式，使得依赖图和计分板更加可读
    // auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
    //                   std::vector<std::string>{},
    //                   std::vector<int>{int(seq_len), int(hidden_size)}, 
    //                   TileInfo(int(seq_len), int(hidden_size)));

    auto inputBNode = std::make_shared<InputNode>(ExpertNum, 
                      std::vector<int>{1});

    auto moeComputeExpertTokensNode = std::make_shared<OpNode>(tilingData.outData, /*OpType::MATMUL,*/
                      std::vector<void*>{tilingData.inData, ExpertNum},
                      std::vector<int>{128}, 
                      TileInfo{128, 1});

    // TODO：索引计算拓展到多维
    OpGraphTileConverter moeComputeConverter;

    moeComputeConverter.addInputNode(inputANode);
    moeComputeConverter.addInputNode(inputBNode);
    
    moeComputeConverter.addOp(moeComputeExpertTokensNode);

    moeComputeConverter.process();

    // ffnConverter.printResults();

    auto tileGraph = moeComputeConverter.getDependencyGraph();
    auto scoreboard = moeComputeConverter.getScoreboard();
    auto opRanges = moeComputeConverter.getOpRanges();

    auto readyTiles = moeComputeConverter.buildReadyList();

    // std::vector<OpHandle> op = ffnConverter.generateOpHandles();

    // ffnConverter.printTileList(readyTiles);

    DepCbCtx ctx;
    ctx.opNum = moeComputeConverter.getOpNum();
    ctx.opRangesSize = opRanges.size();
    ctx.opRanges = (DepCbCtx::OpRange_*)malloc(sizeof(DepCbCtx::OpRange_) * ctx.opRangesSize);
    // ctx不需要维度信息
    for(int i = 0; i < ctx.opRangesSize; i++){
        ctx.opRanges[i].baseIndex = opRanges[i].baseIndex;
        ctx.opRanges[i].totalTiles = opRanges[i].totalTiles;
    }
    ctx.scoreboard = scoreboard.data();
    ctx.scoreboardSize = scoreboard.size();
    ctx.row_ptr = tileGraph.row_ptr.data();
    ctx.row_ptrSize = tileGraph.row_ptr.size();
    ctx.col_indices = tileGraph.col_indices.data();
    ctx.col_indicesSize = tileGraph.col_indices.size();
    ctx.readyTiles = readyTiles.data();
    ctx.readyTilesSize = readyTiles.size();

    void* cbData = ctx.serialize();


    // warm up
    for(int i = 0; i < warm_up; i++) {
        CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        std::cout<<"mega done"<<std::endl;
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "mega sync done" << std::endl;
    }

    // test performance
    std::vector<double> time_list;
    for(int i = 0; i < test_num; i++){
        CHECK_ACL(aclrtRecordEvent(evStart, stm));
        CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtRecordEvent(evStop, stm));
        CHECK_ACL(aclrtSynchronizeEvent(evStop));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, evStart, evStop));
        time_list.push_back(static_cast<double>(ms));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    std::vector<uint32_t> result{0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                                 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
                                 3, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
                                 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                                 7, 7, 7, 7, 7, 7, 8, 8};
    CHECK_ACL(aclrtMemcpy(hostC.data(), 128 * sizeof(uint32_t), data[1],
                          128 * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < 128; i ++) {
        if (hostC[i] != result[i]) {
            std::cout << "index " << i << " data " << hostC[i] << std::endl;
        }
    }
    std::cout << " ok " << std::endl;


    // check result with a stride of 16
//    swiglu_forward<fp16_t>(hostA, hostC, M, N);

//    report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyEvent(evStart));
    CHECK_ACL(aclrtDestroyEvent(evStop));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}