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
#include "tiling/tiling.h"

using std::cout;
using std::endl;

#include "prof_utils.h"

#include "utils.h"
#include "fp16_t.h"
using fp16_t = op::fp16_t;

#ifndef ROW
#define ROW 3500
#endif

#ifndef COL
#define COL 128
#endif


#define sizeK 8


#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);


bool compareTensors(const std::vector<fp16_t>& hostB, const std::vector<fp16_t>& hostC) {
    // 检查大小是否相同
    if (hostB.size() != hostC.size()) {
        std::cout << "❌ Size mismatch: hostB=" << hostB.size() 
                  << ", hostC=" << hostC.size() << std::endl;
        return false;
    }
    
    // 快速memcmp比较
    if (memcmp(hostB.data(), hostC.data(), hostB.size() * sizeof(fp16_t)) == 0) {
        std::cout << "✅ Tensors are identical" << std::endl;
        return true;
    }
    
    // 找出第一个不匹配的位置
    for (size_t i = 0; i < hostB.size(); ++i) {
        if (hostB[i] != hostC[i]) {
            std::cout << "❌ First mismatch at index " << i 
                      << ": hostB=" << static_cast<float>(hostB[i]) 
                      << ", hostC=" << static_cast<float>(hostC[i]) 
                      << std::endl;
            return false;
        }
    }
    
    return true;
}

void printMoeGatingTopKSoftmaxPerfTilingData(const MoeGatingTopKSoftmaxPerfTilingData& data) {
    std::cout << "tilingKey: " << data.tilingKey << std::endl;
    std::cout << "row: " << data.row << std::endl;
    std::cout << "col: " << data.col << std::endl;
    std::cout << "colBytesAlign: " << data.colBytesAlign << std::endl;
    std::cout << "colAlign: " << data.colAlign << std::endl;
    std::cout << "k: " << data.k << std::endl;
    std::cout << "kAlign: " << data.kAlign << std::endl;
    std::cout << "blockNum: " << data.blockNum << std::endl;
    std::cout << "blockFormer: " << data.blockFormer << std::endl;
    std::cout << "blockTail: " << data.blockTail << std::endl;
    std::cout << "ubLoopOfFormerBlock: " << data.ubLoopOfFormerBlock << std::endl;
    std::cout << "ubLoopOfTailBlock: " << data.ubLoopOfTailBlock << std::endl;
    std::cout << "ubFormer: " << data.ubFormer << std::endl;
    std::cout << "ubTailOfFormerBlock: " << data.ubTailOfFormerBlock << std::endl;
    std::cout << "ubTailOfTailBlock: " << data.ubTailOfTailBlock << std::endl;
    std::cout << "topKValuesMask: " << data.topKValuesMask << std::endl;
    std::cout << "topKIndicesMask: " << data.topKIndicesMask << std::endl;
    std::cout << "bufferElemSize: " << data.bufferElemSize << std::endl;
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
    const char *fn = "moe_gating_topk_softmax";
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
    void *data[4];
    int topk = 8;
    void* k = &topk;

    // Currently, it can only perform aclrtLaunchMega once
    int warm_up = 1, test_num = 1;
    aclrtEvent evStart = nullptr, evStop = nullptr;
    CHECK_ACL(aclrtCreateEvent(&evStart));
    CHECK_ACL(aclrtCreateEvent(&evStop));

    std::vector<fp16_t> hostA(ROW * COL);
    std::vector<fp16_t> hostB(ROW * sizeK);
    std::vector<fp16_t> hostC(ROW * sizeK);
    // fill matrix with random values
    //fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    ReadFile("/home/l30075062/npu_input.bin", hostA.data(), ROW * COL * sizeof(fp16_t));
    ReadFile("/home/l30075062/topk_weights.bin", hostC.data(), ROW * sizeK * sizeof(uint16_t));

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  ROW * COL * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[0], ROW * COL * sizeof(uint16_t), hostA.data(),
                          ROW * COL * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&data[1],  ROW * sizeK * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[2],  ROW * sizeK * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[3],  ROW * sizeK * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // prepare args for op and pass to opHandle

    MoeGatingTopKSoftmaxPerfTilingData tilingData = DoOpTiling(ROW, COL, sizeK, 98304, 20);
    MoeGatingTopKSoftmaxPerfParamsHost params {
        data[0],
        data[1],
        data[2],
        data[3],
        tilingData
    };
    printMoeGatingTopKSoftmaxPerfTilingData(tilingData);
    // create opHandle
    // OpHandle op[] = {
    //         {
    //                 .kernel_name = fn,
    //                 .obj_name = target_obj.c_str(),
    //                 .args = &params,
    //                 .args_size = sizeof(params),
    //                 .type = 1,
    //         }
    // };

    // 准备callback的数据
    // 将tiling等信息定义为attribute
    // tensor信息定义为data
    // 依赖构建仅需要data
    auto inputANode = std::make_shared<InputNode>(params.in0,
                      std::vector<int>{ROW * COL});
    
    // 在debug阶段也可以使用如下构建方式，使得依赖图和计分板更加可读
    // auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
    //                   std::vector<std::string>{},
    //                   std::vector<int>{int(seq_len), int(hidden_size)}, 
    //                   TileInfo(int(seq_len), int(hidden_size)));
 
    auto inputBNode = std::make_shared<InputNode>(k, 
                      std::vector<int>{1});

    std::vector<std::vector<int>> outputShapes = {
        {ROW, sizeK},
        {ROW, sizeK},
        {ROW, sizeK}
    };

 
    auto moeTopkNode = std::make_shared<OpNode>(std::vector<void*>{params.out0,params.out1,params.out2}, /*OpType::MATMUL,*/
                      std::vector<void*>{params.in0, k},
                      outputShapes,
                      std::vector<TileInfo>{TileInfo{int(tilingData.blockFormer), sizeK},TileInfo{int(tilingData.blockFormer), sizeK},TileInfo{int(tilingData.blockFormer), sizeK}},
                      "moe_gating_topk_softmax","moe_gating_topk_softmax.o",
                      &params, sizeof(params), 1);
 
    // TODO：索引计算拓展到多维
    OpGraphTileConverter moeTopkConverter;
 
    moeTopkConverter.addInputNode(inputANode);
    moeTopkConverter.addInputNode(inputBNode);
    
    moeTopkConverter.addOp(moeTopkNode);
 
    moeTopkConverter.process();
 
    // ffnConverter.printResults();
 
    std::vector<OpHandle> op = moeTopkConverter.generateOpHandles();
    auto ctx = moeTopkConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    // warm up
    for(int i = 0; i < warm_up; i++) {
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        std::cout<<"mega done"<<std::endl;
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "mega sync done" << std::endl;
    }

    // test performance
    std::vector<double> time_list;
    for(int i = 0; i < test_num; i++){
        CHECK_ACL(aclrtRecordEvent(evStart, stm));
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtRecordEvent(evStop, stm));
        CHECK_ACL(aclrtSynchronizeEvent(evStop));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, evStart, evStop));
        time_list.push_back(static_cast<double>(ms));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostB.data(), ROW * sizeK * sizeof(uint16_t), data[1], ROW * sizeK * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    compareTensors(hostB, hostC);
    // WriteFile("hostB.bin", hostB.data(), ROW * sizeK * sizeof(uint16_t));

    // check result with a stride of 16
    //swiglu_forward<fp16_t>(hostA, hostC, M, N);

//    report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyEvent(evStart));
    CHECK_ACL(aclrtDestroyEvent(evStop));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    // std::cout << "finish" << std::endl;
    return 0;
}


