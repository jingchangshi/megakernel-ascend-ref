#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>

#include "megakernel.h"
#include "data_pack.h"
#include "build_tile_graph.h"

#include "./tiling/norm_and_rope_tiling_data.h"
#include "./tiling/norm_and_rope_tiling.h"

using std::cout;
using std::endl;
using std::string;

#include "helper_funcs.hpp"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

int main(int argc, char* argv[]){

    /* 算子说明：
      1. 当前融合算子仅支持	float16 数据类型
      2. 当前融合算子是针对deepseekv3做的融合优化，因此只对key做了rope操作，后续接MLA
      3. 输入构造需要注意slot_mapping的数据不能有重复值，该输入是用来做内存地址搬运参考的
    */

    if (argc != 2) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path of data file>\n", argv[0]);
        return EXIT_FAILURE;
    }
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./libnorm_rope_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸
    uint64_t input_token_num = 64;
    uint64_t head_num = 1;
    uint64_t head_dim_x = 512;
    uint64_t head_dim_rope = 64;
    uint64_t head_dim_RAC = 576;
    uint64_t rope_hidden_size = head_num * head_dim_rope;
    uint64_t block_num = 193;
    uint64_t block_size = 512;

    // 输入tensor
    std::vector<fp16_t> host0(input_token_num * head_num * head_dim_x); // x
    std::vector<fp16_t> host1(head_dim_x);                              // gamma
    std::vector<fp16_t> host2(input_token_num * rope_hidden_size);      // keyRope
    std::vector<fp16_t> host3(input_token_num * head_dim_rope);         // cos
    std::vector<fp16_t> host4(input_token_num * head_dim_rope);         // sin
    std::vector<int32_t> host5(input_token_num);                        // slotMapping

    // 输出tensor
    std::vector<fp16_t> host_out(block_num * block_size * head_num * head_dim_RAC); // keycacheout

    // 分配显存，并搬移数据
    void* x, *gamma, *key_rope, *cos, *sin, *slot_mapping, *key_cache_out;
    // input
    allocateTensor(host0, x, input_token_num * head_num * head_dim_x);
    allocateTensor(host1, gamma, head_dim_x);
    allocateTensor(host2, key_rope, input_token_num * rope_hidden_size);
    allocateTensor(host3, cos, input_token_num * head_dim_rope);
    allocateTensor(host4, sin, input_token_num * head_dim_rope);
    allocateTensor(host5, slot_mapping, input_token_num);
    std::string data_path = argv[1];
    readFile(data_path + "/x.bin", host0.data(), host0.size() * sizeof(fp16_t));
    copyTensorH2D(host0, x);
    readFile(data_path + "/gamma.bin", host1.data(), host1.size() * sizeof(fp16_t));
    copyTensorH2D(host1, gamma);
    readFile(data_path + "/key_rope.bin", host2.data(), host2.size() * sizeof(fp16_t));
    copyTensorH2D(host2, key_rope);
    readFile(data_path + "/cos.bin", host3.data(), host3.size() * sizeof(fp16_t));
    copyTensorH2D(host3, cos);
    readFile(data_path + "/sin.bin", host4.data(), host4.size() * sizeof(fp16_t));
    copyTensorH2D(host4, sin);
    readFile(data_path + "/slot_mapping_continuous.bin", host5.data(), host5.size() * sizeof(int32_t));
    copyTensorH2D(host5, slot_mapping);

    // printf("\nslot value: \n");
    // for (int64_t i = 0; i < 64; ++i) {
    //     printf("%d, ", host5[i]);
    // }

    // output
    allocateTensor(host_out, key_cache_out, block_num * block_size * head_num * head_dim_RAC);
    fill_random<fp16_t>(host_out, 0.0f, 0.0f);
    copyTensorH2D(host_out, key_cache_out);

    // prepare args
    uint32_t tileNum = 16;
    RmsNormAndRopeAndReshapeAndCacheTilingData norm_rope_args;
    std::vector<int64_t> xShape {(int64_t)input_token_num, (int64_t)head_num, (int64_t)head_dim_x};
    std::vector<int64_t> keyRopeShape {(int64_t)input_token_num, (int64_t)rope_hidden_size};
    std::vector<int64_t> cosShape {(int64_t)input_token_num, (int64_t)head_dim_rope};
    std::vector<int64_t> slotMappingShape {(int64_t)input_token_num};
    RmsNormAndRopeAndReshapeAndCacheTiling(x, gamma, key_rope, cos, sin, slot_mapping, key_cache_out, xShape,
                                            keyRopeShape, cosShape, slotMappingShape, tileNum, norm_rope_args);

    // 可以由converter生成，但是需要修改megakernel文件的结构
    OpHandle op[] = {
        {
            .kernel_name = "rms_norm_and_rope_and_reshape_and_cache_new",
            .obj_name = "norm_rope.o",
            .args = &norm_rope_args,
            .args_size = sizeof(norm_rope_args),
            .type = 1,
        }
    };

    // 准备callback的数据
    // 将tiling等信息定义为attribute
    // tensor信息定义为data
    // 依赖构建仅需要data
    auto inputXNode = std::make_shared<OpNode>(x, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(input_token_num), int(head_num), int(head_dim_x)}, 
                      TileInfo({int(input_token_num), int(head_num), int(head_dim_x)}));
    
    // 在debug阶段也可以使用如下构建方式，使得依赖图和计分板更加可读
    // auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
    //                   std::vector<std::string>{},
    //                   std::vector<int>{int(seq_len), int(hidden_size)}, 
    //                   TileInfo(int(seq_len), int(hidden_size)));

    auto inputGammaNode = std::make_shared<OpNode>(gamma, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(head_dim_x)}, 
                      TileInfo({int(head_dim_x)}));

    auto inputKeyRopeNode = std::make_shared<OpNode>(key_rope, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(input_token_num), int(rope_hidden_size)}, 
                      TileInfo(int(input_token_num), int(rope_hidden_size)));

    auto inputCosNode = std::make_shared<OpNode>(cos, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(input_token_num), int(head_dim_rope)}, 
                      TileInfo(int(input_token_num), int(head_dim_rope)));

    auto inputSinNode = std::make_shared<OpNode>(sin, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(input_token_num), int(head_dim_rope)}, 
                      TileInfo(int(input_token_num), int(head_dim_rope)));
    
    auto inputSlotNode = std::make_shared<OpNode>(slot_mapping, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(input_token_num)}, 
                      TileInfo({int(input_token_num)}));

    auto normRopeNode = std::make_shared<OpNode>(key_cache_out, /*OpType::NormRope,*/
                      std::vector<void*>{x, gamma, key_rope, cos, sin, slot_mapping},
                      std::vector<int>{int(block_num) * int(block_size) * int(head_num), int(head_dim_RAC)}, 
                      TileInfo(int(block_num) * int(block_size) * int(head_num) / tileNum, int(head_dim_RAC))); // (6176, 576)

    // TODO：索引计算拓展到多维
    OpGraphTileConverter ffnConverter;

    ffnConverter.addOp(inputXNode);
    ffnConverter.addOp(inputGammaNode);
    ffnConverter.addOp(inputKeyRopeNode);
    ffnConverter.addOp(inputCosNode);
    ffnConverter.addOp(inputSinNode);
    ffnConverter.addOp(inputSlotNode);
    
    ffnConverter.addOp(normRopeNode);

    ffnConverter.process();

    // ffnConverter.printResults();

    auto tileGraph = ffnConverter.getDependencyGraph();
    auto scoreboard = ffnConverter.getScoreboard();
    auto opRanges = ffnConverter.getOpRanges();

    auto readyTiles = ffnConverter.buildReadyList();

    // std::vector<OpHandle> op = ffnConverter.generateOpHandles();

    // ffnConverter.printTileList(readyTiles);

    DepCbCtx ctx;
    ctx.opNum = ffnConverter.getOpNum();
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

    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), tileNum, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    
    // print output result
    copyTensorD2H(host_out, key_cache_out, block_num * block_size * head_num * head_dim_RAC);
    const int64_t total = block_num * block_size * head_num * head_dim_RAC;
    printf("shape=(%ld,%ld,%ld,%ld)  total=%ld\n", block_num, block_size, head_num, head_dim_RAC, total);
    printf("npu value: \n");
    for (int64_t i = 0; i < 576 * 64; ++i) {
        if (i % 576 == 0) {
            printf("\n");
        }
        printf("%f, ", float(host_out[i]));
    }
    
    // compare output result with golden data
    std::vector<fp16_t> host_out_golden(total);
    readFile(data_path + "/out_16core_ok.bin", host_out_golden.data(), total * sizeof(fp16_t));
    int count = 0;
    for (int64_t i = 0; i < total; ++i) {
        float actualValue = static_cast<float>(host_out[i]);
        float expectValue = static_cast<float>(host_out_golden[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff != 0.0f) {
            std::cout << "  Mismatch at (" << i 
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "\n";
            count += 1;
        }
    }
    printf("total=%ld, mismatch count=%d\n", total, count);
    
    

    return ret;
}