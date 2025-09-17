#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>

#include "megakernel.h"
#include "data_pack.h"
#include "build_tile_graph.h"

#include "swiglu_tiling/swiglu_forward_backward_common_tiling.h"
#include "swiglu_tiling/swiglu_forward_tiling.h"

using std::cout;
using std::endl;
using std::string;

// #include "prof_utils.h"

#include "helper_funcs.hpp"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

int main(int argc, char* argv[]){

    if(argc != 4){
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s seq_len hidden_size intermediate_size\n", argv[0]);
        return 0;
    }
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./libffn_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸
    uint64_t seq_len = std::stoi(argv[1]);
    uint64_t hidden_size = std::stoi(argv[2]);
    uint64_t intermediate_size = std::stoi(argv[3]); // N dimension should be 2 * intermediate_size
    // int projTM = std::stoi(argv[4]), projTN = std::stoi(argv[5]);
    // int swigTM = std::stoi(argv[6]), swigTN = std::stoi(argv[7]);

    uint64_t projTM = 256, projTN = 256; // proj输出tensor的tile块的尺寸

    // TileInfo matmulTile(projTM, projTN); // tile的尺寸
    // TileInfo swigluTile(swigTM, swigTN); // tile的尺寸

    // 分配内存
    // 输入tensor
    std::vector<fp16_t> host_hidden_states;
    std::vector<fp16_t> host_up_and_gate_weight;
    std::vector<fp16_t> host_down_weight;

    // 输出tensor
    std::vector<fp16_t> host_up_and_gate_out;
    std::vector<fp16_t> host_swiglu_out;
    std::vector<fp16_t> host_down_out;

    // // 初始化数据
    // fill_random<fp16_t>(host_hidden_states, 0.1f, 0.1f);
    // fill_random<fp16_t>(host_up_and_gate_weight, 0.1f, 0.1f);
    // fill_random<fp16_t>(host_down_weight, 0.01f, 0.01f);
    // fill_random<fp16_t>(host_up_and_gate_out, 0.0f, 0.0f);
    // fill_random<fp16_t>(host_swiglu_out, 0.0f, 0.0f);
    // fill_random<fp16_t>(host_down_out, 0.0f, 0.0f);

    // 分配显存，并搬移数据
    void* hidden_states, *up_and_gate_weight, *down_weight, *up_and_gate_out, *swiglu_out, *down_out;

    // input
    // allocateTensor(host_hidden_states, hidden_states, seq_len * hidden_size, 0.1f, 0.1f);
    // allocateTensor(host_up_and_gate_weight, up_and_gate_weight, hidden_size * intermediate_size * 2, 0.1f, 0.1f);
    // allocateTensor(host_down_weight, down_weight, intermediate_size * hidden_size, 0.01f, 0.01f);
    allocateTensor(host_hidden_states, hidden_states, seq_len * hidden_size);
    allocateTensor(host_up_and_gate_weight, up_and_gate_weight, hidden_size * intermediate_size * 2);
    allocateTensor(host_down_weight, down_weight, intermediate_size * hidden_size);

    // output
    // allocateTensor(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2, 0.0f, 0.0f);
    // allocateTensor(host_swiglu_out, swiglu_out, seq_len * intermediate_size, 0.0f, 0.0f);
    // allocateTensor(host_down_out, down_out, seq_len * hidden_size, 0.0f, 0.0f);
    allocateTensor(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);
    allocateTensor(host_swiglu_out, swiglu_out, seq_len * intermediate_size);
    allocateTensor(host_down_out, down_out, seq_len * hidden_size);

    readFile("./data/hidden_states.bin", host_hidden_states.data(), host_hidden_states.size() * sizeof(fp16_t));
    copyTensorH2D(host_hidden_states, hidden_states);

    readFile("./data/up_and_gate_weight.bin", host_up_and_gate_weight.data(), host_up_and_gate_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_up_and_gate_weight, up_and_gate_weight);

    readFile("./data/down_weight.bin", host_down_weight.data(), host_down_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_down_weight, down_weight);


    // CHECK_ACL(aclrtMalloc(&hidden_states, seq_len * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(hidden_states, seq_len * hidden_size * sizeof(uint16_t), host_hidden_states.data(), seq_len * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    
    // CHECK_ACL(aclrtMalloc(&up_and_gate_weight, hidden_size * intermediate_size * 2 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(up_and_gate_weight, hidden_size * intermediate_size * 2 * sizeof(uint16_t), host_up_and_gate_weight.data(), hidden_size * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // CHECK_ACL(aclrtMalloc(&down_weight, intermediate_size * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(down_weight, intermediate_size * hidden_size * sizeof(uint16_t), host_down_weight.data(), intermediate_size * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // CHECK_ACL(aclrtMalloc(&up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), host_up_and_gate_out.data(), seq_len * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // CHECK_ACL(aclrtMalloc(&swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), host_swiglu_out.data(), seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // CHECK_ACL(aclrtMalloc(&down_out, seq_len * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(down_out, seq_len * hidden_size * sizeof(uint16_t), host_down_out.data(), seq_len * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    ProjArgs up_and_gate_args = ProjArgs(hidden_states, up_and_gate_weight, up_and_gate_out, seq_len, intermediate_size * 2, hidden_size, projTM, projTN);

    TileOps::SwiGluForwardTilingData swiglu_args;
    std::vector<int64_t> inShape {(int64_t)seq_len, (int64_t)intermediate_size * 2};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, up_and_gate_out, swiglu_out, dataType, swiglu_args, 20, -1);

    ProjArgs down_args = ProjArgs(swiglu_out, down_weight, down_out, seq_len, hidden_size, intermediate_size, projTM, projTN);

    // 可以由converter生成，但是需要修改megakernel文件的结构
    OpHandle op[] = {
        {
            .kernel_name = "tile_up_proj",
            .obj_name = "tile_up_proj_op.o",
            .args = &up_and_gate_args,
            .args_size = sizeof(up_and_gate_args),
            .type = 0,
        },
        {
            .kernel_name = "swiglu_forward",
            .obj_name = "swiglu_forward.o",
            .args = &swiglu_args,
            .args_size = sizeof(swiglu_args),
            .type = 1,
        },
        {
            .kernel_name = "tile_up_proj",
            .obj_name = "tile_up_proj_op.o",
            .args = &down_args,
            .args_size = sizeof(down_args),
            .type = 0,
        }
    };

    // 准备callback的数据
    // 将tiling等信息定义为attribute
    // tensor信息定义为data
    // 依赖构建仅需要data
    auto inputANode = std::make_shared<OpNode>(hidden_states, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(seq_len), int(hidden_size)}, 
                      TileInfo(int(seq_len), int(hidden_size)));
    
    // 在debug阶段也可以使用如下构建方式，使得依赖图和计分板更加可读
    // auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
    //                   std::vector<std::string>{},
    //                   std::vector<int>{int(seq_len), int(hidden_size)}, 
    //                   TileInfo(int(seq_len), int(hidden_size)));

    auto inputBNode = std::make_shared<OpNode>(up_and_gate_weight, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(hidden_size), int(intermediate_size * 2)}, 
                      TileInfo(int(hidden_size), int(intermediate_size * 2)));

    auto inputCNode = std::make_shared<OpNode>(down_weight, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(intermediate_size), int(hidden_size)}, 
                      TileInfo(int(intermediate_size), int(hidden_size)));

    auto matmulNode = std::make_shared<OpNode>(up_and_gate_out, OpType::MATMUL,
                      std::vector<void*>{hidden_states, up_and_gate_weight},
                      std::vector<int>{int(seq_len), int(intermediate_size * 2)}, 
                      TileInfo{256, 256},
                      "tile_up_proj", "tile_up_proj_op.o",
                      &up_and_gate_args, sizeof(up_and_gate_args), 0);

    auto swigluNode = std::make_shared<OpNode>(swiglu_out, OpType::SWIGLU,
                      std::vector<void*>{up_and_gate_out},
                      std::vector<int>{int(seq_len), int(intermediate_size)}, 
                      TileInfo{static_cast<int>(swiglu_args.rowLenPerTile), 
                               static_cast<int>(swiglu_args.colLenPerTile)},
                      "swiglu_forward", "swiglu_forward.o",
                      &swiglu_args, sizeof(swiglu_args), 1);

    auto downpjNode = std::make_shared<OpNode>(down_out, OpType::MATMUL,
                      std::vector<void*>{swiglu_out, down_weight}, 
                      std::vector<int>{int(seq_len), int(hidden_size)}, 
                      TileInfo{256, 256},
                      "tile_up_proj", "tile_up_proj_op.o",
                      &down_args, sizeof(down_args), 0);

    cout << swiglu_args.rowLenPerTile << " " << swiglu_args.colLenPerTile << endl;

    OpGraphTileConverter ffnConverter;

    ffnConverter.addOp(inputANode);
    ffnConverter.addOp(inputBNode);
    ffnConverter.addOp(inputCNode);
    
    ffnConverter.addOp(matmulNode);
    ffnConverter.addOp(swigluNode);
    ffnConverter.addOp(downpjNode);

    ffnConverter.process();

    // ffnConverter.printResults();

    auto tileGraph = ffnConverter.getDependencyGraph();
    auto scoreboard = ffnConverter.getScoreboard();
    auto opRanges = ffnConverter.getOpRanges();

    auto readyTiles = ffnConverter.buildReadyList();

    // std::vector<OpHandle> op = ffnConverter.generateOpHandles();

    // ffnConverter.printTileList(readyTiles);

    DepCbCtx ctx;
    ctx.opNum = 3;
    ctx.inputNum = 3;
    ctx.opRanges = opRanges.data();
    ctx.opRangesSize = opRanges.size();
    ctx.scoreboard = scoreboard.data();
    ctx.scoreboardSize = scoreboard.size();
    ctx.row_ptr = tileGraph.row_ptr.data();
    ctx.row_ptrSize = tileGraph.row_ptr.size();
    ctx.col_indices = tileGraph.col_indices.data();
    ctx.col_indicesSize = tileGraph.col_indices.size();
    ctx.readyTiles = readyTiles.data();
    ctx.readyTilesSize = readyTiles.size();

    void* cbData = ctx.serialize();

    // for(auto readyTile: readyTiles) {
    //     cout << "TileID: " << readyTile << "-> " << ctx.findOpId(readyTile) - ctx.inputNum << "\n";
    // }

    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize()));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;


    // std::vector<fp16_t> host_up_and_gate_out_golden(hidden_size * intermediate_size * 2);
    // CHECK_ACL(aclrtMemcpy(host_up_and_gate_out.data(), seq_len * intermediate_size * 2 * sizeof(uint16_t), 
    //     up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // CHECK_ACL(aclrtMemcpy(host_swiglu_out.data(), seq_len * intermediate_size * sizeof(uint16_t), 
    //     swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // CHECK_ACL(aclrtMemcpy(host_down_out.data(), seq_len * hidden_size * sizeof(uint16_t), 
    //     down_out, seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    copyTensorD2H(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);

    copyTensorD2H(host_swiglu_out, swiglu_out, seq_len * intermediate_size);

    copyTensorD2H(host_down_out, down_out, seq_len * hidden_size);

    std::vector<float> host_up_and_gate_out_golden(host_up_and_gate_out.size());
    std::vector<float> host_swiglu_out_golden(host_swiglu_out.size());
    std::vector<float> host_down_out_golden(host_down_out.size());

    readFile("./data/up_and_gate_out.bin", host_up_and_gate_out_golden.data(), host_up_and_gate_out_golden.size() * sizeof(float));
    readFile("./data/swiglu_out.bin", host_swiglu_out_golden.data(), host_swiglu_out_golden.size() * sizeof(float));
    readFile("./data/down_out.bin", host_down_out_golden.data(), host_down_out_golden.size() * sizeof(float));

    CompareData(host_up_and_gate_out, host_up_and_gate_out_golden, hidden_size);
    CompareData(host_swiglu_out, host_swiglu_out_golden, hidden_size);
    CompareData(host_down_out, host_down_out_golden, intermediate_size);

    // float rtol = 1.0f / 128;
    // float golden_value = 10.24f;
    // for(int i = 0; i < host_up_and_gate_out.size(); i++){
    //     float diff = std::fabs(static_cast<float>(host_up_and_gate_out[i]) - golden_value);
    //     if(diff > rtol * std::max(golden_value, 1.0f)){
    //         std::cout << "up_and_gate_out_golden[" << i << "] = " 
    //                   << static_cast<float>(host_up_and_gate_out[i]) 
    //                   << ", golden_value = " << golden_value << std::endl;
    //     }
    // }

    // golden_value = golden_value * (1.0f / (1.0f + expf(-1 * golden_value))) * golden_value;
    // for(int i = 0; i < host_swiglu_out.size(); i++){
    //     float diff = std::fabs(static_cast<float>(host_swiglu_out[i]) - golden_value);
    //     if(diff > rtol * std::max(golden_value, 1.0f)){
    //         std::cout << "swiglu_out[" << i << "] = " 
    //                   << static_cast<float>(host_swiglu_out[i]) 
    //                   << ", golden_value = " << golden_value << std::endl;
    //     }
    // }

    // golden_value = golden_value * 10.24f;
    // for(int i = 0; i < host_down_out.size(); i++){
    //     float diff = std::fabs(static_cast<float>(host_down_out[i]) - golden_value);
    //     if(diff > rtol * std::max(golden_value, 1.0f)){
    //         std::cout << "down_out[" << i << "] = " 
    //                   << static_cast<float>(host_down_out[i]) 
    //                   << ", golden_value = " << golden_value << std::endl;
    //     }
    // }
    // cout << "Compare success\n";

    return ret;
}