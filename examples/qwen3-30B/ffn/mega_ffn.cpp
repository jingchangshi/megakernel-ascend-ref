#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>

#include "megakernel.h"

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

    uint64_t projTM = 256, projTN = 256; // proj输出tensor的tile块的尺寸

    // 输入tensor
    std::vector<fp16_t> host_hidden_states;
    std::vector<fp16_t> host_up_and_gate_weight;
    std::vector<fp16_t> host_down_weight;

    // 输出tensor
    std::vector<fp16_t> host_up_and_gate_out;
    std::vector<fp16_t> host_swiglu_out;
    std::vector<fp16_t> host_down_out;

    // 分配显存，并搬移数据
    void* hidden_states, *up_and_gate_weight, *down_weight, *up_and_gate_out, *swiglu_out, *down_out;

    // input
    allocateTensor(host_hidden_states, hidden_states, seq_len * hidden_size);
    allocateTensor(host_up_and_gate_weight, up_and_gate_weight, hidden_size * intermediate_size * 2);
    allocateTensor(host_down_weight, down_weight, intermediate_size * hidden_size);

    readFile("../../../data/hidden_states.bin", host_hidden_states.data(), host_hidden_states.size() * sizeof(fp16_t));
    copyTensorH2D(host_hidden_states, hidden_states);

    readFile("../../../data/up_and_gate_weight.bin", host_up_and_gate_weight.data(), host_up_and_gate_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_up_and_gate_weight, up_and_gate_weight);

    readFile("../../../data/down_weight.bin", host_down_weight.data(), host_down_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_down_weight, down_weight);

    // output
    allocateTensor(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);
    allocateTensor(host_swiglu_out, swiglu_out, seq_len * intermediate_size);
    allocateTensor(host_down_out, down_out, seq_len * hidden_size);

    // prepare args
    ProjArgs up_and_gate_args = ProjArgs(hidden_states, up_and_gate_weight, up_and_gate_out, seq_len, intermediate_size * 2, hidden_size, projTM, projTN);

    TileOps::SwiGluForwardTilingData swiglu_args;
    std::vector<int64_t> inShape {(int64_t)seq_len, (int64_t)intermediate_size * 2};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, up_and_gate_out, swiglu_out, dataType, swiglu_args, 20, -1);

    ProjArgs down_args = ProjArgs(swiglu_out, down_weight, down_out, seq_len, hidden_size, intermediate_size, projTM, projTN);

    // 准备callback的数据
    // 将tiling等信息定义为attribute
    // tensor信息定义为data
    // 依赖构建仅需要data
    auto inputANode = std::make_shared<InputNode>(hidden_states,
                      std::vector<int>{int(seq_len), int(hidden_size)});
    
    // 在debug阶段也可以使用如下构建方式，使得依赖图和计分板更加可读
    // auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
    //                   std::vector<std::string>{},
    //                   std::vector<int>{int(seq_len), int(hidden_size)}, 
    //                   TileInfo(int(seq_len), int(hidden_size)));

    auto inputBNode = std::make_shared<InputNode>(up_and_gate_weight, 
                      std::vector<int>{int(hidden_size), int(intermediate_size * 2)});

    auto inputCNode = std::make_shared<InputNode>(down_weight,
                      std::vector<int>{int(intermediate_size), int(hidden_size)});

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{up_and_gate_out},
                      std::vector<void*>{hidden_states, up_and_gate_weight},
                      std::vector<std::vector<int>>{std::vector<int>{int(seq_len), int(intermediate_size * 2)}},
                      std::vector<TileInfo>{TileInfo{256, 256}}, 
                      "tile_up_proj", "tile_up_proj_op.o",
                      &up_and_gate_args, sizeof(up_and_gate_args), 0);

    auto swigluNode = std::make_shared<OpNode>(std::vector<void*>{swiglu_out},
                      std::vector<void*>{up_and_gate_out},
                      std::vector<std::vector<int>>{std::vector<int>{int(seq_len), int(intermediate_size)}},
                      std::vector<TileInfo>{TileInfo{static_cast<int>(swiglu_args.rowLenPerTile),
                                            static_cast<int>(swiglu_args.colLenPerTile)}},
                      "swiglu_forward", "swiglu_forward.o", 
                      &swiglu_args, sizeof(swiglu_args), 1);

    auto downpjNode = std::make_shared<OpNode>(std::vector<void*>{down_out},
                      std::vector<void*>{swiglu_out, down_weight}, 
                      std::vector<std::vector<int>>{std::vector<int>{int(seq_len), int(hidden_size)}},
                      std::vector<TileInfo>{TileInfo{256, 256}}, 
                      "tile_up_proj", "tile_up_proj_op.o",
                      &down_args, sizeof(down_args), 0);

    // TODO：索引计算拓展到多维
    OpGraphTileConverter ffnConverter;

    ffnConverter.addInputNode(inputANode);
    ffnConverter.addInputNode(inputBNode);
    ffnConverter.addInputNode(inputCNode);
    
    ffnConverter.addOp(matmulNode);
    ffnConverter.addOp(swigluNode);
    ffnConverter.addOp(downpjNode);

    ffnConverter.process();

    // ffnConverter.printResults();
    // ffnConverter.printTileList(readyTiles);

    std::vector<OpHandle> op = ffnConverter.generateOpHandles();
    auto ctx = ffnConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;


    copyTensorD2H(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);
    copyTensorD2H(host_swiglu_out, swiglu_out, seq_len * intermediate_size);
    copyTensorD2H(host_down_out, down_out, seq_len * hidden_size);

    std::vector<float> host_up_and_gate_out_golden(host_up_and_gate_out.size());
    std::vector<float> host_swiglu_out_golden(host_swiglu_out.size());
    std::vector<float> host_down_out_golden(host_down_out.size());

    readFile("../../../data/up_and_gate_out.bin", host_up_and_gate_out_golden.data(), host_up_and_gate_out_golden.size() * sizeof(float));
    readFile("../../../data/swiglu_out.bin", host_swiglu_out_golden.data(), host_swiglu_out_golden.size() * sizeof(float));
    readFile("../../../data/down_out.bin", host_down_out_golden.data(), host_down_out_golden.size() * sizeof(float));

    CompareData(host_up_and_gate_out, host_up_and_gate_out_golden, hidden_size);
    CompareData(host_swiglu_out, host_swiglu_out_golden, hidden_size);
    CompareData(host_down_out, host_down_out_golden, intermediate_size);

    return ret;
}