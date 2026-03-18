#include <vector>
#include <iostream>
#include <acl/acl.h>
#include "fp16_t.h"
#include "build_tile_graph.h"
#include "megakernel.h"

#include "../../../include/utils.h"
#include "../../../include/kernel_dispatcher.h"

#include "swiglu_tiling/swiglu_forward_backward_common_tiling.h"
#include "swiglu_tiling/swiglu_forward_tiling.h"

#include "utils/helper_funcs.hpp"

using fp16_t = op::fp16_t;

void AllocateSpaceMegaffnfloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{

    uint64_t seq_len = shapes[0], hidden_size = shapes[1], intermediate_size = shapes[2];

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

    // 生成输入数据
    std::string exeDir = GetExecutableDir();
    std::string cmd = "python " + exeDir + "/../../benchmark/kernel/mega_kernel/ffn/scripts/gen_data.py " +
                                            std::to_string(seq_len) + " " +
                                            std::to_string(hidden_size) + " " +
                                            std::to_string(intermediate_size) + " " +
                                            exeDir + "/../../data";
    std::cout << "cmd: " << cmd << std::endl;
    auto result = RunShellCommand(cmd);
    std::cout << "output: " << result.output << "\n";
    std::cout << "exitCode: " << result.exitCode << "\n";

    readFile(exeDir + "/../../data/hidden_states.bin", host_hidden_states.data(), 
                                                                host_hidden_states.size() * sizeof(fp16_t));
    copyTensorH2D(host_hidden_states, hidden_states);

    readFile(exeDir + "/../../data/up_and_gate_weight.bin", host_up_and_gate_weight.data(), 
                                                                host_up_and_gate_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_up_and_gate_weight, up_and_gate_weight);

    readFile(exeDir + "/../../data/down_weight.bin", host_down_weight.data(), host_down_weight.size() * sizeof(fp16_t));
    copyTensorH2D(host_down_weight, down_weight);

    // output
    allocateTensor(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);
    allocateTensor(host_swiglu_out, swiglu_out, seq_len * intermediate_size);
    allocateTensor(host_down_out, down_out, seq_len * hidden_size);

    hostDatas.push_back(host_hidden_states);
    hostDatas.push_back(host_up_and_gate_weight);
    hostDatas.push_back(host_down_weight);
    hostDatas.push_back(host_up_and_gate_out);
    hostDatas.push_back(host_swiglu_out);
    hostDatas.push_back(host_down_out);

    devicePtrs.push_back(hidden_states);
    devicePtrs.push_back(up_and_gate_weight);
    devicePtrs.push_back(down_weight);
    devicePtrs.push_back(up_and_gate_out);
    devicePtrs.push_back(swiglu_out);
    devicePtrs.push_back(down_out);
}

void LaunchMegaffnfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes
)
{
    void *hidden_states = devicePtrs[0], *up_and_gate_weight = devicePtrs[1], *down_weight = devicePtrs[2];
    void *up_and_gate_out = devicePtrs[3], *swiglu_out = devicePtrs[4], *down_out = devicePtrs[5];

    uint64_t seq_len = shapes[0], hidden_size = shapes[1], intermediate_size = shapes[2];
    uint64_t projTM = tileShapes[0], projTN = tileShapes[1], tile_count = tileShapes[2];

    CHECK_ACL(aclrtMemset(up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), 0, 
                                                        seq_len * intermediate_size * 2 * sizeof(uint16_t)));
    CHECK_ACL(aclrtMemset(swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), 0, 
                                                        seq_len * intermediate_size * sizeof(uint16_t)));
    CHECK_ACL(aclrtMemset(down_out, seq_len * hidden_size * sizeof(uint16_t), 0, 
                                                        seq_len * hidden_size * sizeof(uint16_t)));

    std::string exeDir = GetExecutableDir();
    std::string target_obj_tile_up_proj = exeDir + "/../examples/ffn/tile_up_proj_op.o";
    std::string target_obj_swiglu = exeDir + "/../examples/ffn/swiglu_forward.o";

    // prepare args
    ProjArgs up_and_gate_args = ProjArgs(hidden_states, up_and_gate_weight, up_and_gate_out,
                                                seq_len, intermediate_size * 2, hidden_size, projTM, projTN);

    TileOps::SwiGluForwardTilingData swiglu_args;
    std::vector<int64_t> inShape {(int64_t)seq_len, (int64_t)intermediate_size * 2};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, up_and_gate_out, swiglu_out, dataType, swiglu_args, tile_count, -1);

    ProjArgs down_args = ProjArgs(swiglu_out, down_weight, down_out, 
                                                seq_len, hidden_size, intermediate_size, projTM, projTN);
    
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
                      int(seq_len / projTM) * int(intermediate_size * 2 / projTN),
                      "tile_up_proj", target_obj_tile_up_proj.c_str(),
                      &up_and_gate_args, sizeof(up_and_gate_args), 0);

    auto swigluNode = std::make_shared<OpNode>(std::vector<void*>{swiglu_out},
                      std::vector<void*>{up_and_gate_out},
                      std::vector<std::vector<int>>{std::vector<int>{int(seq_len), int(intermediate_size)}},
                      int(seq_len / swiglu_args.rowLenPerTile) * int(intermediate_size / swiglu_args.colLenPerTile),
                      "swiglu_forward", target_obj_swiglu.c_str(), 
                      &swiglu_args, sizeof(swiglu_args), 1);

    auto downpjNode = std::make_shared<OpNode>(std::vector<void*>{down_out},
                      std::vector<void*>{swiglu_out, down_weight}, 
                      std::vector<std::vector<int>>{std::vector<int>{int(seq_len), int(hidden_size)}},
                      int(seq_len / projTM) * int(hidden_size / projTN),
                      "tile_up_proj", target_obj_tile_up_proj.c_str(),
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

    std::string libcb_path = exeDir + "/../examples/ffn/libffn_cb.so";
    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 3, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;
}

void CheckResultMegaffnfloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    
    // 输出tensor
    std::vector<fp16_t> &host_up_and_gate_out = hostDatas[3];
    std::vector<fp16_t> &host_swiglu_out = hostDatas[4];
    std::vector<fp16_t> &host_down_out = hostDatas[5];

    void *up_and_gate_out = devicePtrs[3], *swiglu_out = devicePtrs[4], *down_out = devicePtrs[5];

    uint64_t seq_len = shapes[0], hidden_size = shapes[1], intermediate_size = shapes[2];

    copyTensorD2H(host_up_and_gate_out, up_and_gate_out, seq_len * intermediate_size * 2);
    copyTensorD2H(host_swiglu_out, swiglu_out, seq_len * intermediate_size);
    copyTensorD2H(host_down_out, down_out, seq_len * hidden_size);

    std::vector<float> host_up_and_gate_out_golden(host_up_and_gate_out.size());
    std::vector<float> host_swiglu_out_golden(host_swiglu_out.size());
    std::vector<float> host_down_out_golden(host_down_out.size());

    std::string exeDir = GetExecutableDir();
    readFile(exeDir + "/../../data/up_and_gate_out.bin", host_up_and_gate_out_golden.data(), host_up_and_gate_out_golden.size() * sizeof(float));
    readFile(exeDir + "/../../data/swiglu_out.bin", host_swiglu_out_golden.data(), host_swiglu_out_golden.size() * sizeof(float));
    readFile(exeDir + "/../../data/down_out.bin", host_down_out_golden.data(), host_down_out_golden.size() * sizeof(float));

    CompareData(host_up_and_gate_out, host_up_and_gate_out_golden, hidden_size);
    CompareData(host_swiglu_out, host_swiglu_out_golden, hidden_size);
    CompareData(host_down_out, host_down_out_golden, intermediate_size);
}

REGISTER_MEGA_KERNEL_FUNCS(ffn, float16);