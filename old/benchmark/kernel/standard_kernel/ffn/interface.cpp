#include <vector>
#include <iostream>
#include <acl/acl.h>
#include <system_error>
#include "fp16_t.h"
#undef FP16_MAX
#undef FP16_MIN
#include "utils/helper_funcs.hpp"

#include "../../../include/kernel_dispatcher.h"
#include "../../../include/utils.h"
#include "../../../include/binary_register.h"
#include "../../../include/utils.h"

#include "tiling/tiling_data.h"
#include "tiling/swiglu_forward_tiling.h"

using fp16_t = op::fp16_t;

void AllocateSpaceffnfloat16(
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

void Launchffnfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes
)
{

    uint8_t *hidden_states = reinterpret_cast<uint8_t *>(devicePtrs[0]);
    uint8_t *up_and_gate_weight = reinterpret_cast<uint8_t *>(devicePtrs[1]);
    uint8_t *down_weight = reinterpret_cast<uint8_t *>(devicePtrs[2]);
    uint8_t *up_and_gate_out = reinterpret_cast<uint8_t *>(devicePtrs[3]);
    uint8_t *swiglu_out = reinterpret_cast<uint8_t *>(devicePtrs[4]);
    uint8_t *down_out = reinterpret_cast<uint8_t *>(devicePtrs[5]);

    uint32_t seq_len = shapes[0], hidden_size = shapes[1], intermediate_size = shapes[2];
    uint32_t projTM = tileShapes[0], projTN = tileShapes[1];
    uint32_t double_intermediate_size = intermediate_size * 2;

    CHECK_ACL(aclrtMemset(up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), 0, 
                                                        seq_len * intermediate_size * 2 * sizeof(uint16_t)));
    CHECK_ACL(aclrtMemset(swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), 0, 
                                                        seq_len * intermediate_size * sizeof(uint16_t)));
    CHECK_ACL(aclrtMemset(down_out, seq_len * hidden_size * sizeof(uint16_t), 0, 
                                                        seq_len * hidden_size * sizeof(uint16_t)));

    char *buffer = nullptr;
    const char *matmul_name = "standard_matmul";
    std::string exeDir = GetExecutableDir();
    std::string matmul_bin_file = exeDir + "/standard_op_obj/ffn/matmul.o";
    void *stubFunc;
    rtError_t res = rtGetFunctionByName(matmul_name, &stubFunc);
    if(res != RT_ERROR_NONE) {
        std::string ret = RegisterBinaryKernel(matmul_name, matmul_bin_file.c_str(), &buffer, 0); // cube算子
        if (ret != "true") {
            printf("RegisterBinaryKernel Failed!\n");
            return;
        } 
    }

    const char *swiglu_name = "swiglu_forward";
    std::string swiglu_bin_file = exeDir + "/standard_op_obj/ffn/swiglu.o";
    res = rtGetFunctionByName(swiglu_name, &stubFunc);
    if(res != RT_ERROR_NONE) {
        std::string ret = RegisterBinaryKernel(swiglu_name, swiglu_bin_file.c_str(), &buffer, 1); // vector算子
        if (ret != "true") {
            printf("RegisterBinaryKernel Failed!\n");
            return;
        } 
    }


    struct MatmulArgs {
        uint8_t *A;
        uint8_t *B;
        uint8_t *C;
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t tm;
        uint32_t tn;
    } up_and_gate_args;

    up_and_gate_args.A = hidden_states;
    up_and_gate_args.B = up_and_gate_weight;
    up_and_gate_args.C = up_and_gate_out;
    up_and_gate_args.m = seq_len;
    up_and_gate_args.n = double_intermediate_size;
    up_and_gate_args.k = hidden_size;
    up_and_gate_args.tm = projTM;
    up_and_gate_args.tn = projTN;

    CHECK_ACL(rtKernelLaunch((void *)matmul_name, 20, &up_and_gate_args, sizeof(up_and_gate_args), NULL, stm));





    uint64_t tile_count = 20; // aicore num
    TileOps::SwiGluForwardTilingData tilingData;
    std::vector<int64_t> inShape {(int64_t)seq_len, (int64_t)(double_intermediate_size)};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, up_and_gate_out, swiglu_out, dataType, tilingData, tile_count, -1);

    struct SwigluArgs {
        uint8_t *input_gm;
        uint8_t *output_gm;
        TileOps::SwiGluForwardTilingData tilingData;
    } swiglu_args;

    swiglu_args.input_gm = up_and_gate_out;
    swiglu_args.output_gm = swiglu_out;
    swiglu_args.tilingData = tilingData;

    CHECK_ACL(rtKernelLaunch((void *)swiglu_name, 20, &swiglu_args, sizeof(swiglu_args), NULL, stm));



    struct MatmulArgs down_args;
    down_args.A = swiglu_out;
    down_args.B = down_weight;
    down_args.C = down_out;
    down_args.m = seq_len;
    down_args.n = hidden_size;
    down_args.k = intermediate_size;
    down_args.tm = projTM;
    down_args.tn = projTN;

    CHECK_ACL(rtKernelLaunch((void *)matmul_name, 20, &down_args, sizeof(down_args), NULL, stm));

    CHECK_ACL(aclrtSynchronizeStream(stm));
}

void CheckResultffnfloat16(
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

REGISTER_STANDARD_KERNEL_FUNCS(ffn, float16);