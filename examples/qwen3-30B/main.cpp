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

#include "build_tile_graph.h"
#include "megakernel.h"
#include "data_utils.h"
#include "moe_init_routing_tiling.h"
#include "moe_compute_expert_tokens_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "swiglu_forward_tiling.h"
#include "moe_finalize_routing_v2_tiling.h"
#include "moe_gating_top_k_softmax_tiling.h"
#include "moe_gating_top_k_softmax_tiling_def.h"
#include "rms_norm_tiling_data.h"
#include "op_attention.h"
#include "helper_funcs.hpp"
#include "op_matmul.h"
#include "op_expert.h"
#include "op_add_rms_norm.h"
#include "op_split_rms_norm.h"
#include "op_rope.h"
#include "op_reshape_cache.h"
#include "op_fai.h"
#include "op_topk_softmax.h"
#include "op_init_routing.h"
#include "op_compute_expert_tokens.h"
#include "op_group_matmul.h"
#include "op_swiglu.h"
#include "op_finalize_routing.h"
#include "load_weight.h"


#include "prof_utils.h"
#include "bfloat16.h"
#include "common.h"
using namespace Mega;
using fp16_t = op::fp16_t;
// using OpsInputAddr = std::vector<void*>;
// using OpsOutputAddr = std::vector<void*>;

#ifndef MatrixM
#define MatrixM 8
#endif

#ifndef MatrixN
#define MatrixN 1
#endif
#define NUM_ARGS 8

//#define CHECK_ACL(x)                                                                        \
//    do {                                                                                    \
//        aclError __ret = x;                                                                 \
//        if (__ret != ACL_ERROR_NONE) {                                                      \
//          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
//        }                                                                                   \
//    } while (0);
using namespace TileOps;
using namespace std;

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
    if (argc != 11) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file> num_tokens topk hidden_size expert_weight_dim data_path aicpuDim warmup_num test_num\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string libcb_path(argv[2]);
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

    ModelArgs ops_args = {
        .num_token = std::stoi(argv[3]),
        .active_rows = std::stoi(argv[3]),
        .topk = std::stoi(argv[4]),
        .hidden_size = std::stoi(argv[5]),
        .num_expert = 128,
        .expert_weight_dim = std::stoi(argv[6]),
        .head_dim = 128,
        .num_head = 32,
        .kvHeads = 4,
        .intermediate_size = 1536,
        .DataPath = argv[7]
    };

    int aicpuDim = std::stoi(argv[8]);
    int warmupNum = std::stoi(argv[9]);
    int testNum   = std::stoi(argv[10]);

    OpGraphTileConverter Converter;
    OpsInputAddr InputAttn, InputPrepareMLP, InputMoe;
    OpsInputAddr InputRmsNorm;

    size_t HiddenStateSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    size_t ResidualSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);

    std::vector<bfloat16> InputHiddenState_host(ops_args.num_token * ops_args.hidden_size);
    std::vector<bfloat16> InputResidual_host(ops_args.num_token * ops_args.hidden_size);

    fill_random<bfloat16>(InputHiddenState_host, -2.0f, 2.0f);
    fill_random<bfloat16>(InputResidual_host, 0.0f, 0.0f);

    void *HiddenState, *Residual;

    CHECK_ACL(aclrtMalloc((void **)&HiddenState, HiddenStateSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&Residual, ResidualSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(HiddenState, HiddenStateSize, InputHiddenState_host.data(), HiddenStateSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(Residual, ResidualSize, InputResidual_host.data(), ResidualSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare_attn
    OpsInputAddr Input;
    Input.push_back(HiddenState);
    Input.push_back(Residual);

    auto inputHiddenStateNode = std::make_shared<InputNode>(HiddenState,
                    std::vector<int>{int(ops_args.num_token), int(ops_args.hidden_size)});

    auto inputResidualNode = std::make_shared<InputNode>(Residual,
                    std::vector<int>{int(ops_args.num_token), int(ops_args.hidden_size)});

    Converter.addInputNode(inputHiddenStateNode);
    Converter.addInputNode(inputResidualNode);
    std::map<std::string, bfloat16 *> weight = GenerateQwen30BWeight<bfloat16>(ops_args);
    uint32_t  layer = 0;
    std::string head = "model.layers." + std::to_string(layer) + ".";
    std::string name =  head + "input_layernorm.weight";
    Mega::OpRunnerAddRmsNorm<bfloat16> addRmsNormPrepareATTNOp(Input, weight[name], ops_args);
    addRmsNormPrepareATTNOp.Build(Converter);
//    Ops_Runner_AddRmsNorm(Converter, Input, OutputPrepareAttn, ops_args);

    // qkv_proj
    OpsInputAddr InputQkvProjMatmul;
    InputQkvProjMatmul.push_back(addRmsNormPrepareATTNOp.GetOutput()[0]);
    OpMatmulArgs qkvProjMatmulArgs(ops_args.num_token, (ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim, ops_args.hidden_size);
    Mega::OpRunnerMatmul qkvProjMatmulOp(InputQkvProjMatmul, qkvProjMatmulArgs);
    qkvProjMatmulOp.Build(Converter);
//    Ops_Runner_Matmul(Converter, InputMatmul0, OutputMatmul0, ops_args,
//                     ops_args.num_token, (ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim, ops_args.hidden_size);

    InputRmsNorm.push_back(qkvProjMatmulOp.GetOutput()[0]);

    Mega::OpRunnerSplitRmsNorm splitRmsNormQOp(InputRmsNorm, ops_args, 0, 5120, 4096);
    splitRmsNormQOp.Build(Converter);
    //Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormQ, ops_args, 0, 5120, 4096);

    Mega::OpRunnerSplitRmsNorm splitRmsNormKOp(InputRmsNorm, ops_args, 4096, 5120, 512);
    splitRmsNormKOp.Build(Converter);
    //Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormK, ops_args, 4096, 5120, 512);

    //attn
    OpsInputAddr InputRope;
    InputRope.push_back(splitRmsNormQOp.GetOutput()[0]);
    InputRope.push_back(splitRmsNormKOp.GetOutput()[0]);
    Mega::OpRunnerRope ropeOp(InputRope, ops_args);
    ropeOp.Build(Converter);

    OpsInputAddr InputReshape;
    InputReshape.push_back(ropeOp.GetOutput()[1]);
    InputReshape.push_back(qkvProjMatmulOp.GetOutput()[0]);
    Mega::OpRunnerReshapeCache reshapeOp(InputReshape, ops_args);
    reshapeOp.Build(Converter);

    OpsInputAddr InputFai;
    InputFai.push_back(ropeOp.GetOutput()[0]);
    InputFai.push_back(reshapeOp.GetOutput()[0]);
    InputFai.push_back(reshapeOp.GetOutput()[1]);
    Mega::OpRunnerFAI faiOp(InputFai, ops_args);
    faiOp.Build(Converter);

    // Mega::OpRunnerAttention attentionOp(InputAttn, ops_args);
    // attentionOp.Build(Converter);
//    Ops_Runner_attn(Converter, InputAttn, OutputAttn, ops_args);

    //prepare_MLP
    OpsInputAddr InputMatmul;
    InputMatmul.push_back(faiOp.GetOutput()[0]);
    OpMatmulArgs matmulArgs(ops_args.num_token, ops_args.hidden_size, ops_args.num_head * ops_args.head_dim);
    Mega::OpRunnerMatmul matmulOp(InputMatmul, matmulArgs);
    matmulOp.Build(Converter);
    //Ops_Runner_Matmul(Converter, InputMatmul, OutputMatmul, ops_args, ops_args.num_token, ops_args.hidden_size, ops_args.num_head * ops_args.head_dim);

    InputPrepareMLP.push_back(matmulOp.GetOutput()[0]);
    InputPrepareMLP.push_back(addRmsNormPrepareATTNOp.GetOutput()[1]);

    name =  head + "post_attention_layernorm.weight";
    Mega::OpRunnerAddRmsNorm<bfloat16> addRmsNormPrepareMLPOp(InputPrepareMLP, weight[name], ops_args);
    addRmsNormPrepareMLPOp.Build(Converter);
//    Ops_Runner_AddRmsNorm(Converter, InputPrepareMLP, OutputPrepareMLP, ops_args);


    //moe
    OpsInputAddr InputGate;
    InputGate.push_back(addRmsNormPrepareMLPOp.GetOutput()[0]);
    OpMatmulArgs gateMatmulArgs(ops_args.num_token, ops_args.num_expert, ops_args.hidden_size);
    Mega::OpRunnerMatmul gateMatmulOp(InputGate, gateMatmulArgs);
    gateMatmulOp.Build(Converter);

    OpsInputAddr InputTopk;
    InputTopk.push_back(gateMatmulOp.GetOutput()[0]);
    Mega::OpRunnerTopkSoftmax topkOp(InputTopk, ops_args);
    topkOp.Build(Converter);

    OpsInputAddr InputInitRouting;
    InputInitRouting.push_back(addRmsNormPrepareMLPOp.GetOutput()[0]);
    InputInitRouting.push_back(topkOp.GetOutput()[2]);
    InputInitRouting.push_back(topkOp.GetOutput()[1]);
    Mega::OpRunnerInitRouting initRoutingOp(InputInitRouting, ops_args);
    initRoutingOp.Build(Converter);

    OpsInputAddr InputComputeTokens;
    InputComputeTokens.push_back(initRoutingOp.GetOutput()[2]);
    Mega::OpRunnerComputeExpertTokens computeTokensOp(InputComputeTokens, ops_args);
    computeTokensOp.Build(Converter);

    OpsInputAddr InputGroupMatmul1;
    InputGroupMatmul1.push_back(initRoutingOp.GetOutput()[0]);
    InputGroupMatmul1.push_back(computeTokensOp.GetOutput()[0]);
    OpGroupMatmulArgs groupMatmulArgs1(int(std::min(ops_args.num_token, ops_args.active_rows) * ops_args.topk),
                                        ops_args.expert_weight_dim, ops_args.hidden_size, ops_args.num_expert);
    Mega::OpRunnerGroupMatmul groupMatmulOp1(InputGroupMatmul1, groupMatmulArgs1);
    groupMatmulOp1.Build(Converter);

    OpsInputAddr InputSwiglu;
    InputSwiglu.push_back(groupMatmulOp1.GetOutput()[0]);
    Mega::OpRunnerSwiglu swigluOp(InputSwiglu, ops_args);
    swigluOp.Build(Converter);

    OpsInputAddr InputGroupMatmul2;
    InputGroupMatmul2.push_back(swigluOp.GetOutput()[0]);
    InputGroupMatmul2.push_back(computeTokensOp.GetOutput()[0]);
    OpGroupMatmulArgs groupMatmulArgs2(int(std::min(ops_args.num_token, ops_args.active_rows) * ops_args.topk),
                                        ops_args.hidden_size, ops_args.expert_weight_dim / 2, ops_args.num_expert);
    Mega::OpRunnerGroupMatmul groupMatmulOp2(InputGroupMatmul2, groupMatmulArgs2);
    groupMatmulOp2.Build(Converter);

    OpsInputAddr InputFinalize;
    InputFinalize.push_back(groupMatmulOp2.GetOutput()[0]);
    InputFinalize.push_back(topkOp.GetOutput()[0]);
    InputFinalize.push_back(initRoutingOp.GetOutput()[1]);
    InputFinalize.push_back(topkOp.GetOutput()[1]);
    Mega::OpRunnerFinalizeRouting finalizeOp(InputFinalize, ops_args);
    finalizeOp.Build(Converter);


    // InputMoe.push_back(addRmsNormPrepareMLPOp.GetOutput()[0]);
    // Mega::OpRunnerExpert expertOp(InputMoe, ops_args);
    // expertOp.Build(Converter);
//    Ops_Runner_Expert(Converter, InputMoe, OutputMoe, ops_args);

    Converter.process();

    std::vector<OpHandle> op = Converter.generateOpHandles();
    auto ctx = Converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
    Converter.printResults();
//    uint64_t time = 0;
    for (uint32_t i = 0; i < warmupNum ; i++) {
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, aicpuDim, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }
    std::cout << "warmup done " << std::endl;

//    TRACE_RECORD_BEGIN(aclrtLaunchMega_sync);
    for (uint32_t i = 0; i < testNum; i++) {
//        uint64_t start = GetTimeNs();
//        TRACE_BEGIN(aclrtLaunchMega);
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, aicpuDim, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
//        uint64_t end = GetTimeNs() - time;
//        TRACE_END_PRINT(aclrtLaunchMega);
//        TRACE_RECORD_TICK(aclrtLaunchMega_sync, end);
//        std::cout<<"aclrtLaunchMega TIME "<< end <<std::endl;
    }
    // std::cout<<"mega done"<<std::endl;
//    TRACE_RECORD_PRINT(aclrtLaunchMega_sync);
    std::cout<<"mega sync done"<<std::endl;


    // add_rms_norm check
    size_t add_rms_norm_size = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    std::vector<bfloat16> OutputY_host(ops_args.num_token * ops_args.hidden_size), OutputX_host(2 * 2048);
    CHECK_ACL(aclrtMemcpy(OutputY_host.data(), add_rms_norm_size, addRmsNormPrepareATTNOp.GetOutput()[0], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX_host.data(), add_rms_norm_size, addRmsNormPrepareATTNOp.GetOutput()[1], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout<<std::endl<<"------------ OutputY_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputY_host[i]<<std::endl;
    }
    std::cout<<std::endl<<"------------ OutputX_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputX_host[i]<<std::endl;
    }

    //Matmul check
    
    std::cout<<std::endl<<"------------ Matmul0_host output "<<std::endl;

    int total_element = ops_args.num_token * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim);
    std::vector<bfloat16> OutputMatmul0_host(total_element);
    copyTensorD2H(OutputMatmul0_host, qkvProjMatmulOp.GetOutput()[0], total_element);

    for(int i=0; i<ops_args.num_token; ++i){
        for(int j=0; j<100; ++j){
            std::cout<<"idx#"<<i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j
                            <<' '
                            <<(float)OutputMatmul0_host[i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j]<<std::endl;
        }
        for(int j=4096+512; j<4096+512+100; ++j){
            std::cout<<"idx#"<<i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j
                            <<' '
                            <<(float)OutputMatmul0_host[i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j]<<std::endl;
        }
        std::cout<<std::endl;
    }

    std::cout<<std::endl<<"------------ RmsNormQ_host output "<<std::endl;
    std::vector<bfloat16> OutputQ_host(2 * 4096);
    CHECK_ACL(aclrtMemcpy(OutputQ_host.data(), 2 * 4096 * sizeof(bfloat16), splitRmsNormQOp.GetOutput()[0], 2 * 4096 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputQ_host[i]<<std::endl;
    }

    std::cout<<std::endl<<"------------ RmsNormK_host output "<<std::endl;
    std::vector<bfloat16> OutputK_host(2 * 512);
    CHECK_ACL(aclrtMemcpy(OutputK_host.data(), 2 * 512 * sizeof(bfloat16), splitRmsNormKOp.GetOutput()[0], 2 * 512 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputK_host[i]<<std::endl;
    }

    // Attn check

    std::cout<<std::endl<<"------------ Attn_host output "<<std::endl;
    total_element = 2 * 32 * 128;
    std::vector<bfloat16> OutputAttn_host(total_element);
    copyTensorD2H(OutputAttn_host, faiOp.GetOutput()[0], total_element);

    for(int i=0; i<ops_args.num_token; ++i){
        for(int j=0; j<100; ++j){
            std::cout<<"idx#"<<i * 4096 + j<<' '<<(float)OutputAttn_host[i * 4096 + j]<<std::endl;
        }
    }

    std::cout<<std::endl;

    // total_element = ops_args.num_token * 32 * 128;
    // std::vector<bfloat16> queryOut_host(total_element);
    // copyTensorD2H(queryOut_host, OutputAttn[1], total_element);   
    // for(int i=0; i<100; ++i){
    //     std::cout<<"idx#"<<i<<' '<<(float)queryOut_host[i]<<std::endl;
    // }

    // std::cout<<std::endl;

    // total_element = 128 * 128 * 8 * 128;
    // std::vector<bfloat16> keycacheOut_host(total_element);
    // copyTensorD2H(keycacheOut_host, OutputAttn[2], total_element);   
    // for(int i=0; i<100; ++i){
    //     std::cout<<"idx#"<<i<<' '<<(float)keycacheOut_host[i]<<std::endl;
    // }

    // std::cout<<std::endl;

    // total_element = 128 * 128 * 8 * 128;
    // std::vector<bfloat16> valuecacheOut_host(total_element);
    // copyTensorD2H(valuecacheOut_host, OutputAttn[3], total_element);   
    // for(int i=0; i<100; ++i){
    //     std::cout<<"idx#"<<i<<' '<<(float)valuecacheOut_host[i]<<std::endl;
    // }

    // std::cout<<std::endl;


    //Matmul check

    std::cout<<std::endl<<"------------ Matmul1_host output "<<std::endl;

    total_element = ops_args.num_token * ops_args.hidden_size;
    std::vector<bfloat16> OutputMatmul_host(total_element);
    copyTensorD2H(OutputMatmul_host, matmulOp.GetOutput()[0], total_element);

    for(int i=0; i<ops_args.num_token; ++i){
        float res = 0;
        for(int j=0; j<4096; ++j){
            res = res + (float)OutputAttn_host[i * 4096 + j] * 0.01f;
        }
        std::cout<<"result = "<<(float) res <<std::endl;
        for(int j=0; j<100; ++j){
            
            if(fabs((float)OutputMatmul_host[i * ops_args.hidden_size + j] - res) > fabs(res/256.0f)){
                std::cout<<"idx#"<<i * ops_args.hidden_size + j<<' '<<(float)OutputMatmul_host[i * ops_args.hidden_size + j] - res<<std::endl;
            }
        }
        std::cout<<std::endl;
    }

    // add_rms_norm check
    add_rms_norm_size = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    std::vector<bfloat16> OutputY1_host(ops_args.num_token * ops_args.hidden_size), OutputX1_host(ops_args.num_token * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(OutputY1_host.data(), add_rms_norm_size, addRmsNormPrepareMLPOp.GetOutput()[0], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX1_host.data(), add_rms_norm_size, addRmsNormPrepareMLPOp.GetOutput()[1], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout<<std::endl<<"------------ OutputY1_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputY1_host[i]<<std::endl;
    }
    std::cout<<std::endl<<"------------ OutputX1_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputX1_host[i]<<std::endl;
    }


    // // gate out check
    std::cout<<"\n-------------------- gate output\n"<<std::endl;
    uint32_t gate_out_num = ops_args.num_token * ops_args.num_expert;
    std::vector<bfloat16>host_gate_out(gate_out_num);
    CHECK_ACL(aclrtMemcpy(host_gate_out.data(), gate_out_num * sizeof(bfloat16), gateMatmulOp.GetOutput()[0], gate_out_num * sizeof(bfloat16), 
    aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    float gate_result = 0;
    for(int i=0; i<ops_args.hidden_size; ++i){
        gate_result+= 0.01f * (float)OutputY1_host[i];
    }
    std::cout<<"gate result = "<<gate_result<<std::endl;
    for(int i=0; i<ops_args.num_token; ++i){
        for(int j=0; j<ops_args.num_expert; ++j){
            int Off = i*ops_args.num_expert + j;
            std::cout<<"row#"<<i<<", expert#"<<j<<":  "<<host_gate_out[Off]<<std::endl;
        }
    }
    
    // moe_gating_topk_softmax check
    std::cout<<"\n-------------------- Topk output\n"<<std::endl;

    int Num_rows = ops_args.num_token;
    int Hidden_size = ops_args.hidden_size;
    int Topk = ops_args.topk;

    std::vector<bfloat16> topk_weight_host(Num_rows * Topk);
    std::vector<int32_t> expertIdx_host(Num_rows * Topk), rowIdx_host(Num_rows * Topk);
    int topk_weights_size_ = Num_rows * Topk * sizeof(bfloat16);
    int expertIdx_Size_ = Num_rows * Topk * sizeof(int32_t);
    int rowIdx_Size_ = Num_rows * Topk * sizeof(int32_t);
    
    CHECK_ACL(aclrtMemcpy(topk_weight_host.data(), topk_weights_size_, topkOp.GetOutput()[0], topk_weights_size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(expertIdx_host.data(), expertIdx_Size_, topkOp.GetOutput()[1], expertIdx_Size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(rowIdx_host.data(), rowIdx_Size_, topkOp.GetOutput()[2], rowIdx_Size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<Num_rows; ++i){
        std::cout<<"topk_weight: [";
        for(int j=0; j<Topk; ++j){
            int Off = i*Topk + j;
            std::cout<<(float)topk_weight_host[Off]<<',';
        }
        std::cout<<']'<<std::endl;
    }
    for(int i=0; i<Num_rows; ++i){
        std::cout<<"expertIdx: [";
        for(int j=0; j<Topk; ++j){
            int Off = i*Topk + j;
            std::cout<<expertIdx_host[Off]<<',';
        }
        std::cout<<']'<<std::endl;
    }
    for(int i=0; i<Num_rows; ++i){
        std::cout<<"rowIdx: [";
        for(int j=0; j<Topk; ++j){
            int Off = i*Topk + j;
            std::cout<<rowIdx_host[Off]<<',';
        }
        std::cout<<']'<<std::endl;
    }
    std::cout<<std::endl;

    // // copy result to host
    // auto tilingPtr = (const MoeInitRoutingTilingData *)tilingInfo.data();
    // size_t out_row = tilingPtr->n > active_rows ? active_rows : tilingPtr->n;
    // size_t expandedXSize = out_row * tilingPtr->k * tilingPtr->cols * sizeof(bfloat16);
    // std::vector<uint8_t> xOut(expandedXSize);
    // CHECK_ACL(aclrtMemcpy(xOut.data(), expandedXSize, moe_init_routing_args[3], expandedXSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    
    // for(int i=0; i<16; ++i){
    //     std::cout<<(float)(*(xOut.data()+i))<<", ";
    // }
    // std::cout<<std::endl;
    

    // size_t expandedRowIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    // std::vector<uint8_t> expandedRowIdxOut(expandedRowIdxSize);
    // CHECK_ACL(aclrtMemcpy(expandedRowIdxOut.data(), expandedRowIdxSize, moe_init_routing_args[4], expandedRowIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // size_t expandedExpertIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    // void *expandedExpertIdxOut;
    // CHECK_ACL(aclrtMallocHost((void **)(&expandedExpertIdxOut), expandedExpertIdxSize));
    // // printf(" moe_init_routing_args[5] %p\n",  moe_init_routing_args[5]);
    // CHECK_ACL(aclrtMemcpy(expandedExpertIdxOut, expandedExpertIdxSize, (void *)moe_init_routing_args[5], expandedExpertIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // auto rowIdx = (const float *)expandedExpertIdxOut;
    // std::cout << "\033[32;1mexpandedExpertIdxOut float: \033[0m" << std::endl;
    // for (auto i = 0; i < Num_rows * Topk; ++i) {
    //     std::cout << *(rowIdx+i) << ", ";
    // }
    // std::cout << std::endl;

    // auto rowIdxint = reinterpret_cast<const int32_t *>(expandedExpertIdxOut);
    // std::cout << "\033[32;1mexpandedExpertIdxOut 555: \033[0m" << std::endl;
    // for (auto i = 0; i < Num_rows * Topk; ++i) {
    //     std::cout << (int32_t)(*(rowIdxint+i)) << ", ";
    // }
    // std::cout << std::endl;
    


    // char * path_ = get_current_dir_name();
    // string path(path_);
    // WriteFile(path+"/golden/xOut.bin", xOut.data(), expandedXSize);
    // WriteFile(path+"/golden/expandedRowIdxOut.bin", expandedRowIdxOut.data(), expandedRowIdxSize);
    // WriteFile(path+"/golden/expandedExpertIdxOut.bin", expandedExpertIdxOut, expandedExpertIdxSize);

    // // system("cd ./golden/ && python3 compare_data.py golden_expandedX.bin xOut.bin bfloat16");
    // system("cd ./golden/ && python3 compare_data.py golden_expandedRowIdx.bin expandedRowIdxOut.bin int32");
    // system("cd ./golden/ && python3 compare_data.py golden_expandedExpertIdx.bin expandedExpertIdxOut.bin int32");

    
    // //--------------------MoeComputeExpertToken check

    std::cout<<"----------moe_compute_expert_tokens check"<<std::endl;
    int inputExpertNum = ops_args.num_expert;
    std::vector<uint32_t>hostC(inputExpertNum);
    CHECK_ACL(aclrtMemcpy(hostC.data(), inputExpertNum * sizeof(uint32_t), computeTokensOp.GetOutput()[0],
                          inputExpertNum * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for(int i=0; i<inputExpertNum; ++i){
        std::cout<<"index " << i << " data " << hostC[i] << std::endl;
    }


    // //--------------------group matmul1 check
    std::cout<<"----------group matmul1 check"<<std::endl;
    int real_row = std::min(ops_args.num_token, ops_args.active_rows) * ops_args.topk;
    int expert_weight_dim = ops_args.expert_weight_dim;
    std::vector<bfloat16> upProject_host(real_row * expert_weight_dim);
    CHECK_ACL(aclrtMemcpy(upProject_host.data(), real_row * expert_weight_dim * sizeof(uint16_t), groupMatmulOp1.GetOutput()[0],
                          real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)upProject_host[i]<<std::endl;

    // float rtol = 1.0f/256.0f;
    // int reported = 0;
    // int max_report = 100;
    // for(int i=0; i<real_row * expert_weight_dim; ++i){
    //     float got = upProject_host[i];
    //     float err = std::abs(got - 2.048f);
    //     float tol = rtol * std::abs(2.048f);
    //     if (err > tol) {
    //         if (reported < max_report) {
    //             std::cout<<"index "<<i<<": "<<got<<std::endl;
    //         }
    //         ++reported;
    //     }
    // }

    // //---------------- swiglu check
    // // copy result to host
    std::vector<bfloat16> swigluOut_host(real_row * expert_weight_dim / 2);
    CHECK_ACL(aclrtMemcpy(swigluOut_host.data(), real_row * expert_weight_dim * sizeof(uint16_t) / 2, swigluOp.GetOutput()[0],
                          real_row * expert_weight_dim * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout<<"----------swiglu output"<<std::endl;
    for(int i=0;i<100;++i)std::cout<<i<<' '<<(float)swigluOut_host[i]<<std::endl;
    // check result with a stride of 16
    swiglu_forward<bfloat16>(upProject_host, swigluOut_host, real_row, expert_weight_dim);

    // //-----------------group matmul2 check

    std::cout<<"----------group matmul2 check"<<std::endl;
    std::vector<bfloat16> downProject_host(real_row * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(downProject_host.data(), real_row * Hidden_size * sizeof(uint16_t), groupMatmulOp2.GetOutput()[0],
                          real_row * Hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)downProject_host[i]<<std::endl;

    // for(int i=0; i<real_row * Hidden_size; ++i){
    //     float got = downProject_host[i];
    //     float err = std::abs(got - 284.0f);
    //     float tol = rtol * std::abs(284.0f);
    //     if (err > tol) {
    //         if (reported < max_report) {
    //             std::cout<<"index "<<i<<": "<<got<<std::endl;
    //         }
    //         ++reported;
    //     }
    // }

    //-----------------Moe_Finalize_Routing_v2 check

    std::cout<<"----------moe_finalize_routing_v2 check"<<std::endl;
    std::vector<bfloat16> Final_Output(ops_args.num_token * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(Final_Output.data(), ops_args.num_token * ops_args.hidden_size * sizeof(uint16_t), finalizeOp.GetOutput()[0],
                          ops_args.num_token * ops_args.hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)Final_Output[i]<<std::endl;
    

    float rtol = 1.0f/256.0f;
    int reported = 0;
    int max_report = 100;

    for(int i=0; i<ops_args.num_token * ops_args.hidden_size; ++i){
        float got = Final_Output[i];
        float err = std::abs(got - 284.0f);
        float tol = rtol * std::abs(284.0f);
        if (err > tol) {
            if (reported < max_report) {
                std::cout<<"index "<<i<<": "<<got<<std::endl;
            }
            ++reported;
        }
    }

    // CHECK_ACL(aclrtFree(moe_init_routing_args[0]));
    // CHECK_ACL(aclrtFree(moe_init_routing_args[1]));
    // CHECK_ACL(aclrtFreeHost(expandedExpertIdxOut));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

