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
#include "moe_init_routing/tiling/moe_init_routing_tiling.h"
#include "moe_compute_expert_tokens/tiling/moe_compute_expert_tokens_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "../swiglu_forward/tiling/swiglu_forward_tiling.h"
#include "../moe_finalize_routing_v2/tiling/moe_finalize_routing_v2_tiling.h"
#include "../moe_gating_topk_softmax/tiling/tiling.h"
#include "../moe_gating_topk_softmax/tiling/tiling_def.h"
#include "add_rms_norm/tiling/add_rms_norm_tiling.h"
#include "rms_norm/tiling/tiling_data.h"
#include "attn_gqa/mega_attn.h"
#include "log.h"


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

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);
using namespace TileOps;
using namespace std;

size_t active_rows = 8;
size_t g_tilingKey = 1;

size_t Num_rows=8;
size_t Topk=2;
size_t Hidden_size=5120;


bool prepare_data(std::vector<void *> &args, std::vector<uint8_t> &tilingHost,
                    void *xDevice_, void *rowIdxDevice_, void *expertIdxDevice_)
{
    /*
    手动设置Input args, Output args
    -->调用Tiling
    #           num_rows:   topk:   hidden_size:    active_rows:
    # case0:    8           2       5120            8
    # case1:    4096        40      8               8  
    # case2:    1           48      1024            1
    # case3:    20          20      44321           20
    */
    const char *OpName = "moe_init_routing";

    std::vector<MoeInitRoutingTensorShape>Input;
    MoeInitRoutingTensorShape input_x, input_rowIdx, input_expertIdx;
    input_x.DimInfo.push_back(Num_rows), input_x.DimInfo.push_back(Hidden_size);
    input_rowIdx.DimInfo.push_back(Num_rows), input_rowIdx.DimInfo.push_back(Topk);
    input_expertIdx.DimInfo.push_back(Num_rows), input_expertIdx.DimInfo.push_back(Topk);
    Input.push_back(input_x);
    Input.push_back(input_rowIdx);
    Input.push_back(input_expertIdx);

    std::vector<MoeInitRoutingTensorShape>Output;
    MoeInitRoutingTensorShape expanded_activations, expanded_src_to_dst_row, new_expert_for_source_row;
    expanded_activations.DimInfo.push_back(std::min(Num_rows,active_rows)*Topk), expanded_activations.DimInfo.push_back(Hidden_size);
    expanded_src_to_dst_row.DimInfo.push_back(Num_rows*Topk);
    new_expert_for_source_row.DimInfo.push_back(Num_rows*Topk);
    Output.push_back(expanded_activations);
    Output.push_back(expanded_src_to_dst_row);
    Output.push_back(new_expert_for_source_row);    

    MoeInitRoutingTilingBase tiling_;
    if(tiling_.DoTiling((MoeInitRoutingTilingData *)tilingHost.data(),OpName,active_rows,Input,Output) == TilingStatus::TILING_FAILED)puts("tiling failed");
    auto tiling = (MoeInitRoutingTilingData *)tilingHost.data();



    // tiling获取
    size_t tiling_FileSize = sizeof(MoeInitRoutingTilingData);
    void *tilingDevice;
    char * path_ = get_current_dir_name();
    string path(path_);

    // golden生成
    // system("cp -r ../../../examples/moe/moe_init_routing/golden ./");
    // system("chmod -R 755 ./golden/");
    // system("cd ./golden/ && rm -rf ./*bin");
    // std::string genDataCmd = "cd ./golden/ && python3 gen_data.py " + std::to_string(tiling->n) + " " + std::to_string(tiling->k)
    //                             + " " + std::to_string(tiling->cols) + " "+ std::to_string(active_rows) + " float16";
    // system(genDataCmd.data());   

    size_t num_rows = tiling->n;    // 8
    size_t k = tiling->k;   // 2
    size_t cols = tiling->cols;  //5120
    uint32_t blockDim = tiling->coreNum;    // 1
    size_t out_row = num_rows > active_rows ? active_rows : num_rows;   // 8

    size_t x_FileSize = num_rows * cols * sizeof(bfloat16);
    size_t rowIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expertIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expandedX_FileSize = out_row * k * cols * sizeof(bfloat16);
    size_t expandedRowIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expandedExpertIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t workspace_FileSize = tiling_.GetUserWorkspace();

    // input: x
    // std::vector<bfloat16> xHost(num_rows * cols);
    // // ReadFile(path + "/golden/input_x.bin", x_FileSize, xHost.data(), x_FileSize);
    // fill_random<bfloat16>(xHost, 0.001f, 0.001f);
    // void *xDevice;
    // CHECK_ACL(aclrtMalloc(&xDevice, x_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(xDevice, x_FileSize, xHost.data(), x_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)xDevice_);    // 0
    tiling->x = xDevice_;
    
    // for(int i=0; i<16; ++i){
    //     std::cout<<(float)(*(xHost.data()+i))<<", ";
    // }
    // std::cout<<std::endl;

    // auto xFloat = reinterpret_cast<const float *>(xHost.data());
    // std::cout << "\033[32;1mData X: \033[0m" << std::endl;
    // for (auto i = 0; i < 16; ++i) {
    //     std::cout << (float)(*(xFloat+i)) << ", ";
    // }
    // std::cout << std::endl;

    // input: rowIdx
    // std::vector<uint8_t> rowIdxHost(rowIdx_FileSize);
    // ReadFile(path + "/golden/input_rowIdx.bin", rowIdx_FileSize, rowIdxHost.data(), rowIdx_FileSize);
    // void *rowIdxDevice;
    // CHECK_ACL(aclrtMalloc(&rowIdxDevice, rowIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(rowIdxDevice, rowIdx_FileSize, rowIdxHost.data(), rowIdx_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)rowIdxDevice_);   // 1
    tiling->rowIdx = rowIdxDevice_;

    // auto rowIdxPtr = (const int32_t *)rowIdxHost.data();
    // for (auto i = 0; i < 16; i++) {
    //     std::cout << *(rowIdxPtr + i) << " ";
    // }
    // std::cout << std::endl;

    // input: expertIdx
    // std::vector<uint8_t> expertIdxHostData(expertIdx_FileSize);
    // ReadFile(path + "/golden/input_expertIdx.bin", expertIdx_FileSize, expertIdxHostData.data(), expertIdx_FileSize);
    // void *expertIdxDevice;
    // void *expertIdxHost;
    // CHECK_ACL(aclrtMallocHost((void **)(&expertIdxHost), expertIdx_FileSize));
    // CHECK_ACL(aclrtMemcpy(expertIdxHost, expertIdx_FileSize, expertIdxHostData.data(), expertIdx_FileSize, ACL_MEMCPY_HOST_TO_HOST));
    // CHECK_ACL(aclrtMalloc(&expertIdxDevice, expertIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(expertIdxDevice, expertIdx_FileSize, expertIdxHost, expertIdx_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)expertIdxDevice_);    // 2
    tiling->expertIdx = expertIdxDevice_;

    // printf("==== expertIdxDevice %p\n", expertIdxDevice);
    // auto pointers = (const int32_t *)expertIdxHost;
    // for (auto i = 0; i < 16; i++) {
    //     std::cout << *(pointers + i) << ", ";
    // }
    // std::cout << std::endl;

    // output: expandedX
    void *expandedXDevice;
    CHECK_ACL(aclrtMalloc(&expandedXDevice, expandedX_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    args.push_back((void *)expandedXDevice);    // 3
    tiling->expandedX = expandedXDevice;

    // output: expandedRowIdx
    void *expandedRowIdxDevice;
    CHECK_ACL(aclrtMalloc(&expandedRowIdxDevice, expandedRowIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    args.push_back((void *)expandedRowIdxDevice);   // 4
    tiling->expandedRowIdx = expandedRowIdxDevice;

    // output: expandedExpertIdx
    void *expandedExpertIdxDevice;
    CHECK_ACL(aclrtMalloc(&expandedExpertIdxDevice, expandedExpertIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    args.push_back((void *)expandedExpertIdxDevice); // 5
    tiling->expandedExpertIdx = expandedExpertIdxDevice;
    // printf("=== expandedExpertIdxDevice %p\n", expandedExpertIdxDevice);

    // workspace
    void *workspaceDevice;
    CHECK_ACL(aclrtMalloc(&workspaceDevice, workspace_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    args.push_back((void *)workspaceDevice);    // 6
    tiling->workspace = workspaceDevice;

    // tiling
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tiling_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingDevice, tiling_FileSize, tilingHost.data(), tiling_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)tilingDevice);   // 7

    // tilingKey
    g_tilingKey = tiling->tilingkey;
    args.push_back((void *)g_tilingKey);  // 8

    void *assistDevice;
    size_t assistSize =  assist.size()* sizeof(int32_t);
    CHECK_ACL(aclrtMalloc(&assistDevice, assistSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(assistDevice, assistSize, assist.data(), assistSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)assistDevice);   // 1
    tiling->assist = assistDevice;

    return true;
}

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

// add expert node

uint32_t Ops_Runner_Expert(OpGraphTileConverter &Converter, OpsInputAddr &OpInput, OpsOutputAddr &OpOutput, ModelArgs &OpArgs)
{
    Num_rows = OpArgs.num_token;
    Topk = OpArgs.topk;
    Hidden_size = OpArgs.hidden_size;
    uint64_t expert_weight_dim = OpArgs.expert_weight_dim;
    active_rows = OpArgs.active_rows;
    int64_t M = Num_rows * Topk;
    int inputExpertNum = 128;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;

    std::cout<<"Num_rows = "<<Num_rows<<std::endl
             <<"Topk = "<<Topk<<std::endl
             <<"Hidden_size = "<<Hidden_size<<std::endl
             <<"expert_weight_dim = "<<expert_weight_dim<<std::endl
             <<"active_rows = "<<active_rows<<std::endl;

    //prepare data ---- gate
    std::vector<bfloat16> host_hidden_states(Num_rows * Hidden_size);
    std::vector<bfloat16> host_gate_weight(Hidden_size * inputExpertNum);

    // 输出tensor
    std::vector<bfloat16> host_gate_out(Num_rows * inputExpertNum);

    // 分配显存，并搬移数据
    void *gate_weight, *gate_out;
    // void *hidden_states;
    void *hidden_states = OpInput[0];

    fill_random<bfloat16>(host_hidden_states, 0.001f, 0.001f);

    for(int i=0; i<Hidden_size; ++i){
        for(int j=0; j<Topk; ++j){
            int Off = i*inputExpertNum + j;
            host_gate_weight[Off] = (bfloat16)(0.1f*(j + 1));
        }
    }

    size_t hidden_states_size = Num_rows * Hidden_size * sizeof(bfloat16);
    size_t gate_weight_size = Hidden_size * inputExpertNum * sizeof(bfloat16);
    size_t gate_out_size = Num_rows * inputExpertNum * sizeof(bfloat16);

    // CHECK_ACL(aclrtMalloc(&hidden_states, hidden_states_size, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(hidden_states, hidden_states_size, host_hidden_states.data(), hidden_states_size, ACL_MEMCPY_HOST_TO_DEVICE));
    
    CHECK_ACL(aclrtMalloc(&gate_weight, gate_weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(gate_weight, gate_weight_size, host_gate_weight.data(), gate_weight_size, ACL_MEMCPY_HOST_TO_DEVICE));

    
    CHECK_ACL(aclrtMalloc(&gate_out, gate_out_size, ACL_MEM_MALLOC_HUGE_FIRST));

    struct GateArgs{
        void* hidden_states_;
        void* gate_weight_;
        void* gate_out_;
        uint64_t M_, N_, K_;
        uint64_t projTM_, projTN_;

        GateArgs(void* hidden_states, void* up_and_gate_weight, void* up_and_gate_out, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN):hidden_states_(hidden_states), gate_weight_(up_and_gate_weight), gate_out_(up_and_gate_out), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
    };
    GateArgs *gate_args = (GateArgs*)malloc(sizeof(GateArgs));
    *gate_args = GateArgs(hidden_states, gate_weight, gate_out, Num_rows, inputExpertNum, Hidden_size, 1, 32);
    // GateArgs gate_args = GateArgs(hidden_states, gate_weight, gate_out, Num_rows, inputExpertNum, Hidden_size, 1, 32);

    // prepare data ---- moe_gating_topk_softmax

    void *topk_weight_, *expertIdx_, *rowIdx_;
     
    uint64_t topk_weights_size_ = Num_rows  * Topk * sizeof(uint16_t);
    size_t rowIdx_Size_ = Num_rows * Topk * sizeof(int32_t);
    size_t expertIdx_Size_ = Num_rows * Topk * sizeof(int32_t);

    CHECK_ACL(aclrtMalloc(&topk_weight_, topk_weights_size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&rowIdx_, rowIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&expertIdx_, expertIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));

    MoeGatingTopKSoftmaxPerfTilingData tilingData_topk = DoOpTiling(Num_rows, inputExpertNum, Topk, 98304, 20);
    MoeGatingTopKSoftmaxPerfParamsHost *params_topk = (MoeGatingTopKSoftmaxPerfParamsHost*)malloc(sizeof(MoeGatingTopKSoftmaxPerfParamsHost));
    *params_topk = {
        gate_args->gate_out_,
        topk_weight_,
        expertIdx_,
        rowIdx_,
        tilingData_topk
    };
    // MoeGatingTopKSoftmaxPerfParamsHost params_topk {
    //     gate_args.gate_out_,
    //     topk_weight_,
    //     expertIdx_,
    //     rowIdx_,
    //     tilingData_topk
    // };

    // prepare data ---- moe_init_routing

    std::vector<void *> moe_init_routing_args;
    std::vector<uint8_t> tilingInfo(sizeof(MoeInitRoutingTilingData));
    prepare_data(moe_init_routing_args, tilingInfo, hidden_states, rowIdx_, expertIdx_);    

    auto routing_args = (MoeInitRoutingTilingData*)malloc(sizeof(MoeInitRoutingTilingData));
    memcpy(routing_args, tilingInfo.data(), tilingInfo.size());
    print_tiling(routing_args);

    // prepare input data ---- moe_compute_expert_tokens
    void *data[3];
    void* ExpertNum = &inputExpertNum;

    std::vector<uint32_t> hostC(inputExpertNum);
    fill_random<uint32_t>(hostC, 0, 0);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  M * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMalloc(&data[1],  inputExpertNum * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[1], inputExpertNum * sizeof(uint32_t), hostC.data(), 128, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    MoeComputeExpertTokensTilingData tilingData_computeToken_;
    std::vector<int64_t> inShape_computeToken {M};
    
    Tiling4MoeComputeExpertTokens(inShape_computeToken, inputExpertNum, tilingData_computeToken_, 20);
    tilingData_computeToken_.outData = data[1];
    CHECK_ACL(aclrtMalloc(&data[2],  tilingData_computeToken_.userWorkspaceSize * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    tilingData_computeToken_.ws = data[2];
    tilingData_computeToken_.inData = routing_args->expandedExpertIdx;

    MoeComputeExpertTokensTilingData *tilingData_computeToken = (MoeComputeExpertTokensTilingData*)malloc(sizeof(MoeComputeExpertTokensTilingData));
    *tilingData_computeToken = tilingData_computeToken_;


    //----------------------- group matmul1
    /*
    m ---> real_row
    k ---> Hidden_size
    n ---> expert_weight_dim
    */

    void *expertWeight1_device, *upProject_device;
    std::vector<bfloat16> expertWeight1_host(Hidden_size * expert_weight_dim * inputExpertNum), upProject_host(real_row * expert_weight_dim);
    // fill matrix with random values
    fill_random<bfloat16>(expertWeight1_host, 0.01f, 0.01f);
    fill_random<bfloat16>(upProject_host, 0.0f, 0.0f);

    // malloc gm and perform memcpy

    CHECK_ACL(aclrtMalloc(&expertWeight1_device,  Hidden_size * expert_weight_dim * inputExpertNum * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(expertWeight1_device, Hidden_size * expert_weight_dim * inputExpertNum * sizeof(uint16_t), expertWeight1_host.data(),
                          Hidden_size * expert_weight_dim * inputExpertNum * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&upProject_device,  real_row * expert_weight_dim * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(upProject_device, real_row * expert_weight_dim * sizeof(uint16_t), upProject_host.data(),
                          real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    struct GroupedMatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        void* groupList;
    };
    /*
    expandedX  ---- shape[real_row, Hidden_size]
    */

    GroupedMatmulArgs *group_matmul_args1 = (GroupedMatmulArgs*)malloc(sizeof(GroupedMatmulArgs));
    *group_matmul_args1 = {routing_args->expandedX, expertWeight1_device,
                         upProject_device, real_row, expert_weight_dim, Hidden_size, tilingData_computeToken->outData};
    // GroupedMatmulArgs group_matmul_args1{routing_args->expandedX, expertWeight1_device,
    //                      upProject_device, real_row, expert_weight_dim, Hidden_size, tilingData_computeToken.outData};

    // --------------------------- swiglu
    void *swigluOut_device;
    /*
    M ----> real_row
    N ----> expert_weight_dim
    */

    std::vector<bfloat16> swigluOut_host(real_row * expert_weight_dim / 2);
    // fill matrix with random values
    fill_random<bfloat16>(swigluOut_host, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&swigluOut_device,  real_row * expert_weight_dim * sizeof(uint16_t) / 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(swigluOut_device, real_row * expert_weight_dim * sizeof(uint16_t) / 2, swigluOut_host.data(),
                          real_row * expert_weight_dim * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    SwiGluForwardTilingData tilingData_swiglu_;
    std::vector<int64_t> inShape_swiglu {(int64_t)real_row, (int64_t)expert_weight_dim};
    const uint32_t dataType_swiglu = TENSOR_DTYPE_BF16;
    SwiGluForwardTiling(inShape_swiglu, upProject_device, swigluOut_device, dataType_swiglu, tilingData_swiglu_, 20, -1);
    
    SwiGluForwardTilingData *tilingData_swiglu = (SwiGluForwardTilingData*)malloc(sizeof(SwiGluForwardTilingData));
    *tilingData_swiglu = tilingData_swiglu_;

    std::cout << " in addr " << tilingData_swiglu->inData << "\n"
              << " out addr " << tilingData_swiglu->outData << "\n"
              << "tilingData_swiglu.rowLen " << tilingData_swiglu->rowLen << "\n"
              << "tilingData_swiglu.colLen " << tilingData_swiglu->colLen << "\n"
              << "tilingData_swiglu.rowLenPerTile " <<tilingData_swiglu->rowLenPerTile << "\n"
              << "tilingData_swiglu.colLenPerTile " <<tilingData_swiglu->colLenPerTile << "\n"
              << "tilingData_swiglu.tileNumPerLine " <<tilingData_swiglu->tileNumPerLine << "\n"
              << "tilingData_swiglu.basicRowLen " <<tilingData_swiglu->basicRowLen << "\n"
              << "tilingData_swiglu.basicColLen " <<tilingData_swiglu->basicColLen << "\n"
              << "tilingData_swiglu.dataType " <<tilingData_swiglu->dataType << "\n"
              << std::endl;

    //---------------------------- group matmul2

    void *expertWeight2_device, *downProject_device;
    std::vector<bfloat16> expertWeight2_host(Hidden_size * expert_weight_dim/2 * inputExpertNum), downProject_host(real_row * Hidden_size);
    // fill matrix with random values
    fill_random<bfloat16>(expertWeight2_host, 0.1f, 0.1f);
    fill_random<bfloat16>(downProject_host, 0.0f, 0.0f);

    // malloc gm and perform memcpy

    CHECK_ACL(aclrtMalloc(&expertWeight2_device,  Hidden_size * expert_weight_dim/2 * inputExpertNum * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(expertWeight2_device, Hidden_size * expert_weight_dim/2 * inputExpertNum * sizeof(uint16_t), expertWeight2_host.data(),
                          Hidden_size * expert_weight_dim/2 * inputExpertNum * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&downProject_device,  real_row * Hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(downProject_device, real_row * Hidden_size * sizeof(uint16_t), downProject_host.data(),
                          real_row * Hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    // GroupedMatmulArgs group_matmul_args2{tilingData_swiglu.outData, expertWeight2_device,
    //                      downProject_device, real_row, Hidden_size, expert_weight_dim/2, tilingData_computeToken.outData};

    GroupedMatmulArgs *group_matmul_args2 = (GroupedMatmulArgs*)malloc(sizeof(GroupedMatmulArgs));
    *group_matmul_args2 = {tilingData_swiglu->outData, expertWeight2_device,
                         downProject_device, real_row, Hidden_size, expert_weight_dim/2, tilingData_computeToken->outData};

    //-----------------------moe_finalize_routing prepare data
    
    uint64_t hidden_state_size = Topk * Num_rows * Hidden_size * sizeof(uint16_t);
    uint64_t topk_weights_size = Topk  * Num_rows * sizeof(uint16_t);
    uint64_t expanded_row_idx_size = Topk  * Num_rows  * sizeof(uint32_t);
    uint64_t topk_ids_size = Num_rows  * Topk * sizeof(uint32_t);

    uint64_t out_hidden_state_size = Num_rows  * Hidden_size * sizeof(uint16_t);
    std::vector<bfloat16> out_host_hidden_state(Num_rows  * Hidden_size);
    fill_random<bfloat16>(out_host_hidden_state, 0.0f, 0.0f);

    std::vector<bfloat16> topk_weights(topk_weights_size);
    fill_random<bfloat16>(topk_weights, 0.125f, 0.125f);

    // malloc gm and perform memcpy
    TileOps::MoeFinalizeRoutingV2TilingData tilingData_finalize_;
    tilingData_finalize_.expandedPermutedRows = group_matmul_args2->C;

    // CHECK_ACL(aclrtMalloc(&(tilingData_finalize.scales),  topk_weights_size, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(tilingData_finalize.scales, topk_weights_size, topk_weights.data(),
    //                       topk_weights_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    tilingData_finalize_.scales = topk_weight_;

    tilingData_finalize_.expandedSrcToDstRow = routing_args->expandedRowIdx;
    tilingData_finalize_.expertForSourceRow = routing_args->expertIdx;

    CHECK_ACL(aclrtMalloc(&(tilingData_finalize_.out),  out_hidden_state_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData_finalize_.out, out_hidden_state_size, out_host_hidden_state.data(),
                          out_hidden_state_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    TileOps::MoeFinalizeRoutingV2InputShapes inputs_MoeFinalize;
    inputs_MoeFinalize.expandedXShape = {int(Topk * Num_rows), int(Hidden_size)};  // Input, MoeF的FN输出，2D tensor; 数据类型是 FLOAT16、BFLOAT16、FLOAT32
    inputs_MoeFinalize.expandedRowIdxShape = {int(Topk * Num_rows)};  // Input, 1D tensor
    inputs_MoeFinalize.x1OptionalShape = {};  // Input, 2D tensor
    inputs_MoeFinalize.x2OptionalShape = {};  // Input, 2D tensor
    inputs_MoeFinalize.biasOptionalShape = {};  // Input, 2D tensor
    inputs_MoeFinalize.scalesOptionalShape = {int(Num_rows), int(Topk)};  // Input, 2D tensor
    inputs_MoeFinalize.expertIdxOptionalShape = {int(Num_rows), int(Topk)};  // Input, 2D tensor
    inputs_MoeFinalize.outShape = {int(Num_rows), int(Hidden_size)}; // Output, out, 2D tensor
    inputs_MoeFinalize.workspaceSizeShape = {0};  // Output, 需要在Device侧申请的workspace大小
    inputs_MoeFinalize.dropPadModeOptional = 0;  //  Input, int64数据类型，表示是否支持丢弃模式，取值范围为0，默认值为0

    int64_t tileNums_MoeFinalize = 20;
    int64_t ubSize_MoeFinalize = 16*1024;
    TileOps::DataType dataType_MoeFinalize = TileOps::DataType::BF16;
    TileOps::Tiling4MoeFinalizeRoutingV2(inputs_MoeFinalize, tilingData_finalize_, tileNums_MoeFinalize, ubSize_MoeFinalize, dataType_MoeFinalize);
    CHECK_ACL(aclrtMalloc(&(tilingData_finalize_.userWS), tilingData_finalize_.workSpaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    MoeFinalizeRoutingV2TilingData *tilingData_finalize = (MoeFinalizeRoutingV2TilingData*)malloc(sizeof(MoeFinalizeRoutingV2TilingData));
    *tilingData_finalize = tilingData_finalize_;
    
    //---------------------- gate node
    auto inputHiddenStateNode = std::make_shared<InputNode>(hidden_states,
                      std::vector<int>{int(Num_rows), int(Hidden_size)});

    auto inputGateWeightNode = std::make_shared<InputNode>(gate_weight, 
                      std::vector<int>{int(Hidden_size), int(inputExpertNum)});

    auto gateNode = std::make_shared<OpNode>(std::vector<void*>{gate_out},
                      std::vector<void*>{hidden_states, gate_weight},
                      std::vector<std::vector<int>>{std::vector<int>{int(Num_rows), int(inputExpertNum)}},
                      std::vector<TileInfo>{TileInfo{1, 32}}, 
                      "tile_up_proj", "tile_up_proj_op.o",
                      gate_args, sizeof(*gate_args), 0);

    //----------------------- moe_gating_topk_softmax

    std::vector<std::vector<int>> outputShapes_topk = {
        {int(Num_rows), int(Topk)},
        {int(Num_rows), int(Topk)},
        {int(Num_rows), int(Topk)}
    };
 
    auto moeTopkNode = std::make_shared<OpNode>(std::vector<void*>{params_topk->out0, params_topk->out1, params_topk->out2}, /*OpType::MATMUL,*/
                      std::vector<void*>{params_topk->in0},
                      outputShapes_topk,
                      std::vector<TileInfo>{TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
                                            TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
                                            TileInfo{int(tilingData_topk.blockFormer), int(Topk)}},
                      "moe_gating_topk_softmax","moe_gating_topk_softmax.o",
                      params_topk, sizeof(*params_topk), 1);

    //----------------------- moe_init_routing node
    auto inputXNode = std::make_shared<InputNode>(routing_args->x,
                      std::vector<int>{int(routing_args->n), int(routing_args->cols)});
    auto inputRowIdxNode = std::make_shared<InputNode>(routing_args->rowIdx,
                      std::vector<int>{int(routing_args->n), int(routing_args->k)});
    auto inputExpertIdxNode = std::make_shared<InputNode>(routing_args->expertIdx,
                      std::vector<int>{int(routing_args->n), int(routing_args->k)});
    auto InitRoutingNode = std::make_shared<OpNode>(
                      std::vector<void*>{routing_args->expandedX, routing_args->expandedRowIdx, routing_args->expandedExpertIdx},
                      std::vector<void*>{routing_args->x, routing_args->rowIdx, routing_args->expertIdx},
                      std::vector<std::vector<int>>{{int(std::min(int(active_rows), int(routing_args->n)) * routing_args->k), int(routing_args->cols)},
                                                    {int(routing_args->n * routing_args->k)},
                                                    {int(routing_args->n * routing_args->k)}},
                      std::vector<TileInfo>{TileInfo({}), TileInfo({}), TileInfo({})},
                      "moe_init_routing","moe_init_routing.o",
                      routing_args, tilingInfo.size(), 1);
    InitRoutingNode->opType = OpType::MoeInitRouting;
    
                      
    //----------------------- moe_compute_expert_tokens node 

    auto moeComputeExpertTokensNode = std::make_shared<OpNode>(std::vector<void*>{tilingData_computeToken->outData}, /*OpType::MATMUL,*/
                      std::vector<void*>{tilingData_computeToken->inData},
                      std::vector<std::vector<int>>{std::vector<int>{inputExpertNum}},
                      std::vector<TileInfo>{TileInfo{{inputExpertNum / int(tilingData_computeToken->usedCoreNumBefore)}}},
//                                                               std::vector<TileInfo>{TileInfo({1})},
                      "moe_compute_expert_tokens","moe_compute_expert_tokens.o",
                      tilingData_computeToken, sizeof(*tilingData_computeToken), 1);

                      
    //------------------------grouped matmul1 node
    auto inputExpertWeight1Node = std::make_shared<InputNode>(expertWeight1_device,
                      std::vector<int>{int(inputExpertNum), int(Hidden_size), int(expert_weight_dim)});
    int averageRowPerTile = 1;
    // assert(
    //     real_row % inputExpertNum == 0 &&
    //     "Currently, grouped matmul only supports cases where M is evenly divisible by problemCnt."
    // );

    auto groupedMatmul1Node = std::make_shared<OpNode>(std::vector<void*>{upProject_device},
                      std::vector<void*>{group_matmul_args1->A, group_matmul_args1->B, group_matmul_args1->groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(real_row), int(expert_weight_dim)}},
                      std::vector<TileInfo>{TileInfo{averageRowPerTile, int(expert_weight_dim)}},
                      "tiled_grouped_matmul", "tiled_grouped_matmul_op.o",
                      group_matmul_args1, sizeof(GroupedMatmulArgs), 0);


    // -----------------------swiglu node
    auto swigluNode = std::make_shared<OpNode>(std::vector<void*>{tilingData_swiglu->outData},
                      std::vector<void*>{tilingData_swiglu->inData},
                      std::vector<std::vector<int>>{{int(real_row), int(expert_weight_dim/2)}},
                      std::vector<TileInfo>{TileInfo{int(tilingData_swiglu->rowLenPerTile), int(tilingData_swiglu->colLenPerTile)}},
                      "swiglu_forward", "swiglu_forward.o",
                      tilingData_swiglu, sizeof(*tilingData_swiglu), 1);

    // -----------------------group matmul2 node
    auto inputExpertWeight2Node = std::make_shared<InputNode>(expertWeight2_device,
                      std::vector<int>{int(inputExpertNum), int(expert_weight_dim/2), int(Hidden_size)});

    auto groupedMatmul2Node = std::make_shared<OpNode>(std::vector<void*>{downProject_device},
                      std::vector<void*>{group_matmul_args2->A, group_matmul_args2->B, group_matmul_args2->groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(real_row), int(Hidden_size)}},
                      std::vector<TileInfo>{TileInfo{averageRowPerTile, int(Hidden_size)}},
                      "tiled_grouped_matmul", "tiled_grouped_matmul_op.o",
                      group_matmul_args2, sizeof(GroupedMatmulArgs), 0);

    // -----------------------moe_finalize_routing node

    auto inputscales = std::make_shared<InputNode>(tilingData_finalize->scales,
                                                         inputs_MoeFinalize.scalesOptionalShape);

    auto moeFinalizeRoutingNode = std::make_shared<OpNode>(std::vector<void*>{tilingData_finalize->out}, /*OpType::NormRope,*/
                                                 std::vector<void*>{tilingData_finalize->expandedPermutedRows,
                                                                    tilingData_finalize->scales,
                                                                    tilingData_finalize->expandedSrcToDstRow,
                                                                    tilingData_finalize->expertForSourceRow
                                                                    },
                                                 std::vector<std::vector<int>>{std::vector<int>{int(Num_rows), int(Hidden_size)}},
                                                 std::vector<TileInfo>{TileInfo(tilingData_finalize->normalCoreHandleNum, tilingData_finalize->normalH)},
                                                 "moe_finalize_routing_v2", "moe_finalize_routing_demo.o", tilingData_finalize, sizeof(*tilingData_finalize), 1); // (2, 1632)


    // Converter.addInputNode(inputHiddenStateNode);
    Converter.addInputNode(inputGateWeightNode);
    Converter.addOp(gateNode);

    Converter.addOp(moeTopkNode);
    
    Converter.addOp(InitRoutingNode);

    Converter.addOp(moeComputeExpertTokensNode);

    Converter.addInputNode(inputExpertWeight1Node);
    Converter.addOp(groupedMatmul1Node);

    Converter.addOp(swigluNode);

    Converter.addInputNode(inputExpertWeight2Node);
    Converter.addOp(groupedMatmul2Node);

    Converter.addOp(moeFinalizeRoutingNode);

    OpOutput.push_back(tilingData_finalize->out);
    return 0;
}

uint32_t Ops_Runner_AddRmsNorm(OpGraphTileConverter &Converter, OpsInputAddr &OpInput, OpsOutputAddr &OpOutput, ModelArgs &OpArgs)
{

    AsdOps::TilingTensor xShape,x1Shape,x2Shape,gammaShape,yShape,rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    //输入向量x的类型DTYPE 0：half 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型

    uint32_t num_token = OpArgs.num_token;
    uint32_t hidden_size = OpArgs.hidden_size;

    xShape = AsdOps::TilingTensor(2, {num_token, hidden_size});
    x1Shape = AsdOps::TilingTensor(2, {num_token, hidden_size});
    x2Shape = AsdOps::TilingTensor(2, {num_token, hidden_size});
    gammaShape = AsdOps::TilingTensor(1, {hidden_size});
    yShape = AsdOps::TilingTensor(2, {num_token, hidden_size});
    rstdShape = AsdOps::TilingTensor(1, {num_token});

    uint64_t InputXSize=xShape.GetNumel()*sizeof(bfloat16);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(bfloat16);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);

    std::vector<bfloat16> InputX1_host(num_token * hidden_size);
    std::vector<bfloat16> InputX2_host(num_token * hidden_size);
    std::vector<bfloat16> InputGamma_host(hidden_size);

    fill_random<bfloat16>(InputX1_host, -2.0f, 2.0f);
    fill_random<bfloat16>(InputX2_host, -2.0f, 2.0f);
    fill_random<bfloat16>(InputGamma_host, 1.0f, 1.0f);

    void *InputX1_device = OpInput[0];
    void *InputX2_device = OpInput[1];
    // void *InputX2_device;
    bfloat16 *InputGamma_device;
    bfloat16 *OutputX_device;
    bfloat16 *OutputY_device;
    float *OutputRstd_device;

    // CHECK_ACL(aclrtMalloc((void **)&InputX1_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMalloc((void **)&InputX2_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // CHECK_ACL(aclrtMemcpy(InputX1_device, InputXSize, InputX1_host.data(), InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    // CHECK_ACL(aclrtMemcpy(InputX2_device, InputXSize, InputX2_host.data(), InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host.data(), InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));

    const float epsilon=1e-6;

    uint64_t TilingSize=sizeof(AsdOps::AddRmsNormForwardTilingData);
    AsdOps::AddRmsNormForwardTilingData *add_rms_norm_args = (AsdOps::AddRmsNormForwardTilingData*)malloc(TilingSize);
    if(AsdOps::AddRmsNormTiling(InputX1_device, InputX2_device, InputGamma_device, OutputX_device, OutputY_device, OutputRstd_device,
                                xShape, gammaShape, epsilon, add_rms_norm_args, 2))puts("Tiling fault!");

    
    printf("%d\n%d\n%d\n%d\n%d\n%.4f\n%.4f\n%d\n",add_rms_norm_args->numRow,
    add_rms_norm_args->numCol,
    add_rms_norm_args->blockFactor,
    add_rms_norm_args->rowFactor,
    add_rms_norm_args->ubFactor,
    add_rms_norm_args->epsilon,
    add_rms_norm_args->avgFactor,
    add_rms_norm_args->tilingkey);

    auto inputX1Node = std::make_shared<InputNode>(InputX1_device,
                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    
    auto inputX2Node = std::make_shared<InputNode>(InputX2_device,
                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    //InputGamma
    auto inputGammaNode = std::make_shared<InputNode>(InputGamma_device,
                      std::vector<int>{int(gammaShape.info[0])});

    auto AddRmsNormNode = std::make_shared<OpNode>(
                    std::vector<void*>{OutputX_device, OutputY_device, OutputRstd_device},
                    std::vector<void*>{InputX1_device, InputX2_device, InputGamma_device},
                    std::vector<std::vector<int>>{{int(xShape.info[0]), int(xShape.info[1])},
                                                  {int(xShape.info[0]), int(xShape.info[1])},
                                                  {int(xShape.info[0])}},
                    std::vector<TileInfo>{TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                                          TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                                          TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor)})},
                    "add_rms_norm","add_rms_norm_op.o",
                    add_rms_norm_args, sizeof(*add_rms_norm_args), 1);
    

    // Converter.addInputNode(inputX1Node);
    // Converter.addInputNode(inputX2Node);
    Converter.addInputNode(inputGammaNode);
    
    Converter.addOp(AddRmsNormNode);    

    OpOutput.push_back(OutputY_device);
    OpOutput.push_back(OutputX_device);
    return 0;
}

uint32_t Ops_Runner_Split_RmsNorm(OpGraphTileConverter &Converter, OpsInputAddr &OpInput, OpsOutputAddr &OpOutput, ModelArgs &OpArgs, uint32_t Offset, uint32_t strideQKV, uint32_t stride_)
{
    uint32_t num_token = OpArgs.num_token;
    uint32_t hidden_size = stride_;

    AsdOps::TilingTensor xShape,gammaShape,yShape,rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    xShape = AsdOps::TilingTensor(2, {num_token, strideQKV});
    gammaShape = AsdOps::TilingTensor(1, {hidden_size});
    yShape = AsdOps::TilingTensor(2, {num_token, stride_});
    rstdShape = AsdOps::TilingTensor(1, {num_token});

    const float epsilon=1e-6;

    uint64_t InputXSize=xShape.GetNumel()*sizeof(bfloat16);
    uint64_t InputYSize=yShape.GetNumel()*sizeof(bfloat16);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(bfloat16);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);
    // bfloat16 *InputX_host=(bfloat16*)malloc(InputXSize);
    // bfloat16 *InputGamma_host=(bfloat16*)malloc(InputGammaSize);
    // bfloat16 *OutputY_host=(bfloat16*)malloc(InputYSize);
    // std::vector<bfloat16> InputX_host(xShape.GetNumel());
    std::vector<bfloat16> InputGamma_host(gammaShape.GetNumel());

    // fill_random<bfloat16>(InputX_host, 1.0f, 1.0f);
    fill_random<bfloat16>(InputGamma_host, -5.0f, 5.0f);
    
    // for(int i=0; i<100; ++i)std::cout<<"idx#"<<i<<": "<<(float)InputX_host[i]<<std::endl;

    // for(int i=0; i<100; ++i)std::cout<<"idx#"<<i<<": "<<(float)InputGamma_host[i]<<std::endl;

    void *InputX_device = OpInput[0];
    void *InputGamma_device;
    void *OutputY_device;
    void *OutputRstd_device;

    // CHECK_ACL(aclrtMalloc((void **)&InputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // CHECK_ACL(aclrtMemcpy(InputX_device, InputXSize, InputX_host.data(), InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host.data(), InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));

    auto rms_norm_args = (AsdOps::RmsNormForwardTilingData*)malloc(sizeof(AsdOps::RmsNormForwardTilingData));
    if(AsdOps::RmsNormTiling((void*)((bfloat16*)InputX_device + Offset), InputGamma_device, OutputY_device, OutputRstd_device, 
                            xShape, gammaShape, epsilon, rms_norm_args, 2, xShape.info[1]))puts("Tiling fault!");
    
    printf("%d\n%d\n%d\n%d\n%d\n%d\n%.4f\n%.4f\n%d\n",rms_norm_args->numRow,
    rms_norm_args->numCol,
    rms_norm_args->stride,
    rms_norm_args->blockFactor,
    rms_norm_args->rowFactor,
    rms_norm_args->ubFactor,
    rms_norm_args->epsilon,
    rms_norm_args->avgFactor,
    rms_norm_args->tilingkey);

    auto inputXNode = std::make_shared<InputNode>(InputX_device,
                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    
    //InputGamma
    auto inputGammaNode = std::make_shared<InputNode>(InputGamma_device,
                      std::vector<int>{int(gammaShape.info[0])});

    auto RmsNormNode = std::make_shared<OpNode>(
                    std::vector<void*>{OutputY_device, OutputRstd_device},
                    std::vector<void*>{InputX_device, InputGamma_device},
                    std::vector<std::vector<int>>{{int(yShape.info[0]), int(yShape.info[1])},
                                                  {int(rstdShape.info[0])}},
                    std::vector<TileInfo>{TileInfo(std::vector<int>{int(rms_norm_args->blockFactor), int(yShape.info[1])}),
                                          TileInfo({int(rms_norm_args->blockFactor)})},
                    "rms_norm_forward","rms_norm_op.o",
                    rms_norm_args, sizeof(*rms_norm_args), 1);

    // Converter.addInputNode(inputXNode);
    Converter.addInputNode(inputGammaNode);
    
    Converter.addOp(RmsNormNode);

    OpOutput.push_back(OutputY_device);
    return 0;
}

int main(int argc, char* argv[])
{
    if (argc != 8) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file> <active rows> <tilingKey> <case#>\n", argv[0]);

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

    /*
struct ModelArgs{
    int num_token;
    int active_rows;
    int topk;
    int hidden_size;
    int num_expert;
    int expert_weight_dim;
    int head_dim;
    int num_head;
    int kvHeads;
    int intermediate_size;
    std::string DataPath;
};
    */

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

    OpGraphTileConverter Converter;
    OpsInputAddr InputAttn, InputMatmul, InputPrepareMLP, InputMoe, Input;
    OpsInputAddr InputMatmul0, InputRmsNorm;
    OpsOutputAddr OutputAttn, OutputMatmul, OutputMatmul0, OutputRmsNormQ, OutputRmsNormK;
    OpsOutputAddr OutputMoe, OutputPrepareAttn, OutputPrepareMLP;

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

    Input.push_back(HiddenState);
    Input.push_back(Residual);

    auto inputHiddenStateNode = std::make_shared<InputNode>(HiddenState,
                    std::vector<int>{int(ops_args.num_token), int(ops_args.hidden_size)});

    auto inputResidualNode = std::make_shared<InputNode>(Residual,
                    std::vector<int>{int(ops_args.num_token), int(ops_args.hidden_size)});

    Converter.addInputNode(inputHiddenStateNode);
    Converter.addInputNode(inputResidualNode);

    Ops_Runner_AddRmsNorm(Converter, Input, OutputPrepareAttn, ops_args);

    InputMatmul0.push_back(OutputPrepareAttn[0]);

    Ops_Runner_Matmul(Converter, InputMatmul0, OutputMatmul0, ops_args,
                     ops_args.num_token, (ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim, ops_args.hidden_size);

    InputRmsNorm.push_back(OutputMatmul0[0]);

    Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormQ, ops_args, 0, 5120, 4096);

    Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormK, ops_args, 4096, 5120, 512);

    InputAttn.push_back(OutputRmsNormQ[0]);
    InputAttn.push_back(OutputRmsNormK[0]);
    InputAttn.push_back(OutputMatmul0[0]);

    Ops_Runner_attn(Converter, InputAttn, OutputAttn, ops_args);

    InputMatmul.push_back(OutputAttn[0]);

    Ops_Runner_Matmul(Converter, InputMatmul, OutputMatmul, ops_args, ops_args.num_token, ops_args.hidden_size, ops_args.num_head * ops_args.head_dim);

    InputPrepareMLP.push_back(OutputMatmul[0]);
    InputPrepareMLP.push_back(OutputPrepareAttn[1]);

    Ops_Runner_AddRmsNorm(Converter, InputPrepareMLP, OutputPrepareMLP, ops_args);

    InputMoe.push_back(OutputPrepareMLP[0]);

    Ops_Runner_Expert(Converter, InputMoe, OutputMoe, ops_args);

    Converter.process();

    std::vector<OpHandle> op = Converter.generateOpHandles();
    auto ctx = Converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
    Converter.printResults();
    uint64_t time = 0;
    for (uint32_t i = 0; i < 3 ; i++) {
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0, time));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }
    std::cout << "warmup done " << std::endl;

    TRACE_RECORD_BEGIN(aclrtLaunchMega_sync);
    for (uint32_t i = 0; i < 100; i++) {
//        uint64_t start = GetTimeNs();
        TRACE_BEGIN(aclrtLaunchMega);
        CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0, time));
        CHECK_ACL(aclrtSynchronizeStream(stm));
        uint64_t end = GetTimeNs() - time;
        TRACE_END_PRINT(aclrtLaunchMega);
        TRACE_RECORD_TICK(aclrtLaunchMega_sync, end);
        std::cout<<"aclrtLaunchMega TIME "<< end <<std::endl;
    }
    // std::cout<<"mega done"<<std::endl;
    TRACE_RECORD_PRINT(aclrtLaunchMega_sync);
    std::cout<<"mega sync done"<<std::endl;


    // add_rms_norm check
    size_t add_rms_norm_size = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    std::vector<bfloat16> OutputY_host(ops_args.num_token * ops_args.hidden_size), OutputX_host(2 * 2048);
    CHECK_ACL(aclrtMemcpy(OutputY_host.data(), add_rms_norm_size, OutputPrepareAttn[0], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX_host.data(), add_rms_norm_size, OutputPrepareAttn[1], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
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
    copyTensorD2H(OutputMatmul0_host, OutputMatmul0[0], total_element);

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
    CHECK_ACL(aclrtMemcpy(OutputQ_host.data(), 2 * 4096 * sizeof(bfloat16), OutputRmsNormQ[0], 2 * 4096 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputQ_host[i]<<std::endl;
    }

    std::cout<<std::endl<<"------------ RmsNormK_host output "<<std::endl;
    std::vector<bfloat16> OutputK_host(2 * 512);
    CHECK_ACL(aclrtMemcpy(OutputK_host.data(), 2 * 512 * sizeof(bfloat16), OutputRmsNormK[0], 2 * 512 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputK_host[i]<<std::endl;
    }

    // Attn check

    std::cout<<std::endl<<"------------ Attn_host output "<<std::endl;
    total_element = 2 * 32 * 128;
    std::vector<bfloat16> OutputAttn_host(total_element);
    copyTensorD2H(OutputAttn_host, OutputAttn[0], total_element);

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
    copyTensorD2H(OutputMatmul_host, OutputMatmul[0], total_element);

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
    CHECK_ACL(aclrtMemcpy(OutputY1_host.data(), add_rms_norm_size, OutputPrepareMLP[0], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX1_host.data(), add_rms_norm_size, OutputPrepareMLP[1], add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout<<std::endl<<"------------ OutputY1_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputY1_host[i]<<std::endl;
    }
    std::cout<<std::endl<<"------------ OutputX1_host output "<<std::endl;
    for(int i=0; i<100; ++i){
        std::cout<<"idx#"<<i<<": "<<(float)OutputX1_host[i]<<std::endl;
    }


    // // gate out check
    // CHECK_ACL(aclrtMemcpy(host_gate_out.data(), gate_out_size, gate_out, gate_out_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // for(int i=0; i<Num_rows; ++i){
    //     for(int j=0; j<inputExpertNum; ++j){
    //         int Off = i*inputExpertNum + j;
    //         std::cout<<"row#"<<i<<", expert#"<<j<<":  "<<host_gate_out[Off]<<std::endl;
    //     }
    // }
    
    // moe_gating_topk_softmax check

    // std::vector<bfloat16> topk_weight_host(Num_rows * Topk);
    // std::vector<int32_t> expertIdx_host(Num_rows * Topk), rowIdx_host(Num_rows * Topk);
    
    // CHECK_ACL(aclrtMemcpy(topk_weight_host.data(), topk_weights_size_, params_topk.out0, topk_weights_size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // CHECK_ACL(aclrtMemcpy(expertIdx_host.data(), expertIdx_Size_, params_topk.out1, expertIdx_Size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // CHECK_ACL(aclrtMemcpy(rowIdx_host.data(), rowIdx_Size_, params_topk.out2, rowIdx_Size_, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // for(int i=0; i<Num_rows; ++i){
    //     std::cout<<"topk_weight: [";
    //     for(int j=0; j<Topk; ++j){
    //         int Off = i*Topk + j;
    //         std::cout<<(float)topk_weight_host[Off]<<',';
    //     }
    //     std::cout<<']'<<std::endl;
    // }
    // for(int i=0; i<Num_rows; ++i){
    //     std::cout<<"expertIdx: [";
    //     for(int j=0; j<Topk; ++j){
    //         int Off = i*Topk + j;
    //         std::cout<<expertIdx_host[Off]<<',';
    //     }
    //     std::cout<<']'<<std::endl;
    // }
    // for(int i=0; i<Num_rows; ++i){
    //     std::cout<<"rowIdx: [";
    //     for(int j=0; j<Topk; ++j){
    //         int Off = i*Topk + j;
    //         std::cout<<rowIdx_host[Off]<<',';
    //     }
    //     std::cout<<']'<<std::endl;
    // }
    // std::cout<<std::endl;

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

    // std::cout<<"----------moe_compute_expert_tokens check"<<std::endl;
    // CHECK_ACL(aclrtMemcpy(hostC.data(), inputExpertNum * sizeof(uint32_t), data[1],
    //                       inputExpertNum * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // for(int i=0; i<inputExpertNum; ++i){
    //     std::cout<<"index " << i << " data " << hostC[i] << std::endl;
    // }


    // //--------------------group matmul1 check
    // std::cout<<"----------group matmul1 check"<<std::endl;
    // CHECK_ACL(aclrtMemcpy(upProject_host.data(), real_row * expert_weight_dim * sizeof(uint16_t), upProject_device,
    //                       real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)upProject_host[i]<<std::endl;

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
    // CHECK_ACL(aclrtMemcpy(swigluOut_host.data(), real_row * expert_weight_dim * sizeof(uint16_t) / 2, swigluOut_device,
    //                       real_row * expert_weight_dim * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // std::cout<<"----------swiglu output"<<std::endl;
    // for(int i=0;i<100;++i)std::cout<<i<<' '<<(float)swigluOut_host[i]<<std::endl;
    // // check result with a stride of 16
    // swiglu_forward<bfloat16>(upProject_host, swigluOut_host, real_row, expert_weight_dim);

    // //-----------------group matmul2 check

    // std::cout<<"----------group matmul2 check"<<std::endl;
    // CHECK_ACL(aclrtMemcpy(downProject_host.data(), real_row * Hidden_size * sizeof(uint16_t), downProject_device,
    //                       real_row * Hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)downProject_host[i]<<std::endl;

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
    std::vector<bfloat16> Final_Output(Num_rows * Hidden_size);
    CHECK_ACL(aclrtMemcpy(Final_Output.data(), Num_rows * Hidden_size * sizeof(uint16_t), OutputMoe[0],
                          Num_rows * Hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)Final_Output[i]<<std::endl;
    

    float rtol = 1.0f/256.0f;
    int reported = 0;
    int max_report = 100;

    for(int i=0; i<Num_rows * Hidden_size; ++i){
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

