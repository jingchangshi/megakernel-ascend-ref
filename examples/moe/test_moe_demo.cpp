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


#include "prof_utils.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;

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


bool prepare_data(std::vector<void *> &args, std::vector<uint8_t> &tilingHost)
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
    system("cp -r ../../../examples/moe/moe_init_routing/golden ./");
    system("chmod -R 755 ./golden/");
    system("cd ./golden/ && rm -rf ./*bin");
    std::string genDataCmd = "cd ./golden/ && python3 gen_data.py " + std::to_string(tiling->n) + " " + std::to_string(tiling->k)
                                + " " + std::to_string(tiling->cols) + " "+ std::to_string(active_rows) + " float16";
    system(genDataCmd.data());   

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
    std::vector<bfloat16> xHost(num_rows * cols);
    // ReadFile(path + "/golden/input_x.bin", x_FileSize, xHost.data(), x_FileSize);
    fill_random<bfloat16>(xHost, 1.0f, 1.0f);
    void *xDevice;
    CHECK_ACL(aclrtMalloc(&xDevice, x_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDevice, x_FileSize, xHost.data(), x_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)xDevice);    // 0
    tiling->x = xDevice;
    
    for(int i=0; i<16; ++i){
        std::cout<<(float)(*(xHost.data()+i))<<", ";
    }
    std::cout<<std::endl;

    // auto xFloat = reinterpret_cast<const float *>(xHost.data());
    // std::cout << "\033[32;1mData X: \033[0m" << std::endl;
    // for (auto i = 0; i < 16; ++i) {
    //     std::cout << (float)(*(xFloat+i)) << ", ";
    // }
    // std::cout << std::endl;

    // input: rowIdx
    std::vector<uint8_t> rowIdxHost(rowIdx_FileSize);
    ReadFile(path + "/golden/input_rowIdx.bin", rowIdx_FileSize, rowIdxHost.data(), rowIdx_FileSize);
    void *rowIdxDevice;
    CHECK_ACL(aclrtMalloc(&rowIdxDevice, rowIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(rowIdxDevice, rowIdx_FileSize, rowIdxHost.data(), rowIdx_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)rowIdxDevice);   // 1
    tiling->rowIdx = rowIdxDevice;

    auto rowIdxPtr = (const int32_t *)rowIdxHost.data();
    for (auto i = 0; i < 16; i++) {
        std::cout << *(rowIdxPtr + i) << " ";
    }
    std::cout << std::endl;

    // input: expertIdx
    std::vector<uint8_t> expertIdxHostData(expertIdx_FileSize);
    ReadFile(path + "/golden/input_expertIdx.bin", expertIdx_FileSize, expertIdxHostData.data(), expertIdx_FileSize);
    void *expertIdxDevice;
    void *expertIdxHost;
    CHECK_ACL(aclrtMallocHost((void **)(&expertIdxHost), expertIdx_FileSize));
    CHECK_ACL(aclrtMemcpy(expertIdxHost, expertIdx_FileSize, expertIdxHostData.data(), expertIdx_FileSize, ACL_MEMCPY_HOST_TO_HOST));
    CHECK_ACL(aclrtMalloc(&expertIdxDevice, expertIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(expertIdxDevice, expertIdx_FileSize, expertIdxHost, expertIdx_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)expertIdxDevice);    // 2
    tiling->expertIdx = expertIdxDevice;

    // printf("==== expertIdxDevice %p\n", expertIdxDevice);
    auto pointers = (const int32_t *)expertIdxHost;
    for (auto i = 0; i < 16; i++) {
        std::cout << *(pointers + i) << ", ";
    }
    std::cout << std::endl;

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
    printf("=== expandedExpertIdxDevice %p\n", expandedExpertIdxDevice);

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

int main(int argc, char* argv[])
{
    if (argc != 7) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file> <active rows> <tilingKey> <case#>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string libcb_path(argv[2]);
    Num_rows= std::stoi(argv[3]);
    Topk = std::stoi(argv[4]);
    Hidden_size=std::stoi(argv[5]);
    uint64_t expert_weight_dim = std::stoi(argv[6]);
    active_rows = Num_rows;
    int64_t M = Num_rows * Topk;
    int inputExpertNum = 128;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;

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
    // prepare data ---- moe_init_routing
    std::vector<void *> moe_init_routing_args;
    std::vector<uint8_t> tilingInfo(sizeof(MoeInitRoutingTilingData));
    prepare_data(moe_init_routing_args, tilingInfo);    
    print_tiling((const MoeInitRoutingTilingData *)tilingInfo.data());

    // --------------------
    // prepare input data ---- moe_compute_expert_tokens
    void *data[3];
    void* ExpertNum = &inputExpertNum;
    // Currently, it can only perform aclrtLaunchMega once

    std::vector<uint32_t> hostC(inputExpertNum);
    fill_random<uint32_t>(hostC, 0, 0);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  M * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMalloc(&data[1],  inputExpertNum * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[1], inputExpertNum * sizeof(uint32_t), hostC.data(), 128, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // prepare args for op and pass to opHandle

    MoeComputeExpertTokensTilingData tilingData;
    std::vector<int64_t> inShape {M};
    
    TileOps::Tiling4MoeComputeExpertTokens(inShape, inputExpertNum, tilingData, 20);
    auto routing_args = (MoeInitRoutingTilingData*)tilingInfo.data();
    tilingData.outData = data[1];
    CHECK_ACL(aclrtMalloc(&data[2],  tilingData.userWorkspaceSize * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    tilingData.ws = data[2];
    tilingData.inData = routing_args->expandedExpertIdx;


    //----------------------- group matmul
    /*
    m ---> real_row
    k ---> Hidden_size
    n ---> expert_weight_dim
    */

    void *expertWeight_device, *upProject_device;
    std::vector<bfloat16> expertWeight_host(Hidden_size * expert_weight_dim * inputExpertNum), upProject_host(real_row * expert_weight_dim);
    // fill matrix with random values
    fill_random<bfloat16>(expertWeight_host, 1.0f, 1.0f);
    fill_random<bfloat16>(upProject_host, 0.0f, 0.0f);

    // malloc gm and perform memcpy

    CHECK_ACL(aclrtMalloc(&expertWeight_device,  Hidden_size * expert_weight_dim * inputExpertNum * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(expertWeight_device, Hidden_size * expert_weight_dim * inputExpertNum * sizeof(uint16_t), expertWeight_host.data(),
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
    GroupedMatmulArgs args{routing_args->expandedX, expertWeight_device,
                         upProject_device, real_row, expert_weight_dim, Hidden_size, tilingData.outData};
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
                      tilingInfo.data(), tilingInfo.size(), 1);
    InitRoutingNode->opType = OpType::MoeInitRouting;
    
                      
    //----------------------- moe_compute_expert_tokens node 
    auto inputBNode = std::make_shared<InputNode>(ExpertNum, 
                      std::vector<int>{1});
    auto moeComputeExpertTokensNode = std::make_shared<OpNode>(std::vector<void*>{tilingData.outData}, /*OpType::MATMUL,*/
                      std::vector<void*>{tilingData.inData, ExpertNum},
                      std::vector<std::vector<int>>{std::vector<int>{inputExpertNum}},
                      std::vector<TileInfo>{TileInfo({1})},
                      "moe_compute_expert_tokens","moe_compute_expert_tokens.o",
                      &tilingData, sizeof(tilingData), 1);

                      
    //------------------------grouped matmul node
    auto inputExpertWeightNode = std::make_shared<InputNode>(expertWeight_device,
                      std::vector<int>{int(inputExpertNum), int(Hidden_size), int(expert_weight_dim)});
    int averageRowPerTile = 1;
    // assert(
    //     real_row % inputExpertNum == 0 &&
    //     "Currently, grouped matmul only supports cases where M is evenly divisible by problemCnt."
    // );

    auto groupedMatmulNode = std::make_shared<OpNode>(std::vector<void*>{upProject_device},
                      std::vector<void*>{args.A, args.B, args.groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(real_row), int(expert_weight_dim)}},
                      std::vector<TileInfo>{TileInfo{averageRowPerTile, int(expert_weight_dim)}},
                      "tiled_grouped_matmul", "tiled_grouped_matmul_op.o",
                      &args, sizeof(GroupedMatmulArgs), 0);




    OpGraphTileConverter MoeConverter;

    MoeConverter.addInputNode(inputXNode);
    MoeConverter.addInputNode(inputRowIdxNode);
    MoeConverter.addInputNode(inputExpertIdxNode);
    
    MoeConverter.addOp(InitRoutingNode);
    
    MoeConverter.addInputNode(inputBNode);

    MoeConverter.addOp(moeComputeExpertTokensNode);

    MoeConverter.addInputNode(inputExpertWeightNode);
    MoeConverter.addOp(groupedMatmulNode);


    MoeConverter.process();

    MoeConverter.printResults();

    std::vector<OpHandle> op = MoeConverter.generateOpHandles();
    auto ctx = MoeConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    MoeConverter.printResults();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;

    // copy result to host
    auto tilingPtr = (const MoeInitRoutingTilingData *)tilingInfo.data();
    size_t out_row = tilingPtr->n > active_rows ? active_rows : tilingPtr->n;
    size_t expandedXSize = out_row * tilingPtr->k * tilingPtr->cols * sizeof(bfloat16);
    std::vector<uint8_t> xOut(expandedXSize);
    CHECK_ACL(aclrtMemcpy(xOut.data(), expandedXSize, moe_init_routing_args[3], expandedXSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    
    for(int i=0; i<16; ++i){
        std::cout<<(float)(*(xOut.data()+i))<<", ";
    }
    std::cout<<std::endl;
    

    size_t expandedRowIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    std::vector<uint8_t> expandedRowIdxOut(expandedRowIdxSize);
    CHECK_ACL(aclrtMemcpy(expandedRowIdxOut.data(), expandedRowIdxSize, moe_init_routing_args[4], expandedRowIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    size_t expandedExpertIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    void *expandedExpertIdxOut;
    CHECK_ACL(aclrtMallocHost((void **)(&expandedExpertIdxOut), expandedExpertIdxSize));
    // printf(" moe_init_routing_args[5] %p\n",  moe_init_routing_args[5]);
    CHECK_ACL(aclrtMemcpy(expandedExpertIdxOut, expandedExpertIdxSize, (void *)moe_init_routing_args[5], expandedExpertIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    auto rowIdx = (const float *)expandedExpertIdxOut;
    std::cout << "\033[32;1mexpandedExpertIdxOut float: \033[0m" << std::endl;
    for (auto i = 0; i < Num_rows * Topk; ++i) {
        std::cout << *(rowIdx+i) << ", ";
    }
    std::cout << std::endl;

    auto rowIdxint = reinterpret_cast<const int32_t *>(expandedExpertIdxOut);
    std::cout << "\033[32;1mexpandedExpertIdxOut 555: \033[0m" << std::endl;
    for (auto i = 0; i < Num_rows * Topk; ++i) {
        std::cout << (int32_t)(*(rowIdxint+i)) << ", ";
    }
    std::cout << std::endl;
    


    char * path_ = get_current_dir_name();
    string path(path_);
    WriteFile(path+"/golden/xOut.bin", xOut.data(), expandedXSize);
    WriteFile(path+"/golden/expandedRowIdxOut.bin", expandedRowIdxOut.data(), expandedRowIdxSize);
    WriteFile(path+"/golden/expandedExpertIdxOut.bin", expandedExpertIdxOut, expandedExpertIdxSize);

    // system("cd ./golden/ && python3 compare_data.py golden_expandedX.bin xOut.bin bfloat16");
    system("cd ./golden/ && python3 compare_data.py golden_expandedRowIdx.bin expandedRowIdxOut.bin int32");
    system("cd ./golden/ && python3 compare_data.py golden_expandedExpertIdx.bin expandedExpertIdxOut.bin int32");

    

    CHECK_ACL(aclrtMemcpy(hostC.data(), inputExpertNum * sizeof(uint32_t), data[1],
                          inputExpertNum * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for(int i=0; i<inputExpertNum; ++i){
        std::cout<<"index " << i << " data " << hostC[i] << std::endl;
    }

    CHECK_ACL(aclrtMemcpy(upProject_host.data(), real_row * expert_weight_dim * sizeof(uint16_t), upProject_device,
                          real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for(int i=0; i<100; ++i)std::cout<<i<<' '<<(float)upProject_host[i]<<std::endl;

    float rtol = 1.0f/256.0f;
    int reported = 0;
    int max_report = 100;
    for(int i=0; i<real_row * expert_weight_dim; ++i){
        float got = upProject_host[i];
        float err = std::abs(got - 2048.0f);
        float tol = rtol * std::abs(2048.0f);
        if (err > tol) {
            if (reported < max_report) {
                std::cout<<"index "<<i<<": "<<got<<std::endl;
            }
            ++reported;
        }
    }

    CHECK_ACL(aclrtFree(moe_init_routing_args[0]));
    CHECK_ACL(aclrtFree(moe_init_routing_args[1]));
    CHECK_ACL(aclrtFreeHost(expandedExpertIdxOut));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

