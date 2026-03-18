#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <math.h>

#include "build_tile_graph.h"
#include "megakernel.h"
#include "data_utils.h"
#include "tiling/moe_init_routing_tiling.h"
#include "tiling/platform/platform_ascendc.h"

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
std::string g_testCase;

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
    system("cp -r ../../../examples/moe_init_routing/golden ./");
    system("chmod -R 755 ./golden/");
    system("cd ./golden/ && rm -rf ./*bin");
    std::string genDataCmd = "cd ./golden/ && python3 gen_data.py " + std::to_string(tiling->n) + " " + std::to_string(tiling->k)
                                + " " + std::to_string(tiling->cols) + " "+ std::to_string(active_rows) + " float32";
    system(genDataCmd.data());   

    size_t num_rows = tiling->n;    // 8
    size_t k = tiling->k;   // 2
    size_t cols = tiling->cols;  //5120
    uint32_t blockDim = tiling->coreNum;    // 1
    size_t out_row = num_rows > active_rows ? active_rows : num_rows;   // 8

    size_t x_FileSize = num_rows * cols * sizeof(float);
    size_t rowIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expertIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expandedX_FileSize = out_row * k * cols * sizeof(float);
    size_t expandedRowIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t expandedExpertIdx_FileSize = num_rows * k * sizeof(int32_t);
    size_t workspace_FileSize = tiling_.GetUserWorkspace();

    // input: x
    std::vector<uint8_t> xHost(x_FileSize);
    ReadFile(path + "/golden/input_x.bin", x_FileSize, xHost.data(), x_FileSize);
    void *xDevice;
    CHECK_ACL(aclrtMalloc(&xDevice, x_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDevice, x_FileSize, xHost.data(), x_FileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    args.push_back((void *)xDevice);    // 0
    tiling->x = xDevice;
    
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
    if (argc != 9) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file> <active rows> <tilingKey> <case#>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    std::string activeRowStr(argv[3]);
    std::string tilingKeyStr(argv[4]);
    g_testCase = std::string(argv[5]);
    Num_rows= std::stoi(argv[6]);
    Topk = std::stoi(argv[7]);
    Hidden_size=std::stoi(argv[8]);
    const char *fn = "moe_init_routing";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);
    active_rows = std::stoi(activeRowStr.data());
    g_tilingKey = std::stoi(tilingKeyStr.data());

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));
    // prepare data
    std::vector<void *> moe_init_routing_args;
    std::vector<uint8_t> tilingInfo(sizeof(MoeInitRoutingTilingData));
    prepare_data(moe_init_routing_args, tilingInfo);    
    print_tiling((const MoeInitRoutingTilingData *)tilingInfo.data());
    // return 0;

    // create opHandle
    // OpHandle op[5];
    // size_t opLen = 0; 
    // if (g_tilingKey == 0) {
    //     // op[opLen++] = {
    //     //     .kernel_name = fn,
    //     //     .obj_name = target_obj.c_str(),
    //     //     .args = moe_init_routing_args.data(),
    //     //     .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //     //     .type = 1,
    //     // };
    //     op[opLen++] = {
    //         .kernel_name = fn,
    //         .obj_name = target_obj.c_str(),
    //         .args = tilingInfo.data(),
    //         .args_size = tilingInfo.size(),
    //         .type = 1,
    //     };
    // }
    // else if (g_tilingKey == 1 || g_tilingKey == 3){
    //     op[opLen++] = {
    //         .kernel_name = fn,
    //         .obj_name = target_obj.c_str(),
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     op[opLen++] = {
    //         .kernel_name = "moe_src_to_dst",
    //         .obj_name = "moe_src_to_dst.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     op[opLen++] = {
    //         .kernel_name = "moe_gather_out",
    //         .obj_name = "moe_gather_out.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    // } 
    // else if (g_tilingKey == 2 || g_tilingKey == 4) {
    //     //两个一维输入 expertIdx, RowIdx , 每个 tile输出一部分 expertIdx排序结果，保存在workspace里
    //     op[opLen++] = {
    //         .kernel_name = "moe_block_sort",
    //         .obj_name = "moe_block_sort.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     //等所有bsort做完排序后，每个mergesort在workspace里取连续的4个block排序，结果还是保存在workspace里
    //     /*
    //     std::vector<int>pre_round;
    //     while(block_cnt>4){
    //         for(int i=0;i<Ceil(block_cnt>>2);++i){
    //             TileOp cur_tile;
    //             cur_tile.Input=pre_round;
    //             cur_tile.....
    //             tileop[++cnt]=cur_tile;
    //         }
    //         block_cnt=Ceil(block_cnt>>2);
    //     }

    //     一直merge直到剩下<=4个block
    //     */
    //     op[opLen++] = {
    //         .kernel_name = "moe_merge_sort",
    //         .obj_name = "moe_merge_sort.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     //将最后剩下的workspace中的<=4个block进行merge，并将结果从workspace中copy out到 expandedexpertIdx 中
    //     //这个小算子只有一个tile，做最后的merge和copy out
    //     op[opLen++] = {
    //         .kernel_name = "moe_merge_sort_out",
    //         .obj_name = "moe_merge_sort_out.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     /*
    //     输入前序的sort得到的expandedDstToSrc的结果（从workspace中取），计算后结果输出到expandedRowIdx里
    //     */
    //     op[opLen++] = {
    //         .kernel_name = "moe_src_to_dst",
    //         .obj_name = "moe_src_to_dst.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    //     op[opLen++] = {
    //         .kernel_name = "moe_gather_out",
    //         .obj_name = "moe_gather_out.o",
    //         .args = moe_init_routing_args.data(),
    //         .args_size = moe_init_routing_args.size() * sizeof(moe_init_routing_args[0]),
    //         .type = 1,
    //     };
    // }

    // std::vector<void *> cbData;
    // auto tiling = (const MoeInitRoutingTilingData *)tilingInfo.data();
    // cbData.push_back((void*)(g_tilingKey));    // tilingKey
    // cbData.push_back((void*)(tiling->vbsComputeParamsOp.needCoreNum));  // block sort使用核数
    // cbData.push_back((void*)(tiling->vmsMiddleComputeParamsOp.needCoreNum));    // merge sort可用核数
    // cbData.push_back((void*)(tiling->gatherOutComputeParamsOp.needCoreNum));    // gather out可用核数
    // cbData.push_back((void*)(tiling->srcToDstComputeParamsOp.needCoreNum));    // gather out可用核数


    // int warm_up = 1, test_num = 1;
    // // warm up
    // for(int i = 0; i < warm_up; i++) {
    //     CHECK_ACL(aclrtLaunchMega(op, opLen, 20, 3, stm, libcb_path, cbData.data(), cbData.size() * sizeof(cbData[0]), 0));
    //     std::cout<<"mega done"<<std::endl;
    //     CHECK_ACL(aclrtSynchronizeStream(stm));
    //     std::cout << "mega sync done" << std::endl;
    // }

    //tilingkey = 0 测试
    auto routing_args = (MoeInitRoutingTilingData*)tilingInfo.data();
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
                      0,
                      "moe_init_routing","moe_init_routing.o",
                      tilingInfo.data(), tilingInfo.size(), 1);
    
    InitRoutingNode->opType = OpType::MoeInitRouting;

    OpGraphTileConverter InitRoutingConverter;

    InitRoutingConverter.addInputNode(inputXNode);
    InitRoutingConverter.addInputNode(inputRowIdxNode);
    InitRoutingConverter.addInputNode(inputExpertIdxNode);
    
    InitRoutingConverter.addOp(InitRoutingNode);

    InitRoutingConverter.process();

    std::vector<OpHandle> op = InitRoutingConverter.generateOpHandles();
    auto ctx = InitRoutingConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    InitRoutingConverter.printResults();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;

    // test performance
    // std::vector<double> time_list;
    // aclrtEvent evStart = nullptr, evStop = nullptr;
    // CHECK_ACL(aclrtCreateEvent(&evStart));
    // CHECK_ACL(aclrtCreateEvent(&evStop));
//     for(int i = 0; i < test_num; i++){
//         CHECK_ACL(aclrtRecordEvent(evStart, stm));
//         CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, &tilingData, sizeof(tilingData)));
//         CHECK_ACL(aclrtRecordEvent(evStop, stm));
//         CHECK_ACL(aclrtSynchronizeEvent(evStop));
//         float ms = 0.0f;
//         CHECK_ACL(aclrtEventElapsedTime(&ms, evStart, evStop));
//         time_list.push_back(static_cast<double>(ms));
//     }
//     CHECK_ACL(aclrtSynchronizeStream(stm));

    // copy result to host
    auto tilingPtr = (const MoeInitRoutingTilingData *)tilingInfo.data();
    size_t out_row = tilingPtr->n > active_rows ? active_rows : tilingPtr->n;
    size_t expandedXSize = out_row * tilingPtr->k * tilingPtr->cols * sizeof(float);
    std::vector<uint8_t> xOut(expandedXSize);
    CHECK_ACL(aclrtMemcpy(xOut.data(), expandedXSize, moe_init_routing_args[3], expandedXSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // auto xOutFloat = reinterpret_cast<const float *>(xOut.data());
    // std::cout << "\033[32;1mexpandedX: \033[0m" << std::endl;
    // for (auto i = 0; i < 16; ++i) {
    //     std::cout << (float)(*(xOutFloat+i)) << ", "; // << (int32_t)(*(xOutFloat+i)) << "\n ";
    // }
    // std::cout << std::endl;

    size_t expandedRowIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    std::vector<uint8_t> expandedRowIdxOut(expandedRowIdxSize);
    CHECK_ACL(aclrtMemcpy(expandedRowIdxOut.data(), expandedRowIdxSize, moe_init_routing_args[4], expandedRowIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    size_t expandedExpertIdxSize = tilingPtr->n * tilingPtr->k * sizeof(int32_t);
    void *expandedExpertIdxOut;
    CHECK_ACL(aclrtMallocHost((void **)(&expandedExpertIdxOut), expandedExpertIdxSize));
    // printf(" moe_init_routing_args[5] %p\n",  moe_init_routing_args[5]);
    CHECK_ACL(aclrtMemcpy(expandedExpertIdxOut, expandedExpertIdxSize, (void *)moe_init_routing_args[5], expandedExpertIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // auto rowIdx = (const float *)expandedExpertIdxOut;
    // std::cout << "\033[32;1mexpandedExpertIdxOut float: \033[0m" << std::endl;
    // for (auto i = 0; i < Num_rows * Topk; ++i) {
    //     std::cout << *(rowIdx+i) << ", ";
    // }
    // std::cout << std::endl;

    auto rowIdxint = reinterpret_cast<const int32_t *>(expandedExpertIdxOut);
    std::cout << "\033[32;1mexpandedExpertIdxOut 555: \033[0m" << std::endl;
    int cnt1=0, cnt2=0;
    for (auto i = 0; i < Num_rows * Topk; ++i) {
        // std::cout << (int32_t)(*(rowIdxint+i)) << ", ";
        if((int32_t)(*(rowIdxint+i)) < 0)++cnt1;
        if((int32_t)(*(rowIdxint+i)) == 0)++cnt2;
    }
    std::cout<<cnt1<<std::endl;
    std::cout<<cnt2<<std::endl;
    std::cout << std::endl;

    // auto src2dst = reinterpret_cast<const int32_t *>(expandedRowIdxOut.data());
    // std::cout << "\033[32;1mexpandedExpertIdxOut: \033[0m" << std::endl;
    // for (auto i = 0; i < 16; ++i) {
    //     std::cout << (int32_t)(*(src2dst+i)) << ", ";
    // }
    // std::cout << std::endl;

    char * path_ = get_current_dir_name();
    string path(path_);
    WriteFile(path+"/golden/xOut.bin", xOut.data(), expandedXSize);
    WriteFile(path+"/golden/expandedRowIdxOut.bin", expandedRowIdxOut.data(), expandedRowIdxSize);
    WriteFile(path+"/golden/expandedExpertIdxOut.bin", expandedExpertIdxOut, expandedExpertIdxSize);

    system("cd ./golden/ && python3 compare_data.py golden_expandedX.bin xOut.bin float32");
    system("cd ./golden/ && python3 compare_data.py golden_expandedRowIdx.bin expandedRowIdxOut.bin int32");
    system("cd ./golden/ && python3 compare_data.py golden_expandedExpertIdx.bin expandedExpertIdxOut.bin int32");
//     // check result with a stride of 16
//     swiglu_forward<fp16_t>(hostA, hostC, M, N);

// //    report_time_stats(time_list, M, N, K);

    // CHECK_ACL(aclrtDestroyEvent(evStart));
    // CHECK_ACL(aclrtDestroyEvent(evStop));
    std::cout<<"!!!"<<endl;
    CHECK_ACL(aclrtFree(moe_init_routing_args[0]));
    CHECK_ACL(aclrtFree(moe_init_routing_args[1]));
    CHECK_ACL(aclrtFreeHost(expandedExpertIdxOut));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

