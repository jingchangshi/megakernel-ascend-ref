#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>

#include "megakernel.h"

#include "build_tile_graph.h"
#include "data_pack.h"

using std::cout;
using std::endl;

#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
#include <fstream>  
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main(int argc, char* argv[])
{
    if (argc != 8) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    const char *fn = "tiled_grouped_matmul";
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
    void *A, *B, *C, *groupList;
    uint64_t m = std::stoi(argv[3]), n = std::stoi(argv[4]), k = std::stoi(argv[5]);
    uint64_t problemCnt = std::stoi(argv[6]), tn = std::stoi(argv[7]);

    std::vector<bfloat16> hostA(m * k), hostB(k * n * problemCnt), hostC(m * n);
    //m是bs*topk
    //k是hidden_size
    //problemCnt是num_experts:128
    //n是expertweight:OpArgs.expert_weight_dim*2 / OpArgs.ranks = 768
    //hostA 是input
    //hostB 是weight

    // fill matrix with random values
    //fill_random<bfloat16>(hostA, -1.0f, 1.0f);
    //fill_random<bfloat16>(hostB, -1.0f, 1.0f);
    fill_random<bfloat16>(hostC, 0.0f, 0.0f);
    //std::vector<int32_t> hostGroupList = GenerateGroupList<int32_t>(m, problemCnt);
    std::vector<int32_t> hostGroupList(problemCnt);
    
    std::ifstream bin_file("/home/yjy/emb/SGLang/check_results/tp_2/rank_0/groupMatmulOp1/input.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/sglang_decode_inputs.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/rms_norm_input1.bin", std::ios::binary | std::ios::ate);
    const size_t file_size_bytes = bin_file.tellg();
    printf("file_size_bytes: %zu\n", file_size_bytes);
    // printf("file_size_bytes: %zu\n", file_size_bytes);
    // const size_t file_size_bytes = xShape.GetNumel() * sizeof(bfloat16);
    bin_file.seekg(0, std::ios::beg);
    bin_file.read(reinterpret_cast<char*>(hostA.data()), file_size_bytes);

    std::ifstream bin_file1("/home/yjy/emb/SGLang/check_results/tp_2/rank_0/groupMatmulOp1/expert_tokens.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/sglang_decode_inputs.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/rms_norm_input1.bin", std::ios::binary | std::ios::ate);
    const size_t file_size_bytes1 = bin_file1.tellg();
    printf("file_size_bytes: %zu\n", file_size_bytes1);
    // printf("file_size_bytes: %zu\n", file_size_bytes);
    // const size_t file_size_bytes = xShape.GetNumel() * sizeof(bfloat16);
    bin_file1.seekg(0, std::ios::beg);
    bin_file1.read(reinterpret_cast<char*>(hostGroupList.data()), file_size_bytes1);


    std::ifstream bin_file2("/home/yjy/emb/SGLang/check_results/tp_2/rank_0/groupMatmulOp1/w13.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/sglang_decode_inputs.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/rms_norm_input1.bin", std::ios::binary | std::ios::ate);
    const size_t file_size_bytes2 = bin_file2.tellg();
    printf("file_size_bytes: %zu\n", file_size_bytes2);
    // printf("file_size_bytes: %zu\n", file_size_bytes);
    // const size_t file_size_bytes = xShape.GetNumel() * sizeof(bfloat16);
    bin_file2.seekg(0, std::ios::beg);
    bin_file2.read(reinterpret_cast<char*>(hostB.data()), file_size_bytes2);
    

    for (int i = 0; i < problemCnt; ++i) {
        std::cout << hostGroupList[i] << " ";
    }
    std::cout << "\n";

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * problemCnt * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * problemCnt * sizeof(uint16_t), hostB.data(),
                          k * n * problemCnt * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&groupList, problemCnt * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(groupList, problemCnt * sizeof(int32_t), hostGroupList.data(),
                          problemCnt * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    struct GroupedMatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        void* groupList;
        uint64_t tn;
    };
    GroupedMatmulArgs args{A, B, C, m, n, k, groupList, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(problemCnt), int(k), int(n)});

    auto inputGroupListNode = std::make_shared<InputNode>(groupList,
                              std::vector<int>{int(problemCnt)});

    auto groupedMatmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B, groupList},
                      std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
                      int(problemCnt * ((n + tn - 1) / tn)), /* 行方向按照专家维度切分 */
                      fn, target_obj.c_str(),
                      &args, sizeof(GroupedMatmulArgs), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);
    converter.addInputNode(inputGroupListNode);

    converter.addOp(groupedMatmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    //std::vector<OpHandle> op = converter.generateOpHandles();
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    // perform
    CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 20, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    
    std::string dataPath = "/home/yjy/emb/MegaKernel/check_results/tp_2/rank_0/groupMatmulOp1/"; 
    std::string bin_path1 =  dataPath + "output.bin";
    bool write_success = static_cast<bool>(
        std::ofstream(bin_path1, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(hostC.data()), m * n * sizeof(bfloat16))
    );
    
    std::string bin_path0 =  dataPath + "input.bin";
    write_success = static_cast<bool>(
        std::ofstream(bin_path0, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(hostA.data()), m * k * sizeof(bfloat16))
    );

    std::string bin_path2 =  dataPath + "expert_tokens.bin";
    write_success = static_cast<bool>(
        std::ofstream(bin_path2, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(hostGroupList.data()), problemCnt* sizeof(int32_t))
    );

    //std::vector<float> hostGolden(m * n);
    //computeGroupedMatmul(hostA, hostB, hostGolden, m, n, k, hostGroupList);
    /*
    std::vector<uint64_t> errorIndices = CompareData(hostC, hostGolden, k, m * n);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }*/

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}