#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <cmath>
#include "megakernel.h"
#include "data_pack.h"
#include "build_tile_graph.h"
#include <math.h>
#include <memory>
#include "tiling/gather_v2_tiling.h"

using std::cout;
using std::endl;
using std::string;

// #include "prof_utils.h"

#include "helper_funcs.hpp"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

int main(int argc, char* argv[]){
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./libemb_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸
    uint64_t batch_size = std::stoi(argv[1]);  // 1
    uint64_t seq_len = std::stoi(argv[2]);  // 1
    uint64_t hidden_size = std::stoi(argv[3]); // 2048
    uint64_t vocab_size = std::stoi(argv[4]);  // 151936

    // TileInfo matmulTile(projTM, projTN); // tile的尺寸
    // TileInfo swigluTile(swigTM, swigTN); // tile的尺寸

    // 分配内存
    std::vector<int64_t> host_tokens(batch_size * seq_len);
    std::vector<float> host_vocab_weight(batch_size * vocab_size * hidden_size);
    std::vector<float> host_hidden_out;

    // 初始化数据
    readFile("../../../data/indices.bin", host_tokens.data(), host_tokens.size() * sizeof(int32_t));
    readFile("../../../data/emb_weight.bin", host_vocab_weight.data(), host_vocab_weight.size() * sizeof(int32_t));

    // 分配显存，并搬移数据
    void* hidden_out, *axis, *vocab_weight, *tokens, *workspace;
    int64_t indices_size = batch_size * seq_len;

    CHECK_ACL(aclrtMalloc(&tokens, batch_size * seq_len * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tokens, batch_size * seq_len * sizeof(int32_t), host_tokens.data(), batch_size * seq_len * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    
    CHECK_ACL(aclrtMalloc(&vocab_weight, batch_size * vocab_size * hidden_size * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(vocab_weight, batch_size * vocab_size * hidden_size * sizeof(int32_t), host_vocab_weight.data(), batch_size * vocab_size * hidden_size * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&workspace, 1024*1024*20, ACL_MEM_MALLOC_HUGE_FIRST));
    allocateTensor(host_hidden_out, hidden_out, batch_size * seq_len * hidden_size);

    // prepare args
    TileOps::GatherV2TilingData gather_args;
    std::vector<int64_t> inShape {
        (int64_t)batch_size, 
        (int64_t)hidden_size, 
        (int64_t)vocab_size, 
        (int64_t)indices_size};

    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    // coreNum == tileCount
    GatherV2Tiling(inShape, vocab_weight, tokens, axis, hidden_out,workspace, dataType, gather_args, 16, -1);

    // 准备callback的数据
    auto inputANode = std::make_shared<InputNode>(vocab_weight,
                      std::vector<int>{int(vocab_size), int(hidden_size)});

    auto inputBNode = std::make_shared<InputNode>(tokens,
                      std::vector<int>{int(batch_size), int(seq_len)});
    auto gatherNode = std::make_shared<OpNode>(
                      std::vector<void *>{hidden_out},
                      std::vector<void*>{vocab_weight, tokens},
                      std::vector<std::vector<int>>{std::vector<int>{int(batch_size * seq_len), int(hidden_size)}}, 
                      16,
                      "gather_v2", 
                      "gather_v2.o", 
                      &gather_args,
                      sizeof(gather_args), 
                      1);

    OpGraphTileConverter embedConverter;

    embedConverter.addInputNode(inputANode);
    embedConverter.addInputNode(inputBNode);
    embedConverter.addOp(gatherNode);
    embedConverter.process();
    OpHandle* opDataPtr = nullptr;
    uint32_t opSize = embedConverter.generateOpHandles(&opDataPtr);
    auto ctx = embedConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));

    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    
    std::vector<float> host_hidden_out_float(host_hidden_out.size());
    CHECK_ACL(aclrtMemcpy(host_hidden_out_float.data(), batch_size * seq_len * hidden_size * sizeof(int32_t), 
        hidden_out, batch_size * seq_len * hidden_size * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> host_hidden_out_golden(host_hidden_out.size());
    readFile("../../../data/emb_out.bin", host_hidden_out_golden.data(), host_hidden_out_golden.size() * sizeof(int32_t));

    
   
    if (CompareData(host_hidden_out_float, host_hidden_out_golden, hidden_size)){
        cout << "Compare success!!!!!!!!!\n";
    }

    return ret;
}