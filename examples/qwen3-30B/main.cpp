/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 16:06:02
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\examples\qwen3-30B\main.cpp
 */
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
#include "qwen3_layer.h"
#include "qwen3_30b.h"
#include "logger.h"
#include <string>
#include "prof_utils.h"
#include "bfloat16.h"
#include "common.h"
#include "communication.h"
using namespace Mega;
using fp16_t = op::fp16_t;
// using OpsInputAddr = std::vector<void*>;
// using OpsOutputAddr = std::vector<void*>;
#define RED_TEXT "\033[31m"
#define RESET_COLOR "\033[0m"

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
void swiglu_forward(const std::vector<TA>& input,  // 输入张量指针
                    const std::vector<TB>& output,  // 输入张量指针
                    int M, int N,
                    float beta = 1.0f,  // Swish激活参数β，默认为1.0
                    float rtol = 1.0f / 256.0f, int max_report = 10)
{
    const int col = N / 2;
    int reported = 0;
    long long checked = 0;
    auto as_float = [](auto v) {
        return static_cast<float>(v);
    };
    // 并行处理所有元素（实际实现中应使用并行化优化）
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < col; ++j) {
            // 分割输入为A和B两部分
            const TA a = input[i * N + j];
            const TA b = input[i * N + col + j];

            // 计算Swish(A) = A * σ(βA)
            const TA swish_a = as_float(a) * (1.0f / (1.0f + expf(-beta * as_float(a))));

            // 计算输出元素：Swish(A) * B
            float ref = as_float(swish_a) * as_float(b);
            uint32_t idxC = i * col + j;
            float got = as_float(output[idxC]);
            float err = std::abs(got - ref);
            float tol = rtol * std::abs(ref);
            if (err > tol) {
                if (reported < max_report) {
                    std::cout << "["
                              << "swiglu "
                              << "] Mismatch at (" << i << "," << j << ") idx=" << idxC << "  got=" << got
                              << "  ref=" << ref << "  |diff|=" << err << "  tol=" << tol << "\n";
                }
                ++reported;
            }
            ++checked;
        }
    }
}

void GenerateInput(ModelArgs& ops_args, void** InputIds, void** position_id, void** cosSinCache, std::string& dataPath)
{
    size_t InputIdsSize = ops_args.batch_size * ops_args.seq_len * sizeof(int64_t);
    std::vector<int64_t> InputIds_host(ops_args.batch_size * ops_args.seq_len);
    fill_random<int64_t>(InputIds_host, 0.0f, static_cast<float>(ops_args.vocab_size));

    CHECK_ACL(aclrtMalloc((void**)InputIds, InputIdsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(*InputIds, InputIdsSize, InputIds_host.data(), InputIdsSize, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> host_position(ops_args.batch_size * ops_args.seq_len);
    int32_t rotaryDim = 32;
    std::vector<fp16_t> host_cos_sin_cache(ops_args.max_position_embeddings * rotaryDim);
    allocateTensor(host_position, *position_id, ops_args.batch_size * ops_args.seq_len);
    allocateTensor(host_cos_sin_cache, *cosSinCache, ops_args.max_position_embeddings * rotaryDim);
    // readFile(dataPath + "/position.bin", host_position.data(), host_position.size() * sizeof(int64_t));
    copyTensorH2D(host_position, *position_id);
    // readFile(dataPath + "/cos_sin_cache.bin", host_cos_sin_cache.data(),
    //          host_cos_sin_cache.size() * sizeof(fp16_t));
    for (int i = 0; i < host_cos_sin_cache.size(); ++i) {
        fp16_t* ptr = host_cos_sin_cache.data();
        bfloat16 tmp = (bfloat16)host_cos_sin_cache[i];
        ((bfloat16*)ptr)[i] = tmp;
    }
    copyTensorH2D(host_cos_sin_cache, *cosSinCache);
}

void GenerateKVCache(ModelArgs& ops_args, std::vector<uint64_t>* KCache, std::vector<uint64_t>* VCache,
                     void** SlotMapping, void** FAMask, void** KVBlockTable, void** KVSeqsLens, uint64_t seqLens,
                     std::string& dataPath)
{
    int32_t kvHeads = ops_args.kvHeads;
    int32_t embeddingSize = ops_args.head_dim;
    int32_t blockSize = ops_args.KVBlockSize;
    int32_t numBlocks = ops_args.KVNumBlocks;
    int32_t numTokens = ops_args.batch_size * ops_args.seq_len;

    int32_t headSize = embeddingSize;

    // reshape cache input & output

    for (uint32_t i = 0; i < ops_args.layerCount; i++) {
        std::vector<fp16_t> host_key_cache(numBlocks * blockSize * kvHeads * headSize);
        std::vector<fp16_t> host_value_cache(numBlocks * blockSize * kvHeads * headSize);
        void *keyCache, *valueCache;
        allocateTensor(host_key_cache, keyCache, numBlocks * blockSize * kvHeads * headSize);
        allocateTensor(host_value_cache, valueCache, numBlocks * blockSize * kvHeads * headSize);
        (*KCache).push_back((uint64_t)keyCache);
        (*VCache).push_back((uint64_t)valueCache);
        readFile(dataPath + "/key_cache.bin", host_key_cache.data(), host_key_cache.size() * sizeof(fp16_t));
        for (int i = 0; i < host_key_cache.size(); ++i) {
            fp16_t* ptr = host_key_cache.data();
            bfloat16 tmp = (bfloat16)host_key_cache[i];
            ((bfloat16*)ptr)[i] = tmp;
        }
        copyTensorH2D(host_key_cache, keyCache);
        readFile(dataPath + "/value_cache.bin", host_value_cache.data(), host_value_cache.size() * sizeof(fp16_t));
        for (int i = 0; i < host_value_cache.size(); ++i) {
            fp16_t* ptr = host_value_cache.data();
            bfloat16 tmp = (bfloat16)host_value_cache[i];
            ((bfloat16*)ptr)[i] = tmp;
        }
        copyTensorH2D(host_value_cache, valueCache);
    }
    void* slotMapping;
    std::vector<int32_t> host_slot_mapping(numTokens);
    allocateTensor(host_slot_mapping, slotMapping, numTokens);
    // readFile(dataPath + "/slot_mapping.bin", host_slot_mapping.data(), host_slot_mapping.size() * sizeof(int32_t));
    copyTensorH2D(host_slot_mapping, slotMapping);
    *SlotMapping = slotMapping;

    void *maskDevice, *blockTableDevice;
    std::vector<fp16_t> host_mask(1024 * 1024);
    std::vector<int32_t> host_block_table(numBlocks);  // 128
    allocateTensor(host_mask, maskDevice, 1024 * 1024);
    allocateTensor(host_block_table, blockTableDevice, numBlocks);
    readFile(dataPath + "/mask.bin", host_mask.data(), host_mask.size() * sizeof(fp16_t));
    for (int i = 0; i < host_mask.size(); ++i) {
        fp16_t* ptr = host_mask.data();
        bfloat16 tmp = (bfloat16)host_mask[i];
        ((bfloat16*)ptr)[i] = tmp;
    }
    copyTensorH2D(host_mask, maskDevice);
    readFile(dataPath + "/block_table.bin", host_block_table.data(), host_block_table.size() * sizeof(int32_t));
    copyTensorH2D(host_block_table, blockTableDevice);
    *FAMask = maskDevice;
    *KVBlockTable = blockTableDevice;

    std::vector<int32_t> host_kv_seq(numTokens, (int32_t)seqLens);  // batch为1的场景 512
    void* kvSeqDevice;
    allocateTensor(host_kv_seq, kvSeqDevice, numTokens);
    aclrtMemcpy(kvSeqDevice, numTokens * sizeof(int32_t), host_kv_seq.data(), numTokens * sizeof(int32_t),
                ACL_MEMCPY_HOST_TO_DEVICE);
    *KVSeqsLens = kvSeqDevice;
}

int main(int argc, char* argv[])
{
    if (argc != 16) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr,
                "用法: %s <path to kernel obj file> <path of cb so file> num_tokens topk hidden_size expert_weight_dim "
                "data_path aicpuDim warmup_num test_num\n",
                argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string libcb_path(argv[2]);
    //    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(argv[13]);
    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));
    int tpSize = std::stoi(argv[12]);
    std::map<std::string, std::string> OpPathDefault = {{"add_rms_norm_op", "add_rms_norm_op.o"},
                                                        {"moe_compute_expert_tokens", "moe_compute_expert_tokens.o"},
                                                        {"tiled_fai_op", "tiled_fai_op.o"},
                                                        {"moe_finalize_routing_demo", "moe_finalize_routing_demo.o"},
                                                        {"tiled_grouped_matmul_op", "tiled_grouped_matmul_op.o"},
                                                        {"moe_init_routing", "moe_init_routing.o"},
                                                        {"reshape_cache", "reshape_cache.o"},
                                                        {"norm_rope", "norm_rope.o"},
                                                        {"rms_norm_op", "rms_norm_op.o"},
                                                        {"swiglu_forward", "swiglu_forward.o"},
                                                        {"moe_gating_topk_softmax", "moe_gating_topk_softmax.o"},
                                                        {"group_matmul", "tiled_grouped_matmul_op.o"},
                                                        {"matmul", "tiled_matmul.o"},
                                                        {"allreduce", "allreduce.o"},
                                                        {"embed", "gather_v2.o"},
                                                        {"allgather", "allreduce.o"}};
    ModelArgs ops_args = {.batch_size = std::stoi(argv[3]),
                          .topk = std::stoi(argv[4]),
                          .hidden_size = std::stoi(argv[5]),
                          .num_expert = 128,
                          .expert_weight_dim = std::stoi(argv[6]),
                          .head_dim = 128,
                          .num_head = 32 / tpSize,
                          .kvHeads = 4 / tpSize,
                          .intermediate_size = 1536,
                          .rotaryDim = 32,
                          .layerCount = std::stoi(argv[14]),
                          .KVBlockSize = 128,
                          .KVNumBlocks = (std::stoi(argv[14]) + 127) / 128,
                          .MaskType = 1,
                          .rankId = std::stoi(argv[11]),
                          .ranks = tpSize,
                          .OpPath = OpPathDefault,
                          .vocab_size = 151936,
                          .seq_len = 1};

    int aicpuDim = std::stoi(argv[8]);
    int warmupNum = std::stoi(argv[9]);
    int testNum = std::stoi(argv[10]);
    std::string dataPath = argv[7];
    std::string ipPort = "tcp://127.0.0.1:";
    uint32_t port = 6780 + deviceId;
    if (tpSize > 1) {
        port = 6770;
    }
    ipPort = ipPort + std::to_string(port);
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    ShmemInit(ops_args.rankId, ops_args.ranks, local_mem_size, ipPort.c_str());

    OpGraphTileConverter Converter;
    OpsInputAddr InputAttn, InputPrepareMLP, InputMoe;
    OpsInputAddr InputRmsNorm;

    void *InputIds, *positionId, *cosSinCache, *KVSlotMapping, *FAMask, *KVBlockTable, *KVSeqsLens;
    std::vector<uint64_t> KCache, VCache;
    GenerateInput(ops_args, &InputIds, &positionId, &cosSinCache, dataPath);
    GenerateKVCache(ops_args, &KCache, &VCache, &KVSlotMapping, &FAMask, &KVBlockTable, &KVSeqsLens,
                    std::stoi(argv[15]), dataPath);

    std::map<std::string, bfloat16*> weight = GenerateQwen30BWeight<bfloat16>(ops_args, ops_args.ranks);
    uint32_t layerId = 0;
    std::vector<uint64_t> layers_to_capture;
    Qwen3_30B<bfloat16> qwen3_30B((int64_t*)InputIds, positionId, &layers_to_capture, cosSinCache, &KCache, &VCache, KVSlotMapping, FAMask,
                                  KVBlockTable, KVSeqsLens, weight, ops_args);
    qwen3_30B.Build(Converter, 0);
    Converter.process();

    OpHandle* opDataPtr = nullptr;
    uint32_t opSize = Converter.generateOpHandles(&opDataPtr);
    auto ctx = Converter.buildDepCbCtx();
    ctx.groupList = qwen3_30B.GetLayers(0)->GetOpOutputs()["computeTokensOp"]->GetOutput()[0];
    ctx.maxKvSeqlen = (void *)((uint64_t)qwen3_30B.GetLayers(0)->GetOpOutputs()["faiOp"]->GetWorkspace()[5] + offsetof(FATilingData, maxKvSeqlen));
    ctx.expertNum = ops_args.num_expert;
    for (uint32_t i = 0; i < ctx.readyTilesSize; i++) {
        std::cout << "ctx  readyTile " << ctx.readyTiles[i] << std::endl;
    }
    void* cbData = ctx.serialize();

    std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
    // Converter.printResults();
    //    uint64_t time = 0;
#ifdef ENABLE_PLATFORM_A3
    uint32_t aiCoreCount = 24;
#else
    uint32_t aiCoreCount = 20;
#endif
    for (uint32_t i = 0; i < warmupNum; i++) {
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, aiCoreCount, aicpuDim, stm, libcb_path, cbData,
                                  ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "warmup" << i << " done " << std::endl;
    }
    std::cout << "warmup done " << std::endl;

    //    TRACE_RECORD_BEGIN(aclrtLaunchMega_sync);
    for (uint32_t i = 0; i < testNum; i++) {
        //        uint64_t start = GetTimeNs();
        //        TRACE_BEGIN(aclrtLaunchMega);
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, aiCoreCount, aicpuDim, stm, libcb_path, cbData,
                                  ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "test " << i << " done " << std::endl;
        //        uint64_t end = GetTimeNs() - time;
        //        TRACE_END_PRINT(aclrtLaunchMega);
        //        TRACE_RECORD_TICK(aclrtLaunchMega_sync, end);
        //        std::cout<<"aclrtLaunchMega TIME "<< end <<std::endl;
    }
    // std::cout<<"mega done"<<std::endl;
    //    TRACE_RECORD_PRINT(aclrtLaunchMega_sync);
    std::cout << "mega sync done" << std::endl;
    // CHECK_ACL(aclrtFree(moe_init_routing_args[0]));
    // CHECK_ACL(aclrtFree(moe_init_routing_args[1]));
    // CHECK_ACL(aclrtFreeHost(expandedExpertIdxOut));
    ShmemUninit();
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
