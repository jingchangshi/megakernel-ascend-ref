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
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>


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

#include "prof_utils.h"
#include "bfloat16.h"
#include "common.h"
#include "communication.h"
using namespace Mega;
namespace py = pybind11;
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

#define DATA_TYPE_SIZE sizeof(bfloat16)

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
void swiglu_forward(const std::vector<TA> &input,   // 输入张量指针
                    const std::vector<TB> &output,  // 输入张量指针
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

void GenerateInput(ModelArgs &ops_args, void **HiddenState, void **Residual, void **position_id, void **cosSinCache)
{
    size_t HiddenStateSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    size_t ResidualSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);

    std::vector<bfloat16> InputHiddenState_host(ops_args.num_token * ops_args.hidden_size);
    std::vector<bfloat16> InputResidual_host(ops_args.num_token * ops_args.hidden_size);

    fill_random<bfloat16>(InputHiddenState_host, -2.0f, 2.0f);
    fill_random<bfloat16>(InputResidual_host, 0.0f, 0.0f);

    CHECK_ACL(aclrtMalloc((void **)HiddenState, HiddenStateSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)Residual, ResidualSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(*HiddenState, HiddenStateSize, InputHiddenState_host.data(), HiddenStateSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(*Residual, ResidualSize, InputResidual_host.data(), ResidualSize, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> host_position(ops_args.num_token);
    int32_t rotaryDim = 32;
    std::vector<fp16_t> host_cos_sin_cache(ops_args.num_token * rotaryDim);
    allocateTensor(host_position, *position_id, ops_args.num_token);
    allocateTensor(host_cos_sin_cache, *cosSinCache, ops_args.num_token * rotaryDim);
    readFile(ops_args.DataPath + "/position.bin", host_position.data(), host_position.size() * sizeof(int64_t));
    copyTensorH2D(host_position, *position_id);
    readFile(ops_args.DataPath + "/cos_sin_cache.bin", host_cos_sin_cache.data(),
             host_cos_sin_cache.size() * sizeof(fp16_t));
    for (int i = 0; i < host_cos_sin_cache.size(); ++i) {
        fp16_t *ptr = host_cos_sin_cache.data();
        bfloat16 tmp = (bfloat16)host_cos_sin_cache[i];
        ((bfloat16 *)ptr)[i] = tmp;
    }
    copyTensorH2D(host_cos_sin_cache, *cosSinCache);
}

void GenerateKVCache(ModelArgs &ops_args, void **SlotMapping, void **FAMask)
{
    int32_t kvHeads = ops_args.kvHeads;
    int32_t embeddingSize = ops_args.head_dim;
    int32_t blockSize = ops_args.KVBlockSize;
    int32_t numBlocks = ops_args.KVNumBlocks;
    int32_t numTokens = ops_args.num_token;

    int32_t headSize = embeddingSize;

    std::string dataPath = ops_args.DataPath;

    // reshape cache input & output

    /*
    for (uint32_t i = 0; i < ops_args.layerCount; i++) {
        std::vector<fp16_t> host_key_cache(numBlocks * blockSize * kvHeads * headSize);
        std::vector<fp16_t> host_value_cache(numBlocks * blockSize * kvHeads * headSize);
        void *keyCache, *valueCache;
        allocateTensor(host_key_cache, keyCache, numBlocks * blockSize * kvHeads * headSize);
        allocateTensor(host_value_cache, valueCache, numBlocks * blockSize * kvHeads * headSize);
        (*KCache).push_back(keyCache);
        (*VCache).push_back(valueCache);
        readFile(dataPath + "/key_cache.bin", host_key_cache.data(), host_key_cache.size() * sizeof(fp16_t));
        for (int i = 0; i < host_key_cache.size(); ++i) {
            fp16_t *ptr = host_key_cache.data();
            bfloat16 tmp = (bfloat16)host_key_cache[i];
            ((bfloat16 *)ptr)[i] = tmp;
        }
        copyTensorH2D(host_key_cache, keyCache);
        readFile(dataPath + "/value_cache.bin", host_value_cache.data(), host_value_cache.size() * sizeof(fp16_t));
        for (int i = 0; i < host_value_cache.size(); ++i) {
            fp16_t *ptr = host_value_cache.data();
            bfloat16 tmp = (bfloat16)host_value_cache[i];
            ((bfloat16 *)ptr)[i] = tmp;
        }
        copyTensorH2D(host_value_cache, valueCache);
    }
    */
    void *slotMapping;
    std::vector<int32_t> host_slot_mapping(numTokens);
    allocateTensor(host_slot_mapping, slotMapping, numTokens);
    readFile(dataPath + "/slot_mapping.bin", host_slot_mapping.data(), host_slot_mapping.size() * sizeof(int32_t));
    copyTensorH2D(host_slot_mapping, slotMapping);
    *SlotMapping = slotMapping;

    void *maskDevice;//, *blockTableDevice;
    std::vector<fp16_t> host_mask(1024 * 1024);
    // std::vector<int32_t> host_block_table(numBlocks);  // 128
    allocateTensor(host_mask, maskDevice, 1024 * 1024);
    // allocateTensor(host_block_table, blockTableDevice, numBlocks);
    readFile(dataPath + "/mask.bin", host_mask.data(), host_mask.size() * sizeof(fp16_t));
    for (int i = 0; i < host_mask.size(); ++i) {
        fp16_t *ptr = host_mask.data();
        bfloat16 tmp = (bfloat16)host_mask[i];
        ((bfloat16 *)ptr)[i] = tmp;
    }
    copyTensorH2D(host_mask, maskDevice);
    /*
    readFile(dataPath + "/block_table.bin", host_block_table.data(), host_block_table.size() * sizeof(int32_t));
    copyTensorH2D(host_block_table, blockTableDevice);
    *FAMask = maskDevice;
    *KVBlockTable = blockTableDevice;
    */
}

int32_t deviceId = 0;
aclrtStream stm = nullptr;
std::string libcb_path;
std::string DataPath;
std::map<std::string, std::string> OpPath;
std::map<std::string, bfloat16 *> weight;

void megaInit(std::string lib_cb_path, std::string data_path, std::map<std::string, std::string> op_path, int32_t deviceID, int32_t tp_size, int32_t rank_id)
{
//    const char *devIdEnv = std::getenv("DEVICE_ID");
//    deviceId = std::stoi(devIdEnv);
    // 初始化
    // printf("start init %ld\n", (long)getpid());
    // CHECK_ACL(aclInit(nullptr));
    deviceId = deviceID;
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));
    libcb_path = lib_cb_path;
    DataPath = data_path;
    OpPath = op_path;

    std::string ipPort = "tcp://127.0.0.1:";
    uint32_t port = 6780 + deviceId;
    if (tp_size > 1) {
        port = 6780;
    }
    ipPort = ipPort + std::to_string(port);
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    ShmemInit(rank_id, tp_size, local_mem_size, ipPort.c_str());
}

void megaForward(int32_t batch_size, int32_t topk, int32_t aicpuDim,
                 uint64_t hidden_state_ptr, uint64_t residual_ptr,
                 uint64_t position_ptr, uint64_t sin_cos_ptr, std::map<std::string, int64_t> weights,
                 std::vector<uint64_t> k_cache, std::vector<uint64_t> v_cache, uint64_t block_tables,
                 uint64_t slot_mapping, int32_t kv_seq_len, int32_t num_blocks, int32_t mask_type,
                 int32_t tp_size, int rank_id)
{
//    printf("tp_size = %d\n", tp_size);
//    printf("rank_id = %d\n", rank_id);

    int hidden_size = 2048;

    ModelArgs ops_args = {
        .num_token = batch_size,
        .active_rows = batch_size,
        .topk = topk,
        .hidden_size = hidden_size,
        .num_expert = 128,
        .expert_weight_dim = 1536,
        .head_dim = 128 / tp_size,
        .num_head = 32,
        .kvHeads = 4,
        .intermediate_size = 1536,
        .rotaryDim = 32,
        .DataPath = DataPath,
        .layerCount = 48,
        .KVBlockSize = 128,
        .KVNumBlocks = num_blocks,
        .KVSeqLen = kv_seq_len,
        .MaskType = mask_type,
        .rankId = rank_id,
        .ranks = tp_size,
        .OpPath = OpPath,
    };

    // int aicpuDim = aicpuDim;
    ///int warmupNum = std::stoi(argv[9]);
    ///int testNum = std::stoi(argv[10]);

    OpGraphTileConverter Converter;
    OpsInputAddr InputAttn, InputPrepareMLP, InputMoe;
    OpsInputAddr InputRmsNorm;

    // TODO:增加输入读入
    void *HiddenState, *Residual, *positionId, *cosSinCache, *KVSlotMapping, *FAMask, *KVBlockTable;

    HiddenState = (void*)hidden_state_ptr;
    Residual = (void*)residual_ptr;
    cosSinCache = (void*)sin_cos_ptr;
    positionId = (void*)position_ptr;
    KVBlockTable = (void*)block_tables;
    KVSlotMapping = (void*)slot_mapping;

    std::vector<void *> KCache, VCache;
    std::cout << "kcache.size: " << k_cache.size() << std::endl;
    std::cout << "vcache.size: " << v_cache.size() << std::endl;
    for (int i = 0; i < k_cache.size(); ++i){
        KCache.push_back((void*)k_cache[i]);
        VCache.push_back((void*)v_cache[i]);
    }
    std::cout << "after load kvcache" << std::endl;

    //void *HiddenState1, *Residual1, *positionId1;
    // GenerateInput(ops_args, &HiddenState, &Residual, &positionId, &cosSinCache);
    // GenerateKVCache(ops_args, &KCache, &VCache, &KVSlotMapping, &FAMask, &KVBlockTable);
    // GenerateKVCache(ops_args, &KVSlotMapping, &FAMask);

    // std::map<std::string, bfloat16 *> weight = GenerateQwen30BWeight<bfloat16>(ops_args);
    // std::map<std::string, bfloat16 *> weight; //= LoadQwen30BWeight<bfloat16>(ops_args, weights);
    if (weight.empty()){
        for (map<string, int64_t>::iterator it = weights.begin(); it != weights.end(); ++it) {
            if(it->first.find("self_attn.q_norm.weight") != string::npos){
                bfloat16 *q_norm_device;
                size_t copy_size = 128 * sizeof(bfloat16);
                CHECK_ACL(aclrtMalloc((void **)&q_norm_device, 32 * copy_size, ACL_MEM_MALLOC_HUGE_FIRST));
                for (int i = 0; i < 32; ++i) {
                    void* destPtr = q_norm_device + i * copy_size;
                    aclrtMemcpy(destPtr, copy_size, (void*)it->second, copy_size, ACL_MEMCPY_DEVICE_TO_DEVICE);
                }
                weight[it->first] = q_norm_device;
            }
            else if(it->first.find("self_attn.k_norm.weight") != string::npos){
                bfloat16 *k_norm_device;
                size_t copy_size = 128 * sizeof(bfloat16);
                CHECK_ACL(aclrtMalloc((void **)&k_norm_device, 4 * copy_size, ACL_MEM_MALLOC_HUGE_FIRST));
                for (int i = 0; i < 4; ++i) {
                    void* destPtr = k_norm_device + i * copy_size;
                    aclrtMemcpy(destPtr, copy_size, (void*)it->second, copy_size, ACL_MEMCPY_DEVICE_TO_DEVICE);
                }
                weight[it->first] = k_norm_device;
            }
            else {
                weight[it->first] = (bfloat16 *)it->second;
            }
        }
    }
    uint32_t layerId = 0;
    Qwen3_30B<bfloat16> qwen3_30B((bfloat16 *)HiddenState, (bfloat16 *)Residual, positionId, cosSinCache, &KCache,
                                  &VCache, KVSlotMapping, FAMask, KVBlockTable, weight, ops_args);
    qwen3_30B.GenerateOutput();
    qwen3_30B.Build(Converter, 0);
    Converter.process();

    std::vector<OpHandle> op = Converter.generateOpHandles();
    auto ctx = Converter.buildDepCbCtx();
    ctx.groupList = qwen3_30B.GetLayers(0)->GetOpOutputs()["computeTokensOp"]->GetOutput()[0];
    void *cbData = ctx.serialize();

    std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
    Converter.printResults();

    for(auto e : op){
        std::cout << e.kernel_name << "  " << e.obj_name << std::endl;
    }

    //    TRACE_RECORD_BEGIN(aclrtLaunchMega_sync);

    //        uint64_t start = GetTimeNs();
    //        TRACE_BEGIN(aclrtLaunchMega);
    CHECK_ACL(
        aclrtLaunchMega(op.data(), op.size(), 20, aicpuDim, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    CHECK_ACL(aclrtSynchronizeStream(stm));
    // std::cout << "test " << i << " done " << std::endl;
    //        uint64_t end = GetTimeNs() - time;
    //        TRACE_END_PRINT(aclrtLaunchMega);
    //        TRACE_RECORD_TICK(aclrtLaunchMega_sync, end);
    //        std::cout<<"aclrtLaunchMega TIME "<< end <<std::endl;

    // std::cout<<"mega done"<<std::endl;
    //    TRACE_RECORD_PRINT(aclrtLaunchMega_sync);
    // std::cout << "mega sync done" << std::endl;

    // get output
    std::vector<void*> output = qwen3_30B.GetOutput();

    CHECK_ACL(aclrtMemcpy((uint8_t *)hidden_state_ptr, batch_size * hidden_size * sizeof(bfloat16),
                output[0], batch_size * hidden_size * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy((uint8_t *)residual_ptr, batch_size * hidden_size * sizeof(bfloat16),
                output[1], batch_size * hidden_size * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));
    // todo:改变出参类型

    return;



    // add_rms_norm check
    std::shared_ptr<OpRunnerAddRmsNorm<bfloat16>> addRmsNormPrepareATTNOp =
        static_pointer_cast<OpRunnerAddRmsNorm<bfloat16>>(
            qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareATTNOp"]);
    if (addRmsNormPrepareATTNOp->Check()) {
        puts("Prepare Attn check failed!!");
    } else {
        puts("Prepare Attn check successful!");
    }
    size_t add_rms_norm_size = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    std::vector<bfloat16> OutputY_host(ops_args.num_token * ops_args.hidden_size), OutputX_host(ops_args.num_token * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(OutputY_host.data(), add_rms_norm_size,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareATTNOp"]->GetOutput()[0],
                          add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX_host.data(), add_rms_norm_size,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareATTNOp"]->GetOutput()[1],
                          add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << std::endl << "------------ OutputY_host output " << std::endl;
    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputY_host[i] << " ";
    }
    std::cout << std::endl << "------------ OutputX_host output " << std::endl;
    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputX_host[i] << " ";
    }

//    Matmul check

    std::cout << std::endl << "------------ Matmul0_host output " << std::endl;

    size_t total_element = ops_args.num_token * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim);
    std::vector<bfloat16> OutputMatmul0_host(total_element);
    copyTensorD2H(OutputMatmul0_host, qwen3_30B.GetLayers(0)->GetOpOutputs()["qkvProjMatmulOp"]->GetOutput()[0],
                  total_element);

    for (int i = 0; i < ops_args.num_token; ++i) {
        for (int j = 0; j < 100; ++j) {
            std::cout
                << "idx#" << i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j << ' '
                << (float)OutputMatmul0_host[i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j]
                << " ";
        }
        std::cout << std::endl;
        for (int j = 4096 + 512; j < 4096 + 512 + 100; ++j) {
            std::cout
                << "idx#" << i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j << ' '
                << (float)OutputMatmul0_host[i * ((ops_args.num_head + ops_args.kvHeads * 2) * ops_args.head_dim) + j]
                << " ";
        }
        std::cout << std::endl;
    }

    std::cout << std::endl << "------------ RmsNormQ_host output " << std::endl;
    std::shared_ptr<OpRunnerSplitRmsNorm<bfloat16>> splitRmsNormQOp =
        static_pointer_cast<OpRunnerSplitRmsNorm<bfloat16>>(qwen3_30B.GetLayers(0)->GetOpOutputs()["splitRmsNormQOp"]);
    if (splitRmsNormQOp->Check()) {
        puts("split rms norm Q check failed!");
    } else {
        puts("split rms norm Q check successful!");
    }
    std::vector<bfloat16> OutputQ_host(2 * 4096);
    CHECK_ACL(aclrtMemcpy(OutputQ_host.data(), 2 * 4096 * sizeof(bfloat16),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["splitRmsNormQOp"]->GetOutput()[0],
                          2 * 4096 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputQ_host[i] << " ";
    }

    std::cout << std::endl << "------------ RmsNormK_host output " << std::endl;
    std::shared_ptr<OpRunnerSplitRmsNorm<bfloat16>> splitRmsNormKOp =
        static_pointer_cast<OpRunnerSplitRmsNorm<bfloat16>>(qwen3_30B.GetLayers(0)->GetOpOutputs()["splitRmsNormKOp"]);
    if (splitRmsNormKOp->Check()) {
        puts("split rms norm K check failed!");
    } else {
        puts("split rms norm K check successful!");
    }
    std::vector<bfloat16> OutputK_host(2 * 512);
    CHECK_ACL(aclrtMemcpy(OutputK_host.data(), 2 * 512 * sizeof(bfloat16),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["splitRmsNormKOp"]->GetOutput()[0],
                          2 * 512 * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));

    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputK_host[i] << " ";
    }

    // Attn check

    std::cout << std::endl << "------------ Attn_host output " << std::endl;
    total_element = 2 * 32 * 128;
    std::vector<bfloat16> OutputAttn_host(total_element);
    copyTensorD2H(OutputAttn_host, qwen3_30B.GetLayers(0)->GetOpOutputs()["faiOp"]->GetOutput()[0], total_element);

    for (int i = 0; i < ops_args.num_token; ++i) {
        for (int j = 0; j < 100; ++j) {
            std::cout << "idx#" << i * 4096 + j << ' ' << (float)OutputAttn_host[i * 4096 + j] << " ";
        }
    }

    std::cout << std::endl;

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

    std::cout << std::endl << "------------ Matmul1_host output " << std::endl;

    total_element = ops_args.num_token * ops_args.hidden_size;
    std::vector<bfloat16> OutputMatmul_host(total_element);
    copyTensorD2H(OutputMatmul_host, qwen3_30B.GetLayers(0)->GetOpOutputs()["matmulOp"]->GetOutput()[0], total_element);

    for (int i = 0; i < ops_args.num_token; ++i) {
        float res = 0;
        for (int j = 0; j < 4096; ++j) {
            res = res + (float)OutputAttn_host[i * 4096 + j] * 0.01f;
        }
        std::cout << "result = " << (float)res << std::endl;
        for (int j = 0; j < 100; ++j) {
            if (fabs((float)OutputMatmul_host[i * ops_args.hidden_size + j] - res) > fabs(res / 256.0f)) {
                std::cout << "idx#" << i * ops_args.hidden_size + j << ' '
                          << (float)OutputMatmul_host[i * ops_args.hidden_size + j] - res << " ";
            }
        }
        std::cout << std::endl;
    }

    // add_rms_norm check
    std::shared_ptr<OpRunnerAddRmsNorm<bfloat16>> addRmsNormPrepareMLPOp =
        static_pointer_cast<OpRunnerAddRmsNorm<bfloat16>>(
            qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareMLPOp"]);
    if (addRmsNormPrepareMLPOp->Check()) {
        puts("Prepare MLP check failed!!");
    } else {
        puts("Prepare MLP check successful!");
    }
    add_rms_norm_size = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    std::vector<bfloat16> OutputY1_host(ops_args.num_token * ops_args.hidden_size),
        OutputX1_host(ops_args.num_token * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(OutputY1_host.data(), add_rms_norm_size,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareMLPOp"]->GetOutput()[0],
                          add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputX1_host.data(), add_rms_norm_size,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["addRmsNormPrepareMLPOp"]->GetOutput()[1],
                          add_rms_norm_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << std::endl << "------------ OutputY1_host output " << std::endl;
    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputY1_host[i] << " ";
    }
    std::cout << std::endl << "------------ OutputX1_host output " << " ";
    for (int i = 0; i < 100; ++i) {
        std::cout << "idx#" << i << ": " << (float)OutputX1_host[i] << " ";
    }

    // // gate out check
    std::cout << "\n-------------------- gate output\n" << std::endl;
    uint32_t gate_out_num = ops_args.num_token * ops_args.num_expert;
    std::vector<bfloat16> host_gate_out(gate_out_num);
    CHECK_ACL(aclrtMemcpy(host_gate_out.data(), gate_out_num * sizeof(bfloat16),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["gateMatmulOp"]->GetOutput()[0],
                          gate_out_num * sizeof(bfloat16), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    float gate_result = 0;
    for (int i = 0; i < ops_args.hidden_size; ++i) {
        gate_result += 0.01f * (float)OutputY1_host[i];
    }
    std::cout << "gate result = " << gate_result << std::endl;
    for (int i = 0; i < ops_args.num_token; ++i) {
        for (int j = 0; j < ops_args.num_expert; ++j) {
            int Off = i * ops_args.num_expert + j;
            std::cout << "row#" << i << ", expert#" << j << ":  " << host_gate_out[Off] << " ";
        }
    }

    // moe_gating_topk_softmax check
    std::cout << "\n-------------------- Topk output\n" << std::endl;

    int Num_rows = ops_args.num_token;
    int Hidden_size = ops_args.hidden_size;
    int Topk = ops_args.topk;

    std::vector<bfloat16> topk_weight_host(Num_rows * Topk);
    std::vector<int32_t> expertIdx_host(Num_rows * Topk), rowIdx_host(Num_rows * Topk);
    int topk_weights_size_ = Num_rows * Topk * sizeof(bfloat16);
    int expertIdx_Size_ = Num_rows * Topk * sizeof(int32_t);
    int rowIdx_Size_ = Num_rows * Topk * sizeof(int32_t);

    CHECK_ACL(aclrtMemcpy(topk_weight_host.data(), topk_weights_size_,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["topkOp"]->GetOutput()[0], topk_weights_size_,
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(expertIdx_host.data(), expertIdx_Size_,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["topkOp"]->GetOutput()[1], expertIdx_Size_,
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(rowIdx_host.data(), rowIdx_Size_,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["topkOp"]->GetOutput()[2], rowIdx_Size_,
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for (int i = 0; i < Num_rows; ++i) {
        std::cout << "topk_weight: [";
        for (int j = 0; j < Topk; ++j) {
            int Off = i * Topk + j;
            std::cout << (float)topk_weight_host[Off] << ',';
        }
        std::cout << ']' << std::endl;
    }
    for (int i = 0; i < Num_rows; ++i) {
        std::cout << "expertIdx: [";
        for (int j = 0; j < Topk; ++j) {
            int Off = i * Topk + j;
            std::cout << expertIdx_host[Off] << ',';
        }
        std::cout << ']' << std::endl;
    }
    for (int i = 0; i < Num_rows; ++i) {
        std::cout << "rowIdx: [";
        for (int j = 0; j < Topk; ++j) {
            int Off = i * Topk + j;
            std::cout << rowIdx_host[Off] << ',';
        }
        std::cout << ']' << std::endl;
    }
    std::cout << std::endl;

// ------------------------------------ Init Routing Check
    std::cout << "----------moe_init_routing check" << std::endl;
    std::shared_ptr<OpRunnerInitRouting> initRoutingOp =
        static_pointer_cast<OpRunnerInitRouting>(qwen3_30B.GetLayers(0)->GetOpOutputs()["initRoutingOp"]);
    if (initRoutingOp->Check()) {
        puts("init routing check failed!");
    } else {
        puts("init routing check successful!");
    }
    // // copy result to host
    // auto tilingPtr = (const MoeInitRoutingTilingData *)tilingInfo.data();
    // size_t out_row = ops_args.num_token > ops_args.active_rows ? ops_args.active_rows : ops_args.num_token;
    // size_t expandedXSize = out_row * ops_args.topk * ops_args.hidden_size * sizeof(bfloat16);
    // std::vector<uint8_t> xOut(expandedXSize);
    // CHECK_ACL(aclrtMemcpy(xOut.data(), expandedXSize, initRoutingOp.GetOutput()[0], expandedXSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // for(int i=0; i<16; ++i){
    //     std::cout<<(float)(*(xOut.data()+i))<<", ";
    // }
    // std::cout<<std::endl;

    // size_t expandedRowIdxSize = ops_args.num_token * ops_args.topk * sizeof(int32_t);
    // std::vector<uint8_t> expandedRowIdxOut(expandedRowIdxSize);
    // CHECK_ACL(aclrtMemcpy(expandedRowIdxOut.data(), expandedRowIdxSize, initRoutingOp.GetOutput()[1], expandedRowIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    // size_t expandedExpertIdxSize = ops_args.num_token * ops_args.topk * sizeof(int32_t);
    // void *expandedExpertIdxOut;
    // CHECK_ACL(aclrtMallocHost((void **)(&expandedExpertIdxOut), expandedExpertIdxSize));
    // // printf(" moe_init_routing_args[5] %p\n",  moe_init_routing_args[5]);
    // CHECK_ACL(aclrtMemcpy(expandedExpertIdxOut, expandedExpertIdxSize, initRoutingOp.GetOutput()[2], expandedExpertIdxSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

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

    std::cout << "----------moe_compute_expert_tokens check" << std::endl;
    std::shared_ptr<OpRunnerComputeExpertTokens> computeTokensOp =
        static_pointer_cast<OpRunnerComputeExpertTokens>(qwen3_30B.GetLayers(0)->GetOpOutputs()["computeTokensOp"]);
    if (computeTokensOp->Check()) {
        puts("compute tokens check failed!");
    } else {
        puts("compute tokens check successful!");
    }
    int inputExpertNum = ops_args.num_expert;
    std::vector<uint32_t> hostC(inputExpertNum);
    CHECK_ACL(aclrtMemcpy(hostC.data(), inputExpertNum * sizeof(uint32_t),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["computeTokensOp"]->GetOutput()[0],
                          inputExpertNum * sizeof(uint32_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < inputExpertNum; ++i) {
        std::cout << "index " << i << " data " << hostC[i] << " ";
    }

    // //--------------------group matmul1 check
    std::cout << std::endl << "----------group matmul1 check" << std::endl;
    int real_row = std::min(ops_args.num_token, ops_args.active_rows) * ops_args.topk;
    int expert_weight_dim = ops_args.expert_weight_dim;
    std::vector<bfloat16> upProject_host(real_row * expert_weight_dim);
    CHECK_ACL(aclrtMemcpy(upProject_host.data(), real_row * expert_weight_dim * sizeof(uint16_t),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["groupMatmulOp1"]->GetOutput()[0],
                          real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < 100; ++i)
        std::cout << i << ' ' << (float)upProject_host[i] << " ";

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
    CHECK_ACL(aclrtMemcpy(swigluOut_host.data(), real_row * expert_weight_dim * sizeof(uint16_t) / 2,
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["swigluOp"]->GetOutput()[0],
                          real_row * expert_weight_dim * sizeof(uint16_t) / 2,
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << std::endl << "----------swiglu output" << std::endl;
    for (int i = 0; i < 100; ++i)
        std::cout << i << ' ' << (float)swigluOut_host[i] << " ";
    // check result with a stride of 16
    swiglu_forward<bfloat16>(upProject_host, swigluOut_host, real_row, expert_weight_dim);

    // //-----------------group matmul2 check

    std::cout << std::endl << "----------group matmul2 check" << std::endl;
    std::vector<bfloat16> downProject_host(real_row * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(downProject_host.data(), real_row * Hidden_size * sizeof(uint16_t),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["groupMatmulOp2"]->GetOutput()[0],
                          real_row * Hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < 100; ++i)
        std::cout << i << ' ' << (float)downProject_host[i] << " ";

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

    std::cout << std::endl << "----------moe_finalize_routing_v2 check" << std::endl;
    std::vector<bfloat16> Final_Output(ops_args.num_token * ops_args.hidden_size);
    CHECK_ACL(aclrtMemcpy(Final_Output.data(), ops_args.num_token * ops_args.hidden_size * sizeof(uint16_t),
                          qwen3_30B.GetLayers(0)->GetOpOutputs()["finalizeOp"]->GetOutput()[0],
                          ops_args.num_token * ops_args.hidden_size * sizeof(uint16_t),
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for (int i = 0; i < 100; ++i)
        std::cout << i << ' ' << (float)Final_Output[i] << " ";

    std::cout << std::endl;

    float rtol = 1.0f / 256.0f;
    int reported = 0;
    int max_report = 100;

    for (int i = 0; i < ops_args.num_token * ops_args.hidden_size; ++i) {
        float got = Final_Output[i];
        float err = std::abs(got - 284.0f);
        float tol = rtol * std::abs(284.0f);
        if (err > tol) {
            if (reported < max_report) {
                std::cout << "Index " << i << ": " << got << "; ";
            }
            ++reported;
        }
    }
    std::cout << std::endl;

    // CHECK_ACL(aclrtFree(moe_init_routing_args[0]));
    // CHECK_ACL(aclrtFree(moe_init_routing_args[1]));
    // CHECK_ACL(aclrtFreeHost(expandedExpertIdxOut));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return;
}

void megaFinalize() {
    ShmemUninit();
    // CHECK_ACL(shmem_finalize());
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
}

PYBIND11_MODULE(mega_pybind, m) {
    m.doc() = "Python binding for mega_mq functions";

    m.def("init", &megaInit, "init for megakernel mq",
        py::arg("lib_cb_path"),
        py::arg("data_path"),
        py::arg("op_path"),
        py::arg("deviceID"),
        py::arg("tp_size"),
        py::arg("rank_id"));

    m.def("forward", &megaForward, "forward for megakernel mq",
        py::arg("batch_size"),
        py::arg("topk"),
        py::arg("aicpuDim"),
        py::arg("hidden_states_ptr"),
        py::arg("residual_ptr"),
        py::arg("position_ptr"),
        py::arg("sin_cos_ptr"),
        py::arg("weights"),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("block_tables"),
        py::arg("slot_mapping"),
        py::arg("kv_seq_len"),
        py::arg("num_blocks"),
        py::arg("mask_type"),
        py::arg("tp_size"),
        py::arg("rankId"));

    m.def("finalize", &megaFinalize, "finalize shmem");
}