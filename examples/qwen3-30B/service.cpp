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
#include "tracer.h"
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

struct QwenInput
    {
        void *HiddenState;
        void *Residual;
        void *positionId;
        void *slotMapping;
        void *blockTables;
        void *KVSeqLen;
        void* maxSeqLen;
        QwenInput(void *HiddenStateIn, void *ResidualIn, void *positionIdIn, void *slotMappingIn, void *blockTablesIn, void *KVSeqLenIn, void *maxSeqLenIn) :
        HiddenState(HiddenStateIn),
        Residual{ResidualIn},
        positionId(positionIdIn),
        slotMapping(slotMappingIn),
        blockTables(blockTablesIn),
        KVSeqLen(KVSeqLenIn),
        maxSeqLen(maxSeqLenIn){};
        QwenInput(){};
    };

struct QwenInput allocInput(ModelArgs &ops_args)
{
    QwenInput input;
    size_t HiddenStateSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    size_t ResidualSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    CHECK_ACL(aclrtMalloc((void **)&(input.HiddenState), HiddenStateSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&(input.Residual), ResidualSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&(input.positionId), ops_args.num_token * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&(input.slotMapping), ops_args.num_token * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&(input.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&(input.KVSeqLen), ops_args.num_token * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    std::cout << "allocInput " << input.Residual << " "
    << input.HiddenState  << " "<< input.slotMapping  << " "<< input.slotMapping << std::endl;
    return input;
}

Result updateInput(ModelArgs &ops_args, QwenInput &input, QwenInput forwardInput)
{
//    std::cout << "updateInput " << input.Residual << " " << input.HiddenState << " " << input.slotMapping  << " "<< input.slotMapping << std::endl;
    size_t HiddenStateSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    size_t ResidualSize = ops_args.num_token * ops_args.hidden_size * sizeof(bfloat16);
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.HiddenState), HiddenStateSize, (uint8_t *)(forwardInput.HiddenState), HiddenStateSize, ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.Residual), ResidualSize, (uint8_t *)(forwardInput.Residual), ResidualSize, ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.positionId), ops_args.num_token * sizeof(int64_t), (uint8_t *)(forwardInput.positionId), ops_args.num_token * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.slotMapping), ops_args.num_token * sizeof(int32_t), (uint8_t *)(forwardInput.slotMapping), ops_args.num_token * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks, (uint8_t *)(forwardInput.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks, ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.KVSeqLen), ops_args.num_token * sizeof(int64_t), (uint8_t *)(forwardInput.KVSeqLen), ops_args.num_token * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMemcpy((uint8_t *)(input.maxSeqLen), sizeof(int32_t), (uint8_t *)(forwardInput.maxSeqLen), sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE));

    return 1;
}

int32_t deviceId = 0;
aclrtStream stm = nullptr;
std::string libcb_path;
std::map<std::string, std::string> OpPath;
std::map<std::string, bfloat16 *> weight;

void megaInit(std::string lib_cb_path, std::map<std::string, std::string> op_path, int32_t deviceID, int32_t tp_size, int32_t rank_id)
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
    OpPath = op_path;

    std::string ipPort = "tcp://127.0.0.1:";
    uint32_t port = 6780 + deviceId;
    if (tp_size > 1) {
        port = 6760;
    }
    ipPort = ipPort + std::to_string(port);
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    std::cout <<"ShmemInit rank_id " << rank_id << " tp_size " << tp_size << " ipPort.c_str() " << ipPort.c_str() <<std::endl;
    ShmemInit(rank_id, tp_size, local_mem_size, ipPort.c_str());
    rdtsc_init();
}
struct megaLaunchData {
    QwenInput input;
    OpHandle* opHandlerPtr;
    uint64_t opHandlerSize;
    void* cbDataPtr;
    uint64_t cbDataSize;
    megaLaunchData(OpHandle* opHandlerPtrIn, uint64_t opHandlerSizeIn, void* cbDataPtrIn, uint64_t cbDataSizeIn)
        : opHandlerPtr(opHandlerPtrIn),
          opHandlerSize(opHandlerSizeIn),
          cbDataPtr(cbDataPtrIn),
          cbDataSize(cbDataSizeIn)
    {
    }
    megaLaunchData(){}
};
static std::map<uint32_t, megaLaunchData> tilingCache;
void megaForward(int32_t batch_size, int32_t topk, int32_t aicpuDim,
                 uint64_t hidden_state_ptr, uint64_t residual_ptr,
                 uint64_t position_ptr, uint64_t sin_cos_ptr, std::map<std::string, int64_t> weights,
                 std::vector<uint64_t> k_cache, std::vector<uint64_t> v_cache, uint64_t block_tables,
                 uint64_t slot_mapping, uint64_t kv_seq_len, uint64_t max_kv_seq_len, int32_t num_blocks, int32_t mask_type,
                 int32_t tp_size, int rank_id)
{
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
        .layerCount = 48,
        .KVBlockSize = 128,
        .KVNumBlocks = num_blocks,
        .MaskType = mask_type,
        .rankId = rank_id,
        .ranks = tp_size,
        .OpPath = OpPath,
    };

//    TRACE_BEGIN_HOST(forward)
//    TRACE_BEGIN_HOST(beforeUpdate)
    OpGraphTileConverter Converter;
    OpsInputAddr InputAttn, InputPrepareMLP, InputMoe;
    OpsInputAddr InputRmsNorm;

    // TODO:增加输入读入
    void *HiddenState, *Residual, *positionId, *cosSinCache, *KVSlotMapping, *FAMask, *KVBlockTable, *KVSeqLen;

    HiddenState = (void*)hidden_state_ptr;
    Residual = (void*)residual_ptr;
    cosSinCache = (void*)sin_cos_ptr;
    positionId = (void*)position_ptr;
    KVBlockTable = (void*)block_tables;
    KVSlotMapping = (void*)slot_mapping;

    std::vector<void *> KCache, VCache;
//    std::cout << "kcache.size: " << k_cache.size() << std::endl;
//    std::cout << "vcache.size: " << v_cache.size() << std::endl;
    for (int i = 0; i < k_cache.size(); ++i){
        KCache.push_back((void*)k_cache[i]);
        VCache.push_back((void*)v_cache[i]);
    }
//    std::cout << "after load kvcache" << std::endl;

    //void *HiddenState1, *Residual1, *positionId1;
    // GenerateInput(ops_args, &HiddenState, &Residual, &positionId, &cosSinCache);
    // GenerateKVCache(ops_args, &KCache, &VCache, &KVSlotMapping, &FAMask, &KVBlockTable);
    // GenerateKVCache(ops_args, &KVSlotMapping, &FAMask);

    // std::map<std::string, bfloat16 *> weight = GenerateQwen30BWeight<bfloat16>(ops_args);
    // std::map<std::string, bfloat16 *> weight; //= LoadQwen30BWeight<bfloat16>(ops_args, weights);
    if (weight.empty()){
        std::cout << "format weight " << std::endl;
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
    if (tilingCache.find(batch_size) == tilingCache.end()) {
        // TRACE_BEGIN_HOST(tiling)
        QwenInput input = allocInput(ops_args);
        Qwen3_30B <bfloat16> qwen3_30B((bfloat16 *) input.HiddenState, (bfloat16 *) input.Residual, (void*)input.positionId, cosSinCache,
                                       &KCache,
                                       &VCache, (void*)input.slotMapping, FAMask, (void*)input.blockTables, (void*)input.KVSeqLen, max_kv_seq_len, weight, ops_args);
        qwen3_30B.GenerateOutput();
        qwen3_30B.Build(Converter, 0);
        Converter.process();
        OpHandle* opDataPtr = nullptr;
        uint32_t opSize = Converter.generateOpHandles(&opDataPtr);
        auto ctx = Converter.buildDepCbCtx();
        ctx.groupList = qwen3_30B.GetLayers(0)->GetOpOutputs()["computeTokensOp"]->GetOutput()[0];
        ctx.maxKvSeqlen = qwen3_30B.GetLayers(0)->GetOpOutputs()["faiOp"]->GetWorkspace()[5] + offsetof(FATilingData, maxKvSeqlen);
        void *cbData = ctx.serialize();
        std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
        input.maxSeqLen = ctx.maxKvSeqlen;
        megaLaunchData megaData(opDataPtr, opSize, cbData, ctx.getSerializedSize());
        megaData.input = input;
        tilingCache[batch_size] = megaData;
        // TRACE_END_HOST(tiling)
        // TRACE_PRINT(tiling);

    }
    megaLaunchData megaData = tilingCache[batch_size];
//    TRACE_END_HOST(beforeUpdate)
//    TRACE_BEGIN_HOST(Update)
uint32_t max_kv_seq_len_tmp = max_kv_seq_len;
    updateInput(ops_args, megaData.input, {(void*)hidden_state_ptr, (void*)residual_ptr, (void*)position_ptr, (void*)slot_mapping, (void*)block_tables, (void*) kv_seq_len, (void *)&max_kv_seq_len_tmp});
//    TRACE_END_HOST(Update)
#ifdef ENABLE_PLATFORM_A3
    uint32_t aiCoreCount = 24;
#else
    uint32_t aiCoreCount = 20;
#endif
//    TRACE_BEGIN_HOST(aclrtLaunchMega)
    CHECK_ACL(

        aclrtLaunchMega(megaData.opHandlerPtr, megaData.opHandlerSize, aiCoreCount, aicpuDim, stm, libcb_path,
                        megaData.cbDataPtr,  megaData.cbDataSize, 0));
//    TRACE_END_HOST(aclrtLaunchMega)
//    TRACE_BEGIN_HOST(aclrtSynchronizeStream)
    CHECK_ACL(aclrtSynchronizeStream(stm));
//    TRACE_END_HOST(aclrtSynchronizeStream)
//    TRACE_END_HOST(forward)
//    std::cout << "test  done " << std::endl;
//    TRACE_PRINT(forward);
//    TRACE_PRINT(beforeUpdate);
//    TRACE_PRINT(Update);
//    TRACE_PRINT(aclrtLaunchMega);
//    TRACE_PRINT(aclrtSynchronizeStream);


    // std::cout<<"mega done"<<std::endl;
    //    TRACE_RECORD_PRINT(aclrtLaunchMega_sync);
    // std::cout << "mega sync done" << std::endl;

    // get output
//    std::vector<void*> output = qwen3_30B.GetOutput();
/*todo*/
//    CHECK_ACL(aclrtMemcpy((uint8_t *)hidden_state_ptr, batch_size * hidden_size * sizeof(bfloat16),
//                output[0], batch_size * hidden_size * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));
//    CHECK_ACL(aclrtMemcpy((uint8_t *)residual_ptr, batch_size * hidden_size * sizeof(bfloat16),
//                output[1], batch_size * hidden_size * sizeof(bfloat16), ACL_MEMCPY_DEVICE_TO_HOST));
//    // todo:改变出参类型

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
        py::arg("max_kv_seq_len"),
        py::arg("num_blocks"),
        py::arg("mask_type"),
        py::arg("tp_size"),
        py::arg("rankId"));

    m.def("finalize", &megaFinalize, "finalize shmem");
}