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
#include <string>

#include "build_tile_graph.h"
#include "megakernel.h"
#include "data_utils.h"
#include "helper_funcs.hpp"
#include "load_weight.h"
#include "qwen3_layer.h"
#include "qwen3_30b.h"
#include "logger.h"
#include "op_runner.h"

#include "prof_utils.h"
#include "bfloat16.h"
#include "common.h"
#include "communication.h"
#include "tracer.h"
using namespace Mega;
namespace py = pybind11;
using fp16_t = op::fp16_t;
using namespace std;
int32_t deviceId = 0;
aclrtStream stm = nullptr;
std::string libcb_path;
std::map<std::string, std::string> OpPath;
std::map<std::string, bfloat16*> weight;

struct Qwen3MoeInput {
    void* inputIds;
    void* positionId;
    void* slotMapping;
    void* blockTables;
    void* KVSeqLen;

    Qwen3MoeInput(void* inputIds, void* positionIdIn, void* slotMappingIn, void* blockTablesIn, void* KVSeqLenIn)
        : inputIds(inputIds),
          positionId(positionIdIn),
          slotMapping(slotMappingIn),
          blockTables(blockTablesIn),
          KVSeqLen(KVSeqLenIn){};

    Qwen3MoeInput(){};
};

struct Qwen3MoeInput allocInput(ModelArgs& ops_args)
{
    Qwen3MoeInput input;
    CHECK_ACL(aclrtMalloc((void**)&(input.inputIds), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(
        aclrtMalloc((void**)&(input.positionId), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(
        aclrtMalloc((void**)&(input.slotMapping), ops_args.batch_size * ops_args.seq_len * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(
        aclrtMalloc((void**)&(input.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void**)&(input.KVSeqLen), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    return input;
}

Result UpdateInput(ModelArgs& ops_args, Qwen3MoeInput& input, Qwen3MoeInput forwardInput)
{
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(input.inputIds), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               (uint8_t*)(forwardInput.inputIds), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(input.positionId), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               (uint8_t*)(forwardInput.positionId), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(input.slotMapping), ops_args.batch_size * ops_args.seq_len * sizeof(int32_t),
                               (uint8_t*)(forwardInput.slotMapping), ops_args.batch_size * ops_args.seq_len * sizeof(int32_t),
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(input.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks,
                               (uint8_t*)(forwardInput.blockTables), sizeof(int32_t) * ops_args.KVNumBlocks,
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(input.KVSeqLen), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               (uint8_t*)(forwardInput.KVSeqLen), ops_args.batch_size * ops_args.seq_len * sizeof(int64_t),
                               ACL_MEMCPY_HOST_TO_DEVICE, stm));
    return MEGA_OK;
}

Result UpdateOutput(ModelArgs& ops_args, void* logits, std::vector<uint64_t> &aux_hidden_states,
                    std::vector<uint64_t> &aux_residuals, void* mkLogits, std::vector<void *> &mk_aux_hidden_states,
                    std::vector<void *> &mk_aux_residuals)
{
    //    std::cout << "UpdateInput " << input.Residual << " " << input.HiddenState << " " << input.slotMapping  << " "<< input.slotMapping << std::endl;
    CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(logits), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                               (uint8_t*)(mkLogits), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                               ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    if (aux_hidden_states.size() != mk_aux_hidden_states.size() || aux_residuals.size() != mk_aux_residuals.size()) {
        return MEGA_ERROR;
    }
    for (uint32_t i = 0; i < aux_hidden_states.size(); i++) {
        CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(aux_hidden_states[i]), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                                   (uint8_t*)(mk_aux_hidden_states[i]), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
        CHECK_ACL(aclrtMemcpyAsync((uint8_t*)(aux_residuals[i]), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                                   (uint8_t*)(mk_aux_residuals[i]), ops_args.batch_size * ops_args.seq_len * ops_args.hidden_size * sizeof(bfloat16),
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, stm));
    }

    return MEGA_OK;
}

void megaInit(std::string lib_cb_path, std::map<std::string, std::string> op_path, int32_t deviceID, int32_t tp_size,
              int32_t rank_id)
{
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
        port = 6750 + (deviceID / tp_size) * tp_size;
    }
    ipPort = ipPort + std::to_string(port);
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    std::cout << "ShmemInit rank_id " << rank_id << " tp_size " << tp_size << " ipPort.c_str() " << ipPort.c_str()
              << std::endl;
    ShmemInit(rank_id, tp_size, local_mem_size, ipPort.c_str());
    rdtsc_init();
}

struct megaLaunchData {
    Qwen3MoeInput input;
    OpHandle* opHandlerPtr;
    uint64_t opHandlerSize;
    void* cbDataPtr;
    uint64_t cbDataSize;
    std::shared_ptr<Qwen3_30B<bfloat16>> modelCache;

    megaLaunchData(OpHandle* opHandlerPtrIn, uint64_t opHandlerSizeIn, void* cbDataPtrIn, uint64_t cbDataSizeIn)
        : opHandlerPtr(opHandlerPtrIn),
          opHandlerSize(opHandlerSizeIn),
          cbDataPtr(cbDataPtrIn),
          cbDataSize(cbDataSizeIn)
    {
    }

    megaLaunchData()
    {
    }
};

static std::map<uint32_t, megaLaunchData> tilingCache;

void megaForward(const std::map<std::string, int>& modelArgs, int32_t aicpuDim, int32_t q_seq_lens, std::vector<uint64_t> layers_to_capture,
                 std::vector<uint64_t> aux_hidden_states, std::vector<uint64_t> aux_residuals,
                 uint64_t hidden_states_ptr, uint64_t input_ids_ptr, uint64_t position_ptr, uint64_t sin_cos_ptr,
                 std::map<std::string, int64_t> weights, std::vector<uint64_t> k_cache, std::vector<uint64_t> v_cache,
                 uint64_t block_tables, uint64_t slot_mapping, uint64_t kv_seq_len, int32_t num_blocks,
                 int32_t mask_type, int32_t tp_size, int rank_id, bool check_accuracy)
{
    int batch_size = modelArgs.at("batch_size");
    ModelArgs ops_args = {
        .batch_size = modelArgs.at("batch_size"),
        .max_position_embeddings = modelArgs.at("max_position_embeddings"),
        .topk = modelArgs.at("topk"),
        .hidden_size = modelArgs.at("hidden_size"),
        .num_expert = modelArgs.at("num_experts"),
        .expert_weight_dim = modelArgs.at("moe_intermediate_size"),  // modelArgs.at("moe_intermediate_size")
        .head_dim = modelArgs.at("head_dim"),
        .num_head = modelArgs.at("num_attention_heads") / tp_size,
        .kvHeads = modelArgs.at("num_key_value_heads") / tp_size,
        .intermediate_size = 1536,  // modelArgs.at("intermediate_size")
        .rotaryDim = modelArgs.at("head_dim"),
        .layerCount = modelArgs.at("num_hidden_layers"),
        .KVBlockSize = 128,
        .KVNumBlocks = num_blocks,
        .MaskType = mask_type,
        .rankId = rank_id,
        .ranks = tp_size,
        .OpPath = OpPath,
        .vocab_size = 151936,
        .seq_len = q_seq_lens};

    //    TRACE_BEGIN_HOST(forward)
    //    TRACE_BEGIN_HOST(beforeUpdate)

    if (weight.empty()) {
        std::cout << "format weight " << std::endl;
        for (map<string, int64_t>::iterator it = weights.begin(); it != weights.end(); ++it) {
            weight[it->first] = (bfloat16*)it->second;
        }
    }
    if (tilingCache.find(batch_size) == tilingCache.end()) {
        // TRACE_BEGIN_HOST(tiling)
        OpGraphTileConverter Converter;
        OpsInputAddr InputAttn, InputPrepareMLP, InputMoe;
        OpsInputAddr InputRmsNorm;

        // TODO:增加输入读入
        void* FAMask = nullptr;
        aclrtMalloc(&FAMask, 1024 * 1024 * sizeof(bfloat16), ACL_MEM_MALLOC_HUGE_FIRST);
        // create a 1024 * 1024 mask
        std::vector<bfloat16> hostMask(1024 * 1024, (bfloat16)(0.0));
        for (int mi = 0; mi < 1024; mi++) {
            for (int nj = mi + 1; nj < 1024; nj++) {
                hostMask[mi * 1024 + nj] = (bfloat16)(1.0);
            }
        }
        aclrtMemcpy(FAMask, 1024 * 1024 * sizeof(bfloat16), hostMask.data(), 1024 * 1024 * sizeof(bfloat16),
                    ACL_MEMCPY_HOST_TO_DEVICE);
        Qwen3MoeInput input = allocInput(ops_args);
        std::shared_ptr<Qwen3_30B<bfloat16>> qwen3_30B = std::make_shared<Qwen3_30B<bfloat16>>(
            (int64_t*)input.inputIds, (void*)input.positionId, layers_to_capture, (void*)sin_cos_ptr, &k_cache,
            &v_cache, (void*)input.slotMapping, FAMask, (void*)input.blockTables, (void*)input.KVSeqLen, weight,
            ops_args);
        qwen3_30B->GenerateOutput();
        qwen3_30B->Build(Converter, 0);
        Converter.process();
        OpHandle* opDataPtr = nullptr;
        uint32_t opSize = Converter.generateOpHandles(&opDataPtr);
        auto ctx = Converter.buildDepCbCtx();
        ctx.groupList = qwen3_30B->GetLayers(0)->GetOpOutputs()["computeTokensOp"]->GetOutput()[0];
        ctx.maxKvSeqlen = (void*)((uint64_t)(qwen3_30B->GetLayers(0)->GetOpOutputs()["faiOp"]->GetWorkspace()[5]) +
                                  offsetof(FATilingData, maxKvSeqlen));
        void* cbData = ctx.serialize();
        std::cout << "aclrtLaunchMega ctx size " << ctx.getSerializedSize() << std::endl;
        megaLaunchData megaData(opDataPtr, opSize, cbData, ctx.getSerializedSize());
        megaData.input = input;
        megaData.modelCache = qwen3_30B;
        tilingCache[batch_size] = megaData;
        // TRACE_END_HOST(tiling)
        // TRACE_PRINT(tiling);
    }
    megaLaunchData megaData = tilingCache[batch_size];
    //    TRACE_END_HOST(beforeUpdate)
    //    TRACE_BEGIN_HOST(Update)
    UpdateInput(
        ops_args, megaData.input,
        {(void*)input_ids_ptr, (void*)position_ptr, (void*)slot_mapping, (void*)block_tables, (void*)kv_seq_len});
//    TRACE_END_HOST(Update)
#ifdef ENABLE_PLATFORM_A3
    uint32_t aiCoreCount = 24;
#else
    uint32_t aiCoreCount = 20;
#endif
    //    TRACE_BEGIN_HOST(aclrtLaunchMega)
    CHECK_ACL(aclrtSynchronizeStream(stm));
    CHECK_ACL(aclrtLaunchMega(megaData.opHandlerPtr, megaData.opHandlerSize, aiCoreCount, aicpuDim, stm, libcb_path,
                              megaData.cbDataPtr, megaData.cbDataSize, 0));
    //    TRACE_END_HOST(aclrtLaunchMega)
    //    TRACE_BEGIN_HOST(aclrtSynchronizeStream)
    CHECK_ACL(aclrtSynchronizeStream(stm));
    UpdateOutput(ops_args, (void*)hidden_states_ptr, aux_hidden_states, aux_residuals,
                 megaData.modelCache->GetOutput()[0], megaData.modelCache->GetAuxHiddenStates(), megaData.modelCache->GetAuxResiduals());
    CHECK_ACL(aclrtSynchronizeStream(stm));
    if (check_accuracy) {
        if (ops_args.layerCount != 1) {
            std::cout << "MK accuracy check need set layerCount is 1" << std::endl;
            exit(1);
        }
        megaData.modelCache->Check();
    }
    return;
}

void megaFinalize()
{
    std::cout << "MK Finalize" << std::endl;
    ShmemUninit();
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
}

std::string megaDumpTensorPath(bool is_mk, int layer_id, int tp_size, int rank_id)
{
    std::string dataPath;
    GetCheckResultPath(dataPath, is_mk, tp_size, rank_id, layer_id);
    return dataPath;
}

void megaWriteTensor(const std::string& filePath, std::string OpName, std::string BinName, uint64_t data_ptr,
                     size_t size)
{
    void* buffer;
    buffer = (void*)data_ptr;
    bool write_success_x = WriteFile(filePath, OpName, BinName, buffer, size);
    if (!write_success_x) {
        std::cout << "Failed to write file " << filePath << std::endl;
    }
}

PYBIND11_MODULE(mega_pybind, m)
{
    m.doc() = "Python binding for mega_mq functions";

    m.def("init", &megaInit, "init for megakernel mq",
        py::arg("lib_cb_path"),
        py::arg("op_path"),
        py::arg("deviceID"),
        py::arg("tp_size"),
        py::arg("rank_id"));

    m.def("forward", &megaForward, "forward for megakernel mq",
        py::arg("modelArgs"),
        py::arg("aicpuDim"),
        py::arg("q_seq_lens"),
        py::arg("layers_to_capture"),
        py::arg("aux_hidden_states"),
        py::arg("aux_residuals"),
        py::arg("hidden_states_ptr"),
        py::arg("input_ids_ptr"),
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
        py::arg("rankId"),
        py::arg("check_accuracy"));

    m.def("finalize", &megaFinalize, "finalize shmem");

    m.def("dumpTensorPath", &megaDumpTensorPath, "dump tensor path set for megakernel or sglang",
        py::arg("is_mk"),
        py::arg("layer_id"),
        py::arg("tp_size"),
        py::arg("rank_id"));
    
    m.def("writeTensor", &megaWriteTensor, "dump tensor for megakernel or sglang",
        py::arg("filePath"),
        py::arg("OpName"),
        py::arg("BinName"),
        py::arg("data_ptr"),
        py::arg("size"));
}