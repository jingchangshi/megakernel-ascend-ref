#include "qwen3_model.h"
#include "common.h"
#include "helper_funcs.hpp"
#include "megakernel.h"
#include "logger.h"
#include "error_code.h"

// Operator registrations are auto-registered via MK_DEFINE_OP macros.
#include "skip_inactive_callback/skip_inactive_callback.h"

#include "gather_v2/register/register_gather_v2.h"
#include "rms_norm/register/register_rms_norm.h"
#include "add_rms_norm/register/register_add_rms_norm.h"
#include "matmul/register/register_matmul.h"
#include "rope/register/register_rope.h"
#include "reshape_and_cache_nd/register/register_reshape_and_cache_nd.h"
#include "flash_attention_infer/register/register_flash_attention_infer.h"
#include "flash_attention_infer/register/op_host/fai_tiling.h"
#include "flash_attention_infer/register/op_host/common_type.hpp"
#include "moe_gating_topk_softmax/register/register_moe_gating_topk_softmax.h"
#include "moe_gating_topk_softmax/register/op_host/moe_gating_top_k_softmax_tiling.h"
#include "moe_init_routing/register/register_moe_init_routing.h"
#include "moe_compute_expert_tokens/register/register_moe_compute_expert_tokens.h"
#include "grouped_matmul/register/register_grouped_matmul.h"
#include "swiglu_forward/register/register_swiglu_forward.h"
#include "moe_finalize_routing_v2/register/register_moe_finalize_routing_v2.h"
#include "all_reduce/register/register_all_reduce.h"
#include "all_gather/register/register_all_gather.h"

namespace mk::callbacks {
struct PrintCtx;
}

using bfloat16 = op::bfloat16;

namespace Mega {

using namespace mk;

// ============================================================================
// Constructor
// ============================================================================

Qwen3Model::Qwen3Model(const std::map<std::string, int32_t>& modelArgs, int32_t aicpuDim, int32_t qSeqLens,
                        int32_t deviceId, aclrtStream stream, const std::string& libcbPath,
                        const std::string& megaHome, int32_t tpSize, int32_t rankId,
                        int32_t numBlocks, int32_t maskType,
                        mk::GraphCache *planCache)
    : deviceId_(deviceId),
      stream_(stream),
      libcbPath_(libcbPath),
      megaHome_(megaHome),
      aicpuDim_(aicpuDim),
      qSeqLens_(qSeqLens),
      tpSize_(tpSize),
      rankId_(rankId),
      numBlocks_(numBlocks),
      maskType_(maskType)
{
    opsArgs_ = {.batch_size = modelArgs.at("batch_size"),
                .max_position_embeddings = modelArgs.at("max_position_embeddings"),
                .topk = modelArgs.at("topk"),
                .hidden_size = modelArgs.at("hidden_size"),
                .num_expert = modelArgs.at("num_experts"),
                .expert_weight_dim = modelArgs.at("moe_intermediate_size"),
                .head_dim = modelArgs.at("head_dim"),
                .num_head = modelArgs.at("num_attention_heads") / tpSize,
                .kvHeads = modelArgs.at("num_key_value_heads") / tpSize,
                .intermediate_size = modelArgs.count("intermediate_size") ? modelArgs.at("intermediate_size") : 1536,
                .rotaryDim = modelArgs.at("head_dim"),
                .layerCount = modelArgs.at("num_hidden_layers"),
                .KVBlockSize = 128,
                .KVNumBlocks = numBlocks,
                .MaskType = maskType,
                .rankId = rankId,
                .ranks = tpSize,
                .vocab_size = modelArgs.count("vocab_size") ? modelArgs.at("vocab_size") : 151936,
                .seq_len = qSeqLens};
    maxContextLen_ = opsArgs_.max_position_embeddings;
    vocabSize_ = opsArgs_.vocab_size;
    hiddenSize_ = opsArgs_.hidden_size;
    // numTokens_ = batch_size * seq_len — determines the size of intermediate buffers
    // (allReduce, zeros, etc.) and must accommodate the largest batch that will ever
    // run through this model instance.
    numTokens_ = static_cast<int64_t>(opsArgs_.batch_size) * opsArgs_.seq_len;
    numHeads_ = opsArgs_.num_head;
    numKvHeads_ = opsArgs_.kvHeads;
    headDim_ = opsArgs_.head_dim;
    qSize_ = numHeads_ * headDim_;
    kvSize_ = numKvHeads_ * headDim_;
    qkvSize_ = qSize_ + 2 * kvSize_;
    intermediateSize_ = opsArgs_.intermediate_size;
    numExperts_ = opsArgs_.num_expert;
    topK_ = opsArgs_.topk;
    numHiddenLayers_ = opsArgs_.layerCount;
    numLayersBuilt_ = numHiddenLayers_;

    kCacheOutTensors_.resize(numHiddenLayers_);
    vCacheOutTensors_.resize(numHiddenLayers_);

    std::cout<<"opsArgs_.rankId:"<<opsArgs_.rankId<<std::endl;
}

// ============================================================================
// Graph building: Embedding → returns output GraphTensor
// ============================================================================

GraphTensor Qwen3Model::buildEmbedding()
{
    GraphTensor inputIds = gb_->tensor("input_ids", {numTokens_}, DType::I32)
        .pool(MemoryPool::External).addr((void*)extAddrs_.inputIdsPtr);

    GraphTensor embedWeight = gb_->tensor("embed_tokens.weight", {vocabSize_, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External).addr((void*)weightCache_["model.embed_tokens.weight"]);

    // gather_v2(embedWeight, inputIds) → [numTokens, hiddenSize]
    // Schema: inputs("x", "index") → x=embedWeight, index=inputIds
    GraphTensor embedOutput = ops::gather_v2(embedWeight, inputIds);
    return embedOutput;
}

// ============================================================================
// Graph building: Self-attention → returns attention output GraphTensor
// ============================================================================

GraphTensor Qwen3Model::buildSelfAttention(int32_t layerId, const GraphTensor& inputTensor)
{
    auto prefix = "layers." + std::to_string(layerId);
    auto prefixAttn = "layers." + std::to_string(layerId) + ".self_attn";
    auto layerWeightPrefix = "model.layers." + std::to_string(layerId);
    auto attnWeightPrefix = layerWeightPrefix + ".self_attn";

    // --- input_layernorm ---
    GraphTensor layernormWeight = gb_->tensor(
        prefix + ".input_layernorm.weight", {hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".input_layernorm.weight"]);

    GraphTensor normOutput;
    if (layerId == 0) {
        // rms_norm: inputs("x", "gamma")
        normOutput = ops::rms_norm(inputTensor, layernormWeight);
        // Layer 0 has no prior residual — save inputTensor as the residual
        // so post-attention add_rms_norm can use layerResidual_ uniformly.
        layerResidual_ = inputTensor;
    } else {
        // add_rms_norm: inputs("x1", "x2", "gamma") → StaticOpResult<3> (y, x, rstd)
        auto addRmsResult = ops::add_rms_norm(inputTensor, layerResidual_, layernormWeight);
        attnOps_.addRmsNormId = addRmsResult.opId;
        normOutput = addRmsResult.outputs[0];  // y
        layerResidual_ = addRmsResult.outputs[1];  // x (residual)
    }

    // --- QKV projection ---
    GraphTensor qkvWeight = gb_->tensor(prefixAttn + ".qkv_proj.weight", {hiddenSize_, qkvSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".qkv_proj.weight"]);

    // matmul_qkv: inputs("A", "B")
    GraphTensor qkvOutput = ops::matmul_qkv(normOutput, qkvWeight);

    // --- Q norm (per-head rms_norm) ---
    GraphTensor qNormWeight = gb_->tensor(
        prefixAttn + ".q_norm.weight", {qSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".q_norm.weight"]);

    OpAttributes qNormAttrs;
    qNormAttrs.items["head_dim"] = static_cast<int64_t>(headDim_);
    qNormAttrs.items["num_heads"] = static_cast<int64_t>(numHeads_);

    // rms_norm with attrs: inputs("x", "gamma")
    GraphTensor qNormOutput = ops::rms_norm(qNormAttrs, qkvOutput, qNormWeight);

    // --- K norm (per-head rms_norm on KV portion) ---
    GraphTensor kNormWeight = gb_->tensor(
        prefixAttn + ".k_norm.weight", {kvSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".k_norm.weight"]);

    OpAttributes kNormAttrs;
    kNormAttrs.items["offset"] = static_cast<int64_t>(qSize_);
    kNormAttrs.items["head_dim"] = static_cast<int64_t>(headDim_);
    kNormAttrs.items["num_heads"] = static_cast<int64_t>(numKvHeads_);

    GraphTensor kNormOutput = ops::rms_norm(kNormAttrs, qkvOutput, kNormWeight);

    // --- RoPE (rotary position embedding) ---
    GraphTensor position = gb_->tensor(
        prefixAttn + ".position", {numTokens_}, DType::I64)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.positionPtr);

    GraphTensor cosSin = gb_->tensor(prefixAttn + ".cos_sin_cache",
        {opsArgs_.max_position_embeddings, headDim_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.sinCosPtr);

    // rope_flat: inputs("position", "query", "key", "cosSinCache") → StaticOpResult<2> (queryOut, keyOut)
    OpAttributes ropeAttrs;
    ropeAttrs.items["num_q_heads"] = static_cast<int64_t>(numHeads_);
    ropeAttrs.items["num_kv_heads"] = static_cast<int64_t>(numKvHeads_);
    auto ropeResult = ops::rope(ropeAttrs, position, qNormOutput, kNormOutput, cosSin);
    GraphTensor qRopeOutput = ropeResult.outputs[0];  // queryOut
    GraphTensor kRopeOutput = ropeResult.outputs[1];  // keyOut

    // --- Reshape and Cache: write K/V to KV cache ---
    // KV cache layout: [numBlocks*blockSize*headDim, kvHeads] — matches POC op_reshape_cache.cpp
    // This is the interleaved-per-head layout that the reshape_and_cache_nd kernel expects.
    // Each row = one KV slot containing kvHeads values (one per head, each of headDim elements
    // is stored contiguously per head across rows).
    int32_t numSlots = numBlocks_ * opsArgs_.KVBlockSize;

    GraphTensor kCache = gb_->tensor(
        prefixAttn + ".k_cache", {numSlots * static_cast<int32_t>(headDim_), static_cast<int32_t>(numKvHeads_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.kCache[layerId]);

    GraphTensor vCache = gb_->tensor(
        prefixAttn + ".v_cache", {numSlots * static_cast<int32_t>(headDim_), static_cast<int32_t>(numKvHeads_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.vCache[layerId]);

    GraphTensor slotMapping = gb_->tensor(
        prefixAttn + ".slot_mapping", {numTokens_}, DType::I32)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.slotMapping);

    OpAttributes reshapeAttrs;
    reshapeAttrs.items["kv_heads"] = static_cast<int64_t>(numKvHeads_);
    reshapeAttrs.items["head_dim"] = static_cast<int64_t>(headDim_);
    // offsetK: K starts at offset 0 in the QKV tensor (after Q norm, K is at the beginning of rope output)
    reshapeAttrs.items["offsetK"] = static_cast<int64_t>(0);
    // offsetV: V starts after Q+K in the QKV tensor: offsetV = qSize_ + kvSize_
    // Match POC: offsetV = (numHeads + kvHeads) * headDim = qSize_ + kvSize_
    reshapeAttrs.items["offsetV"] = static_cast<int64_t>(qSize_ + kvSize_);
    // strideK/strideV: row stride for K and V inputs.
    // Match POC op_reshape_cache.cpp:
    //   keyIn = kRopeOutput [numTokens, kvSize] → strideK = kvSize_ = headDim*kvHeads
    //   valueIn = qkvOutput [numTokens, qkvSize] → strideV = qkvSize_ = (numHeads+kvHeads*2)*headDim
    reshapeAttrs.items["strideK"] = static_cast<int64_t>(kvSize_);
    reshapeAttrs.items["strideV"] = static_cast<int64_t>(qkvSize_);

    // reshape_and_cache_nd: inputs("keyIn", "valueIn", "keyCacheIn", "valueCacheIn", "slotMapping")
    // keyIn = kRopeOutput, valueIn = qkvOutput (the full qkv tensor, offsetV extracts V portion)
    GraphTensor kCacheOut = gb_->tensor(
        prefixAttn + ".k_cache_out", {numSlots, static_cast<int32_t>(headDim_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.kCache[layerId]);

    GraphTensor vCacheOut = gb_->tensor(
        prefixAttn + ".v_cache_out", {numSlots, static_cast<int32_t>(headDim_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.vCache[layerId]);
    // gb_->addOp("reshape_and_cache_nd", "reshape_and_cache_nd", {kRopeOutput.id(), qkvOutput.id(), kCache.id(), vCache.id(), slotMapping.id()},
    //     {kCacheOut.id(), vCacheOut.id()}, reshapeAttrs);
    ops::reshape_and_cache_nd(reshapeAttrs,{kCacheOut, vCacheOut},
        kRopeOutput, qkvOutput, kCache, vCache, slotMapping);

    // Store output GraphTensors for updateTensorAddress in allocateBuffers
    kCacheOutTensors_[layerId] = kCacheOut;  // keyCacheOut
    vCacheOutTensors_[layerId] = vCacheOut;  // valueCacheOut

    // --- Flash Attention ---
    // K/V cache: read from reshape_and_cache_nd outputs.
    // These are Recyclable by default (addOpWithShapeInfer overrides poolHint),
    // but their addresses are patched to point to the real KV cache in allocateBuffers().
    // Using the reshape outputs creates a proper graph dependency: reshape must complete
    // before FAI reads the cache.
    GraphTensor faiK = kCacheOut;  // keyCacheOut (patched to kCache addr)
    GraphTensor faiV = vCacheOut;  // valueCacheOut (patched to vCache addr)

    GraphTensor faiMask = gb_->tensor(
        prefixAttn + ".fai_mask",
        {1024, 1024}, DType::BF16)  // placeholder shape, actual size managed by Python
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.mask);

    GraphTensor faiBlockTables = gb_->tensor(
        prefixAttn + ".fai_block_tables",
        {numBlocks_}, DType::I32)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.blockTables);

    GraphTensor faiQSeq = gb_->tensor(
        prefixAttn + ".fai_q_seq",
        {opsArgs_.batch_size}, DType::I32)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.qSeqLen);

    GraphTensor faiKvSeq = gb_->tensor(
        prefixAttn + ".fai_kv_seq",
        {opsArgs_.batch_size}, DType::I32)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.kvSeqLen);

    int32_t mm1OutSize = static_cast<int32_t>(aicCoreNum_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3);
    int32_t smOnlineOutSize = static_cast<int32_t>(aicCoreNum_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3);
    int32_t mm2OutSize = static_cast<int32_t>(aicCoreNum_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3);
    int32_t UpdateSize = static_cast<int32_t>(aicCoreNum_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3);

    GraphTensor faiWorkspace_s = gb_->tensor(
        prefixAttn + ".faiWorkspace_s", {mm1OutSize}, DType::I32)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_p = gb_->tensor(
        prefixAttn + ".faiWorkspace_p", {smOnlineOutSize}, DType::BF16)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_o = gb_->tensor(
        prefixAttn + ".faiWorkspace_o", {mm2OutSize}, DType::I32)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_oUpdate = gb_->tensor(
        prefixAttn + ".faiWorkspace_oUpdate", {UpdateSize}, DType::I32)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_tilingDevice = gb_->tensor(
        prefixAttn + ".faiWorkspace_tilingDevice", {sizeof(FATilingData)}, DType::I32)
        .pool(MemoryPool::Recyclable);

    OpAttributes faiAttrs;
    faiAttrs.items["numHeads"] = static_cast<int64_t>(numHeads_);
    faiAttrs.items["numKvHeads"] = static_cast<int64_t>(numKvHeads_);
    faiAttrs.items["headDim"] = static_cast<int64_t>(headDim_);
    faiAttrs.items["numBlocks"] = static_cast<int64_t>(numBlocks_);
    faiAttrs.items["blockSize"] = static_cast<int64_t>(128);
    faiAttrs.items["batch"] = static_cast<int64_t>(opsArgs_.batch_size);
    faiAttrs.items["maskType"] = static_cast<int64_t>(maskType_);
    faiAttrs.items["numHeadsInTile"] = static_cast<int64_t>(8);
    faiAttrs.items["maxKvSeqLen"] = static_cast<int64_t>(opsArgs_.seq_len);

    // tiled_fai: inputs("q", "k", "v", "mask", "blockTables", "qSeq", "kvSeq",
    //                    "faiWorkspace_s", "faiWorkspace_p", "faiWorkspace_o",
    //                    "faiWorkspace_oUpdate", "faiWorkspace_tilingDevice")
    faiOutput_ = ops::tiled_fai(faiAttrs,
        qRopeOutput, faiK, faiV, faiMask, faiBlockTables, faiQSeq, faiKvSeq,
        faiWorkspace_s, faiWorkspace_p, faiWorkspace_o, faiWorkspace_oUpdate, faiWorkspace_tilingDevice);

    attnOps_.faiId = faiOutput_.producerOpId();

    // --- O projection ---
    GraphTensor oProjWeight = gb_->tensor(prefixAttn + ".o_proj.weight",
        {qSize_, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".o_proj.weight"]);

    // Use matmul_qkv kernel (L1Shape 32x128x512) because M=num_tokens is small.
    GraphTensor oProjOutput = ops::matmul_qkv(faiOutput_, oProjWeight);

    GraphTensor attnOutput;
    if (opsArgs_.ranks > 1) {
        // GraphTensor attn_allreduce_ranks = gb_->tensor("attn_allreduce_ranks",
        //     {1}, DType::BF16).pool(MemoryPool::Recyclable);
        oProjOutput.pool(MemoryPool::ShmemRecyclable);
        mk::OpAttributes allReduceAttrs;
        allReduceAttrs.items["rank"] = static_cast<int64_t>(opsArgs_.rankId);
        allReduceAttrs.items["rank_size"] = static_cast<int64_t>(opsArgs_.ranks);
        allReduceAttrs.items["use_shmem"] = static_cast<int64_t>(1);
        attnOutput = ops::all_reduce(allReduceAttrs, oProjOutput).pool(MemoryPool::External).addr(g_allReduceBuffer);
        //attnOutput.addr(g_allReduceBuffer);
        std::cout<<"g_allReduceBuffer:"<<g_allReduceBuffer<<std::endl;
        //attnOutput = allReduceOutput;
        // attnOutput = gb_->tensor("attn_output",{numTokens_, opsArgs_.hidden_size}, DType::BF16).pool(MemoryPool::External);
        // attnOutput.addr(g_allReduceBuffer);
    } else {
        attnOutput = oProjOutput;
    }

    return attnOutput;
}

// ============================================================================
// Graph building: Decoder layer
// Qwen3MoeDecoderLayer = self_attn + post_attention_layernorm + mlp(SparseMoeBlock)
// ============================================================================

GraphTensor Qwen3Model::buildDecoderLayer(int32_t layerId, const GraphTensor& hiddenInput)
{
    // 1. Self-attention: input_layernorm → qkv → q_norm → k_norm → rope → reshape_cache → FAI → o_proj
    GraphTensor attnOutput = buildSelfAttention(layerId, hiddenInput);

    // 2. Post-attention AddRmsNorm
    auto prefix = "layers." + std::to_string(layerId);
    auto layerWeightPrefix = "model.layers." + std::to_string(layerId);

    GraphTensor postAttnNormWeight = gb_->tensor(
        prefix + ".post_attention_layernorm.weight", {hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".post_attention_layernorm.weight"]);

    // add_rms_norm: inputs("x1", "x2", "gamma") → StaticOpResult<3>
    // Fix: use layerResidual_ (accumulated hidden state from self_attn's add_rms_norm)
    // instead of hiddenInput (raw MoE output from previous layer).
    // For layer 0, layerResidual_ was set to inputTensor in buildSelfAttention, so this is equivalent.
    // For layers 1+, layerResidual_ holds the full accumulated residual (all prior skip connections).
    auto addRmsNormResult = ops::add_rms_norm(attnOutput, layerResidual_, postAttnNormWeight);
    attnOps_.addRmsNormId = addRmsNormResult.opId;
    GraphTensor mlpInput = addRmsNormResult.outputs[0];  // y
    layerResidual_ = addRmsNormResult.outputs[1];  // x (residual)

    // 3. MLP (SparseMoeBlock)
    GraphTensor mlpOutput = buildMoeMLP(layerId, mlpInput, layerResidual_);

    return mlpOutput;
}

// ============================================================================
// Graph building: MoE MLP
// Qwen3MoeSparseMoeBlock.forward_normal() = gate → topk → experts
// ============================================================================

GraphTensor Qwen3Model::buildMoeMLP(int32_t layerId, const GraphTensor& mlpInput, const GraphTensor& residual)
{
    auto prefix = "layers." + std::to_string(layerId);
    auto layerWeightPrefix = "model.layers." + std::to_string(layerId);

    // --- Gate projection: matmul(mlp_input, gate.weight) ---
    // gate.weight: [hidden_size, num_experts]
    GraphTensor gateWeight = gb_->tensor(prefix + ".gate.weight",
        {hiddenSize_, numExperts_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".mlp.gate.weight"]);

    // matmul_gate: inputs("A", "B")
    gateOutput_ = ops::matmul_gate(mlpInput, gateWeight);
    moeOps_.gateId = gateOutput_.producerOpId();

    // --- MoE Gating TopK Softmax → Init Routing → ... → Finalize Routing ---
    GraphTensor moeOutput = buildMoeSparseMoeBlock(layerId, gateOutput_, mlpInput, residual);
    return moeOutput;
}

// ============================================================================
// Graph building: Sparse MoE Block
// topk → init_routing → compute_expert_tokens → gmm_up_gate → swiglu → gmm_down → finalize_routing
// ============================================================================

GraphTensor Qwen3Model::buildMoeSparseMoeBlock(int32_t layerId, const GraphTensor& gateOutput,
                                                const GraphTensor& mlpInput, const GraphTensor& residual)
{
    auto prefix = "layers." + std::to_string(layerId);
    auto layerWeightPrefix = "model.layers." + std::to_string(layerId);

    // --- MoE Gating TopK Softmax ---
    // inputs("gating") → StaticOpResult<3> (out, indicesOut, sourceRowsOut)
    OpAttributes topkAttrs;
    topkAttrs.items["k"] = static_cast<int64_t>(topK_);

    auto topkResult = ops::moe_gating_topk_softmax(topkAttrs, gateOutput);
    moeOps_.topkId = topkResult.opId;
    topkOutput_ = topkResult.outputs[0];       // topk weights [num_tokens*topK] bf16
    GraphTensor topkIndices = topkResult.outputs[1];    // expert indices
    GraphTensor topkSourceRows = topkResult.outputs[2]; // source row indices

    // --- MoE Init Routing ---
    int64_t totalLength = numTokens_ * topK_;
    int64_t sortWorkspace = totalLength * sizeof(float) * 4 * 3;
    int64_t coreSyncWorkspace = aicCoreNum_ * 32 * 2;
    int64_t scatterWorkspace = totalLength * sizeof(int32_t);
    int64_t initRoutingWorkspaceSize = sortWorkspace + coreSyncWorkspace + scatterWorkspace + 16 * 1024 * 1024;

    GraphTensor initRoutingWorkspace = gb_->tensor(prefix + ".init_routing_workspace",
        {initRoutingWorkspaceSize}, DType::I32)
        .pool(MemoryPool::Recyclable);

    // moe_init_routing: inputs("x", "rowIdx", "expertIdx", "workspace")
    // Fix #4: x=mlpInput (the normed input to MoE), NOT residual (the sum from add_rms_norm)
    auto initRoutingResult = ops::moe_init_routing(mlpInput, topkSourceRows, topkIndices, initRoutingWorkspace);
    moeOps_.initRoutingId = initRoutingResult.opId;
    GraphTensor initRoutingOutput = initRoutingResult.outputs[0];      // expandedX
    GraphTensor initRoutingRowIdx = initRoutingResult.outputs[1];      // expandedRowIdx
    GraphTensor initRoutingExpertIdx = initRoutingResult.outputs[2];   // expandedExpertIdx

    // --- MoE Compute Expert Tokens ---
    GraphTensor numExpert = gb_->tensor(prefix + ".computeExpert_tokens_numExpert",
        {numExperts_}, DType::BF16)
        .pool(MemoryPool::Recyclable);

    if (groupList_g_ == nullptr) {
        aclrtMalloc(reinterpret_cast<void **>(&groupList_g_), numExperts_ * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    }

    GraphTensor groupList = gb_->tensor(prefix + ".computeExpert_tokens_output_group_list",
        {numExperts_}, DType::I32)
        .pool(MemoryPool::External).addr(groupList_g_);

    GraphTensor computeExpertWS = gb_->tensor(prefix + ".computeExpert_tokens_output_ws",
        {1024}, DType::I32)
        .pool(MemoryPool::Recyclable);

    // moe_compute_expert_tokens: inputs("sortedExperts", "numExpert", "workspace")
    GraphTensor computeExpertTokensOutput = ops::moe_compute_expert_tokens(
        initRoutingExpertIdx, numExpert, computeExpertWS);
    moeOps_.computeExpertTokensId = computeExpertTokensOutput.producerOpId();

    // --- Grouped Matmul Up+Gate (w13) ---
    int64_t expertWeightDim = opsArgs_.expert_weight_dim;
    int64_t w13N = expertWeightDim * 2;
    int64_t w13K = hiddenSize_;

    GraphTensor w13Weight = gb_->tensor(prefix + ".w13_weight",
        {numExperts_, w13N, w13K}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".mlp.experts.w13_weight"]);

    // tiled_grouped_matmul_up_gate: inputs("X", "W", "groupList")
    GraphTensor gmmUpGateOutput = ops::tiled_grouped_matmul_up_gate(
        initRoutingOutput, w13Weight, computeExpertTokensOutput);
    moeOps_.gmmUpGateId = gmmUpGateOutput.producerOpId();

    // --- SwiGLU ---
    // swiglu_forward: inputs("input", "groupList")
    GraphTensor swigluOutput = ops::swiglu_forward(gmmUpGateOutput, computeExpertTokensOutput);
    moeOps_.swigluId = swigluOutput.producerOpId();

    // --- Grouped Matmul Down (w2) ---
    GraphTensor w2Weight = gb_->tensor(prefix + ".w2_weight",
        {numExperts_, hiddenSize_, expertWeightDim}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".mlp.experts.w2_weight"]);

    // tiled_grouped_matmul_down: inputs("X", "W", "groupList")
    GraphTensor gmmDownOutput = ops::tiled_grouped_matmul_down(
        swigluOutput, w2Weight, computeExpertTokensOutput);
    moeOps_.gmmDownId = gmmDownOutput.producerOpId();

    // --- MoE Finalize Routing V2 ---
    // Fix #4: Use a zero buffer as skip1 instead of residual.
    // The residual connection is handled by add_rms_norm between layers,
    // NOT inside finalize_routing. Passing residual as skip1 would cause
    // double-counting: once in finalize_routing, once in the next layer's add_rms_norm.
    GraphTensor finalizeSkip1 = gb_->tensor(prefix + ".finalize_skip1",
        {numTokens_, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr(g_zerosBuffer);

    GraphTensor finalizeSkip2 = gb_->tensor(prefix + ".finalize_skip2",
        {0, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::Persistent);

    GraphTensor finalizeBias = gb_->tensor(prefix + ".finalize_bias",
        {0, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::Persistent);

    int64_t finalizeWorkspaceSize = 4 * 1024 * 1024;
    GraphTensor finalizeUserWS = gb_->tensor(prefix + ".finalize_userWS",
        {finalizeWorkspaceSize}, DType::I32)
        .pool(MemoryPool::Recyclable);

    OpAttributes finalizeAttrs;
    finalizeAttrs.items["skip1_is_null"] = static_cast<int64_t>(0);  // skip1 is a zero buffer, not null
    finalizeAttrs.items["skip2_is_null"] = static_cast<int64_t>(1);
    finalizeAttrs.items["bias_is_null"] = static_cast<int64_t>(1);

    // moe_finalize_routing_v2: inputs("expanded_x", "expanded_row_idx", "skip1", "skip2", "bias", "scales", "expert_idx", "userWS")
    GraphTensor finalizeOutput = ops::moe_finalize_routing_v2(finalizeAttrs,
        gmmDownOutput, initRoutingRowIdx, finalizeSkip1, finalizeSkip2,
        finalizeBias, topkOutput_, topkIndices, finalizeUserWS);
    moeOps_.finalizeRoutingId = finalizeOutput.producerOpId();

    GraphTensor moeOutput;
    if (opsArgs_.ranks > 1) {
        // GraphTensor moe_allreduce_ranks = gb_->tensor("moe_allreduce_ranks",
        //     {1}, DType::BF16).pool(MemoryPool::Recyclable);
        finalizeOutput.pool(MemoryPool::ShmemRecyclable);
        mk::OpAttributes moeAllReduceAttrs;
        moeAllReduceAttrs.items["rank"] = static_cast<int64_t>(opsArgs_.rankId);
        moeAllReduceAttrs.items["rank_size"] = static_cast<int64_t>(opsArgs_.ranks);
        moeAllReduceAttrs.items["use_shmem"] = static_cast<int64_t>(1);

        moeOutput = ops::all_reduce(moeAllReduceAttrs, finalizeOutput).pool(MemoryPool::External).addr(g_moeAllReduceBuffer);
    } else {
        moeOutput = finalizeOutput;
    }

    return moeOutput;
}


GraphTensor Qwen3Model::buildLMHead(const GraphTensor& mlpOutput, const GraphTensor& residual)
{
    // --- Final norm ---
    GraphTensor layernormWeight = gb_->tensor("norm.weight",
        {hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_["model.norm.weight"]);

    // add_rms_norm: inputs("x1", "x2", "gamma") → StaticOpResult<3>
    auto normResult = ops::add_rms_norm(mlpOutput, residual, layernormWeight);
    GraphTensor normOutput = normResult.outputs[0];

    // --- LM Head ---
    GraphTensor lmHeadWeight = gb_->tensor("lm_head.weight", {hiddenSize_, vocabSize_ / opsArgs_.ranks}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_["lm_head.weight"]);

    // matmul_qkv: inputs("A", "B") — using matmul_qkv kernel for small M
    GraphTensor lmHeadMatmulOutput = ops::matmul_lmhead(normOutput, lmHeadWeight);

    // --- AllGather ---
    GraphTensor lmHeadOutput;
    if (opsArgs_.ranks > 1) {
        GraphTensor lmHead_allgather_ranks = gb_->tensor("lmHead_allgather_ranks",
            {opsArgs_.ranks}, DType::BF16).pool(MemoryPool::Recyclable);
        lmHeadMatmulOutput.pool(MemoryPool::ShmemRecyclable);
        //gb_->setTensorStorageKind(lmHeadMatmulOutputTensorId, TensorStorageKind::Shmem);
        mk::OpAttributes allGatherAttrs;
        allGatherAttrs.items["rank"] = static_cast<int64_t>(opsArgs_.rankId);
        allGatherAttrs.items["rank_size"] = static_cast<int64_t>(opsArgs_.ranks);
        allGatherAttrs.items["use_shmem"] = static_cast<int64_t>(1);
        lmHeadOutput = ops::all_gather(allGatherAttrs, lmHeadMatmulOutput, lmHead_allgather_ranks);
    } else {
        lmHeadOutput = lmHeadMatmulOutput;
    }

    return lmHeadOutput;
}

// ============================================================================
// Graph building: Full model
// ============================================================================

mk::MErrorCode Qwen3Model::buildGraph()
{
    gb_ = std::make_shared<mk::GraphBuilder>();
    std::cout<<"AllocSize:"<<numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t)<<std::endl;
    std::cout<<"buildGraph alloc g_allReduceBuffer begin"<<std::endl;
    if (this->g_allReduceBuffer == nullptr) {
        void *tmpPtr;
        aclrtMalloc(&tmpPtr, numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        std::cout<<"buildGraph alloc attn allReduceBuffer ok:"<<tmpPtr<<std::endl;
        this->g_allReduceBuffer = tmpPtr;
    }
    if (opsArgs_.ranks > 1 && this->g_moeAllReduceBuffer == nullptr) {
        void *tmpPtr;
        aclrtMalloc(&tmpPtr, numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        std::cout<<"buildGraph alloc moe allReduceBuffer ok:"<<tmpPtr<<std::endl;
        this->g_moeAllReduceBuffer = tmpPtr;
    }
    // Allocate a zero-filled device buffer for finalize_routing skip1 (no residual add inside MoE)
    if (this->g_zerosBuffer == nullptr) {
        void *tmpPtr;
        size_t zerosBytes = numTokens_ * hiddenSize_ * sizeof(uint16_t);
        aclrtMalloc(&tmpPtr, zerosBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        // Zero-fill the buffer so finalize_routing skip1 adds nothing
        aclrtMemset(tmpPtr, zerosBytes, 0, zerosBytes);
        std::cout<<"buildGraph alloc zerosBuffer ok:"<<tmpPtr<<std::endl;
        this->g_zerosBuffer = tmpPtr;
    }
    std::cout<<"buildGraph alloc g_allReduceBuffer ok:"<<g_allReduceBuffer<<std::endl;

    // 1. Embedding
    GraphTensor hiddenStates = buildEmbedding();

    // 2. Decoder layers
    for (int32_t i = 0; i < numHiddenLayers_; i++) {
        hiddenStates = buildDecoderLayer(i, hiddenStates);
    }

    // 3. LM Head
    outputTensor_ = buildLMHead(hiddenStates, layerResidual_);

    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Compile plan
// ============================================================================

mk::MErrorCode Qwen3Model::compilePlan()
{
    try {
        mk::OpGraph graph = gb_->buildOpGraph();

        mk::LaunchPlanner compiler;
        mk::CompileOptions compileOpts;
        compileOpts.mega_kernel_home = megaHome_;
        plan_ = std::make_shared<mk::LaunchPlan<mk::callbacks::SkipInactiveCtx>>(compiler.buildLaunchPlan<mk::callbacks::SkipInactiveCtx>(graph, compileOpts));
        plan_->ctx.groupList = groupList_g_;
        plan_->ctx.numExperts = numExperts_;
        plan_->syncSerializedCbCtx();  // persist groupList device addr + numExperts into serialized blob

    } catch (const std::exception& e) {
        mk_err("compilePlan EXCEPTION: %s", e.what());
        return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
    }
    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Allocate buffers and bind weights
// ============================================================================

void Qwen3Model::DumpOpHandles(int rankId) {
    plan_->DumpOpHandles(rankId);
}

// ============================================================================
// Allocate buffers and bind weights
// ============================================================================

mk::MErrorCode Qwen3Model::allocateBuffers()
{
    std::cout<<"[allocateBuffers]enter!!"<<std::endl;
    try {
        bufferMgr_ = std::make_shared<mk::BufferManager<mk::callbacks::SkipInactiveCtx>>(*plan_);
        std::cout<<"tpSize_:"<<tpSize_<<std::endl;
        std::cout<<"shmemPtr_g:"<<shmemPtr_g<<std::endl;
        if ((tpSize_ > 1) && (shmemPtr_g != nullptr)) {
            bufferMgr_->setShmemMemory(shmemPtr_g, g_local_mem_block * (BLOCK_MB_SIZE));
        }
        bufferMgr_->allocate();
        // External tensor addresses are auto-filled from LaunchPlan.externalAddrs by allocate()
    } catch (const std::exception& e) {
        mk_err("allocateBuffers exception: %s", e.what());
        return mk::MErrorCode::ERR_INVALID_PARAM;
    }

    // Patch KV cache output tensor addresses: reshape_and_cache writes in-place,
    // so keyCacheOut/valueCacheOut must point to the same buffers as keyCache/valueCache inputs.
    // for (int32_t i = 0; i < numLayersBuilt_; i++) {
    //     if (kCacheOutTensors_[i].valid() && i < static_cast<int32_t>(extAddrs_.kCache.size())) {
    //         bufferMgr_->updateTensorAddress(kCacheOutTensors_[i].name(), (void*)extAddrs_.kCache[i]);
    //     }
    //     if (vCacheOutTensors_[i].valid() && i < static_cast<int32_t>(extAddrs_.vCache.size())) {
    //         bufferMgr_->updateTensorAddress(vCacheOutTensors_[i].name(), (void*)extAddrs_.vCache[i]);
    //     }
    // }

    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Build: Full initialization pipeline
// ============================================================================

mk::MErrorCode Qwen3Model::build(const std::map<std::string, int64_t>& weights, const ExternalAddrs& extAddrs)
{
    std::cout<<"Qwen3Model::build enter"<<std::endl;
    for (const auto& it : weights) {
        weightCache_[it.first] = (bfloat16*)it.second;
    }
    extAddrs_ = extAddrs;

    try {
        std::cout<<"Qwen3Model::try ok"<<std::endl;
        auto bgErr = buildGraph();
        std::cout<<"Qwen3Model::buildGraph ok"<<std::endl;
        MK_ERR_RETURN(bgErr == mk::MErrorCode::SUCCESS, bgErr, "buildGraph");
        auto cpErr = compilePlan();
        std::cout<<"Qwen3Model::compilePlan ok"<<std::endl;
        MK_ERR_RETURN(cpErr == mk::MErrorCode::SUCCESS, cpErr, "compilePlan");
        auto abErr = allocateBuffers();
        std::cout<<"Qwen3Model::allocateBuffers ok"<<std::endl;
        MK_ERR_RETURN(abErr == mk::MErrorCode::SUCCESS, abErr, "allocateBuffers");
    } catch (const std::exception& e) {
        mk_err("build exception: %s", e.what());
        return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
    }

    try {
        bufferMgr_->bindOpHandles();
    } catch (const std::exception& e) {
        mk_err("bindOpHandles failed: %s", e.what());
        return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
    }
    std::cout<<"Qwen3Model::build ok"<<std::endl;
    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Forward: Per-inference execution
// ============================================================================

mk::MErrorCode Qwen3Model::forward(const ForwardArgs& args)
{
    // Bind op handles (addresses are stable from build time)
    try {
        bufferMgr_->bindOpHandles();
    } catch (const std::exception& e) {
        mk_err("bindOpHandles failed: %s", e.what());
        return mk::MErrorCode::ERR_INVALID_PARAM;
    }

    aclrtStream launchStream = stream_;

#ifdef ENABLE_PLATFORM_A3
    uint32_t aiCoreCount = 24;
#else
    uint32_t aiCoreCount = 20;
#endif
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan_->opHandles.data(), plan_->opHandles.size(), aiCoreCount, aicpuDim_, launchStream,
                              libcbPath_, plan_->serializedCbCtx.data(), plan_->serializedCbCtx.size(), 0));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));

    // D2D copy final output to Python's hidden_states buffer.
    int outputId = outputTensor_.id();
    MK_ERR_RETURN(outputId >= 0, mk::MErrorCode::ERR_MEM_INVALID_PTR, "outputTensor_ not valid");
    MK_ERR_RETURN(args.hiddenStatesPtr != 0, mk::MErrorCode::ERR_MEM_INVALID_PTR, "hiddenStatesPtr is null");
    {
        void* outputDevicePtr = nullptr;
        try {
            outputDevicePtr = bufferMgr_->devicePtr(outputId);
        } catch (const std::exception& e) {
            mk_err("devicePtr failed for outputTensor_ id=%d: %s", outputId, e.what());
            //MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(launchStream));
            return mk::MErrorCode::ERR_INVALID_PARAM;
        }
        size_t outputBytes = plan_->memoryPlan.addrByTensor[outputId].bytes;
        // Fix: lm_head output is [numTokens, vocabSize], not [numTokens, hiddenSize]
        size_t dstMaxBytes = numTokens_ * vocabSize_ * sizeof(uint16_t);
        if (outputBytes > dstMaxBytes) outputBytes = dstMaxBytes;
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)args.hiddenStatesPtr, outputBytes, outputDevicePtr, outputBytes,
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
        //MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
    }

    const auto& dump = args.dumpInfo;

    if (dump.faiOutput != 0) {
        int faiId = faiOutput_.id();
        void* faiDevicePtr = nullptr;
        try {
            faiDevicePtr = bufferMgr_->devicePtr(faiId);
        } catch (const std::exception& e) {
            mk_err("devicePtr failed for faiOutput_ id=%d: %s", faiId, e.what());
        }
        if (faiDevicePtr) {
            size_t faiBytes = numTokens_ * qSize_ * sizeof(uint16_t);
            MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.faiOutput, faiBytes, faiDevicePtr, faiBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
            MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
        }
    }

    if (dump.gateOutputPtr != 0) {
        int gateId = gateOutput_.id();
        void* gateDevicePtr = nullptr;
        try {
            gateDevicePtr = bufferMgr_->devicePtr(gateId);
        } catch (const std::exception& e) {
            mk_err("devicePtr failed for gateOutput_ id=%d: %s", gateId, e.what());
        }
        if (gateDevicePtr) {
            size_t gateBytes = numTokens_ * numExperts_ * sizeof(uint16_t);
            MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.gateOutputPtr, gateBytes, gateDevicePtr, gateBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
            MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
        }
    }

    if (dump.topkOutputPtr != 0) {
        int topkId = topkOutput_.id();
        void* topkDevicePtr = nullptr;
        try {
            topkDevicePtr = bufferMgr_->devicePtr(topkId);
        } catch (const std::exception& e) {
            mk_err("devicePtr failed for topkOutput_ id=%d: %s", topkId, e.what());
        }
        if (topkDevicePtr) {
            size_t topkBytes = numTokens_ * topK_ * sizeof(uint16_t);
            MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.topkOutputPtr, topkBytes, topkDevicePtr, topkBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
            MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
        }
    }

    lastOutputPtrs_.outputDevPtr = args.hiddenStatesPtr;
    // Fix: lm_head output is [numTokens, vocabSize], not [numTokens, hiddenSize]
    lastOutputPtrs_.outputBytes = numTokens_ * vocabSize_ * sizeof(uint16_t);
    lastOutputPtrs_.faiDevPtr = dump.faiOutput;
    lastOutputPtrs_.faiBytes = numTokens_ * qSize_ * sizeof(uint16_t);
    lastOutputPtrs_.gateDevPtr = dump.gateOutputPtr;
    lastOutputPtrs_.gateBytes = numTokens_ * numExperts_ * sizeof(uint16_t);
    lastOutputPtrs_.topkDevPtr = dump.topkOutputPtr;
    lastOutputPtrs_.topkBytes = numTokens_ * topK_ * sizeof(uint16_t);

    return mk::MErrorCode::SUCCESS;
}

}  // namespace Mega
