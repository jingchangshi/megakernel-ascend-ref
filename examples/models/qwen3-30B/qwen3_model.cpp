#include "qwen3_model.h"
#include "common.h"
#include "error_code.h"
#include "helper_funcs.hpp"
#include "logger.h"
#include "megakernel.h"
#include "detail/static_runtime.h"
#include <cstdlib>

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

static OpAttributes qwenNormAttrs() {
    OpAttributes attrs;
    attrs.items["epsilon"] = 1e-6; // Qwen3 config.rms_norm_eps
    return attrs;
}

// ============================================================================
// Constructor
// ============================================================================

Qwen3Model::Qwen3Model(const std::map<std::string, int32_t>& modelArgs, int32_t aicpuDim, int32_t qSeqLens,
                        int32_t deviceId, aclrtStream stream, const std::string& libcbPath,
                        const std::string& megaHome, int32_t tpSize, int32_t rankId,
                        int32_t numBlocks, int32_t maskType, std::vector<uint64_t> &layers_to_capture,
                        mk::GraphCache *planCache, bool staticScheduling)
    : deviceId_(deviceId),
      stream_(stream),
      libcbPath_(libcbPath),
      megaHome_(megaHome),
      aicpuDim_(aicpuDim),
      qSeqLens_(qSeqLens),
      tpSize_(tpSize),
      rankId_(rankId),
      numBlocks_(numBlocks),
      maskType_(maskType),
      layers_to_capture_(layers_to_capture)
{
    staticScheduling_ = staticScheduling;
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

    // Initialize per-layer GraphTensor vectors
    qkvOutputs_.resize(numHiddenLayers_);
    oProjOutputs_.resize(numHiddenLayers_);
    mlpInputs_.resize(numHiddenLayers_);
    gmmUpGateOutputs_.resize(numHiddenLayers_);
    swigluOutputs_.resize(numHiddenLayers_);
    gmmDownOutputs_.resize(numHiddenLayers_);
    gateOutputs_.resize(numHiddenLayers_);
    topkOutputs_.resize(numHiddenLayers_);
    initRoutingOutputs_.resize(numHiddenLayers_);
    initRoutingRowIdxOutputs_.resize(numHiddenLayers_);
    initRoutingExpertIdxOutputs_.resize(numHiddenLayers_);
    topkIndicesOutputs_.resize(numHiddenLayers_);
    computeExpertTokensOutputs_.resize(numHiddenLayers_);
    moeOutputs_.resize(numHiddenLayers_);
    finalizeOutputs_.resize(numHiddenLayers_);

    // Initialize newly added per-layer GraphTensor vectors for missing operator dumps
    inputLayernormOutputs_.resize(numHiddenLayers_);
    qNormOutputs_.resize(numHiddenLayers_);
    kNormOutputs_.resize(numHiddenLayers_);
    qRopeOutputs_.resize(numHiddenLayers_);
    kRopeOutputs_.resize(numHiddenLayers_);
    attnAllReduceOutputs_.resize(numHiddenLayers_);
    postAttnAddRmsNormOutputs_.resize(numHiddenLayers_);
}

// ============================================================================
// Graph building: Embedding → returns output GraphTensor
// ============================================================================

Qwen3Model::~Qwen3Model() {
    if (staticScheduling_)
        mk::detail::releaseStatic(reinterpret_cast<uint64_t>(this));
}

GraphTensor Qwen3Model::buildEmbedding()
{
    GraphTensor inputIds = gb_->tensor("input_ids", {numTokens_}, DType::I32)
        .pool(MemoryPool::External).addr((void*)extAddrs_.inputIdsPtr);
    inputIds_ = inputIds;

    // Record the dynamic tensor name for updateExternalAddrs
    inputIdsName_ = "input_ids";

    GraphTensor embedWeight = gb_->tensor("embed_tokens.weight", {vocabSize_, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External).addr((void*)weightCache_["model.embed_tokens.weight"]);

    // gather_v2(embedWeight, inputIds) → [numTokens, hiddenSize]
    // Schema: inputs("x", "index") → x=embedWeight, index=inputIds
    GraphTensor embedOutput = ops::gather_v2(embedWeight, inputIds);
    embedOutput_ = embedOutput;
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
        normOutput = ops::rms_norm(qwenNormAttrs(), inputTensor, layernormWeight);
        // Layer 0 has no prior residual — save inputTensor as the residual
        // so post-attention add_rms_norm can use layerResidual_ uniformly.
        // NOTE: layerResidual_ shares the same tensor ID as inputTensor (embedding output).
        // If layer 0 is in layers_to_capture_, the capture logic in buildDecoderLayer will
        // set this tensor to External pool, causing gather_v2 (embedding) to write directly
        // to the auxHiddenStates buffer. This is correct — the embedding output IS the
        // pre-attention residual for layer 0. EAGLE3 default capture layers are [2, 24, 45]
        // so layer 0 capture is an unlikely edge case.
        layerResidual_ = inputTensor;
    } else {
        // add_rms_norm: inputs("x1", "x2", "gamma") → StaticOpResult<3> (y, x, rstd)
        auto addRmsResult = ops::add_rms_norm(qwenNormAttrs(), inputTensor, layerResidual_, layernormWeight);
        attnOps_.addRmsNormId = addRmsResult.opId;
        normOutput = addRmsResult.outputs[0];  // y
        layerResidual_ = addRmsResult.outputs[1];  // x (residual)
    }
    inputLayernormOutputs_[layerId] = normOutput;

    // --- QKV projection ---
    GraphTensor qkvWeight = gb_->tensor(prefixAttn + ".qkv_proj.weight", {hiddenSize_, qkvSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".qkv_proj.weight"]);

    // matmul_qkv: inputs("A", "B")
    GraphTensor qkvOutput = ops::matmul_qkv(normOutput, qkvWeight);
    qkvOutputs_[layerId] = qkvOutput;

    // --- Q norm (per-head rms_norm) ---
    GraphTensor qNormWeight = gb_->tensor(
        prefixAttn + ".q_norm.weight", {qSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".q_norm.weight"]);

    OpAttributes qNormAttrs = qwenNormAttrs();
    qNormAttrs.items["head_dim"] = static_cast<int64_t>(headDim_);
    qNormAttrs.items["num_heads"] = static_cast<int64_t>(numHeads_);
    // stride: row stride of the input QKV tensor ([numTokens, qkvSize_]).
    // The rms_norm per-head mode (head_dim>0 && num_heads>0) defaults stride to
    // head_dim when this attr is absent, which is ONLY correct when each input
    // row is exactly num_heads*head_dim wide. Here the input is the full fused
    // qkvOutput [numTokens, qkvSize_] where qkvSize_ = qSize_ + 2*kvSize_, so
    // the per-token row stride is qkvSize_, NOT head_dim. Without this attr the
    // kernel computes xGm = x + tId * headDim, which for BatchSize>1 makes
    // tId=numHeads read token 0's K portion instead of token 1's Q head 0,
    // producing garbage q_norm output for every non-first request. This is the
    // root cause of the BatchSize>1 accuracy regression.
    qNormAttrs.items["stride"] = static_cast<int64_t>(qkvSize_);

    // rms_norm with attrs: inputs("x", "gamma")
    GraphTensor qNormOutput = ops::rms_norm(qNormAttrs, qkvOutput, qNormWeight);
    qNormOutputs_[layerId] = qNormOutput;

    // --- K norm (per-head rms_norm on KV portion) ---
    GraphTensor kNormWeight = gb_->tensor(
        prefixAttn + ".k_norm.weight", {kvSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".k_norm.weight"]);

    OpAttributes kNormAttrs = qwenNormAttrs();
    // offset: K starts after Q in every qkvOutput row.
    kNormAttrs.items["offset"] = static_cast<int64_t>(qSize_);
    kNormAttrs.items["head_dim"] = static_cast<int64_t>(headDim_);
    kNormAttrs.items["num_heads"] = static_cast<int64_t>(numKvHeads_);
    // stride: same root-cause fix as q_norm — the input row stride is qkvSize_,
    // not head_dim. Without this, k_norm reads token 0's V portion (and beyond)
    // for tId >= numKvHeads when BatchSize>1.
    kNormAttrs.items["stride"] = static_cast<int64_t>(qkvSize_);

    GraphTensor kNormOutput = ops::rms_norm(kNormAttrs, qkvOutput, kNormWeight);
    kNormOutputs_[layerId] = kNormOutput;

    // --- RoPE (rotary position embedding) ---
    GraphTensor position = gb_->tensor(
        prefixAttn + ".position", {numTokens_}, DType::I64)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.positionPtr);

    GraphTensor cosSin = gb_->tensor(prefixAttn + ".cos_sin_cache",
        {opsArgs_.max_position_embeddings, headDim_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.sinCosPtr);

    // Record dynamic tensor names for updateExternalAddrs
    positionNames_.push_back(prefixAttn + ".position");
    // sinCos is typically static but include for completeness
    // (per-layer name recorded; all point to the same sinCosPtr)
    sinCosNames_.push_back(prefixAttn + ".cos_sin_cache");

    // rope_flat: inputs("position", "query", "key", "cosSinCache") → StaticOpResult<2> (queryOut, keyOut)
    OpAttributes ropeAttrs;
    ropeAttrs.items["num_q_heads"] = static_cast<int64_t>(numHeads_);
    ropeAttrs.items["num_kv_heads"] = static_cast<int64_t>(numKvHeads_);
    auto ropeResult = ops::rope(ropeAttrs, position, qNormOutput, kNormOutput, cosSin);
    GraphTensor qRopeOutput = ropeResult.outputs[0];  // queryOut
    GraphTensor kRopeOutput = ropeResult.outputs[1];  // keyOut
    qRopeOutputs_[layerId] = qRopeOutput;
    kRopeOutputs_[layerId] = kRopeOutput;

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

    // Record dynamic tensor names for updateExternalAddrs
    kCacheNames_.push_back(prefixAttn + ".k_cache");
    vCacheNames_.push_back(prefixAttn + ".v_cache");

    GraphTensor slotMapping = gb_->tensor(
        prefixAttn + ".slot_mapping", {numTokens_}, DType::I32)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.slotMapping);

    // Record dynamic tensor names for updateExternalAddrs
    slotMappingNames_.push_back(prefixAttn + ".slot_mapping");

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
#if 0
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
#else
    // reshape_and_cache_nd: inputs("keyIn", "valueIn", "keyCacheIn", "valueCacheIn", "slotMapping")
    // keyIn = kRopeOutput, valueIn = qkvOutput (the full qkv tensor, offsetV extracts V portion)
    // Output shape must match keyCacheIn/valueCacheIn: [numSlots*headDim, numKvHeads]
    GraphTensor kCacheOut = gb_->tensor(
        prefixAttn + ".k_cache_out", {numSlots * static_cast<int32_t>(headDim_), static_cast<int32_t>(numKvHeads_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.kCache[layerId]);

    GraphTensor vCacheOut = gb_->tensor(
        prefixAttn + ".v_cache_out", {numSlots * static_cast<int32_t>(headDim_), static_cast<int32_t>(numKvHeads_)}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)extAddrs_.vCache[layerId]);
#endif
    // gb_->addOp("reshape_and_cache_nd", "reshape_and_cache_nd", {kRopeOutput.id(), qkvOutput.id(), kCache.id(), vCache.id(), slotMapping.id()},
    //     {kCacheOut.id(), vCacheOut.id()}, reshapeAttrs);
    // ops::reshape_and_cache_nd(reshapeAttrs,{kCacheOut, vCacheOut},
    //     kRopeOutput, qkvOutput, kCache, vCache, slotMapping);
    auto reshapeResult = gb_->addOp(
        "reshape_and_cache_nd",
        prefixAttn + ".reshape_and_cache_nd",
        {kRopeOutput.id(), qkvOutput.id(), kCache.id(), vCache.id(), slotMapping.id()},
        {kCacheOut.id(), vCacheOut.id()},
        reshapeAttrs);

    // FusionOptions staticFusionOpts;
    // staticFusionOpts.numCores = 24;
    // gb_->fuseOps({
    //     qNormOutput.producerOpId(),
    //     kNormOutput.producerOpId(),
    //     ropeResult.opId,
    //     reshapeResult.opId,
    // }, staticFusionOpts);

    // Store output GraphTensors for updateTensorAddress in allocateBuffers
    kCacheOutTensors_[layerId] = kCacheOut;  // keyCacheOut
    vCacheOutTensors_[layerId] = vCacheOut;  // valueCacheOut

    // Record dynamic tensor names for updateExternalAddrs
    kCacheOutNames_.push_back(prefixAttn + ".k_cache_out");
    vCacheOutNames_.push_back(prefixAttn + ".v_cache_out");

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

    // block_tables: 2D [batch_size, maxNumBlocksPerBatch] where maxNumBlocksPerBatch =
    // ceil(maxKvSeqLen / blockSize). The FAI kernel accesses blockTables[batchIdx * maxNumBlocksPerBatch + blockIdx]
    // (fai_kernel.cpp L220: blockBOffset += maxNumBlocksPerBatch). The previous 1D {numBlocks_}
    // declaration was semantically incorrect — numBlocks_ is the physical block pool size, not the
    // logical block table size. Since this is an External tensor, the shape is metadata that must
    // match the kernel's access pattern for correctness.
    int32_t maxNumBlocksPerBatch = (opsArgs_.max_position_embeddings + opsArgs_.KVBlockSize - 1) / opsArgs_.KVBlockSize;
    GraphTensor faiBlockTables = gb_->tensor(
        prefixAttn + ".fai_block_tables",
        {opsArgs_.batch_size, maxNumBlocksPerBatch}, DType::I32)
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

    // Record dynamic tensor names for updateExternalAddrs
    maskNames_.push_back(prefixAttn + ".fai_mask");
    blockTablesNames_.push_back(prefixAttn + ".fai_block_tables");
    qSeqLenNames_.push_back(prefixAttn + ".fai_q_seq");
    kvSeqLenNames_.push_back(prefixAttn + ".fai_kv_seq");

        // Fix: tensor shape must be in ELEMENTS, not bytes.
    // Previously the byte count was passed as element count, causing 4x over-allocation for I32
    // and 2x for BF16 tensors. Convert byte sizes to element counts.
    //
    // Workspace layout matches FAInferTiling::FillWorkSpaceTilingData:
    //   mm1OutSize     = blockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3  (float workspace for QK, in bytes)
    //   smOnlineOutSize = blockDim * WORKSPACE_BLOCK_SIZE_DB * NUM2 * NUM3  (bf16 workspace for softmax, in bytes)
    //   mm2OutSize     = blockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3  (float workspace for PV, in bytes)
    //   UpdateSize     = blockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3  (float workspace for rescale, in bytes)
    //
    // IMPORTANT: register_fai.cpp hardcodes blockDim=24, so workspace must accommodate 24 cores
    // to match the tiling data values. The kernel wrapper (fai.cpp) uses get_block_idx() for
    // per-core offset: blockIdx * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * 3
    constexpr int64_t kFaiBlockDim = 24;
    int64_t mm1OutBytes = kFaiBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3;
    int64_t smOnlineOutBytes = kFaiBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM2 * NUM3;
    int64_t mm2OutBytes = kFaiBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3;
    int64_t oUpdateBytes = kFaiBlockDim * WORKSPACE_BLOCK_SIZE_DB * NUM4 * NUM3;

    // Convert byte counts to element counts for tensor shape declaration
    int64_t mm1OutElems = mm1OutBytes / sizeof(int32_t);        // DType::I32 = 4 bytes/elem
    int64_t smOnlineOutElems = smOnlineOutBytes / sizeof(uint16_t);  // DType::BF16 = 2 bytes/elem
    int64_t mm2OutElems = mm2OutBytes / sizeof(int32_t);        // DType::I32 = 4 bytes/elem
    int64_t oUpdateElems = oUpdateBytes / sizeof(int32_t);      // DType::I32 = 4 bytes/elem

    GraphTensor faiWorkspace_s = gb_->tensor(
        prefixAttn + ".faiWorkspace_s", {mm1OutElems}, DType::I32)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_p = gb_->tensor(
        prefixAttn + ".faiWorkspace_p", {smOnlineOutElems}, DType::BF16)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_o = gb_->tensor(
        prefixAttn + ".faiWorkspace_o", {mm2OutElems}, DType::I32)
        .pool(MemoryPool::Recyclable);

    GraphTensor faiWorkspace_oUpdate = gb_->tensor(
        prefixAttn + ".faiWorkspace_oUpdate", {oUpdateElems}, DType::I32)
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
    faiAttrs.items["seq_len"] = static_cast<int64_t>(opsArgs_.seq_len);
    // Fix: maxKvSeqLen should be the maximum possible KV sequence length (max_position_embeddings),
    // NOT opsArgs_.seq_len (which equals q_seq_len = 1 for decode). The kernel uses this value
    // for block table offset calculations and workspace sizing during tiling.
    faiAttrs.items["maxKvSeqLen"] = static_cast<int64_t>(opsArgs_.max_position_embeddings);
mk_debug("[tiled_fai debug] layerId=%d numHeads=%ld numKvHeads=%ld headDim=%ld numBlocks=%ld blockSize=%ld batch=%ld maskType=%ld numHeadsInTile=%ld maxKvSeqLen=%ld workspace_tilingDeviceSize=%ld",
        layerId,
        std::get<int64_t>(faiAttrs.items.at("numHeads")),
        std::get<int64_t>(faiAttrs.items.at("numKvHeads")),
        std::get<int64_t>(faiAttrs.items.at("headDim")),
        std::get<int64_t>(faiAttrs.items.at("numBlocks")),
        std::get<int64_t>(faiAttrs.items.at("blockSize")),
        std::get<int64_t>(faiAttrs.items.at("batch")),
        std::get<int64_t>(faiAttrs.items.at("maskType")),
        std::get<int64_t>(faiAttrs.items.at("numHeadsInTile")),
        std::get<int64_t>(faiAttrs.items.at("maxKvSeqLen")),
        sizeof(FATilingData));
    mk_debug("[tiled_fai debug] input tensor external addrs: qRopeOutput(name=%s,id=%d) faiK(name=%s,id=%d) faiV(name=%s,id=%d) faiMask(name=%s,id=%d,addr=%p) faiBlockTables(name=%s,id=%d,addr=%p) faiQSeq(name=%s,id=%d,addr=%p) faiKvSeq(name=%s,id=%d,addr=%p)",
        qRopeOutput.name().c_str(), qRopeOutput.id(),
        faiK.name().c_str(), faiK.id(),
        faiV.name().c_str(), faiV.id(),
        faiMask.name().c_str(), faiMask.id(), (void*)extAddrs_.mask,
        faiBlockTables.name().c_str(), faiBlockTables.id(), (void*)extAddrs_.blockTables,
        faiQSeq.name().c_str(), faiQSeq.id(), (void*)extAddrs_.qSeqLen,
        faiKvSeq.name().c_str(), faiKvSeq.id(), (void*)extAddrs_.kvSeqLen);
    mk_debug("[tiled_fai debug] derived dimensions: numTokens=%ld numHeads=%d numKvHeads=%d headDim=%d numBlocks=%d batchSize=%d seq_len=%d",
        numTokens_, numHeads_, numKvHeads_, headDim_, numBlocks_, opsArgs_.batch_size, opsArgs_.seq_len);
    // tiled_fai: inputs("q", "k", "v", "mask", "blockTables", "qSeq", "kvSeq",
    //                    "faiWorkspace_s", "faiWorkspace_p", "faiWorkspace_o",
    //                    "faiWorkspace_oUpdate", "faiWorkspace_tilingDevice")
    faiOutput_ = ops::tiled_fai(faiAttrs,
        qRopeOutput, faiK, faiV, faiMask, faiBlockTables, faiQSeq, faiKvSeq,
        faiWorkspace_s, faiWorkspace_p, faiWorkspace_o, faiWorkspace_oUpdate, faiWorkspace_tilingDevice);
    if (layerId == numHiddenLayers_ - 1 && extAddrs_.debugFai)
        faiOutput_.pool(MemoryPool::External).addr(reinterpret_cast<void *>(extAddrs_.debugFai));

    attnOps_.faiId = faiOutput_.producerOpId();

    // --- O projection ---
    GraphTensor oProjWeight = gb_->tensor(prefixAttn + ".o_proj.weight",
        {qSize_, hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[attnWeightPrefix + ".o_proj.weight"]);

    // Use matmul_qkv kernel (L1Shape 32x128x512) because M=num_tokens is small.
    GraphTensor oProjOutput = ops::matmul_qkv(faiOutput_, oProjWeight);
    oProjOutputs_[layerId] = oProjOutput;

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
        attnAllReduceOutputs_[layerId] = attnOutput;
    mk_debug("g_allReduceBuffer=%p", (void*)g_allReduceBuffer);
    } else {
        attnOutput = oProjOutput;
        attnAllReduceOutputs_[layerId] = attnOutput;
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
    //    After buildSelfAttention returns, layerResidual_ holds the PRE-ATTENTION residual
    //    (x output from input_layernorm's add_rms_norm), which is what EAGLE3 captures.
    GraphTensor attnOutput = buildSelfAttention(layerId, hiddenInput);

    // Capture the PRE-ATTENTION residual (matches SGLang's prepare_attn_and_capture_last_layer_outputs).
    // The capture must happen here — after buildSelfAttention sets layerResidual_ to the
    // pre-attention residual, and BEFORE the post-attention add_rms_norm overwrites it.
    // Setting the tensor to External makes the add_rms_norm op write the residual directly
    // to the Python-provided auxHiddenStates buffer (no D2D copy).
    if (!layers_to_capture_.empty() && capturedLayerIdx_ < static_cast<int32_t>(layers_to_capture_.size())
        && layers_to_capture_[capturedLayerIdx_] == layerId) {
        layerResidual_ = layerResidual_.pool(MemoryPool::External)
            .addr((void*)extAddrs_.auxHiddenStates[capturedLayerIdx_]);
        // Record tensor name for updateExternalAddrs
        capturedLayerTensorNames_.push_back(layerResidual_.name());
        capturedLayerIdx_++;
    }

    // 2. Post-attention AddRmsNorm
    auto prefix = "layers." + std::to_string(layerId);
    auto layerWeightPrefix = "model.layers." + std::to_string(layerId);

    GraphTensor postAttnNormWeight = gb_->tensor(
        prefix + ".post_attention_layernorm.weight", {hiddenSize_}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".post_attention_layernorm.weight"]);

    // add_rms_norm: inputs("x1", "x2", "gamma") → StaticOpResult<3>
    // x1=attnOutput, x2=layerResidual_ (pre-attention residual, possibly External if captured)
    auto addRmsNormResult = ops::add_rms_norm(qwenNormAttrs(), attnOutput, layerResidual_, postAttnNormWeight);
    attnOps_.addRmsNormId = addRmsNormResult.opId;
    GraphTensor mlpInput = addRmsNormResult.outputs[0];  // y
    mlpInputs_[layerId] = mlpInput;
    postAttnAddRmsNormOutputs_[layerId] = mlpInput;
    layerResidual_ = addRmsNormResult.outputs[1];  // x (post-attention residual)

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
    if (layerId == numHiddenLayers_ - 1 && extAddrs_.debugGate)
        gateOutput_.pool(MemoryPool::External).addr(reinterpret_cast<void *>(extAddrs_.debugGate));
    moeOps_.gateId = gateOutput_.producerOpId();
    gateOutputs_[layerId] = gateOutput_;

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
    if (layerId == numHiddenLayers_ - 1 && extAddrs_.debugTopk)
        topkOutput_.pool(MemoryPool::External).addr(reinterpret_cast<void *>(extAddrs_.debugTopk));
    topkOutputs_[layerId] = topkOutput_;
    GraphTensor topkIndices = topkResult.outputs[1];    // expert indices
    if (layerId == numHiddenLayers_ - 1 && extAddrs_.debugTopkIndices)
        topkIndices.pool(MemoryPool::External).addr(reinterpret_cast<void *>(extAddrs_.debugTopkIndices));
    topkIndicesOutputs_[layerId] = topkIndices;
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
    initRoutingOutputs_[layerId] = initRoutingOutput;
    GraphTensor initRoutingRowIdx = initRoutingResult.outputs[1];      // expandedRowIdx
    initRoutingRowIdxOutputs_[layerId] = initRoutingRowIdx;
    GraphTensor initRoutingExpertIdx = initRoutingResult.outputs[2];   // expandedExpertIdx
    initRoutingExpertIdxOutputs_[layerId] = initRoutingExpertIdx;

    // --- MoE Compute Expert Tokens ---
    GraphTensor numExpert = gb_->tensor(prefix + ".computeExpert_tokens_numExpert",
        {numExperts_}, DType::BF16)
        .pool(MemoryPool::Recyclable);

    if (groupList_g_ == nullptr) {
        aclrtMalloc(reinterpret_cast<void **>(&groupList_g_), numExperts_ * sizeof(uint32_t) * numLayersBuilt_, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemset(groupList_g_, numExperts_ * sizeof(uint32_t) * numLayersBuilt_, 0, 
            numExperts_ * sizeof(uint32_t) * numLayersBuilt_);
    }

    GraphTensor computeExpertWS = gb_->tensor(prefix + ".computeExpert_tokens_output_ws",
        {32768}, DType::I32)
        .pool(MemoryPool::Recyclable);

    // moe_compute_expert_tokens: inputs("sortedExperts", "numExpert", "workspace")
    GraphTensor computeExpertTokensOutput = ops::moe_compute_expert_tokens(
        initRoutingExpertIdx, numExpert, computeExpertWS);
    uint8_t *groupList_layer_i = &groupList_g_[layerId * numExperts_ * sizeof(uint32_t)];
    computeExpertTokensOutput.pool(MemoryPool::External).addr(groupList_layer_i);
    moeOps_.computeExpertTokensId = computeExpertTokensOutput.producerOpId();
    computeExpertTokensOutputs_[layerId] = computeExpertTokensOutput;

    // --- Grouped Matmul Up+Gate (w13) ---
    int64_t expertWeightDim = opsArgs_.expert_weight_dim / opsArgs_.ranks;
    int64_t w13N = expertWeightDim * 2;
    int64_t w13K = hiddenSize_;

    GraphTensor w13Weight = gb_->tensor(prefix + ".w13_weight",
        {numExperts_, w13N, w13K}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".mlp.experts.w13_weight"]);

    // tiled_grouped_matmul_up_gate_nsplit: inputs("X", "W", "groupList")
    // N-only tiling: each tile covers ALL experts but one N-slice.
    // Total tiles = ceil(N / tile_n) — no expert splitting.
    // TP=4: N=384, tile_n=16 → 24 tiles (vs 3072 with per-expert tiling).
    // TP=1: N=1536, tile_n=384 → 4 tiles (vs 512).
    // Dramatically reduces tile-graph edges from init_routing → up_gate.
    OpAttributes gmmUpGateAttrs;
    // 首个GMM暂时不切N, 保证算子前后开销不增加

    GraphTensor gmmUpGateOutput = ops::tiled_grouped_matmul_up_gate(
        gmmUpGateAttrs, initRoutingOutput, w13Weight, computeExpertTokensOutput);
    moeOps_.gmmUpGateId = gmmUpGateOutput.producerOpId();
    gmmUpGateOutputs_[layerId] = gmmUpGateOutput;

    // --- SwiGLU ---
    // swiglu_forward: inputs("input", "groupList")
    GraphTensor swigluOutput = ops::swiglu_forward(gmmUpGateOutput, computeExpertTokensOutput);
    moeOps_.swigluId = swigluOutput.producerOpId();
    swigluOutputs_[layerId] = swigluOutput;

    // --- Grouped Matmul Down (w2) ---
    GraphTensor w2Weight = gb_->tensor(prefix + ".w2_weight",
        {numExperts_, hiddenSize_, expertWeightDim}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_[layerWeightPrefix + ".mlp.experts.w2_weight"]);

    // tiled_grouped_matmul_down: inputs("X", "W", "groupList")
    // TP=4: N=2048, tile_n=2048 → 128 experts × 1 = 128 tiles (no N-split).
    // TP=1: N=2048, tile_n=2048 → 128 experts × 1 = 128 tiles.
    OpAttributes gmmDownAttrs;

    GraphTensor gmmDownOutput = ops::tiled_grouped_matmul_down(
        gmmDownAttrs, swigluOutput, w2Weight, computeExpertTokensOutput);
    moeOps_.gmmDownId = gmmDownOutput.producerOpId();
    gmmDownOutputs_[layerId] = gmmDownOutput;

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

    int64_t finalizeWorkspaceSize = 64 * 1024 * 1024;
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
    finalizeOutputs_[layerId] = finalizeOutput;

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
    moeOutputs_[layerId] = moeOutput;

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
    auto normResult = ops::add_rms_norm(qwenNormAttrs(), mlpOutput, residual, layernormWeight);
    GraphTensor normOutput = normResult.outputs[0];
    finalNormOutput_ = normOutput;

    // --- LM Head ---
    GraphTensor lmHeadWeight = gb_->tensor("lm_head.weight", {hiddenSize_, vocabSize_ / opsArgs_.ranks}, DType::BF16)
        .pool(MemoryPool::External)
        .addr((void*)weightCache_["lm_head.weight"]);

    // matmul_qkv: inputs("A", "B") — using matmul_qkv kernel for small M
    GraphTensor lmHeadMatmulOutput = ops::matmul_lmhead(normOutput, lmHeadWeight);

    // --- AllGather ---
    if (opsArgs_.ranks > 1) {
        GraphTensor lmHead_allgather_ranks = gb_->tensor("lmHead_allgather_ranks",
            {opsArgs_.ranks}, DType::BF16).pool(MemoryPool::Recyclable);
        lmHeadMatmulOutput.pool(MemoryPool::ShmemRecyclable);
        //gb_->setTensorStorageKind(lmHeadMatmulOutputTensorId, TensorStorageKind::Shmem);
        mk::OpAttributes allGatherAttrs;
        allGatherAttrs.items["rank"] = static_cast<int64_t>(opsArgs_.rankId);
        allGatherAttrs.items["rank_size"] = static_cast<int64_t>(opsArgs_.ranks);
        allGatherAttrs.items["use_shmem"] = static_cast<int64_t>(1);
        lmHeadMatmulOutput_ = lmHeadMatmulOutput;
        allGatherOutput_ = ops::all_gather(allGatherAttrs, lmHeadMatmulOutput, lmHead_allgather_ranks);
        return allGatherOutput_;
    } else {
        lmHeadMatmulOutput_ = lmHeadMatmulOutput;
        return lmHeadMatmulOutput;
    }
}

// ============================================================================
// Graph building: Full model
// ============================================================================

mk::MErrorCode Qwen3Model::buildGraph()
{
    gb_ = std::make_shared<mk::GraphBuilder>();

    // Clear dynamic tensor name lists (will be repopulated during build)
    inputIdsName_.clear();
    positionNames_.clear();
    sinCosNames_.clear();
    slotMappingNames_.clear();
    blockTablesNames_.clear();
    qSeqLenNames_.clear();
    kvSeqLenNames_.clear();
    maskNames_.clear();
    kCacheNames_.clear();
    vCacheNames_.clear();
    kCacheOutNames_.clear();
    vCacheOutNames_.clear();
    capturedLayerTensorNames_.clear();
    capturedLayerIdx_ = 0;
    mk_debug("AllocSize=%zu buildGraph alloc g_allReduceBuffer begin", numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t));
    if (this->g_allReduceBuffer == nullptr) {
        void *tmpPtr;
        aclrtMalloc(&tmpPtr, numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        mk_debug("buildGraph alloc attn allReduceBuffer ok:%p", (void*)tmpPtr);
        this->g_allReduceBuffer = tmpPtr;
    }
    if (opsArgs_.ranks > 1 && this->g_moeAllReduceBuffer == nullptr) {
        void *tmpPtr;
        aclrtMalloc(&tmpPtr, numTokens_ * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        //aclrtMalloc(&tmpPtr, 128 * 8 * hiddenSize_ * opsArgs_.ranks * 2 * sizeof(int16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        mk_debug("buildGraph alloc moe allReduceBuffer ok:%p", (void*)tmpPtr);
        this->g_moeAllReduceBuffer = tmpPtr;
    }
    // Allocate a zero-filled device buffer for finalize_routing skip1 (no residual add inside MoE)
    if (this->g_zerosBuffer == nullptr) {
        void *tmpPtr;
        size_t zerosBytes = numTokens_ * hiddenSize_ * sizeof(uint16_t);
        aclrtMalloc(&tmpPtr, zerosBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        // Zero-fill the buffer so finalize_routing skip1 adds nothing
        aclrtMemset(tmpPtr, zerosBytes, 0, zerosBytes);
        mk_debug("buildGraph alloc zerosBuffer ok:%p", (void*)tmpPtr);
        this->g_zerosBuffer = tmpPtr;
    }
    mk_debug("buildGraph alloc g_allReduceBuffer ok:%p", (void*)g_allReduceBuffer);
    // 1. Embedding
    GraphTensor hiddenStates = buildEmbedding();
    preLayerOpNum_ = 
        static_cast<uint32_t>(hiddenStates.producerOpId() + 1);

    // 2. Decoder layers
    for (int32_t i = 0; i < numHiddenLayers_; i++) {
        hiddenStates = buildDecoderLayer(i, hiddenStates);
    }

    // 3. LM Head
    const auto postLayerBeginOpId = hiddenStates.producerOpId() + 1;
    outputTensor_ = buildLMHead(hiddenStates, layerResidual_);
    postLayerOpNum_ = static_cast<uint32_t>(
        outputTensor_.producerOpId() + 1 - postLayerBeginOpId);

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
        compileOpts.staticScheduling = staticScheduling_;
        plan_ = std::make_shared<mk::LaunchPlan<mk::callbacks::SkipInactiveCtx>>(compiler.buildLaunchPlan<mk::callbacks::SkipInactiveCtx>(graph, compileOpts));
        plan_->ctx.numExperts = numExperts_;
        plan_->ctx.skipSteps = 2;
        plan_->ctx.expertsPerTile = 1;
        // groupListAddrs is auto-populated in build() after bindOpHandles()
        // so that device addresses are resolved from the plan's opHandles.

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
    mk_debug("[allocateBuffers]enter!!");
    try {
        bufferMgr_ = std::make_shared<mk::BufferManager<mk::callbacks::SkipInactiveCtx>>(*plan_);
        if ((tpSize_ > 1) && (shmemPtr_g != nullptr)) {
            bufferMgr_->setShmemMemory(shmemPtr_g, g_local_mem_block * (BLOCK_MB_SIZE));
        }
        bufferMgr_->allocate();
        // External tensor addresses are auto-filled from LaunchPlan.externalAddrs by allocate()
    } catch (const std::exception& e) {
        mk_err("allocateBuffers exception: %s", e.what());
        return mk::MErrorCode::ERR_INVALID_PARAM;
    }

    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Build: Full initialization pipeline
// ============================================================================

mk::MErrorCode Qwen3Model::build(const std::map<std::string, int64_t>& weights, const ExternalAddrs& extAddrs)
{
    mk_debug("Qwen3Model::build enter");
    for (const auto& it : weights) {
        weightCache_[it.first] = (bfloat16*)it.second;
    }
    extAddrs_ = extAddrs;
    if (extAddrs_.auxHiddenStates.size() != layers_to_capture_.size()){
        mk_err("auxHiddenStates and layers_to_capture shape mis-match: %ld vs %ld", extAddrs_.auxHiddenStates.size(), layers_to_capture_.size());
        return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
    }
    // Validate layers_to_capture_: must be sorted ascending, no duplicates, in range [0, numHiddenLayers_)
    for (size_t i = 0; i < layers_to_capture_.size(); i++) {
        uint64_t idx = layers_to_capture_[i];
        if (idx >= static_cast<uint64_t>(numHiddenLayers_)) {
            mk_err("layers_to_capture[%zu]=%lu out of range (numHiddenLayers=%ld)",
                   i, idx, numHiddenLayers_);
            return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
        }
        if (i > 0 && idx <= layers_to_capture_[i - 1]) {
            mk_err("layers_to_capture must be strictly ascending: [%lu] <= [%lu] at index %zu",
                   idx, layers_to_capture_[i - 1], i);
            return mk::MErrorCode::ERR_GRAPH_BUILD_FAILED;
        }
    }

    try {
        mk_debug("Qwen3Model::try ok");
        auto bgErr = buildGraph();
        mk_debug("Qwen3Model::buildGraph ok");
        MK_ERR_RETURN(bgErr == mk::MErrorCode::SUCCESS, bgErr, "buildGraph");
        auto cpErr = compilePlan();
        mk_debug("Qwen3Model::compilePlan ok");
        MK_ERR_RETURN(cpErr == mk::MErrorCode::SUCCESS, cpErr, "compilePlan");
        auto abErr = allocateBuffers();
        mk_debug("Qwen3Model::allocateBuffers ok");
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

    // Persist ctx (including auto-populated groupListAddrs) into serialized blob.
    // syncSerializedCbCtx() auto-extracts per-op groupList device addresses
    // from opHandles io[2] of tiled_grouped_matmul_up_gate ops.
    plan_->syncSerializedCbCtx();
    if (staticScheduling_) {
        // Execute the fixed expert upper bound; empty experts return in their
        // kernels, and the common runtime still publishes completion.
        staticSchedule_ = mk::buildStaticSchedule(plan_->ctx, plan_->opHandles, 24);
        staticTuned_ = false;
        staticTuning_ = {};
        staticCbCtx_ = static_cast<const mk::CbCtxBase &>(plan_->ctx).serialize();
        ++staticRevision_;
    }

    // Mark as built and cache the tiling key for reuse detection
    isBuilt_ = true;
    lastTilingKey_ = computeTilingCacheKey();
    mk_debug("Qwen3Model::build ok (tiling cache key hash=%lu)", lastTilingKey_.hash());
    return mk::MErrorCode::SUCCESS;
}

// ============================================================================
// Forward: Per-inference execution
// ============================================================================

mk::StaticTuningResult Qwen3Model::warmupStatic() {
    if (!staticScheduling_ || !isBuilt_)
        throw std::invalid_argument("Build a static model before warmup");
    if (staticTuned_)
        return staticTuning_;
    auto launch = [&](const mk::StaticSchedule &schedule, std::vector<double> *costs) {
        int ret = mk::detail::launchStatic(plan_->opHandles.data(), plan_->opHandles.size(), schedule,
            stream_, staticCbCtx_.data(), staticCbCtx_.size(), reinterpret_cast<uint64_t>(this), false, mk::detail::StaticLaunchOptions::sample(costs));
        return ret ? ret : aclrtSynchronizeStream(stream_);
    };
    staticTuning_ = mk::tuneStaticSchedule(plan_->ctx, plan_->opHandles, staticSchedule_,
        launch);
    staticTuned_ = true;
    ++staticRevision_;
    mk_info("Static warmup: baseline=%.3f ms candidate=%.3f ms selected=%d\n",
        staticTuning_.baselineMs, staticTuning_.candidateMs, staticTuning_.selected);
    return staticTuning_;
}

mk::MErrorCode Qwen3Model::forward(const ForwardArgs& args)
{
    // build() and updateExternalAddrs() own IO binding and revision updates.
    aclrtStream launchStream = stream_;

#ifdef ENABLE_PLATFORM_A3
    uint32_t aiCoreCount = 24;
#else
    uint32_t aiCoreCount = 20;
#endif
    if (staticScheduling_) {
        // The startup replay calibrates once; graph-cache hits reuse the queue.
        warmupStatic();
        mk::detail::StaticLaunchOptions options;
        options.revision = staticRevision_;
        MK_ASSERT(ACL_ERROR_NONE == mk::detail::launchStatic(plan_->opHandles.data(), plan_->opHandles.size(),
                                        staticSchedule_, launchStream, staticCbCtx_.data(), staticCbCtx_.size(),
                                        reinterpret_cast<uint64_t>(this), args.refreshCtx, options));
    } else {
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan_->opHandles.data(), plan_->opHandles.size(), aiCoreCount, aicpuDim_, launchStream,
                                        libcbPath_, plan_->serializedCbCtx.data(), plan_->serializedCbCtx.size(), 0, args.refreshCtx));
    }
    if(groupList_g_ != 0) {
        aclrtMemsetAsync(groupList_g_, numExperts_ * sizeof(uint32_t) * numLayersBuilt_, 0,
            numExperts_ * sizeof(uint32_t) * numLayersBuilt_, launchStream);
    }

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
        if (faiDevicePtr && faiDevicePtr != reinterpret_cast<void *>(dump.faiOutput)) {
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
        if (gateDevicePtr && gateDevicePtr != reinterpret_cast<void *>(dump.gateOutputPtr)) {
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
        if (topkDevicePtr && topkDevicePtr != reinterpret_cast<void *>(dump.topkOutputPtr)) {
            size_t topkBytes = numTokens_ * topK_ * sizeof(uint16_t);
            MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.topkOutputPtr, topkBytes, topkDevicePtr, topkBytes,
                                       ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
            MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
        }
    }

    // D2D copy for per-layer intermediate tensors
    for (int32_t i = 0; i < numHiddenLayers_; i++) {
        // qkvOutput: [numTokens, qkvSize] bf16
        if (i < static_cast<int32_t>(dump.qkvOutputPtrs.size()) && dump.qkvOutputPtrs[i] != 0) {
            int tensorId = qkvOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.qkvOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // oProjOutput: [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.oProjOutputPtrs.size()) && dump.oProjOutputPtrs[i] != 0) {
            int tensorId = oProjOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.oProjOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // mlpInput: [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.mlpInputPtrs.size()) && dump.mlpInputPtrs[i] != 0) {
            int tensorId = mlpInputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.mlpInputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // gmmUpGateOutput: expanded [numTokens*topK, expertWeightDim*2] bf16
        if (i < static_cast<int32_t>(dump.gmmUpGateOutputPtrs.size()) && dump.gmmUpGateOutputPtrs[i] != 0) {
            int tensorId = gmmUpGateOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.gmmUpGateOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // swigluOutput: [numTokens*topK, expertWeightDim] bf16
        if (i < static_cast<int32_t>(dump.swigluOutputPtrs.size()) && dump.swigluOutputPtrs[i] != 0) {
            int tensorId = swigluOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.swigluOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // gmmDownOutput: [numTokens*topK, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.gmmDownOutputPtrs.size()) && dump.gmmDownOutputPtrs[i] != 0) {
            int tensorId = gmmDownOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.gmmDownOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // initRoutingOutput (expandedX): [numTokens*topK, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.initRoutingOutputPtrs.size()) && dump.initRoutingOutputPtrs[i] != 0) {
            int tensorId = initRoutingOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.initRoutingOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // initRoutingRowIdx: [numTokens*topK] i32
        if (i < static_cast<int32_t>(dump.initRoutingRowIdxPtrs.size()) && dump.initRoutingRowIdxPtrs[i] != 0) {
            int tensorId = initRoutingRowIdxOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.initRoutingRowIdxPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // initRoutingExpertIdx: [numTokens*topK] i32
        if (i < static_cast<int32_t>(dump.initRoutingExpertIdxPtrs.size()) && dump.initRoutingExpertIdxPtrs[i] != 0) {
            int tensorId = initRoutingExpertIdxOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.initRoutingExpertIdxPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // topkIndices: [numTokens, topK] i32
        if (i < static_cast<int32_t>(dump.topkIndicesPtrs.size()) && dump.topkIndicesPtrs[i] != 0) {
            int tensorId = topkIndicesOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.topkIndicesPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // computeExpertTokensOutput
        if (i < static_cast<int32_t>(dump.computeExpertTokensOutputPtrs.size()) && dump.computeExpertTokensOutputPtrs[i] != 0) {
            int tensorId = computeExpertTokensOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.computeExpertTokensOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // inputLayernormOutput: rms_norm (layer 0) / add_rms_norm y output (layer 1+) [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.inputLayernormOutputPtrs.size()) && dump.inputLayernormOutputPtrs[i] != 0) {
            int tensorId = inputLayernormOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.inputLayernormOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // qNormOutput: q_norm rms_norm output [numTokens, qSize] bf16
        if (i < static_cast<int32_t>(dump.qNormOutputPtrs.size()) && dump.qNormOutputPtrs[i] != 0) {
            int tensorId = qNormOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.qNormOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // kNormOutput: k_norm rms_norm output [numTokens, kvSize] bf16
        if (i < static_cast<int32_t>(dump.kNormOutputPtrs.size()) && dump.kNormOutputPtrs[i] != 0) {
            int tensorId = kNormOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.kNormOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // qRopeOutput: rope query output [numTokens, qSize] bf16
        if (i < static_cast<int32_t>(dump.qRopeOutputPtrs.size()) && dump.qRopeOutputPtrs[i] != 0) {
            int tensorId = qRopeOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.qRopeOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // kRopeOutput: rope key output [numTokens, kvSize] bf16
        if (i < static_cast<int32_t>(dump.kRopeOutputPtrs.size()) && dump.kRopeOutputPtrs[i] != 0) {
            int tensorId = kRopeOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.kRopeOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // attnAllReduceOutput: all_reduce after o_proj [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.attnAllReduceOutputPtrs.size()) && dump.attnAllReduceOutputPtrs[i] != 0) {
            int tensorId = attnAllReduceOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.attnAllReduceOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // postAttnAddRmsNormOutput: post-attention add_rms_norm y output [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.postAttnAddRmsNormOutputPtrs.size()) && dump.postAttnAddRmsNormOutputPtrs[i] != 0) {
            int tensorId = postAttnAddRmsNormOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.postAttnAddRmsNormOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // finalizeRoutingOutput: moe_finalize_routing_v2 output [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.finalizeRoutingOutputPtrs.size()) && dump.finalizeRoutingOutputPtrs[i] != 0) {
            int tensorId = finalizeOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.finalizeRoutingOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // moeAllReduceOutput: all_reduce after finalize_routing [numTokens, hiddenSize] bf16
        if (i < static_cast<int32_t>(dump.moeAllReduceOutputPtrs.size()) && dump.moeAllReduceOutputPtrs[i] != 0) {
            int tensorId = moeOutputs_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.moeAllReduceOutputPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // kCacheOut: reshape_and_cache_nd key cache output [numSlots*headDim, numKvHeads] bf16
        if (i < static_cast<int32_t>(dump.kCacheOutPtrs.size()) && dump.kCacheOutPtrs[i] != 0) {
            int tensorId = kCacheOutTensors_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.kCacheOutPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
        // vCacheOut: reshape_and_cache_nd value cache output [numSlots*headDim, numKvHeads] bf16
        if (i < static_cast<int32_t>(dump.vCacheOutPtrs.size()) && dump.vCacheOutPtrs[i] != 0) {
            int tensorId = vCacheOutTensors_[i].id();
            void* devPtr = nullptr;
            try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { continue; }
            if (devPtr) {
                size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
                if (bytes > 0) {
                    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.vCacheOutPtrs[i], bytes, devPtr, bytes,
                                               ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
                }
            }
        }
    }

    // D2D copy for model-level intermediate tensors
    // finalNormOutput: [numTokens, hiddenSize] bf16
    if (dump.finalNormOutputPtr != 0) {
        int tensorId = finalNormOutput_.id();
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { }
        if (devPtr) {
            size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
            if (bytes > 0) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.finalNormOutputPtr, bytes, devPtr, bytes,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
            }
        }
    }
    // lmHeadOutput: [numTokens, vocabSize/tpSize] bf16 (before allgather)
    if (dump.lmHeadOutputPtr != 0) {
        int tensorId = lmHeadMatmulOutput_.id();
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { }
        if (devPtr) {
            size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
            if (bytes > 0) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.lmHeadOutputPtr, bytes, devPtr, bytes,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
            }
        }
    }
    // embedOutput: gather_v2 embedding output [numTokens, hiddenSize] bf16
    if (dump.embedOutputPtr != 0) {
        int tensorId = embedOutput_.id();
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { }
        if (devPtr) {
            size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
            if (bytes > 0) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.embedOutputPtr, bytes, devPtr, bytes,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
            }
        }
    }
    // allGatherOutput: all_gather after lm_head matmul [numTokens, vocabSize] bf16
    if (dump.allGatherOutputPtr != 0) {
        int tensorId = allGatherOutput_.id();
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { }
        if (devPtr) {
            size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
            if (bytes > 0) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.allGatherOutputPtr, bytes, devPtr, bytes,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
            }
        }
    }
    // inputIds: [numTokens] i32
    if (dump.inputIdsPtr != 0) {
        int tensorId = inputIds_.id();
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { }
        if (devPtr) {
            size_t bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
            if (bytes > 0) {
                MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpyAsync((void*)dump.inputIdsPtr, bytes, devPtr, bytes,
                                           ACL_MEMCPY_DEVICE_TO_DEVICE, launchStream));
                MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(launchStream));
            }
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

// ============================================================================
// Dump tensors to files
// ============================================================================

void Qwen3Model::dumpTensorsToFiles(const std::string& dumpDir)
{
    if (dumpDir.empty()) return;

    auto dumpSingleTensor = [&](const std::string& opName, const std::string& tensorName, int tensorId) {
        if (tensorId < 0) return;
        void* devPtr = nullptr;
        try { devPtr = bufferMgr_->devicePtr(tensorId); } catch (...) { return; }
        if (!devPtr) return;
        size_t bytes = 0;
        if (static_cast<size_t>(tensorId) < plan_->memoryPlan.addrByTensor.size()) {
            bytes = plan_->memoryPlan.addrByTensor[tensorId].bytes;
        }
        if (bytes == 0) return;
        std::vector<char> hostBuf(bytes);
        aclError ret = aclrtMemcpy(hostBuf.data(), bytes, devPtr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            mk_err("D2H failed for %s/%s", opName.c_str(), tensorName.c_str());
            return;
        }
        WriteFile(dumpDir, tensorName, opName, hostBuf.data(), bytes);
    };
    // Dump per-layer intermediate tensors
    for (int i = 0; i < numHiddenLayers_; i++) {
        std::string layerPrefix = "layer" + std::to_string(i);

        // input layernorm output (rms_norm for layer 0, add_rms_norm y for layer 1+)
        dumpSingleTensor(layerPrefix + "_input_layernorm", "output", inputLayernormOutputs_[i].id());
        // qkv projection output
        dumpSingleTensor(layerPrefix + "_qkv_proj", "output", qkvOutputs_[i].id());
        // q norm output
        dumpSingleTensor(layerPrefix + "_q_norm", "output", qNormOutputs_[i].id());
        // k norm output
        dumpSingleTensor(layerPrefix + "_k_norm", "output", kNormOutputs_[i].id());
        // rope query output
        dumpSingleTensor(layerPrefix + "_q_rope", "output", qRopeOutputs_[i].id());
        // rope key output
        dumpSingleTensor(layerPrefix + "_k_rope", "output", kRopeOutputs_[i].id());
        // o projection output
        dumpSingleTensor(layerPrefix + "_o_proj", "output", oProjOutputs_[i].id());
        // attention all_reduce output
        dumpSingleTensor(layerPrefix + "_attn_all_reduce", "output", attnAllReduceOutputs_[i].id());
        // post-attention add_rms_norm output (y)
        dumpSingleTensor(layerPrefix + "_post_attn_add_rms_norm", "output", postAttnAddRmsNormOutputs_[i].id());
        // mlp input (post-attention add_rms_norm output)
        dumpSingleTensor(layerPrefix + "_mlp_input", "output", mlpInputs_[i].id());
        // gate output
        dumpSingleTensor(layerPrefix + "_gate", "output", gateOutputs_[i].id());
        // topk output
        dumpSingleTensor(layerPrefix + "_topk", "output", topkOutputs_[i].id());
        // topk indices
        dumpSingleTensor(layerPrefix + "_topk_indices", "output", topkIndicesOutputs_[i].id());
        // init routing output (expandedX)
        dumpSingleTensor(layerPrefix + "_init_routing", "output", initRoutingOutputs_[i].id());
        // init routing row idx
        dumpSingleTensor(layerPrefix + "_init_routing_row_idx", "output", initRoutingRowIdxOutputs_[i].id());
        // init routing expert idx
        dumpSingleTensor(layerPrefix + "_init_routing_expert_idx", "output", initRoutingExpertIdxOutputs_[i].id());
        // compute expert tokens output
        dumpSingleTensor(layerPrefix + "_compute_expert_tokens", "output", computeExpertTokensOutputs_[i].id());
        // gmm up gate output
        dumpSingleTensor(layerPrefix + "_gmm_up_gate", "output", gmmUpGateOutputs_[i].id());
        // swiglu output
        dumpSingleTensor(layerPrefix + "_swiglu", "output", swigluOutputs_[i].id());
        // gmm down output
        dumpSingleTensor(layerPrefix + "_gmm_down", "output", gmmDownOutputs_[i].id());
        // finalize routing output (before all_reduce)
        dumpSingleTensor(layerPrefix + "_finalize", "output", finalizeOutputs_[i].id());
        // moe output (after all_reduce)
        dumpSingleTensor(layerPrefix + "_moe", "output", moeOutputs_[i].id());
        // reshape_and_cache_nd key cache output
        dumpSingleTensor(layerPrefix + "_k_cache_out", "output", kCacheOutTensors_[i].id());
        // reshape_and_cache_nd value cache output
        dumpSingleTensor(layerPrefix + "_v_cache_out", "output", vCacheOutTensors_[i].id());
    }

    // Dump model-level intermediate tensors
    dumpSingleTensor("input_ids", "output", inputIds_.id());
    dumpSingleTensor("embedding", "output", embedOutput_.id());
    dumpSingleTensor("fai", "output", faiOutput_.id());
    dumpSingleTensor("final_norm", "output", finalNormOutput_.id());
    dumpSingleTensor("lm_head_matmul", "output", lmHeadMatmulOutput_.id());
    dumpSingleTensor("all_gather", "output", allGatherOutput_.id());
}

// ============================================================================
// Tiling cache key computation
// ============================================================================

TilingCacheKey Qwen3Model::computeTilingCacheKey() const
{
    TilingCacheKey key;
    key.batchSize = static_cast<int32_t>(opsArgs_.batch_size);
    key.seqLen = static_cast<int32_t>(opsArgs_.seq_len);
    key.numBlocks = numBlocks_;
    key.maskType = maskType_;
    key.numTokens = static_cast<int32_t>(numTokens_);
    key.numLayers = static_cast<int32_t>(numHiddenLayers_);
    key.numHeads = static_cast<int32_t>(numHeads_);
    key.numKvHeads = static_cast<int32_t>(numKvHeads_);
    key.headDim = static_cast<int32_t>(headDim_);
    key.hiddenSize = static_cast<int32_t>(hiddenSize_);
    key.numExperts = static_cast<int32_t>(numExperts_);
    key.topK = static_cast<int32_t>(topK_);
    key.intermediateSize = static_cast<int32_t>(intermediateSize_);
    key.expertWeightDim = static_cast<int32_t>(opsArgs_.expert_weight_dim);
    key.vocabSize = static_cast<int32_t>(vocabSize_);
    key.maxPositionEmbeddings = static_cast<int32_t>(opsArgs_.max_position_embeddings);
    key.tpSize = tpSize_;
    key.staticScheduling = staticScheduling_;
    key.debugOutputMask = (extAddrs_.debugFai ? 1 : 0) | (extAddrs_.debugGate ? 2 : 0) |
                          (extAddrs_.debugTopk ? 4 : 0) | (extAddrs_.debugTopkIndices ? 8 : 0);
    // Hash layers_to_capture_ into the cache key so that models with different
    // capture configurations are not incorrectly reused from the model cache.
    {
        size_t h = 0;
        for (uint64_t idx : layers_to_capture_) {
            h ^= std::hash<uint64_t>{}(idx) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        key.layersToCaptureHash = h;
    }
    return key;
}

bool Qwen3Model::needsRebuild(const TilingCacheKey& newKey) const
{
    if (!isBuilt_) return true;
    return lastTilingKey_ != newKey;
}

// ============================================================================
// updateExternalAddrs: lightweight address update for decode reuse
// ============================================================================

mk::MErrorCode Qwen3Model::updateExternalAddrs(const ExternalAddrs& extAddrs)
{
    if (!isBuilt_ || !bufferMgr_) {
        mk_err("updateExternalAddrs called before build()");
        return mk::MErrorCode::ERR_INVALID_HANDLE;
    }

    // Buffer contents may change in place without changing the IO binding.
    if (extAddrs_ == extAddrs)
        return mk::MErrorCode::SUCCESS;

    try {
        // ── Dynamic tensors (address changes every decode step) ──
        // Only these 4 tensors have per-step address changes from the Python
        // scheduler: inputIds (new tensor), position (new tensor), slotMapping
        // (from out_cache_loc, allocator-issued each step), blockTables (new
        // indexed slice [:, ::page_size] // page_size each step).
        if (!inputIdsName_.empty()) {
            bufferMgr_->updateTensorAddress(inputIdsName_, (void *)extAddrs.inputIdsPtr);
        }

        for (int32_t i = 0; i < numHiddenLayers_; i++) {
            if (i < static_cast<int32_t>(positionNames_.size())) {
                bufferMgr_->updateTensorAddress(positionNames_[i], (void *)extAddrs.positionPtr);
            }
            if (i < static_cast<int32_t>(slotMappingNames_.size())) {
                bufferMgr_->updateTensorAddress(slotMappingNames_[i], (void *)extAddrs.slotMapping);
            }
            if (i < static_cast<int32_t>(blockTablesNames_.size())) {
                bufferMgr_->updateTensorAddress(blockTablesNames_[i], (void *)extAddrs.blockTables);
            }

            if (i < static_cast<int32_t>(kCacheNames_.size())) {
                bufferMgr_->updateTensorAddress(kCacheNames_[i], (void *)extAddrs.kCache[i]);
            }
            if (i < static_cast<int32_t>(vCacheNames_.size())) {
                bufferMgr_->updateTensorAddress(vCacheNames_[i], (void *)extAddrs.vCache[i]);
            }
            // kCacheOut and vCacheOut point to the same buffer as kCache/vCache (in-place write)
            if (i < static_cast<int32_t>(kCacheOutNames_.size())) {
                bufferMgr_->updateTensorAddress(kCacheOutNames_[i], (void *)extAddrs.kCache[i]);
            }
            if (i < static_cast<int32_t>(vCacheOutNames_.size())) {
                bufferMgr_->updateTensorAddress(vCacheOutNames_[i], (void *)extAddrs.vCache[i]);
            }
        }

        if (extAddrs.debugFai)
            bufferMgr_->updateTensorAddress(faiOutput_.id(), reinterpret_cast<void *>(extAddrs.debugFai));
        if (extAddrs.debugGate)
            bufferMgr_->updateTensorAddress(gateOutput_.id(), reinterpret_cast<void *>(extAddrs.debugGate));
        if (extAddrs.debugTopk)
            bufferMgr_->updateTensorAddress(topkOutput_.id(), reinterpret_cast<void *>(extAddrs.debugTopk));
        if (extAddrs.debugTopkIndices)
            bufferMgr_->updateTensorAddress(topkIndicesOutputs_.back().id(), reinterpret_cast<void *>(extAddrs.debugTopkIndices));
        // Re-bind all OpHandle IO pointers with the updated addresses
        bufferMgr_->bindOpHandles();

    } catch (const std::exception& e) {
        mk_err("updateExternalAddrs exception: %s", e.what());
        return mk::MErrorCode::ERR_MEM_INVALID_PTR;
    }
    ++staticRevision_;
    extAddrs_ = extAddrs;
    mk_debug("[updateExternalAddrs] Updated dynamic tensor addresses for %d layers + input_ids, re-bound OpHandles", numHiddenLayers_);
    return mk::MErrorCode::SUCCESS;
}

}  // namespace Mega
