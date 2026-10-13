#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <acl/acl.h>

#include "blade.h"
#include "common/communication.h"
#include "common/data_type.h"
#include "common/model_args.h"
#include "error_code.h"
#include "launch_plan/static_schedule.h"
#include "launch_plan/static_tuning.h"

namespace mk::callbacks {
struct SkipInactiveCtx;
}

namespace Mega {

// Tiling cache key: captures all model config parameters that determine the
// LaunchPlan (tile graph, tiling data, memory plan).  When the key matches a
// previously built plan, we can skip the expensive buildGraph + compilePlan +
// allocateBuffers pipeline and only update the per-decode-step external tensor
// addresses.
struct TilingCacheKey {
    int32_t batchSize{0};
    int32_t seqLen{0};
    int32_t numBlocks{0};
    int32_t maskType{0};
    int32_t numTokens{0};   // batchSize * seqLen
    int32_t numLayers{0};
    int32_t numHeads{0};
    int32_t numKvHeads{0};
    int32_t headDim{0};
    int32_t hiddenSize{0};
    int32_t numExperts{0};
    int32_t topK{0};
    int32_t intermediateSize{0};
    int32_t expertWeightDim{0};
    int32_t vocabSize{0};
    int32_t maxPositionEmbeddings{0};
    int32_t tpSize{0};
    size_t layersToCaptureHash{0};  // distinguishes models with different capture configs
    bool staticScheduling{false};
    uint32_t debugOutputMask{0};

    bool operator==(const TilingCacheKey& o) const {
        return batchSize == o.batchSize && seqLen == o.seqLen &&
               numBlocks == o.numBlocks && maskType == o.maskType &&
               numTokens == o.numTokens && numLayers == o.numLayers &&
               numHeads == o.numHeads && numKvHeads == o.numKvHeads &&
               headDim == o.headDim && hiddenSize == o.hiddenSize &&
               numExperts == o.numExperts && topK == o.topK &&
               intermediateSize == o.intermediateSize &&
               expertWeightDim == o.expertWeightDim &&
               vocabSize == o.vocabSize &&
               maxPositionEmbeddings == o.maxPositionEmbeddings &&
               tpSize == o.tpSize &&
               layersToCaptureHash == o.layersToCaptureHash && staticScheduling == o.staticScheduling &&
               debugOutputMask == o.debugOutputMask;
    }
    bool operator!=(const TilingCacheKey& o) const { return !(*this == o); }

    // Simple hash for unordered_map usage
    size_t hash() const {
        size_t h = 0;
        auto mix = [&](int32_t v) { h ^= std::hash<int32_t>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        auto mixU64 = [&](size_t v) { h ^= std::hash<size_t>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        mix(batchSize); mix(seqLen); mix(numBlocks); mix(maskType);
        mix(numTokens); mix(numLayers); mix(numHeads); mix(numKvHeads);
        mix(headDim); mix(hiddenSize); mix(numExperts); mix(topK);
        mix(intermediateSize); mix(expertWeightDim); mix(vocabSize);
        mix(maxPositionEmbeddings); mix(tpSize);
        mixU64(layersToCaptureHash);
        const uint32_t executionFlags = (staticScheduling ? 16U : 0U) | debugOutputMask;
        if (executionFlags)
            mix(executionFlags);
        return h;
    }
};

class Qwen3Model {
public:
    // External tensor addresses — must be provided at build time
    struct ExternalAddrs {
        uint64_t inputIdsPtr;
        uint64_t positionPtr;
        uint64_t sinCosPtr;
        uint64_t slotMapping;
        uint64_t blockTables;
        uint64_t qSeqLen;
        uint64_t kvSeqLen;
        uint64_t mask;
        std::vector<uint64_t> kCache;
        std::vector<uint64_t> vCache;
        std::vector<uint64_t> auxHiddenStates;
        uint64_t debugFai{0}, debugGate{0}, debugTopk{0}, debugTopkIndices{0};

        bool operator==(const ExternalAddrs &o) const {
            return std::tie(inputIdsPtr, positionPtr, sinCosPtr, slotMapping, blockTables,
                       qSeqLen, kvSeqLen, mask, kCache, vCache, auxHiddenStates,
                       debugFai, debugGate, debugTopk, debugTopkIndices) ==
                   std::tie(o.inputIdsPtr, o.positionPtr, o.sinCosPtr, o.slotMapping, o.blockTables,
                       o.qSeqLen, o.kvSeqLen, o.mask, o.kCache, o.vCache, o.auxHiddenStates,
                       o.debugFai, o.debugGate, o.debugTopk, o.debugTopkIndices);
        }
    };

    struct DumpInfo {
        uint64_t faiOutput = 0;
        uint64_t gateOutputPtr = 0;
        uint64_t topkOutputPtr = 0;
        uint64_t sortedScalesPtr = 0;
        uint64_t expandedXPtr = 0;
        uint64_t expandedExpertIdxPtr = 0;
        uint64_t expandedRowIdxPtr = 0;
        uint64_t groupListPtr = 0;
        // Per-layer tensor pointers (arrays of size numHiddenLayers_)
        std::vector<uint64_t> qkvOutputPtrs;
        std::vector<uint64_t> oProjOutputPtrs;
        std::vector<uint64_t> mlpInputPtrs;
        std::vector<uint64_t> gmmUpGateOutputPtrs;
        std::vector<uint64_t> swigluOutputPtrs;
        std::vector<uint64_t> gmmDownOutputPtrs;
        std::vector<uint64_t> initRoutingOutputPtrs;
        std::vector<uint64_t> initRoutingRowIdxPtrs;
        std::vector<uint64_t> initRoutingExpertIdxPtrs;
        std::vector<uint64_t> topkIndicesPtrs;
        std::vector<uint64_t> computeExpertTokensOutputPtrs;
        // Model-level tensor pointers
        uint64_t finalNormOutputPtr = 0;
        uint64_t lmHeadOutputPtr = 0;
        // --- Newly added dump pointers for missing operators ---
        // Model-level (single instance)
        uint64_t embedOutputPtr = 0;                // gather_v2 embedding output [numTokens, hiddenSize] bf16
        // Per-layer tensor pointers (arrays of size numHiddenLayers_)
        std::vector<uint64_t> inputLayernormOutputPtrs;    // rms_norm (layer 0) / add_rms_norm y output (layer 1+)
        std::vector<uint64_t> qNormOutputPtrs;             // q_norm rms_norm output [numTokens, qSize] bf16
        std::vector<uint64_t> kNormOutputPtrs;             // k_norm rms_norm output [numTokens, kvSize] bf16
        std::vector<uint64_t> qRopeOutputPtrs;             // rope query output [numTokens, qSize] bf16
        std::vector<uint64_t> kRopeOutputPtrs;             // rope key output [numTokens, kvSize] bf16
        std::vector<uint64_t> attnAllReduceOutputPtrs;     // all_reduce after o_proj [numTokens, hiddenSize] bf16
        std::vector<uint64_t> postAttnAddRmsNormOutputPtrs; // post-attention add_rms_norm y output [numTokens, hiddenSize] bf16
        std::vector<uint64_t> finalizeRoutingOutputPtrs;   // moe_finalize_routing_v2 output [numTokens, hiddenSize] bf16
        std::vector<uint64_t> moeAllReduceOutputPtrs;      // all_reduce after finalize_routing [numTokens, hiddenSize] bf16
        std::vector<uint64_t> kCacheOutPtrs;               // reshape_and_cache_nd key cache output [numSlots*headDim, numKvHeads] bf16
        std::vector<uint64_t> vCacheOutPtrs;               // reshape_and_cache_nd value cache output [numSlots*headDim, numKvHeads] bf16
        // Model-level single instance
        uint64_t allGatherOutputPtr = 0;             // all_gather after lm_head matmul [numTokens, vocabSize] bf16
        uint64_t inputIdsPtr = 0;                    // input_ids [numTokens] i32
    };

    struct ForwardArgs {
        uint64_t hiddenStatesPtr;  // output buffer (D2D copy target)
        DumpInfo dumpInfo;
        bool checkAccuracy;
        bool refreshCtx;
        std::string dumpDir;  // base directory for dumping tensors to files
    };

    Qwen3Model(const std::map<std::string, int32_t>& modelArgs, int32_t aicpuDim, int32_t qSeqLens, int32_t deviceId,
               aclrtStream stream, const std::string& libcbPath, const std::string& megaHome,
               int32_t tpSize, int32_t rankId, int32_t numBlocks, int32_t maskType, std::vector<uint64_t> &layers_to_capture, mk::GraphCache *planCache, bool staticScheduling);
    ~Qwen3Model();

    mk::MErrorCode build(const std::map<std::string, int64_t>& weights, const ExternalAddrs& extAddrs);
    mk::MErrorCode forward(const ForwardArgs& args);
    mk::StaticTuningResult warmupStatic();
    mk::StaticTuningResult staticTuningResult() const { return staticTuning_; }

    /// Update only the per-decode-step external tensor addresses (inputIds,
    /// position, slotMapping, blockTables, qSeqLen, kvSeqLen, mask, kCache,
    /// vCache) in the BufferManager and re-bind OpHandles.  This avoids
    /// the expensive rebuild of GraphBuilder + LaunchPlanner + BufferManager
    /// when the model topology and tiling are unchanged.
    mk::MErrorCode updateExternalAddrs(const ExternalAddrs& extAddrs);

    /// Check whether the model has been built (at least once).
    bool isBuilt() const { return isBuilt_; }

    /// Compute the tiling cache key for the current model config.
    /// The key captures all parameters that determine the LaunchPlan output.
    TilingCacheKey computeTilingCacheKey() const;

    /// Check if the model needs a full rebuild for the given config,
    /// or if updateExternalAddrs is sufficient.
    bool needsRebuild(const TilingCacheKey& newKey) const;

    // Output device pointers from last forward() call — for D2H when D2D copy is skipped
    struct OutputPtrs {
        uint64_t outputDevPtr = 0;      // finalize_routing output [num_tokens, hidden_size]
        uint64_t faiDevPtr = 0;         // FAI output [num_tokens, num_heads, head_dim]
        uint64_t gateDevPtr = 0;        // gate_proj output [num_tokens, num_experts]
        uint64_t topkDevPtr = 0;        // topk weights output [num_tokens, topK]
        size_t outputBytes = 0;
        size_t faiBytes = 0;
        size_t gateBytes = 0;
        size_t topkBytes = 0;
    };
    const OutputPtrs& getLastOutputPtrs() const { return lastOutputPtrs_; }

    void DumpOpHandles(int rankId);

private:
    mk::MErrorCode buildGraph();
    mk::MErrorCode compilePlan();
    mk::MErrorCode allocateBuffers();

    // Graph building — model-level
    mk::GraphTensor buildEmbedding();

    // Graph building — per-layer (pass GraphTensors in/out)
    mk::GraphTensor buildDecoderLayer(int32_t layerId, const mk::GraphTensor& hiddenInput);
    mk::GraphTensor buildSelfAttention(int32_t layerId, const mk::GraphTensor& inputTensor);
    mk::GraphTensor buildMoeMLP(int32_t layerId, const mk::GraphTensor& mlpInput, const mk::GraphTensor& residual);
    mk::GraphTensor buildMoeSparseMoeBlock(int32_t layerId, const mk::GraphTensor& gateOutput,
                                            const mk::GraphTensor& mlpInput, const mk::GraphTensor& residual);
    mk::GraphTensor buildLMHead(const mk::GraphTensor& mlpOutput, const mk::GraphTensor& residual);

    // External addresses (set at build time)
    ExternalAddrs extAddrs_;

    // Model config
    ModelArgs opsArgs_;
    int32_t deviceId_;
    aclrtStream stream_;
    std::string libcbPath_;
    std::string megaHome_;
    int32_t aicpuDim_;
    int32_t qSeqLens_;

    // TP config
    int32_t tpSize_;
    int32_t rankId_;

    // KV cache config
    int32_t numBlocks_;
    int32_t maskType_;

    // Maximum context length for FAI workspace sizing — derived from max_position_embeddings
    int32_t maxContextLen_;

    // Dimensions (matching Python Qwen3MoeAttention attributes)
    int64_t vocabSize_, hiddenSize_, numTokens_;
    int64_t numHeads_, numKvHeads_, headDim_;
    int64_t qSize_, kvSize_, qkvSize_;  // qSize = numHeads*headDim, kvSize = numKvHeads*headDim
    int64_t intermediateSize_, numExperts_, topK_;
    int64_t numHiddenLayers_;
    int32_t numLayersBuilt_;
    uint32_t preLayerOpNum_{0};
    uint32_t layerOpNum_{0};
    uint32_t postLayerOpNum_{0};

    std::vector<uint64_t> layers_to_capture_;

    // Tensor names for captured layer outputs (for updateExternalAddrs)
    std::vector<std::string> capturedLayerTensorNames_;

    // Index into layers_to_capture_ during buildGraph(); reset in buildGraph()
    int32_t capturedLayerIdx_{0};

    // Framework objects
    std::shared_ptr<mk::GraphBuilder> gb_;
    std::shared_ptr<mk::LaunchPlan<mk::callbacks::SkipInactiveCtx>> plan_;
    std::shared_ptr<mk::BufferManager<mk::callbacks::SkipInactiveCtx>> bufferMgr_;
    bool staticScheduling_{false};
    uint64_t staticRevision_{0};
    mk::StaticSchedule staticSchedule_;
    bool staticTuned_{false};
    mk::StaticTuningResult staticTuning_;
    std::vector<uint8_t> staticCbCtx_;

    // GraphTensors needed across build functions
    mk::GraphTensor outputTensor_;
    mk::GraphTensor layerResidual_;
    mk::GraphTensor faiOutput_;
    mk::GraphTensor gateOutput_;
    mk::GraphTensor topkOutput_;

    mk::GraphTensor inputIds_;                       // input_ids [numTokens] i32 (for dump)
    // Newly added GraphTensors for missing operator dumps
    mk::GraphTensor embedOutput_;                    // gather_v2 embedding output
    mk::GraphTensor allGatherOutput_;                // all_gather after lm_head matmul

    // Per-layer GraphTensors for intermediate tensor storage
    std::vector<mk::GraphTensor> qkvOutputs_;
    std::vector<mk::GraphTensor> oProjOutputs_;
    std::vector<mk::GraphTensor> mlpInputs_;
    std::vector<mk::GraphTensor> gmmUpGateOutputs_;
    std::vector<mk::GraphTensor> swigluOutputs_;
    std::vector<mk::GraphTensor> gmmDownOutputs_;
    std::vector<mk::GraphTensor> gateOutputs_;
    std::vector<mk::GraphTensor> topkOutputs_;
    std::vector<mk::GraphTensor> initRoutingOutputs_;
    std::vector<mk::GraphTensor> initRoutingRowIdxOutputs_;
    std::vector<mk::GraphTensor> initRoutingExpertIdxOutputs_;
    std::vector<mk::GraphTensor> topkIndicesOutputs_;
    std::vector<mk::GraphTensor> computeExpertTokensOutputs_;
    std::vector<mk::GraphTensor> moeOutputs_;
    std::vector<mk::GraphTensor> finalizeOutputs_;

    // Newly added per-layer GraphTensors for missing operator dumps
    std::vector<mk::GraphTensor> inputLayernormOutputs_;     // rms_norm (layer 0) / add_rms_norm y (layer 1+)
    std::vector<mk::GraphTensor> qNormOutputs_;              // q_norm rms_norm output
    std::vector<mk::GraphTensor> kNormOutputs_;              // k_norm rms_norm output
    std::vector<mk::GraphTensor> qRopeOutputs_;              // rope query output
    std::vector<mk::GraphTensor> kRopeOutputs_;              // rope key output
    std::vector<mk::GraphTensor> attnAllReduceOutputs_;      // all_reduce after o_proj
    std::vector<mk::GraphTensor> postAttnAddRmsNormOutputs_; // post-attention add_rms_norm y output

    // Model-level GraphTensors
    mk::GraphTensor finalNormOutput_;
    mk::GraphTensor lmHeadMatmulOutput_;

public:
    // Dump tensors to files method
    void dumpTensorsToFiles(const std::string& dumpDir);

    // GraphTensors for reshape_and_cache outputs (to get names for updateTensorAddress)
    std::vector<mk::GraphTensor> kCacheOutTensors_;
    std::vector<mk::GraphTensor> vCacheOutTensors_;

    // ── Op context: only stores opIds for forward() access ──
    struct AttnOps {
        int32_t faiId = -1;
        int32_t addRmsNormId = -1;
    };

    struct MoeOps {
        int32_t gateId = -1;
        int32_t topkId = -1;
        int32_t initRoutingId = -1;
        int32_t computeExpertTokensId = -1;
        int32_t gmmUpGateId = -1;
        int32_t swigluId = -1;
        int32_t gmmDownId = -1;
        int32_t finalizeRoutingId = -1;
    };

    AttnOps attnOps_;
    MoeOps moeOps_;

    // Weight cache (device pointers from Python side)
    std::map<std::string, bfloat16*> weightCache_;

    // ── Tiling cache state ──
    bool isBuilt_{false};
    TilingCacheKey lastTilingKey_;  // key of the last successful build()

    // Name lists for per-decode-step external tensors that need address updates.
    // Populated during buildGraph() so updateExternalAddrs() can iterate quickly.
    // ── Per-layer dynamic tensor names (one entry per layer) ──
    std::vector<std::string> positionNames_;       // e.g. "layers.0.self_attn.position"
    std::vector<std::string> sinCosNames_;         // e.g. "layers.0.self_attn.cos_sin_cache"
    std::vector<std::string> slotMappingNames_;     // e.g. "layers.0.self_attn.slot_mapping"
    std::vector<std::string> blockTablesNames_;     // e.g. "layers.0.self_attn.fai_block_tables"
    std::vector<std::string> qSeqLenNames_;         // e.g. "layers.0.self_attn.fai_q_seq"
    std::vector<std::string> kvSeqLenNames_;        // e.g. "layers.0.self_attn.fai_kv_seq"
    std::vector<std::string> maskNames_;            // e.g. "layers.0.self_attn.fai_mask"
    std::vector<std::string> kCacheNames_;          // e.g. "layers.0.self_attn.k_cache"
    std::vector<std::string> vCacheNames_;          // e.g. "layers.0.self_attn.v_cache"
    std::vector<std::string> kCacheOutNames_;       // e.g. "layers.0.self_attn.k_cache_out"
    std::vector<std::string> vCacheOutNames_;       // e.g. "layers.0.self_attn.v_cache_out"
    // ── Model-level dynamic tensor names (single instance) ──
    std::string inputIdsName_;   // "input_ids"

    // Output device pointers from last forward() call
    OutputPtrs lastOutputPtrs_;
#ifdef ENABLE_PLATFORM_A3
    uint64_t aicCoreNum_ = 24;
#else
    uint64_t aicCoreNum_ = 20;
#endif
    uint8_t *groupList_g_ = nullptr;
    void *g_allReduceBuffer = nullptr;
    void *g_moeAllReduceBuffer = nullptr;
    void *g_zerosBuffer = nullptr;
    mk::GraphCache *planCache = nullptr;
};

}  // namespace Mega
