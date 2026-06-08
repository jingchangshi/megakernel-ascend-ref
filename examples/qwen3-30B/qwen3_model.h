#pragma once

#include <map>
#include <string>
#include <memory>
#include <vector>
#include <cstdint>

#include <acl/acl.h>
#include "atrt/atrt.h"
#include "util/error_code.h"
#include "common/model_args.h"
#include "common/data_type.h"
#include "common/communication.h"

namespace mk::callbacks {
struct SkipInactiveCtx;
}

namespace Mega {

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
    };

    struct ForwardArgs {
        uint64_t hiddenStatesPtr;  // output buffer (D2D copy target)
        DumpInfo dumpInfo;
        bool checkAccuracy;
    };

    Qwen3Model(const std::map<std::string, int32_t>& modelArgs, int32_t aicpuDim, int32_t qSeqLens, int32_t deviceId,
               aclrtStream stream, const std::string& libcbPath, const std::string& megaHome,
               int32_t tpSize, int32_t rankId, int32_t numBlocks, int32_t maskType, mk::GraphCache *planCache);

    mk::MErrorCode build(const std::map<std::string, int64_t>& weights, const ExternalAddrs& extAddrs);
    mk::MErrorCode forward(const ForwardArgs& args);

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

    // Framework objects
    std::shared_ptr<mk::GraphBuilder> gb_;
    std::shared_ptr<mk::LaunchPlan<mk::callbacks::SkipInactiveCtx>> plan_;
    std::shared_ptr<mk::BufferManager<mk::callbacks::SkipInactiveCtx>> bufferMgr_;

    // GraphTensors needed across build functions
    mk::GraphTensor outputTensor_;
    mk::GraphTensor layerResidual_;
    mk::GraphTensor faiOutput_;
    mk::GraphTensor gateOutput_;
    mk::GraphTensor topkOutput_;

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
