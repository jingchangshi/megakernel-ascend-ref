//
// Created by j50054405 on 2025/10/29.
//
#include "op_fai.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "data_pack.h"

#include "rope_tiling_data.h"
#include "rope_tiling.h"
#include "reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_tiling.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
#include "../fai/common_type.hpp"
#include "../fai/helper_func.hpp"
namespace Mega {

#define WORKSPACE_NUM 24

template <typename DataType>
Result OpRunnerFAI<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // prepare input data
    int32_t batch = OpArgs.batch_size;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t numTokens = OpArgs.batch_size * OpArgs.seq_len;

    int32_t headSize = embeddingSize;

    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    void *queryOut = OpInput_[0], *keyCacheOut = OpInput_[1], *valueCacheOut = OpInput_[2];
    void *maskDevice = OpInput_[3], *blockTableDevice = OpInput_[4];
    void *kvSeqDevice = OpInput_[5];
    GenerateOutput();
    void *oDevice = OpOutput_[0];
    void *qSeqDevice = OpWorkSpace_[0];

    void *sDevice = OpWorkSpace_[1];

    void *pDevice = OpWorkSpace_[2];

    void *oTempDevice = OpWorkSpace_[3];

    void *oUpdateDevice = OpWorkSpace_[4];

    void *tilingDevice = OpWorkSpace_[5];

    // uint32_t numSeqlenInTile = 128;

    uint32_t group = numHeads / kvHeads;
    // uint32_t numHeadsInTile = batch < 8 ? group : group * 2; // 每个batch切kvhead（4）个 或者 kvhead/2（2）个
    uint32_t numHeadsInTile = group * 2;

    if (tilingData_ == nullptr) {
        uint32_t tilingSize = sizeof(FATilingData);
        // 其实需要设定一个tiling key来区分，但是小batch下已有方案更好
        // uint32_t numHTilePerGroup = (group + numHeadsInTile - 1) / numHeadsInTile;
        // uint32_t numHTilePerGroup = (numHeadsInTile + group - 1) / group;
        uint32_t kvHeadsInTile = (numHeadsInTile + group - 1) / group;
        // uint32_t numSeqlenTilesTotal = (qSeqlen + numSeqlenInTile - 1) / numSeqlenInTile;
        FAInfo faInfo;
        // faInfo.numSeqlenTilesTotal = numSeqlenTilesTotal;
        faInfo.numTokens = numTokens;
        faInfo.numHeads = numHeadsInTile;
        faInfo.numHeadsTotal = numHeads;
        faInfo.embeddingSize = embeddingSize;
        faInfo.numBlocks = numBlocks;
        faInfo.blockSize = blockSize;
        faInfo.kvHeads = kvHeadsInTile;
        faInfo.kvHeadsTotal = kvHeads;
        faInfo.batch = batch;
        faInfo.maskType = static_cast<MaskType>(maskType);
        FATilingData faTilingData;

        FAInferTiling::GetFATilingParam(faInfo, WORKSPACE_NUM, faTilingData, 0);

        void *tilingHost = reinterpret_cast<void *>(&faTilingData);

        ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

        // fai_args args_{queryOut, keyCacheOut, valueCacheOut, oDevice,
        //                maskDevice, blockTableDevice, qSeqDevice, kvSeqDevice,
        //                sDevice, pDevice, oTempDevice, oUpdateDevice,
        //                tilingDevice, numHeadsInTile, kvHeadsInTile, (uint64_t) embeddingSize, numSeqlenInTile,
        //                numHTilePerGroup, (uint64_t) batch,
        //                (uint64_t) numHeads};

        fai_args args_{queryOut, keyCacheOut, valueCacheOut, oDevice,
                        maskDevice, blockTableDevice, qSeqDevice, kvSeqDevice,
                        sDevice, pDevice, oTempDevice, oUpdateDevice,
                        tilingDevice, numHeadsInTile, kvHeadsInTile, 
                        (uint64_t)embeddingSize, (uint64_t)batch,
                        (uint64_t)numHeads, OpArgs.seq_len};

        auto args = (fai_args *) malloc(sizeof(fai_args));
        *args = args_;
        tilingData_ = args;
    }
    fai_args *args = (fai_args *)tilingData_;

    std::string op_path = "tiled_fai_op";
    auto faiNode = std::make_shared<OpNode>(layerId,
        OpOutput_, OpType::FlashAttention,                       // output
        std::vector<void *>{queryOut, keyCacheOut, valueCacheOut},                                   // input
        std::vector<std::vector<int>>{{int(numTokens), int(numHeads), int(embeddingSize)}},          // output shape
        int((numHeads + numHeadsInTile - 1) / numHeadsInTile) * batch,
        // std::vector<TileInfo>{TileInfo({int(numTokens), int(numHeadsInTile), int(embeddingSize)})},  // tile info
        "tiled_fai", OpArgs.OpPath[op_path].c_str(), args, sizeof(fai_args), 2);

    Converter.addOp(faiNode);

    //OpOutput_.push_back(oDevice);

    return 0;
}

template <typename DataType>
Result OpRunnerFAI<DataType>::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerFAI GenerateOutput" << std::endl;
        int32_t batch = OpArgs.batch_size;
        int32_t numTokens = OpArgs.batch_size * OpArgs.seq_len;
        int32_t numHeads = OpArgs.num_head;
        int32_t kvHeads = OpArgs.kvHeads;
        int32_t embeddingSize = OpArgs.head_dim;
        uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);

        std::vector<int32_t> host_q_seq (batch, (int32_t)OpArgs.seq_len);  // batch为1的场景 24
        void *qSeqDevice;
        allocateTensor(host_q_seq, qSeqDevice, batch);
        ACL_CHECK(aclrtMemcpy(qSeqDevice, batch * sizeof(int32_t), host_q_seq.data(), batch * sizeof(int32_t),
                              ACL_MEMCPY_HOST_TO_DEVICE));
        // prepare attn args
        uint64_t mm1OutSize = WORKSPACE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
        uint64_t smOnlineOutSize = WORKSPACE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3;
        uint64_t mm2OutSize = WORKSPACE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
        uint64_t UpdateSize = WORKSPACE_NUM * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
        uint64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;

        uint8_t *sDevice;
        ACL_CHECK(aclrtMalloc((void **)(&sDevice), mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
        uint8_t *pDevice;
        ACL_CHECK(aclrtMalloc((void **)(&pDevice), smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
        uint8_t *oTempDevice;
        ACL_CHECK(aclrtMalloc((void **)(&oTempDevice), mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
        uint8_t *oUpdateDevice;
        ACL_CHECK(aclrtMalloc((void **)(&oUpdateDevice), UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));

        uint8_t *oDevice{nullptr};
        ACL_CHECK(aclrtMalloc((void **)(&oDevice), qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));

        uint8_t *tilingDevice;
        ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), sizeof(FATilingData), ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(oDevice);
        OpWorkSpace_.push_back(qSeqDevice);
        OpWorkSpace_.push_back(sDevice);
        OpWorkSpace_.push_back(pDevice);
        OpWorkSpace_.push_back(oTempDevice);
        OpWorkSpace_.push_back(oUpdateDevice);
        OpWorkSpace_.push_back(tilingDevice);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
//        std::cout << "OpRunnerFAI GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerFAI<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        int32_t numTokens = OpArgs.batch_size * OpArgs.seq_len;
        DUMP_INPUT(input_q, GetName(), 0, numTokens * OpArgs.num_head * OpArgs.head_dim * sizeof(DataType));

        DUMP(output, GetName(), 0, numTokens * OpArgs.num_head * OpArgs.head_dim * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;
}
template class OpRunnerFAI<bfloat16>; // 实例化整个类
}