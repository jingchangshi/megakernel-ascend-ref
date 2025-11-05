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
#include "fai_tiling.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
#include "../fai/common_type.hpp"
#include "../fai/helper_func.hpp"
namespace Mega {
Result OpRunnerFAI::Build(OpGraphTileConverter &Converter)
{
    // prepare input data
    int32_t batch = 1;
    int32_t qSeqlen = OpArgs.num_token;
    int32_t kvSeqlen = OpArgs.num_token;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t blockSize = 128;
    int32_t maskType = 1;
    int32_t numBlocks = 128;
    int32_t numTokens = OpArgs.num_token;

    int32_t headSize = embeddingSize;

    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint32_t tilingSize = sizeof(FAInferTiling::FATilingData);

    std::string dataPath = OpArgs.DataPath;

    // fai input & output
    std::vector<int64_t> host_q_seq = {(int64_t)numTokens};  // batch为1的场景 24
    std::vector<int64_t> host_kv_seq = {(int64_t)kvSeqlen};  // batch为1的场景 512
    std::vector<fp16_t> host_mask(1024 * 1024);
    std::vector<int32_t> host_block_table(numBlocks);  // 128
    void *queryOut = OpInput_[0], *keyCacheOut = OpInput_[1], *valueCacheOut = OpInput_[2];
    void *qSeqDevice, *kvSeqDevice;
    void *maskDevice, *blockTableDevice;
    allocateTensor(host_q_seq, qSeqDevice, batch);
    allocateTensor(host_kv_seq, kvSeqDevice, batch);
    allocateTensor(host_mask, maskDevice, 1024 * 1024);
    allocateTensor(host_block_table, blockTableDevice, numBlocks);
    ACL_CHECK(aclrtMemcpy(qSeqDevice, batch * sizeof(int64_t), host_q_seq.data(), batch * sizeof(int64_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, batch * sizeof(int64_t), host_kv_seq.data(), batch * sizeof(int64_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    readFile(dataPath + "/mask.bin", host_mask.data(), host_mask.size() * sizeof(fp16_t));
    for (int i = 0; i < host_mask.size(); ++i) {
        fp16_t *ptr = host_mask.data();
        bfloat16 tmp = (bfloat16)host_mask[i];
        ((bfloat16 *)ptr)[i] = tmp;
    }
    copyTensorH2D(host_mask, maskDevice);
    readFile(dataPath + "/block_table.bin", host_block_table.data(), host_block_table.size() * sizeof(int32_t));
    copyTensorH2D(host_block_table, blockTableDevice);

    // prepare attn args
    uint64_t mm1OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t smOnlineOutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3;
    uint64_t mm2OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t UpdateSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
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
    ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    void *tilingHost = nullptr;
    ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));

    uint32_t numHeadsInTile = 4;
    uint32_t group = numHeads / kvHeads;
    uint32_t numHTilePerGroup = (group + numHeadsInTile - 1) / numHeadsInTile;
    uint32_t kvHeadsInTile = (numHeadsInTile + group - 1) / group;
    uint32_t numSeqlenInTile = 128;
    uint32_t numSeqlenTilesTotal = (qSeqlen + numSeqlenInTile - 1) / numSeqlenInTile;
    FAInferTiling::FAInfo faInfo;
    faInfo.numSeqlenTilesTotal = numSeqlenTilesTotal;
    faInfo.numTokens = numTokens;
    faInfo.numHeads = numHeadsInTile;
    faInfo.numHeadsTotal = numHeads;
    faInfo.embeddingSize = embeddingSize;
    faInfo.numBlocks = numBlocks;
    faInfo.blockSize = blockSize;
    faInfo.kvHeads = kvHeadsInTile;
    faInfo.kvHeadsTotal = kvHeads;
    faInfo.batch = batch;
    faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
    faInfo.qSeqlenList = reinterpret_cast<int64_t *>(host_q_seq.data());
    faInfo.kvSeqlenList = reinterpret_cast<int64_t *>(host_kv_seq.data());

    FAInferTiling::FATilingData faTilingData;

    FAInferTiling::GetFATilingParam(faInfo, 20, faTilingData);

    tilingHost = reinterpret_cast<void *>(&faTilingData);

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    fai_args args_{queryOut,       keyCacheOut,      valueCacheOut, oDevice,
                   maskDevice,     blockTableDevice, qSeqDevice,    kvSeqDevice,
                   sDevice,        pDevice,          oTempDevice,   oUpdateDevice,
                   tilingDevice,   numHeadsInTile,   kvHeadsInTile, (uint32_t)embeddingSize,
                   numSeqlenInTile};

    auto args = (fai_args *)malloc(sizeof(fai_args));
    *args = args_;

    auto faiNode = std::make_shared<OpNode>(
        std::vector<void *>{oDevice},                                                                // output
        std::vector<void *>{queryOut, keyCacheOut, valueCacheOut},                                   // input
        std::vector<std::vector<int>>{{int(numTokens), int(numHeads), int(embeddingSize)}},          // output shape
        int((numHeads + numHeadsInTile - 1) / numHeadsInTile),
        // std::vector<TileInfo>{TileInfo({int(numTokens), int(numHeadsInTile), int(embeddingSize)})},  // tile info
        "tiled_fai", "tiled_fai_op.o", args, sizeof(fai_args), 2);

    Converter.addOp(faiNode);

    OpOutput_.push_back(oDevice);

    return 0;
}
}

Mega::Result Mega::OpRunnerFAI::GenerateOutput()
{
    return 0;
}
