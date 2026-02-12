//
// Created by j50054405 on 2025/10/29.
//
#include "op_reshape_cache.h"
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
template <typename DataType>
Result OpRunnerReshapeCache<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // prepare input data
    uint64_t dataType = 1;  // fp16
    int32_t numTokens = OpArgs.batch_size * OpArgs.seq_len;
    uint32_t tileNum = std::min(OpArgs.batch_size, numTokens);
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t blockSize = OpArgs.KVBlockSize;
    int32_t numBlocks = OpArgs.KVNumBlocks;

    int32_t headDim = embeddingSize;

    // reshape cache input & output
    void *keyOut = OpInput_[0], *value = OpInput_[1];
    void *keyCache = OpInput_[2], *valueCache = OpInput_[3], *slotMapping = OpInput_[4];

    // prepare reshape args
    ReshapeAndCacheTilingData reshape_cache_args_;
    std::vector<uint64_t> kShape{(uint64_t)numTokens, (uint64_t)kvHeads, (uint64_t)headDim};
    std::vector<uint64_t> vShape{(uint64_t)numTokens, (uint64_t)kvHeads, (uint64_t)headDim};
    if (tilingData_ == nullptr) {
        ReshapeAndCacheTilingND(keyOut, value, keyCache, valueCache, slotMapping, keyCache, valueCache, kShape, vShape,
                                dataType, tileNum, reshape_cache_args_, 0, (numHeads + kvHeads) * headDim,
                                headDim * kvHeads, (numHeads + kvHeads * 2) * headDim);

        auto reshape_cache_args = (ReshapeAndCacheTilingData *) malloc(sizeof(ReshapeAndCacheTilingData));
        *reshape_cache_args = reshape_cache_args_;
        tilingData_ = reshape_cache_args;
    }
    ReshapeAndCacheTilingData *reshape_cache_args = (ReshapeAndCacheTilingData *)tilingData_;

    auto inputKCacheNode = std::make_shared<InputNode>(layerId,
        keyCache, std::vector<int>{int(numBlocks) * int(blockSize) * int(headDim), int(kvHeads)});

    auto inputVCacheNode = std::make_shared<InputNode>(layerId,
        valueCache, std::vector<int>{int(numBlocks) * int(blockSize) * int(headDim), int(kvHeads)});

    auto inputSlotNode = std::make_shared<InputNode>(layerId, slotMapping, std::vector<int>{int(numTokens)});

    std::vector<std::vector<int>> outputShapes2 = {{int(numBlocks) * int(blockSize) * int(headDim), int(kvHeads)},
                                                   {int(numBlocks) * int(blockSize) * int(headDim), int(kvHeads)}};
    OpOutput_.push_back(keyCache);
    OpOutput_.push_back(valueCache);
    std::string op_path = "reshape_cache";
    auto reshapeCacheNode = std::make_shared<OpNode>(layerId,
        OpOutput_, OpType::Reshape,
        OpInput_, outputShapes2,
        tileNum,
        // std::vector<TileInfo>{TileInfo(int(numBlocks) * int(blockSize) * int(headDim) / tileNum, int(kvHeads)),
                            //   TileInfo(int(numBlocks) * int(blockSize) * int(headDim) / tileNum, int(kvHeads))},
        "reshape_and_cache_nd", OpArgs.OpPath[op_path].c_str(), reshape_cache_args, sizeof(*reshape_cache_args), 1);

    Converter.addInputNode(inputKCacheNode);
    Converter.addInputNode(inputVCacheNode);
    Converter.addInputNode(inputSlotNode);
    Converter.addOp(reshapeCacheNode);

    return 0;
}

template <typename DataType>
Result OpRunnerReshapeCache<DataType>::GenerateOutput()
{
    return 0;
}

template <typename DataType>
Result OpRunnerReshapeCache<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        int32_t numTokens = OpArgs.batch_size * OpArgs.seq_len;
        DUMP_INPUT(key, GetName(), 0, numTokens * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));
        DUMP_INPUT(value, GetName(), 1, numTokens * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));


        DUMP(key_cache, GetName(), 0, OpArgs.KVNumBlocks * OpArgs.KVBlockSize * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));
        DUMP(value_cache, GetName(), 1, OpArgs.KVNumBlocks * OpArgs.KVBlockSize * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;
}
template class OpRunnerReshapeCache<bfloat16>; // 实例化整个类
}