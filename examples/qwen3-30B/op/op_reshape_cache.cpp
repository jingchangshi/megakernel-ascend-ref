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
Result OpRunnerReshapeCache::Build(OpGraphTileConverter &Converter)
{
    // prepare input data
    uint64_t dataType = 1;  // fp16
    uint32_t tileNum = OpArgs.num_token < 8 ? OpArgs.num_token : 8;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t blockSize = 128;
    int32_t numBlocks = 128;
    int32_t numTokens = OpArgs.num_token;

    int32_t headSize = embeddingSize;

    std::string dataPath = OpArgs.DataPath;

    // reshape cache input & output
    std::vector<fp16_t> host_value(numTokens * kvHeads * headSize);
    std::vector<fp16_t> host_key_cache(numBlocks * blockSize * kvHeads * headSize);
    std::vector<fp16_t> host_value_cache(numBlocks * blockSize * kvHeads * headSize);
    std::vector<int32_t> host_slot_mapping(numTokens);
    void *keyOut = OpInput_[0], *value = OpInput_[1];
    void *keyCache, *valueCache, *slotMapping, *keyCacheOut, *valueCacheOut;
    allocateTensor(host_key_cache, keyCache, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_value_cache, valueCache, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_slot_mapping, slotMapping, numTokens);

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
    readFile(dataPath + "/slot_mapping.bin", host_slot_mapping.data(), host_slot_mapping.size() * sizeof(int32_t));
    copyTensorH2D(host_slot_mapping, slotMapping);

    std::vector<bfloat16> host_key_cache_out(numBlocks * blockSize * kvHeads * headSize);
    std::vector<bfloat16> host_value_cache_out(numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_key_cache_out, keyCacheOut, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_value_cache_out, valueCacheOut, numBlocks * blockSize * kvHeads * headSize);
    fill_random<bfloat16>(host_key_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_cache_out, keyCacheOut);
    fill_random<bfloat16>(host_value_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_value_cache_out, valueCacheOut);

    // prepare reshape args
    ReshapeAndCacheTilingData reshape_cache_args_;
    std::vector<uint64_t> kShape{(uint64_t)numTokens, (uint64_t)headSize, (uint64_t)kvHeads};
    std::vector<uint64_t> vShape{(uint64_t)numTokens, (uint64_t)headSize, (uint64_t)kvHeads};
    ReshapeAndCacheTilingND(keyOut, value, keyCache, valueCache, slotMapping, keyCacheOut, valueCacheOut, kShape,
                            vShape, dataType, tileNum, reshape_cache_args_, 0, (numHeads + kvHeads) * headSize,
                            headSize * kvHeads, (numHeads + kvHeads * 2) * headSize);

    auto reshape_cache_args = (ReshapeAndCacheTilingData *)malloc(sizeof(ReshapeAndCacheTilingData));
    *reshape_cache_args = reshape_cache_args_;

    auto inputKCacheNode = std::make_shared<InputNode>(
        keyCache, std::vector<int>{int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)});

    auto inputVCacheNode = std::make_shared<InputNode>(
        valueCache, std::vector<int>{int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)});

    auto inputSlotNode = std::make_shared<InputNode>(slotMapping, std::vector<int>{int(numTokens)});

    std::vector<std::vector<int>> outputShapes2 = {{int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)},
                                                   {int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)}};

    auto reshapeCacheNode = std::make_shared<OpNode>(
        std::vector<void *>{keyCacheOut, valueCacheOut}, /*OpType::ReshapeCache,*/
        std::vector<void *>{keyOut, value, keyCache, valueCache, slotMapping}, outputShapes2,
        tileNum,
        // std::vector<TileInfo>{TileInfo(int(numBlocks) * int(blockSize) * int(headSize) / tileNum, int(kvHeads)),
                            //   TileInfo(int(numBlocks) * int(blockSize) * int(headSize) / tileNum, int(kvHeads))},
        "reshape_and_cache_nd", "reshape_cache.o", reshape_cache_args, sizeof(*reshape_cache_args), 1);

    Converter.addInputNode(inputKCacheNode);
    Converter.addInputNode(inputVCacheNode);
    Converter.addInputNode(inputSlotNode);
    Converter.addOp(reshapeCacheNode);

    OpOutput_.push_back(keyCacheOut);
    OpOutput_.push_back(valueCacheOut);

    return 0;
}

    Result OpRunnerReshapeCache::GenerateOutput()
    {
        return 0;
    }
}