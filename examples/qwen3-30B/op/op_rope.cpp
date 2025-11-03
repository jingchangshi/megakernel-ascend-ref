//
// Created by j50054405 on 2025/10/29.
//
#include "op_rope.h"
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
Result OpRunnerRope::Build(OpGraphTileConverter &Converter)
{
    // prepare input data
    uint64_t dataType = 1;  // fp16
    uint32_t tileNum = OpArgs.num_token < 8 ? OpArgs.num_token : 8;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t numTokens = OpArgs.num_token;

    int32_t headSize = embeddingSize;
    int32_t rotaryDim = 32;
    int32_t qStride = numHeads * headSize;
    int32_t kStride = kvHeads * headSize;

    bool isNeoxStyle = true;

    std::string dataPath = OpArgs.DataPath;

    // rope input & output
    std::vector<int64_t> host_position(numTokens);
    std::vector<fp16_t> host_query(numTokens * numHeads * headSize);
    std::vector<fp16_t> host_key(numTokens * kvHeads * headSize);
    std::vector<fp16_t> host_cos_sin_cache(numTokens * rotaryDim);
    void *query = OpInput_[0], *key = OpInput_[1];
    void *position, *cosSinCache, *queryOut, *keyOut;
    allocateTensor(host_position, position, numTokens);
    allocateTensor(host_cos_sin_cache, cosSinCache, numTokens * rotaryDim);
    readFile(dataPath + "/position.bin", host_position.data(), host_position.size() * sizeof(int64_t));
    copyTensorH2D(host_position, position);
    readFile(dataPath + "/cos_sin_cache.bin", host_cos_sin_cache.data(), host_cos_sin_cache.size() * sizeof(fp16_t));
    for (int i = 0; i < host_cos_sin_cache.size(); ++i) {
        fp16_t *ptr = host_cos_sin_cache.data();
        bfloat16 tmp = (bfloat16)host_cos_sin_cache[i];
        ((bfloat16 *)ptr)[i] = tmp;
    }
    copyTensorH2D(host_cos_sin_cache, cosSinCache);

    std::vector<bfloat16> host_query_out(numTokens * numHeads * headSize);
    std::vector<bfloat16> host_key_out(numTokens * kvHeads * headSize);
    allocateTensor(host_query_out, queryOut, numTokens * numHeads * headSize);
    allocateTensor(host_key_out, keyOut, numTokens * kvHeads * headSize);
    fill_random<bfloat16>(host_query_out, 0.0f, 0.0f);
    copyTensorH2D(host_query_out, queryOut);
    fill_random<bfloat16>(host_key_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_out, keyOut);

    // prepare rope args
    RopeWithSinCosCacheTilingData rope_cache_args_;
    std::vector<uint64_t> cosSinCacheShape{(uint64_t)numTokens, (uint64_t)rotaryDim};
    std::vector<uint64_t> queryOutShape{(uint64_t)numTokens, (uint64_t)numHeads * (uint64_t)headSize};
    TilingRopeWithSinCosCache(position, query, key, cosSinCache, queryOut, keyOut, numHeads, kvHeads, headSize, qStride,
                              kStride, isNeoxStyle, {}, queryOutShape, cosSinCacheShape, dataType, tileNum,
                              rope_cache_args_);

    auto rope_cache_args = (RopeWithSinCosCacheTilingData *)malloc(sizeof(RopeWithSinCosCacheTilingData));
    *rope_cache_args = rope_cache_args_;

    // 组建tileGraph
    auto inputPNode = std::make_shared<InputNode>(position, std::vector<int>{int(numTokens)});

    auto inputCosNode = std::make_shared<InputNode>(cosSinCache, std::vector<int>{int(numTokens), int(rotaryDim)});

    std::vector<std::vector<int>> outputShapes1 = {{int(numTokens), int(numHeads) * int(headSize)},
                                                   {int(numTokens), int(kvHeads) * int(headSize)}};

    auto ropeCacheNode = std::make_shared<OpNode>(
        std::vector<void *>{queryOut, keyOut}, /*OpType::RopeCache,*/
        std::vector<void *>{position, query, key, cosSinCache}, outputShapes1,
        std::vector<TileInfo>{TileInfo(int(numTokens) / tileNum, int(numHeads) * int(headSize)),
                              TileInfo(int(numTokens) / tileNum, int(kvHeads) * int(headSize))},
        "rope_with_sin_cos_cache", "norm_rope.o", rope_cache_args, sizeof(*rope_cache_args), 1);

    Converter.addInputNode(inputPNode);
    Converter.addInputNode(inputCosNode);
    Converter.addOp(ropeCacheNode);

    OpOutput_.push_back(queryOut);
    OpOutput_.push_back(keyOut);

    return 0;
}

    Result OpRunnerRope::GenerateOutput()
    {
        return 0;
    }
}