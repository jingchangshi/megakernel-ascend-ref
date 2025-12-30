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
template <typename DataType>
Result OpRunnerRope<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // prepare input data
    uint64_t dataType = 1;  // fp16
    uint32_t tileNum = OpArgs.num_token;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t numTokens = OpArgs.num_token;
    int32_t headSize = embeddingSize;
    int32_t rotaryDim = OpArgs.rotaryDim;
    int32_t qStride = numHeads * headSize;
    int32_t kStride = kvHeads * headSize;

    bool isNeoxStyle = true;
    // rope input & output
    void *query = OpInput_[0], *key = OpInput_[1];
    void *position = OpInput_[2], *cosSinCache = OpInput_[3];

    GenerateOutput();

    // prepare rope args
    RopeWithSinCosCacheTilingData rope_cache_args_;
    std::vector<uint64_t> cosSinCacheShape{(uint64_t)numTokens, (uint64_t)rotaryDim};
    std::vector<uint64_t> queryOutShape{(uint64_t)numTokens, (uint64_t)numHeads * (uint64_t)headSize};
    TilingRopeWithSinCosCache(position, query, key, cosSinCache, OpOutput_[0], OpOutput_[1], numHeads, kvHeads,
                              headSize, qStride, kStride, isNeoxStyle, {}, queryOutShape, cosSinCacheShape, dataType,
                              tileNum, rope_cache_args_);

    auto rope_cache_args = (RopeWithSinCosCacheTilingData *)malloc(sizeof(RopeWithSinCosCacheTilingData));
    *rope_cache_args = rope_cache_args_;

    // 组建tileGraph
//    auto inputPNode = std::make_shared<InputNode>(position, std::vector<int>{int(numTokens)});
//    auto inputCosNode = std::make_shared<InputNode>(cosSinCache, std::vector<int>{int(numTokens), int(rotaryDim)});

    std::vector<std::vector<int>> outputShapes1 = {{int(numTokens), int(numHeads) * int(headSize)},
                                                   {int(numTokens), int(kvHeads) * int(headSize)}};

    std::string op_path = "norm_rope";
    auto ropeCacheNode = std::make_shared<OpNode>(layerId,
        OpOutput_, OpType::Rope, OpInput_, outputShapes1,
        tileNum,
        // std::vector<TileInfo>{TileInfo(int(numTokens) / tileNum, int(numHeads) * int(headSize)),
                            //   TileInfo(int(numTokens) / tileNum, int(kvHeads) * int(headSize))},
        "rope_with_sin_cos_cache", OpArgs.OpPath[op_path].c_str(), rope_cache_args, sizeof(*rope_cache_args), 1);

//    Converter.addInputNode(inputPNode);
//    Converter.addInputNode(inputCosNode);
    Converter.addOp(ropeCacheNode);

    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerRope<DataType>::GenerateOutput()
{
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerRope GenerateOutput" << std::endl;
        int32_t numHeads = OpArgs.num_head;
        int32_t kvHeads = OpArgs.kvHeads;
        int32_t embeddingSize = OpArgs.head_dim;
        int32_t numTokens = OpArgs.num_token;
        int32_t headSize = embeddingSize;
        void *queryOut, *keyOut;
        std::vector<bfloat16> host_query_out(numTokens * numHeads * headSize);
        std::vector<bfloat16> host_key_out(numTokens * kvHeads * headSize);
        allocateTensor(host_query_out, queryOut, numTokens * numHeads * headSize);
        allocateTensor(host_key_out, keyOut, numTokens * kvHeads * headSize);
        fill_random<bfloat16>(host_query_out, 0.0f, 0.0f);
        copyTensorH2D(host_query_out, queryOut);
        fill_random<bfloat16>(host_key_out, 0.0f, 0.0f);
        copyTensorH2D(host_key_out, keyOut);
        OpOutput_.push_back(queryOut);
        OpOutput_.push_back(keyOut);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
//        std::cout << "OpRunnerAddRmsNorm GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;

    return MEGA_OK;
}

#define PROCESS_DATA(var, size, src_array, src_idx) \
do { \
    uint8_t *var; \
    CHECK_ACL(aclrtMallocHost((void **)(&var), size)); \
    CHECK_ACL(aclrtMemcpy(var, size, src_array[src_idx], size, ACL_MEMCPY_DEVICE_TO_HOST)); \
    std::string var##_path = dataPath + #var ".bin"; \
    bool write_success_##var = WriteFile(var##_path, var, size); \
} while(0)

#define DUMP_INPUT(var, idx, size) \
    PROCESS_DATA(input_##var, size, OpInput_, idx)

#define DUMP_OUTPUT(var, idx, size) \
    PROCESS_DATA(output_##var, size, OpOutput_, idx)

template <typename DataType>
Result OpRunnerRope<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP_INPUT(query, 0, OpArgs.num_token * OpArgs.num_head * OpArgs.head_dim * sizeof(DataType));
        DUMP_INPUT(key, 1, OpArgs.num_token * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));
        DUMP_INPUT(positions, 2, OpArgs.num_token * sizeof(int64_t));
        DUMP_INPUT(cos_sin, 3, OpArgs.max_position_embeddings * OpArgs.rotaryDim * sizeof(DataType));

        std::cout << "query: " << OpArgs.num_token << " " << OpArgs.num_head << " " << OpArgs.head_dim << std::endl;
        DUMP_OUTPUT(query, 0, OpArgs.num_token * OpArgs.num_head * OpArgs.head_dim * sizeof(DataType));
        std::cout << "key: " << OpArgs.num_token << " " << OpArgs.kvHeads << " " << OpArgs.head_dim << std::endl;
        DUMP_OUTPUT(key, 1, OpArgs.num_token * OpArgs.kvHeads * OpArgs.head_dim * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
template class OpRunnerRope<bfloat16>; // 实例化整个类
}