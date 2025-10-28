#include "kernel_operator.h"
#include "acl/acl.h"
#include "../tiling/common_tiling_data.h"
#include "../tiling/rope_tiling_data.h"
#include "rope_fp32_kernel.h"
#include "rope_f_bf16_kernel.h"

using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void rope_with_sin_cos_cache_impl(
    __gm__ uint8_t* args, uint32_t coreIdx, uint32_t coreNum)
{
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *position = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *query = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *key = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t *cosSinCache = (__gm__ uint8_t*)(args_ptr[3]);
    __gm__ uint8_t *queryOut = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t *keyOut = (__gm__ uint8_t*)(args_ptr[5]);

    RopeWithSinCosCacheTilingData tilingData;
    __gm__ RopeWithSinCosCacheTilingData *ptr2 = (__gm__ RopeWithSinCosCacheTilingData*)args;
    tilingData.core_num_use = ptr2->core_num_use;
    tilingData.num_tokens = ptr2->num_tokens;
    tilingData.num_q_heads = ptr2->num_q_heads;
    tilingData.num_kv_heads = ptr2->num_kv_heads;
    tilingData.head_size = ptr2->head_size;
    tilingData.rotary_dim = ptr2->rotary_dim;
    tilingData.mrope_section0 = ptr2->mrope_section0;
    tilingData.mrope_section1 = ptr2->mrope_section1;
    tilingData.mrope_section2 = ptr2->mrope_section2;
    tilingData.q_leading_dimension = ptr2->q_leading_dimension;
    tilingData.k_leading_dimension = ptr2->k_leading_dimension;
    tilingData.isNeoxStyle = ptr2->isNeoxStyle;
    tilingData.front_core = ptr2->front_core;
    tilingData.tail_core = ptr2->tail_core;
    tilingData.num_tokens_front_core_each_loop = ptr2->num_tokens_front_core_each_loop;
    tilingData.num_tokens_tail_core_each_loop = ptr2->num_tokens_tail_core_each_loop;
    tilingData.num_tokens_each_front_core = ptr2->num_tokens_each_front_core;
    tilingData.num_tokens_each_tail_core = ptr2->num_tokens_each_tail_core;
    tilingData.loop_time_each_front_core = ptr2->loop_time_each_front_core;
    tilingData.loop_time_each_tail_core = ptr2->loop_time_each_tail_core;
    tilingData.num_tokens_front_core_last_loop = ptr2->num_tokens_front_core_last_loop;
    tilingData.num_tokens_tail_core_last_loop = ptr2->num_tokens_tail_core_last_loop;
    tilingData.dataType = ptr2->dataType;
    
    TPipe pipe;
    if (tilingData.dataType == TENSOR_DTYPE_FLOAT16) { // 0代表fp16 type
        RopeWithSinCosCacheFP16<half> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, &pipe, coreIdx);
        op.Process();
    } else if (tilingData.dataType == TENSOR_DTYPE_BF16) { // 1代表bf16 type
        RopeWithSinCosCacheFP16<bfloat16_t> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, &pipe, coreIdx);
        op.Process();
    } else if (tilingData.dataType == TENSOR_DTYPE_FLOAT) { // 2代表float type
        RopeWithSinCosCacheF32<float> op;
        op.Init(position, query, key, cosSinCache, queryOut, keyOut, tilingData, &pipe, coreIdx);
        op.Process();
    }
    
    return;
}

extern "C" __global__ __aicore__ void rope_with_sin_cos_cache()
{
    rope_with_sin_cos_cache_impl(nullptr, 0, 0);
    return;
}
