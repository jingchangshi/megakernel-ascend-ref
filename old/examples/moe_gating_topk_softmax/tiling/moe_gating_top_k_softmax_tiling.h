#ifndef MOE_GATING_TOPK_SOFTMAX_TILING_PERF_H
#define MOE_GATING_TOPK_SOFTMAX_TILING_PERF_H
#include "moe_gating_top_k_softmax_tiling_def.h"
#include <vector>
MoeGatingTopKSoftmaxPerfTilingData DoOpTiling(uint32_t row, uint32_t col, uint32_t k, uint32_t ubSize, uint32_t coreNum);

#endif