/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Reshape Kernel - 只改 shape，不搬数据
 */

#include "kernel_operator.h"
#include "../op_host/reshape_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelReshape {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y,
        const __gm__ ReshapeTilingData* tiling,
        uint16_t tId, uint16_t tCnt)
    {
        // Reshape 不搬数据，输入输出共享同一块内存
        // 这里什么都不用做
    }

    __aicore__ inline void Process()
    {
        // 什么都不做
        // 框架已经处理了 shape 的元数据修改
        return;
    }
};

// ===== 模板实例化 =====
template class KernelReshape<float>;
template class KernelReshape<bfloat16_t>;
template class KernelReshape<int8_t>;

// ===== 外部接口 =====
extern "C" __attribute__((noinline)) __aicore__ void reshape_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR y = (GM_ADDR)(args_ptr[1]);

    const __gm__ ReshapeTilingData* tiling = (const __gm__ ReshapeTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    if (dtypeKey == 1) {
        KernelReshape<float> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    } else if (dtypeKey == 2) {
        KernelReshape<bfloat16_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelReshape<int8_t> op;
        op.Init(x, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void reshape()
{
    reshape_impl(nullptr, nullptr, 0, 0);
}