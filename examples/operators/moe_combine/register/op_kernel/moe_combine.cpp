#include "kernel_operator.h"

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#endif
#include "shmem.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include "../op_host/moe_combine_tiling.h"
#include "moe_combine.h"

extern "C" __attribute__((noinline)) __aicore__ void moe_combine_impl(
    __gm__ uint8_t *ios,
    __gm__ uint8_t *args,
    uint16_t tileIdx,
    uint16_t tileNum)
{
    // inputs: 0 local_expert_output, 1 expert_cumsum_matrix
    // output: 2 returned_output
    // workspaces: 3 stage_output, 4 sync_shmem
    if (ios == nullptr || args == nullptr) {
        return;
    }

    __gm__ uint64_t *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    const __gm__ mk::operators::MoeCombineTilingData *tiling =
        reinterpret_cast<const __gm__ mk::operators::MoeCombineTilingData *>(args);
    if (tileNum != tiling->rankSize) {
        return;
    }

    MoeCombine::Run(
        reinterpret_cast<__gm__ uint8_t *>(io[0]),
        reinterpret_cast<__gm__ int64_t *>(io[1]),
        reinterpret_cast<__gm__ uint8_t *>(io[2]),
        reinterpret_cast<__gm__ uint8_t *>(io[3]),
        reinterpret_cast<__gm__ int32_t *>(io[4]),
        tiling,
        tileIdx);
}

extern "C" __global__ __aicore__ void moe_combine()
{
    moe_combine_impl(nullptr, nullptr, 0, 0);
}
