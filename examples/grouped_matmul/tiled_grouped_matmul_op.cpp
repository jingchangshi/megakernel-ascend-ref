#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
// #include "catlass/gemm/kernel/grouped_matmul_slice_m.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

#include "grouped_matmul_tile_kernel.hpp"

using namespace Catlass;

using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;

constexpr uint32_t preloadStages = 1;
constexpr uint32_t l1Stages = 2;
constexpr uint32_t l0AStages = 4;
constexpr uint32_t l0BStages = 2;
constexpr uint32_t l0CStages = 1;
constexpr bool enableUnitFlag = true;
constexpr bool enableShuffleK = true;

using ArchTag = Arch::AtlasA2;
using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync<
    preloadStages,
    l1Stages, l0AStages, l0BStages, l0CStages,
    enableUnitFlag, enableShuffleK
>;
using L1TileShape = GemmShape<128, 256, 256>;
using L0TileShape = GemmShape<128, 256, 64>;

using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
using BlockEpilogue = void;
using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

// kernel level
using MatmulKernel = Gemm::Kernel::GroupedMatmulSliceM<BlockMmad, BlockEpilogue, BlockScheduler, int32_t>;

using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

extern "C" __attribute__((noinline)) __aicore__ void tiled_grouped_matmul_impl(
    __gm__ uint8_t* args, uint16_t tId /* problemId */, uint16_t tCnt /* problemCnt */
) {
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);
    // __gm__ uint8_t *A = (__gm__ uint8_t*)0x12c0c0013000;
    // __gm__ uint8_t *B = (__gm__ uint8_t*)0x12c041200000;
    // __gm__ uint8_t *C = (__gm__ uint8_t*)0x12c0c0094000;
    unsigned int m = (unsigned int)(args_ptr[3]);
    unsigned int n = (unsigned int)(args_ptr[4]);
    unsigned int k = (unsigned int)(args_ptr[5]);
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(args_ptr[6]);
    unsigned int tileN = (unsigned int)(args_ptr[7]);
    unsigned int expertNum = (unsigned int)(args_ptr[8]);

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    MatmulKernel::Params params{problemShape, expertNum, tId, tileN, groupList, A, layoutA, B, layoutB, C, layoutC};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_grouped_matmul(){
    tiled_grouped_matmul_impl(nullptr, 0, 0);
}