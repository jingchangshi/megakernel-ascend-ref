#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

using namespace Catlass;

#define gen_preload_async_matmul(L1M, L1N, L1K, L0K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES)            \
extern "C" __global__ __aicore__                                               \
void standard_preload_async_matmul_l1m##L1M##_l1n##L1N##_l1k##L1K##_unitflag##UNIT_FLAG##_shufflek##SHUFFLEK##_preloadstages##PRELOAD_STAGES##_l1stages##L1_STAGES##_l0astages##L0A_STAGES##_l0bstages##L0B_STAGES##_l0cstages##L0C_STAGES(      \
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,                  \
    uint32_t m, uint32_t n, uint32_t k)                                       \
{                                                                              \
    using LayoutA = layout::RowMajor;                                          \
    using LayoutB = layout::ColumnMajor;                                          \
    using LayoutC = layout::RowMajor;                                          \
                                                                               \
    using ArchTag = Arch::AtlasA2;                                             \
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync<PRELOAD_STAGES,L1_STAGES,L0A_STAGES,L0B_STAGES,L0C_STAGES,UNIT_FLAG, SHUFFLEK>;      \
                                                                               \
    using L1TileShape = GemmShape<L1M, L1N, L1K>;                              \
    using L0TileShape = GemmShape<L1M, L1N, L0K>;                              \
                                                                               \
    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;                        \
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;                        \
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;                        \
                                                                               \
    using BlockMmad =                                                         \
        Gemm::Block::BlockMmad<                                               \
            DispatchPolicy,                                                   \
            L1TileShape,                                                      \
            L0TileShape,                                                      \
            AType, BType, CType>;                                              \
                                                                               \
    using BlockEpilogue = void;                                                \
    using BlockScheduler =                                                    \
        typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;                 \
                                                                               \
    using MatmulKernel =                                                      \
        Gemm::Kernel::BasicMatmul<                                        \
            BlockMmad,                                                        \
            BlockEpilogue,                                                    \
            BlockScheduler>;                                                  \
                                                                               \
                                                                               \
    MatmulKernel gemm_op;                                                     \
                                                                               \
    GemmCoord problemShape{m, n, k};                                           \
                                                                               \
    LayoutA layoutA{m, k};                                                    \
    LayoutB layoutB{k, n};                                                    \
    LayoutC layoutC{m, n};                                                    \
                                                                               \
    MatmulKernel::Params params{                                               \
        problemShape,                                                         \
        A, layoutA,                                                           \
        B, layoutB,                                                           \
        C, layoutC};                                                          \
                                                                               \
    gemm_op(params);                                                          \
}

#include "./generated_preload_async_matmul.inc"