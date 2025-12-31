#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/kernel/matmul_full_loadA.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

using namespace Catlass;

#define gen_full_loadA_matmul(L1M, L1N, L1K, L0K, UNIT_FLAG)                   \
extern "C" __global__ __aicore__                                               \
void standard_full_loadA_matmul_l1m##L1M##_l1n##L1N##_l1k##L1K##_unitflag##UNIT_FLAG(     \
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,                  \
    uint32_t m, uint32_t n, uint32_t k,                                       \
    uint32_t tm, uint32_t tn)                                                  \
{                                                                              \
    using LayoutA = layout::RowMajor;                                          \
    using LayoutB = layout::ColumnMajor;                                          \
    using LayoutC = layout::RowMajor;                                          \
                                                                               \
    using ArchTag = Arch::AtlasA2;                                             \
    using DispatchPolicy = Gemm::MmadAtlasA2FullLoadA<UNIT_FLAG>;               \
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
        Gemm::Kernel::MatmulFullLoadA<                                        \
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

gen_full_loadA_matmul(16, 16, 2048, 512, false)
gen_full_loadA_matmul(16, 16, 1024, 256, false)
gen_full_loadA_matmul(16, 16, 768, 128, false)
gen_full_loadA_matmul(16, 16, 512, 128, false)
gen_full_loadA_matmul(16, 16, 256, 64, false)
gen_full_loadA_matmul(16, 16, 128, 32, false)
gen_full_loadA_matmul(16, 16, 64, 16, false)
gen_full_loadA_matmul(16, 32, 2048, 512, false)
gen_full_loadA_matmul(16, 32, 1024, 256, false)
gen_full_loadA_matmul(16, 32, 768, 128, false)
gen_full_loadA_matmul(16, 32, 512, 128, false)
gen_full_loadA_matmul(16, 32, 256, 64, false)
gen_full_loadA_matmul(16, 32, 128, 32, false)
gen_full_loadA_matmul(16, 32, 64, 16, false)
gen_full_loadA_matmul(16, 64, 1536, 256, false)
gen_full_loadA_matmul(16, 64, 1024, 256, false)
gen_full_loadA_matmul(16, 64, 768, 128, false)
gen_full_loadA_matmul(16, 64, 512, 128, false)
gen_full_loadA_matmul(16, 64, 256, 64, false)
gen_full_loadA_matmul(16, 64, 128, 32, false)
gen_full_loadA_matmul(16, 64, 64, 16, false)
gen_full_loadA_matmul(16, 96, 768, 128, false)
gen_full_loadA_matmul(16, 96, 512, 128, false)
gen_full_loadA_matmul(16, 96, 256, 64, false)
gen_full_loadA_matmul(16, 96, 128, 32, false)
gen_full_loadA_matmul(16, 96, 64, 16, false)
gen_full_loadA_matmul(16, 112, 768, 128, false)
gen_full_loadA_matmul(16, 112, 512, 128, false)
gen_full_loadA_matmul(16, 112, 256, 64, false)
gen_full_loadA_matmul(16, 112, 128, 32, false)
gen_full_loadA_matmul(16, 112, 64, 16, false)
gen_full_loadA_matmul(16, 128, 768, 128, false)
gen_full_loadA_matmul(16, 128, 512, 128, false)
gen_full_loadA_matmul(16, 128, 256, 64, false)
gen_full_loadA_matmul(16, 128, 128, 32, false)
gen_full_loadA_matmul(16, 128, 64, 16, false)
gen_full_loadA_matmul(16, 256, 256, 64, false)
gen_full_loadA_matmul(16, 256, 128, 32, false)
gen_full_loadA_matmul(16, 256, 64, 16, false)
gen_full_loadA_matmul(16, 512, 128, 32, false)
gen_full_loadA_matmul(16, 512, 64, 16, false)
gen_full_loadA_matmul(16, 1024, 64, 16, false)

gen_full_loadA_matmul(16, 16, 2048, 512, true)
gen_full_loadA_matmul(16, 16, 1024, 256, true)
gen_full_loadA_matmul(16, 16, 768, 128, true)
gen_full_loadA_matmul(16, 16, 512, 128, true)
gen_full_loadA_matmul(16, 16, 256, 64, true)
gen_full_loadA_matmul(16, 16, 128, 32, true)
gen_full_loadA_matmul(16, 16, 64, 16, true)
gen_full_loadA_matmul(16, 32, 2048, 512, true)
gen_full_loadA_matmul(16, 32, 1024, 256, true)
gen_full_loadA_matmul(16, 32, 768, 128, true)
gen_full_loadA_matmul(16, 32, 512, 128, true)
gen_full_loadA_matmul(16, 32, 256, 64, true)
gen_full_loadA_matmul(16, 32, 128, 32, true)
gen_full_loadA_matmul(16, 32, 64, 16, true)
gen_full_loadA_matmul(16, 64, 1536, 256, true)
gen_full_loadA_matmul(16, 64, 1024, 256, true)
gen_full_loadA_matmul(16, 64, 768, 128, true)
gen_full_loadA_matmul(16, 64, 512, 128, true)
gen_full_loadA_matmul(16, 64, 256, 64, true)
gen_full_loadA_matmul(16, 64, 128, 32, true)
gen_full_loadA_matmul(16, 64, 64, 16, true)
gen_full_loadA_matmul(16, 96, 768, 128, true)
gen_full_loadA_matmul(16, 96, 512, 128, true)
gen_full_loadA_matmul(16, 96, 256, 64, true)
gen_full_loadA_matmul(16, 96, 128, 32, true)
gen_full_loadA_matmul(16, 96, 64, 16, true)
gen_full_loadA_matmul(16, 112, 768, 128, true)
gen_full_loadA_matmul(16, 112, 512, 128, true)
gen_full_loadA_matmul(16, 112, 256, 64, true)
gen_full_loadA_matmul(16, 112, 128, 32, true)
gen_full_loadA_matmul(16, 112, 64, 16, true)
gen_full_loadA_matmul(16, 128, 768, 128, true)
gen_full_loadA_matmul(16, 128, 512, 128, true)
gen_full_loadA_matmul(16, 128, 256, 64, true)
gen_full_loadA_matmul(16, 128, 128, 32, true)
gen_full_loadA_matmul(16, 128, 64, 16, true)
gen_full_loadA_matmul(16, 256, 256, 64, true)
gen_full_loadA_matmul(16, 256, 128, 32, true)
gen_full_loadA_matmul(16, 256, 64, 16, true)
gen_full_loadA_matmul(16, 512, 128, 32, true)
gen_full_loadA_matmul(16, 512, 64, 16, true)
gen_full_loadA_matmul(16, 1024, 64, 16, true)