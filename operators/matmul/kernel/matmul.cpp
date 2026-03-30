#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

#include "./matmul.h"

using namespace Catlass;

using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;

using ArchTag = Arch::AtlasA2;

using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

#define DEFINE_TILED_MATMUL(NAME, UNITFLAG, SHUFFLEK, PRELOAD_STAGES,                                                                            \
                            L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES, L1_M, L1_N, L1_K)                                                     \
    extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_##NAME##_impl(                                                             \
        __gm__ uint8_t *args, uint16_t tId, uint16_t tCnt)                                                                                       \
    {                                                                                                                                            \
        __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;                                                                                     \
        __gm__ uint8_t *A = (__gm__ uint8_t *)(args_ptr[0]);                                                                                     \
        __gm__ uint8_t *B = (__gm__ uint8_t *)(args_ptr[1]);                                                                                     \
        __gm__ uint8_t *C = (__gm__ uint8_t *)(args_ptr[2]);                                                                                     \
        unsigned int m = (unsigned int)(args_ptr[3]);                                                                                            \
        unsigned int n = (unsigned int)(args_ptr[4]);                                                                                            \
        unsigned int k = (unsigned int)(args_ptr[5]);                                                                                            \
        unsigned int tm = (unsigned int)(args_ptr[6]);                                                                                           \
        unsigned int tn = (unsigned int)(args_ptr[7]);                                                                                           \
                                                                                                                                                 \
        unsigned int numRows = (m + tm - 1) / tm;                                                                                                \
        unsigned int numCols = (n + tn - 1) / tn;                                                                                                \
                                                                                                                                                 \
        /* 使用宏参数设置模板参数 */                                                                                                               \
        using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync<PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES, UNITFLAG, SHUFFLEK>; \
        using L1TileShape = GemmShape<L1_M, L1_N, L1_K>;                                                                                         \
        /* L0TileShape 的 k 维度为 L1TileShape 的 k 除以 4 */                                                                                     \
        using L0TileShape = GemmShape<L1_M, L1_N, (L1_K / 4)>;                                                                                   \
                                                                                                                                                 \
        using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape,                                                       \
                                                 AType, BType, CType>;                                                                           \
        using BlockEpilogue = void;                                                                                                              \
        using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue,                                                                 \
                                                       BlockScheduler>;                                                                          \
                                                                                                                                                 \
        MatmulKernel gemm_op;                                                                                                                    \
                                                                                                                                                 \
        GemmCoord problemShape{m, n, k};                                                                                                         \
                                                                                                                                                 \
        LayoutA layoutA{m, k};                                                                                                                   \
        LayoutB layoutB{k, n};                                                                                                                   \
        LayoutC layoutC{m, n};                                                                                                                   \
                                                                                                                                                 \
        GemmCoord tileShape = {tm, tn, k};                                                                                                       \
        GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};                                                                                 \
        GemmCoord tileOffset = tileShape * tileCoord;                                                                                            \
        __gm__ uint8_t *tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) *                                                              \
                                           sizeof(BlockMmad::ElementA);                                                                          \
        __gm__ uint8_t *tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) *                                                              \
                                           sizeof(BlockMmad::ElementB);                                                                          \
        __gm__ uint8_t *tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) *                                                              \
                                           sizeof(BlockMmad::ElementC);                                                                          \
                                                                                                                                                 \
        GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);                                                        \
        LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());                                                               \
        LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());                                                               \
        LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());                                                               \
                                                                                                                                                 \
        MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile,                                                                      \
                                    tilePtrB, layoutBTile, tilePtrC, layoutCTile};                                                               \
                                                                                                                                                 \
        gemm_op(params);                                                                                                                         \
    }                                                                                                                                            \
                                                                                                                                                 \
    extern "C" __global__ __aicore__ void tiled_matmul_##NAME()                                                                                  \
    {                                                                                                                                            \
        tiled_matmul_##NAME##_impl(nullptr, 0, 0);                                                                                                 \
    }

DEFINE_TILED_MATMUL(gate, 0, 1, 1, 2, 2, 4, 2, 16,  16, 1024);
DEFINE_TILED_MATMUL(o   , 1, 1, 1, 2, 2, 2, 2, 16,  96,  512);
DEFINE_TILED_MATMUL(qkv , 0, 1, 1, 2, 4, 2, 2, 32, 128,  512);
DEFINE_TILED_MATMUL(lm  , 0, 1, 1, 4, 4, 2, 2, 16, 128,  256);

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);

    unsigned int m = (unsigned int)(args_ptr[0]);
    unsigned int n = (unsigned int)(args_ptr[1]);
    unsigned int k = (unsigned int)(args_ptr[2]);
    unsigned int tm = (unsigned int)(args_ptr[3]);
    unsigned int tn = (unsigned int)(args_ptr[4]);

    unsigned int numRows = (m + tm - 1) / tm;
    unsigned int numCols = (n + tn - 1) / tn;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<128, 256, 256>;

    using L0TileShape = GemmShape<128, 256, 64>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k};

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    GemmCoord tileShape = {tm, tn, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t* tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) * sizeof(BlockMmad::ElementA);
    __gm__ uint8_t* tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) * sizeof(BlockMmad::ElementB);
    __gm__ uint8_t* tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile, tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    gemm_op(params);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_columnmajor_impl(
    __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[5]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[6]);
    unsigned int m = (unsigned int)(args_ptr[7]);
    unsigned int n = (unsigned int)(args_ptr[8]);
    unsigned int k = (unsigned int)(args_ptr[9]);
    unsigned int tm = (unsigned int)(args_ptr[10]);
    unsigned int tn = (unsigned int)(args_ptr[11]);

    unsigned int numRows = (n + tn - 1) / tn;
    unsigned int numCols = (m + tm - 1) / tm;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<128, 256, 256>;

    using L0TileShape = GemmShape<128, 256, 64>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    MatmulKernel gemm_op;

    GemmCoord problemShape{n, m, k};

    LayoutA layoutA{n, k};
    LayoutB layoutB{k, m};
    LayoutC layoutC{n, m};

    GemmCoord tileShape = {tn, tm, k};
    GemmCoord tileCoord = {tId / numCols, tId % numCols, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t* tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) * sizeof(BlockMmad::ElementA);
    __gm__ uint8_t* tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) * sizeof(BlockMmad::ElementB);
    __gm__ uint8_t* tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile, tilePtrB, layoutBTile, tilePtrC, layoutCTile};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul(){
    tiled_matmul_impl(nullptr, nullptr, 0, 0);
}

extern "C" __global__ __aicore__ void tiled_matmul_columnmajor(){
    tiled_matmul_columnmajor_impl(nullptr, 0, 0);
}
