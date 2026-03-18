#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "basic_matmul_tile_kernel.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

using namespace Catlass;

extern "C" __attribute__((noinline)) __aicore__ void tile_up_proj_16_128_impl(
    __gm__ uint8_t* args, uint16_t i, uint16_t Cnt
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 128, 768>;

    using L0TileShape = GemmShape<16, 128, 128>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);
    unsigned int M = (unsigned int)(args_ptr[3]);
    unsigned int N = (unsigned int)(args_ptr[4]);
    unsigned int K = (unsigned int)(args_ptr[5]);
    unsigned int TI = (unsigned int)(args_ptr[6]);
    unsigned int TJ = (unsigned int)(args_ptr[7]);

    unsigned int tileRows = (M + TI - 1) / TI;
    unsigned int tileCols = (N + TJ - 1) / TJ;

    MatmulKernel gemm_op;

    GemmCoord problemShape{M, N, K};

    LayoutA layoutA{M, K};
    LayoutB layoutB{K, N};
    LayoutC layoutC{M, N};

    // TODO: parse the M, N, K etc.
    GemmCoord tileShape = {TI, TJ, K};
    GemmCoord tileCoord = {i / tileCols, i % tileCols, 0};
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

extern "C" __attribute__((noinline)) __aicore__ void tile_up_proj_16_256_impl(
    __gm__ uint8_t* args, uint16_t i, uint16_t Cnt
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 256, 256>;

    using L0TileShape = GemmShape<16, 256, 64>;

    using AType = Gemm::GemmType<bfloat16_t, LayoutA>;
    using BType = Gemm::GemmType<bfloat16_t, LayoutB>;
    using CType = Gemm::GemmType<bfloat16_t, LayoutC>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);
    unsigned int M = (unsigned int)(args_ptr[3]);
    unsigned int N = (unsigned int)(args_ptr[4]);
    unsigned int K = (unsigned int)(args_ptr[5]);
    unsigned int TI = (unsigned int)(args_ptr[6]);
    unsigned int TJ = (unsigned int)(args_ptr[7]);

    unsigned int tileRows = (M + TI - 1) / TI;
    unsigned int tileCols = (N + TJ - 1) / TJ;

    MatmulKernel gemm_op;

    GemmCoord problemShape{M, N, K};

    LayoutA layoutA{M, K};
    LayoutB layoutB{K, N};
    LayoutC layoutC{M, N};

    // TODO: parse the M, N, K etc.
    GemmCoord tileShape = {TI, TJ, K};
    GemmCoord tileCoord = {i / tileCols, i % tileCols, 0};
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

extern "C" __global__ __aicore__ void tile_up_proj_16_128(){
    tile_up_proj_16_128_impl(nullptr, 0, 0);
}

extern "C" __global__ __aicore__ void tile_up_proj_16_256(){
    tile_up_proj_16_256_impl(nullptr, 0, 0);
}