#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_elemwise_add.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "matmul_epilogue_tile_kernel.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

using namespace Catlass;

using LayoutA = layout::RowMajor;
using LayoutB = layout::RowMajor;
using LayoutC = layout::RowMajor;

using ArchTag = Arch::AtlasA2;
using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
using L1TileShape = GemmShape<128, 256, 256>;

using L0TileShape = GemmShape<128, 256, 64>;

using AType = Gemm::GemmType<half, LayoutA>;
using BType = Gemm::GemmType<half, LayoutB>;
using CType = Gemm::GemmType<half, LayoutC>;

using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;

using EpilogueDispatchPolicy = Epilogue::EpilogueAtlasA2ElemWiseOneSource;
using XType = CType;
using DType = CType;
using ComputeType = CType;
constexpr uint32_t computeLength = 16384;
using TileElemWiseEpilogue = Epilogue::Tile::TileElemWiseAdd<ArchTag, ComputeType, computeLength>;
using EpilogueTileCopy = Epilogue::Tile::TileCopy<ArchTag, CType, XType, DType>;
using BlockEpilogue = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy, CType, XType, DType,
        TileElemWiseEpilogue, EpilogueTileCopy>;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

using MatmulKernel = Gemm::Kernel::MatmulEpilogue<BlockMmad, BlockEpilogue, BlockScheduler>;

using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_add_impl(
    __gm__ uint8_t* args, uint16_t i, uint16_t j
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t *workspace = (__gm__ uint8_t*)(args_ptr[3]);
    unsigned int M = (unsigned int)(args_ptr[4]);
    unsigned int N = (unsigned int)(args_ptr[5]);
    unsigned int K = (unsigned int)(args_ptr[6]);
    unsigned int TM = (unsigned int)(args_ptr[7]);
    unsigned int TN = (unsigned int)(args_ptr[8]);

    MatmulKernel gemm_op;

    GemmCoord problemShape{M, N, K};

    LayoutA layoutA{M, K};
    LayoutB layoutB{K, N};
    LayoutC layoutC{M, N};

    GemmCoord tileShape = {TM, TN, K};
    GemmCoord tileCoord = {i, j, 0};
    GemmCoord tileOffset = tileShape * tileCoord;
    __gm__ uint8_t* tilePtrA = A + layoutA.GetOffset(tileOffset.GetCoordMK()) * sizeof(BlockMmad::ElementA);
    __gm__ uint8_t* tilePtrB = B + layoutB.GetOffset(tileOffset.GetCoordKN()) * sizeof(BlockMmad::ElementB);
    __gm__ uint8_t* tilePtrC = C + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);
    __gm__ uint8_t* tileWorkspace = workspace + layoutC.GetOffset(tileOffset.GetCoordMN()) * sizeof(BlockMmad::ElementC);

    GemmCoord actualTileShape = GemmCoord::Min(tileShape, problemShape - tileOffset);
    LayoutA layoutATile = layoutA.GetTileLayout(actualTileShape.GetCoordMK());
    LayoutB layoutBTile = layoutB.GetTileLayout(actualTileShape.GetCoordKN());
    LayoutC layoutCTile = layoutC.GetTileLayout(actualTileShape.GetCoordMN());

    typename BlockEpilogue::Params epilogueParams{tilePtrC, layoutCTile, tilePtrC, layoutCTile};
    MatmulKernel::Params params{actualTileShape, tilePtrA, layoutATile, tilePtrB, layoutBTile, tileWorkspace, epilogueParams};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void tiled_matmul_add(){
    tiled_matmul_add_impl(nullptr, 0, 0);
}