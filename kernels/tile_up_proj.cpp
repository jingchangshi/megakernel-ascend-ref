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
//using fp16_t = op::fp16_t;

//#define GM 2048
//#define GN 2048
//#define GK 2048

#ifndef MatrixM
#define MatrixM 1024
#endif

#ifndef MatrixN
#define MatrixN 1024
#endif

#ifndef MatrixK
#define MatrixK 1024
#endif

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
using BlockEpilogue = void;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

extern "C" __attribute__((noinline)) __aicore__ void tile_up_proj(
//        __gm__ uint8_t* args, __gm__ uint8_t* i, __gm__ uint8_t *j
    __gm__ uint8_t* args, uint16_t i, uint16_t j
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);
//    unsigned int M = (unsigned int)(args_ptr[3]);
//    unsigned int N = (unsigned int)(args_ptr[4]);
//    unsigned int K = (unsigned int)(args_ptr[5]);
//    unsigned int TI = (unsigned int)(args_ptr[6]);
//    unsigned int TJ = (unsigned int)(args_ptr[7]);

//    uintptr_t immA = 0x12c041200000;
//    uintptr_t immB = 0x12c041600000;
//    uintptr_t immC = 0x12c041a00000;
//    __gm__ uint8_t* A = (__gm__ uint8_t*)immA;
//    __gm__ uint8_t* B = (__gm__ uint8_t*)immB;
//    __gm__ uint8_t* C = (__gm__ uint8_t*)immC;

    MatmulKernel gemm_op;

    GemmCoord problemShape{MatrixM, MatrixN, MatrixK};

    LayoutA layoutA{MatrixM, MatrixK};
    LayoutB layoutB{MatrixK, MatrixN};
    LayoutC layoutC{MatrixM, MatrixN};

    GemmCoord tileShape = {256, 512, MatrixK};
    GemmCoord tileCoord = {i, j, 0};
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

extern "C" __global__ __aicore__ void adapter(){
    tile_up_proj(nullptr, 0, 0);
//    tile_up_proj();
}