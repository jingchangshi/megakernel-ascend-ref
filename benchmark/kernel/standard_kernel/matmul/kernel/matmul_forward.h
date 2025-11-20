#pragma once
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

extern "C" __attribute__((noinline)) __aicore__ void standard_matmul_impl(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k}; 

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){
    standard_matmul_impl(A, B, C, m, n, k, tm, tn);
}