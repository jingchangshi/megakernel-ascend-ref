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

extern "C" __global__ __aicore__ void standard_matmul_16_16(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 16, 4096>;

    using L0TileShape = GemmShape<16, 16, 1024>;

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

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_32(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 32, 2560>;

    using L0TileShape = GemmShape<16, 32, 512>;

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

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_64(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 64, 1536>;

    using L0TileShape = GemmShape<16, 64, 256>;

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

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_128(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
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

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k}; 

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_256(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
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

    MatmulKernel gemm_op;

    GemmCoord problemShape{m, n, k}; 

    LayoutA layoutA{m, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{m, n};

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_512(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 512, 128>;

    using L0TileShape = GemmShape<16, 512, 32>;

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

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}

extern "C" __global__ __aicore__ void standard_matmul_16_1024(
    __gm__ uint8_t* A, __gm__ uint8_t* B, __gm__ uint8_t* C,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tm, uint32_t tn
){

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;

    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<16, 1024, 64>;

    using L0TileShape = GemmShape<16, 1024, 16>;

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

    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};
    Arch::Resource<ArchTag> resource;

    gemm_op(params);
}