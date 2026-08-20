#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "tla/layout.hpp"

#include "matmulA5.h"

using namespace Catlass;
using namespace tla;

extern "C" __attribute__((noinline)) __aicore__ unsigned int div(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}

template <class ElementA, class ElementB, class ElementC>
__attribute__((noinline)) __aicore__ void tiled_matmulA5_run(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[2]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    // uint32_t tm = (uint32_t)(args_ptr[3]);
    // uint32_t tn = (uint32_t)(args_ptr[4]);

    GemmCoord problemShape{m, n, k};

    // if no bias, set ElementBias to void
    using ElementBias = void;

    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    LayoutTagA tagA = LayoutTagA::MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::MakeLayout<ElementC>(m, n);


    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident, l1AStages, l1BStages, l0AStages, l0BStages>;

    using L1TileShape = Shape<Int<256>, Int<256>, Int<128>>;
    using L0TileShape = Shape<Int<256>, Int<256>, Int<32>>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC, ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockEpilogue = void;

    // Swizzle offset is 3 and direction is 1.
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

    // kernel level
    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Params params{
            problemShape, 
            (uint32_t)tId, (uint32_t)tCnt, 
            deviceA, layoutA, 
            deviceB, layoutB, 
            deviceC, layoutC};

    MatmulKernel matmulOp;
    matmulOp(params);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    tiled_matmulA5_run<bfloat16_t, bfloat16_t, bfloat16_t>(ios, args, tId, tCnt);
}

extern "C" __global__ __aicore__ void tiled_matmulA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmulA5_impl(null_ptr, nullptr, 0, 0);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmulA5_f32_bf16_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    tiled_matmulA5_run<float, float, bfloat16_t>(ios, args, tId, tCnt);
}

extern "C" __global__ __aicore__ void tiled_matmulA5_f32_bf16(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmulA5_f32_bf16_impl(null_ptr, nullptr, 0, 0);
}

extern "C" __attribute__((noinline)) __aicore__ void tiled_matmul_columnmajorA5_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
    // __gm__ uint8_t*& ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt
){
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *deviceC = (__gm__ uint8_t*)(ios_ptr[2]);

    uint32_t m = (uint32_t)(args_ptr[0]);
    uint32_t n = (uint32_t)(args_ptr[1]);
    uint32_t k = (uint32_t)(args_ptr[2]);
    // uint32_t tm = (uint32_t)(args_ptr[3]);
    // uint32_t tn = (uint32_t)(args_ptr[4]);

    //AscendC::printf("deviceA ptr =%p\n", (void*)ios_ptr[0]);
    //AscendC::printf("deviceB ptr =%p\n", (void*)ios_ptr[1]);
    //AscendC::printf("deviceC ptr =%p\n", (void*)ios_ptr[2]);

    //AscendC::printf("m ptr =%d\n", m);
    //AscendC::printf("n ptr =%d\n", n);
    //AscendC::printf("k ptr =%d\n", k);

    //AscendC::printf("tId ptr =%d\n", tId);
    //AscendC::printf("tCnt ptr =%d\n", tCnt);

    GemmCoord problemShape{m, n, k};

    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementC = bfloat16_t;
    // if no bias, set ElementBias to void
    using ElementBias = void;

    using ElementBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;

    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::ColumnMajor;
    using LayoutTagC = layout::RowMajor;
    LayoutTagA tagA = LayoutTagA::MakeLayout<ElementA>(m, k);
    LayoutTagB tagB = LayoutTagB::MakeLayout<ElementB>(k, n);
    LayoutTagC tagC = LayoutTagC::MakeLayout<ElementC>(m, n);


    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t l1AStages = 2;
    constexpr uint32_t l1BStages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident, l1AStages, l1BStages, l0AStages, l0BStages>;

    using L1TileShape = Shape<Int<256>, Int<256>, Int<128>>;
    using L0TileShape = Shape<Int<256>, Int<256>, Int<32>>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m, k);
    auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m, n);

    using TileCopy = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC, ElementBias>;
    using BlockMmad = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockEpilogue = void;

    // Swizzle offset is 3 and direction is 1.
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

    // kernel level
    using MatmulKernel = Gemm::Kernel::BasicMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;

    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    MatmulKernel::Params params{
            problemShape, 
            (uint32_t)tId, (uint32_t)tCnt, 
            deviceA, layoutA, 
            deviceB, layoutB, 
            deviceC, layoutC};

    MatmulKernel matmulOp;
    matmulOp(params);
}

extern "C" __global__ __aicore__ void tiled_matmul_columnmajorA5(){
    __gm__ uint8_t* null_ptr = nullptr;
    tiled_matmul_columnmajorA5_impl(null_ptr, nullptr, 0, 0);
}
