#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"

#define ACL_CHECK(status)                                                                    \
    do {                                                                                     \
        aclError error = status;                                                             \
        if (error != ACL_ERROR_NONE) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << error << std::endl;  \
        }                                                                                    \
    } while (0)

using namespace Catlass;
// using fp16_t = op::fp16_t;

#define BATCH_SIZE 1024
#define INTERMEDIATE_SIZE 1024
#define HIDDEN_SIZE 1024

using ArchTag = Arch::AtlasA2;
using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
using L1TileShape = GemmShape<128, 256, 256>;

using L0TileShape = GemmShape<128, 256, 64>;

using LayoutA = layout::RowMajor;
using LayoutB = layout::RowMajor;
using LayoutC = layout::RowMajor;

using AType = Gemm::GemmType<half, LayoutA>;
using BType = Gemm::GemmType<half, LayoutB>;
using CType = Gemm::GemmType<half, LayoutC>;

using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
using BlockEpilogue = void;

using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

using MatmulKernel = Gemm::Kernel::BasicMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;

extern "C" __attribute__((noinline)) __aicore__ void catlass_up_proj(
        __gm__ uint8_t* args
){
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]);

    MatmulKernel gemm_op;
    GemmCoord problemShape{BATCH_SIZE, INTERMEDIATE_SIZE, HIDDEN_SIZE};
    LayoutA layoutA{BATCH_SIZE, HIDDEN_SIZE};
    LayoutB layoutB{HIDDEN_SIZE, INTERMEDIATE_SIZE};
    LayoutC layoutC{BATCH_SIZE, INTERMEDIATE_SIZE};
    MatmulKernel::Params params{problemShape, A, layoutA, B, layoutB, C, layoutC};

    gemm_op(params);
}

extern "C" __global__ __aicore__ void adapter(
        /*args*/
){
    catlass_up_proj(nullptr);
}