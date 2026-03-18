#include "kernel_operator.h"
#include "acl/acl.h"

using namespace AscendC;

template <typename T>
__attribute__((always_inline)) inline __aicore__ void CpUB2GM(__gm__ T *gmAddr, __ubuf__ T *ubAddr, uint32_t size) {
    copy_ubuf_to_gm_align_b8(gmAddr, ubAddr, 0, 1, size, 0, 0, 0, 0);
}

template <typename T>
__attribute__((always_inline)) inline __aicore__ void CpGM2UB(__ubuf__ T *ubAddr, __gm__ T *gmAddr, uint32_t size) {
    copy_gm_to_ubuf_align_b8(ubAddr, gmAddr, 0, 1, size, 0, 0, 0, 0);
}

// implementation of kernel function
extern "C" __attribute__((noinline)) __aicore__ void mq_op_h2d_impl(__gm__ uint8_t *args) {
#if 0
    /* 故障测试 */
    int *a = nullptr;
    *a = 12;
#endif

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    __gm__ uint8_t *input = (__gm__ uint8_t *)(args_ptr[0]);
    __gm__ uint8_t *output = (__gm__ uint8_t *)(args_ptr[1]);

    __ubuf__ uint32_t *ub_b4_buff = (__ubuf__ uint32_t *)get_imm(0);
    ub_b4_buff[0] = 123; // write unified buffer: ok
    // TODO __gm__ output = .....;
    // 测试代码ok的，与上面等价
    GlobalTensor<uint32_t> globalTensor;
    globalTensor.SetGlobalBuffer((__gm__ uint32_t *)output);
    // globalTensor.SetValue(0, 12); // write global memory: got stucked
    //  刷新整个Data Cache，性能较差
    //  AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
    //  AscendC::DcciDst::CACHELINE_OUT>(
    //      globalTensor);
    //  AscendC::PipeBarrier<PIPE_ALL>();

    // // 测试代码ok的
    // *((__gm__ int32_t *)output) = 123;
    // // flush data cache to GM after signal to ensure it is visiable to other ranks
    // dcci_cacheline((__gm__ uint8_t *)output);
    // AscendC::PipeBarrier<PIPE_ALL>();

    // CpGM2UB<uint32_t>(ub_b4_buff, (__gm__ uint32_t *)input, sizeof(uint32_t) * 4);
    // AscendC::PipeBarrier<PIPE_ALL>();
    // CpUB2GM<uint32_t>((__gm__ uint32_t *)output, ub_b4_buff, sizeof(uint32_t) * 4);
    // AscendC::PipeBarrier<PIPE_ALL>();
    return;
}

// implementation of kernel function
extern "C" __global__ __aicore__ void mq_op_h2d() {
    mq_op_h2d_impl(nullptr);
    return;
}
