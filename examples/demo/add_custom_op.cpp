#include "kernel_operator.h"
#include "acl/acl.h"


// implementation of kernel function
extern "C" __attribute__((noinline)) __aicore__ void add_custom_impl()
{
#if 0
    /* 故障测试 */
    int *a = nullptr;
    *a = 12;
#endif
    return;
}

// implementation of kernel function
extern "C" __global__ __aicore__ void add_custom()
{
    add_custom_impl();
    return ;
}
