#include <experiment/runtime/runtime/kernel.h>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
using std::cout;
using std::endl;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main()
{
    int ret = 0;

    // 初始化
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    CHECK_ACL(aclrtCreateStream(&stm));


    struct Args{
        const char kernelName[32] = {"testFunc"};
        const char soName[32] = {"test_lib.so"};
    }args;

    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct Args, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct Args, soName);

    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", 5, &rtArgs, NULL, (rtStream_t)stm, 0);
    //while(1);
    cout<<"aicpu launch "<<ret<<endl;
    
    CHECK_ACL(aclrtSynchronizeStream(stm));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}