
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include "megakernel.h"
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
    int32_t deviceId = 1;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    CHECK_ACL(aclrtCreateStream(&stm));






    OpHandle op[0];
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, NULL, NULL));
    
    CHECK_ACL(aclrtSynchronizeStream(stm));
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}