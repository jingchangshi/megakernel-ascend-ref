#if 0
g++ -x c++ "$0" -o ./main -I$ASCEND_HOME_PATH/include -L$ASCEND_HOME_PATH/lib64 -lascendcl && ./main "$@"
rc=$?
rm -f ./main
exit $rc
#endif

#include <stdio.h>
#include <stdlib.h>
#include "acl/acl.h"

#define OK(expr)                     \
    if ((expr) == 0) {               \
        printf("pass " #expr "\n");  \
    } else {                         \
        printf("fail " #expr "\n");  \
    }

int main(int argc, char *argv[]) {
    uint32_t deviceId = 0;
    if (argc > 1) {
        deviceId = (uint32_t)strtoul(argv[1], nullptr, 10);
    }
    printf("deviceId = %u\n", deviceId);
    OK(aclInit(nullptr));
    OK(aclrtSetDevice(deviceId));
    int *a = nullptr;
    size_t bytes = 61UL << 30;
    OK(aclrtMalloc((void**)&a, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    OK(aclrtFree(a));
    OK(aclrtResetDevice(deviceId));
    OK(aclFinalize());
    return 0;
}
