#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include "megakernel.h"
using std::cout;
using std::endl;

#define BATCH_SIZE 1024
#define INTERMEDIATE_SIZE 1024
#define HIDDEN_SIZE 1024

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
    std::string target_obj = "./kernels/up_proj.o";
    const char *fn = "adapter";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 4;
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 常规流程测试
    if(0){
        printf("start %ld \n", (long)getpid());
        void *buf = NULL;
        long size = 0;
        FILE *fp = fopen(target_obj.c_str(), "r");
        fseek(fp, 0, SEEK_END);
        buf = malloc(size = ftell(fp));
        fseek(fp, 0, SEEK_SET);
        fread(buf, size, 1, fp);
        fclose(fp);

        rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF,.version=0,
                .data = buf, .length = (uint64_t)size,  };
        void *binHdl = NULL;
        CHECK_ACL(rtDevBinaryRegister(&binary, &binHdl));

        const size_t ms =  8 * 2048 * sizeof(uint16_t);
        void *arr[3];
        CHECK_ACL(aclrtMalloc(arr,  ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[0], ms, 1, ms));
        CHECK_ACL(aclrtMalloc(arr+1,  ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[1], ms, 2, ms));
        CHECK_ACL(aclrtMalloc(arr+2,  ms, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<void *> args(std::begin(arr), std::end(arr));
        CHECK_ACL(rtFunctionRegister(binHdl, fn ,fn, fn , 0));
        CHECK_ACL(rtKernelLaunch(fn, 10,args.data(), args.size() * sizeof(args[0]), NULL, stm));
        CHECK_ACL(aclrtSynchronizeStream(stm));

        /*char* result = (char *)malloc(ms);
        CHECK_ACL(aclrtMemcpy(result, ms, arr[2], ms, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
        printf("result %d\n", (int)result[0]);*/
        CHECK_ACL(aclrtDestroyStream(stm));
        CHECK_ACL(aclrtResetDevice(deviceId));
        CHECK_ACL(aclFinalize());
        printf("if(1) done\n");
        return 0;
    }


    void *up_proj_args[3];
    uint64_t M = BATCH_SIZE, N = INTERMEDIATE_SIZE, K = HIDDEN_SIZE;
    CHECK_ACL(aclrtMalloc(&up_proj_args[0], M * K * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&up_proj_args[1],  K * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&up_proj_args[2],  INTERMEDIATE_SIZE * HIDDEN_SIZE * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));

    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = up_proj_args,
                    .args_size = sizeof(up_proj_args),
                    .type = 0,
            }
    };

    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, "/home/w00494285/megakernel/libcb.so", NULL));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}