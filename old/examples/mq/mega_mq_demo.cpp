#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include "megakernel.h"
using std::cout;
using std::endl;

#define CHECK_ACL(x)                                                            \
    do {                                                                        \
        aclError __ret = x;                                                     \
        if (__ret != ACL_ERROR_NONE) {                                          \
            fprintf(stderr, "%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                       \
    } while (0);

int main(int argc, char *argv[]) // ./a.out [path to kernel object file ] [path to libcb.so]
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "usage: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    const char *fn = "mq_op_h2d";
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create aicpu stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 常规流程测试
    if (0) {
        printf("start %ld \n", (long)getpid());
        void *buf = NULL;
        long size = 0;
        FILE *fp = fopen(target_obj.c_str(), "r");
        fseek(fp, 0, SEEK_END);
        buf = malloc(size = ftell(fp));
        fseek(fp, 0, SEEK_SET);
        fread(buf, size, 1, fp);
        fclose(fp);

        rtDevBinary_t binary{
            .magic = RT_DEV_BINARY_MAGIC_ELF,
            .version = 0,
            .data = buf,
            .length = (uint64_t)size,
        };
        void *binHdl = NULL;
        CHECK_ACL(rtDevBinaryRegister(&binary, &binHdl));

        const size_t ms = 8 * 2048 * sizeof(uint16_t);
        void *arr[3];
        CHECK_ACL(aclrtMalloc(arr, ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[0], ms, 1, ms));
        CHECK_ACL(aclrtMalloc(arr + 1, ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[1], ms, 2, ms));
        CHECK_ACL(aclrtMalloc(arr + 2, ms, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<void *> args(std::begin(arr), std::end(arr));
        CHECK_ACL(rtFunctionRegister(binHdl, fn, fn, fn, 0));
        CHECK_ACL(rtKernelLaunch(fn, 10, args.data(), args.size() * sizeof(args[0]), NULL, stm));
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

    // PersistentKernel流程测试
    void *add_cust_args[3];
    CHECK_ACL(aclrtMalloc(&add_cust_args[0], 2 << 20, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&add_cust_args[1], 2 << 20, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&add_cust_args[2], 2 << 20, ACL_MEM_MALLOC_HUGE_FIRST));

    OpHandle op[] = {
        {
         .kernel_name = fn,
         .obj_name = target_obj.c_str(),
         .args = add_cust_args,
         .args_size = sizeof(add_cust_args),
         .type = 1,
         }
    };
    std::string libcb_path(argv[2]);

    aclrtStream aicpu_agent_stream = nullptr;
    printf("create aicpu agent stream \n");
    CHECK_ACL(aclrtCreateStream(&aicpu_agent_stream)); // req stream
    printf("create aicpu agent stream success!\n");
    // blockdim是分配的aicore的数量
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 6, 3, stm, libcb_path, nullptr, 4, 1));
    std::vector<uint32_t> vec_h{1, 2, 3, 4};
    uint32_t *data_h = vec_h.data();
    void *data_d;
    uint32_t size = sizeof(uint32_t) * 4;
    void *output_d = nullptr;
    CHECK_ACL(aclrtMalloc(&data_d, size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&output_d, size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data_d, size, data_h, size, ACL_MEMCPY_HOST_TO_DEVICE));
    void *params[2];
    params[0] = data_d;
    params[1] = output_d;
    printf("===================data passed to aclrtLaunchMegaTask is %p\n", params);
    CHECK_ACL(aclrtLaunchMegaTask(aicpu_agent_stream, params));
    printf("launch mega task done!\n");
    CHECK_ACL(aclrtSynchronizeStream(aicpu_agent_stream));
    std::cout << "mega req stream sync done" << std::endl;

    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega stream sync done" << std::endl;
    void *output_h = (void *)malloc(size);
    CHECK_ACL(aclrtMemcpy(output_h, size, output_d, size, ACL_MEMCPY_DEVICE_TO_HOST));
    uint32_t *res = (uint32_t *)output_h;
    for (int i = 0; i < 4; i++) {
        std::cout << res[i] << std::endl;
    }
    CHECK_ACL(aclrtDestroyStream(stm));

    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
