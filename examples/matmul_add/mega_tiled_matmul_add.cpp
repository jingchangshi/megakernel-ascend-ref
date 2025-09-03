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

#include "prof_utils.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#ifndef MatrixM
#define MatrixM 2048
#endif

#ifndef MatrixN
#define MatrixN 2048
#endif

#ifndef MatrixK
#define MatrixK 2048
#endif


#ifndef MatrixTM
#define MatrixTM 256
#endif

#ifndef MatrixTN
#define MatrixTN 512
#endif

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main(int argc, char* argv[])
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    const char *fn = "tiled_matmul_add";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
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

    // prepare input data
    void *tiled_matmul_add_args[5];
    uint64_t M = MatrixM, N = MatrixN, K = MatrixK;
    uint64_t TM = MatrixTM, TN = MatrixTN;

    std::vector<fp16_t> hostA(M * K), hostB(K * N), hostC(M * N), hostX(M * N);
    // fill matrix with random values
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostB, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);
    fill_random<fp16_t>(hostX, -5.0f, 5.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&tiled_matmul_add_args[0], M * K * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tiled_matmul_add_args[0], M * K * sizeof(uint16_t), hostA.data(),
                          M * K * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&tiled_matmul_add_args[1],  K * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tiled_matmul_add_args[1], K * N * sizeof(uint16_t), hostB.data(),
                          K * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // bias / ouput
    CHECK_ACL(aclrtMalloc(&tiled_matmul_add_args[2],  M * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tiled_matmul_add_args[2], M * N * sizeof(uint16_t), hostC.data(),
                          M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    // workspace
    CHECK_ACL(aclrtMalloc(&tiled_matmul_add_args[3],  M * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tiled_matmul_add_args[3], M * N * sizeof(uint16_t), hostX.data(),
                          M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    std::vector<void *> args(std::begin(tiled_matmul_add_args), std::end(tiled_matmul_add_args));
    args.push_back((void *)M);
    args.push_back((void *)N);
    args.push_back((void *)K);
    args.push_back((void *)TM);
    args.push_back((void *)TN);

    // create opHandle
    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = args.data(),
                    .args_size = args.size() * sizeof(args[0]),
                    .type = 2,
            }
    };


    CHECK_ACL(
            aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, NULL));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;


    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), M * N * sizeof(uint16_t), tiled_matmul_add_args[2],
                          M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // check result with a stride of 16
    check_gemm_sampled<fp16_t, fp16_t, fp16_t, fp16_t>(hostA, hostB, hostX, hostC, M, N, K);

//    report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}