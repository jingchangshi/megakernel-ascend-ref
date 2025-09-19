#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include "baremix_custom_tiling.h"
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
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    const char *fn = "matmul_leaky";
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    const char *socVersion = "Ascend910B3";
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    size_t aFileSize = 32768 * sizeof(int16_t);
    size_t bFileSize = 32768 * sizeof(int16_t);
    size_t cFileSize = 16384 * sizeof(float);
    size_t biasFileSize = 640 * sizeof(float);
    size_t tilingFileSize = sizeof(TCubeTiling);
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    size_t workspaceSize = userWorkspaceSize + systemWorkspaceSize;
    std::cout << "workspaceSize " << workspaceSize << " tilingFileSize " << tilingFileSize << std::endl;
    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);
    TCubeTiling *ttt = (TCubeTiling *)tilingBuf;
    std::cout << "tiling M " << ttt->M << " tiling N " << ttt->N << " tiling Ka " << ttt->Ka << " tiling Kb " <<
        ttt->Kb << " tiling singleCoreM " << ttt->singleCoreM << " tiling singleCoreN " << ttt->singleCoreN <<
        std::endl;

    uint8_t *inputAHost;
    uint8_t *inputADevice;
    CHECK_ACL(aclrtMallocHost((void **)(&inputAHost), aFileSize));
    memset(inputAHost, 0, aFileSize);
    CHECK_ACL(aclrtMalloc((void **)&inputADevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(inputADevice, aFileSize, inputAHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *inputBHost;
    uint8_t *inputBDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&inputBHost), bFileSize));
    memset(inputBHost, 0, bFileSize);
    CHECK_ACL(aclrtMalloc((void **)&inputBDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(inputBDevice, bFileSize, inputBHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *outputCDevice;
    CHECK_ACL(aclrtMalloc((void **)&outputCDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *inputBiasHost;
    uint8_t *inputBiasDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&inputBiasHost), biasFileSize));
    memset(inputBiasHost, 0, biasFileSize);
    CHECK_ACL(aclrtMalloc((void **)&inputBiasDevice, biasFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(inputBiasDevice, biasFileSize, inputBiasHost, biasFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *tilingHost;
    uint8_t *tilingDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingHost, tilingFileSize, tilingBuf, tilingFileSize, ACL_MEMCPY_HOST_TO_HOST));
    CHECK_ACL(aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *workspaceDevice;
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // PersistentKernel流程测试
    void *add_cust_args[6];
    add_cust_args[0] = (void *)inputADevice;
    add_cust_args[1] = (void *)inputBDevice;
    add_cust_args[2] = (void *)inputBiasDevice;
    add_cust_args[3] = (void *)outputCDevice;
    add_cust_args[4] = (void *)workspaceDevice;
    add_cust_args[5] = (void *)tilingDevice;

    OpHandle op[] = {
        {
            .kernel_name = fn,
            .obj_name = target_obj.c_str(),
            .args = add_cust_args,
            .args_size = sizeof(add_cust_args),
            .type = 2,
        }
    };
    std::string libcb_path(argv[2]);
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, libcb_path, nullptr, 0, 0));
    std::cout << "mega done" << std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
