<<<<<<< HEAD
=======
#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include "megakernel.h"
#include "tiling_data.h"

#define XDIM 3
#define GAMMADIM 2
#define DTYPE 0

using std::cout;
using std::endl;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

// void Generate_TestData()


int main(int argc, char* argv[]) // ./a.out [path to kernel object file ] [path to libcb.so]
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);
        
        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    const char *fn = "rms_norm_forward";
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

    /*
    rms_norm
    input
    {
        X : TilingTensor   2048*2048
        gamma : TilingTensor    2048
        epsilon : float
    }
    output
    {
        Y : TilingTensor   //same shape with X
        rstd : TilingTensor   //same shape with X.row   2048
    }
    
    
    
    */ 

    /*
    test 1      ----        no need to split
    */
    AsdOps::TilingTensor xShape,gammaShape,yShape,rstdShape;
    xShape.DimCnt=yShape.DimCnt=XDIM;
    gammaShape.DimCnt=GAMMADIM;
    rstdShape.DimCnt=XDIM-GAMMADIM;
    xShape.dtype=gammaShape.dtype=yShape.dtype=rstdShape.dtype=DTYPE;
    uint32_t *xinfo=(uint32_t*)malloc(3*sizeof(uint32_t));
    uint32_t *gammainfo=(uint32_t*)malloc(2*sizeof(uint32_t));
    xinfo[0]=1024;
    xinfo[1]=gammainfo[0]=128;
    xinfo[2]=gammainfo[1]=64;
    xShape.DimCnt=3;
    xShape.info=xinfo;
    gammaShape.DimCnt=2;
    gammaShape.info=gammainfo;
    uint64_t dtypekey=10;
    uint64_t TilingSize=sizeof(AsdOps::RmsNormForwardTilingData);
    AsdOps::RmsNormForwardTilingData *tiling_data_host = (AsdOps::RmsNormForwardTilingData*)malloc(TilingSize);
    AsdOps::RmsNormForwardTilingData *tiling_data_device;
    const float epsilon=1.0;
    if(AsdOps::RmsNormTiling(xShape,gammaShape,epsilon,tiling_data_host))puts("Tiling fault!");
    uint64_t InputXSize=xShape.GetNumel()*sizeof(half);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(half);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(half);
    half *InputX_host=(half*)malloc(InputXSize);
    half *InputGamma_host=(half*)malloc(InputGammaSize);
    half *OutputY_host=(half*)malloc(InputXSize);
    half *OutputRstd_host=(half*)malloc(RstdSize);
    memset(InputX_host,0,InputXSize);
    memset(InputGamma_host,0,InputGammaSize);
    memset(OutputY_host,0,InputXSize);
    memset(OutputRstd_host,0,RstdSize);
    half *InputX_device;
    half *InputGamma_device;
    half *OutputY_device;
    half *OutputRstd_device;
    CHECK_ACL(aclrtMalloc((void **)&InputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&tiling_data_device, TilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(InputX_device, InputXSize, InputX_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host, InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputY_device, InputXSize, OutputY_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputRstd_device, RstdSize, OutputRstd_host, RstdSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(tiling_data_device, TilingSize,
                         tiling_data_host, TilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    void *rms_norm_args[6];
    rms_norm_args[0]=(void*)InputX_device;
    rms_norm_args[1]=(void*)InputGamma_device;
    rms_norm_args[2]=(void*)OutputY_device;
    rms_norm_args[3]=(void*)OutputRstd_device;
    rms_norm_args[4]=(void*)tiling_data_device;
    rms_norm_args[5]=(void*)&dtypekey;
    
    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = rms_norm_args,
                    .args_size = sizeof(rms_norm_args),
                    .type = 1,
            }
    };
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, libcb_path, nullptr));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

>>>>>>> a44d70a (compiling success)
