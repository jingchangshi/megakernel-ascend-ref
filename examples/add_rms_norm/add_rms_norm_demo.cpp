#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include "megakernel.h"
#include "tiling/add_rms_norm_tiling.h"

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


template<typename T>
void fill_random(T *des, uint64_t Length, T l, T r)
{
    for(int i=0;i<Length;++i){
        float cur = l + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (r - l);
        des[i]=static_cast<T>(cur);
    }
}

// void fill_bfloat16(bfloat16_t *des, uint64_t Length, float l, float r)
// {
//     for(int i=0;i<Length;++i){
//         float cur = l + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (r - l).float();
//         des[i]=AscendC::round_to_bfloat16(cur);
//     }
// }

const double eps=1.0/256;

template<typename T>
bool Eql(const T a, const T b)
{
    //计算绝对误差或相对误差
    return fabs(a-b)<fabs(a*eps)||fabs(a-b)<1e-6;
}
template<typename T>
bool Rms_Norm_Check(uint64_t numRow, uint64_t numCol, T *X1_in, T *X2_in, T *Gamma_in, const float epsilon, T *X_out, T *Y_out, float *Rstd_out)
{  
    for(int i=0;i<numRow;++i){
        for(int j=0;j<numCol;++j){
            uint64_t Off=i*numCol+j;
            if(!Eql<T>(X_out[Off],(float)X1_in[Off]+X2_in[Off])){
                printf("row = %d , col = %d\nAdd calc wrong! X_out = %.6f, Real_out = %.6f\n",
                i,
                j,
                X_out[Off],
                X1_in[Off]+X2_in[Off]);
                return 0;
            }
            // printf("X_out = %.6f , diff = %.6f\n",X_out[Off],(T)((float)X_out[Off]-(float)X1_in[Off]-(float)X2_in[Off]));
        }
        // puts("");
    }
    for(int i=0;i<numRow;++i){
        float sum=0;
        for(int j=0;j<numCol;++j){
            uint64_t Off=i*numCol+j;
            float cur_x=(float)X1_in[Off]+X2_in[Off];
            sum+=cur_x*cur_x;
            // printf("%.6f ",X_in[Off]);
        }
        // printf("\nsum=%.6f\n",sum);
        sum=sum/numCol+epsilon;
        sum=1.0/sqrt(sum);
        if(!Eql<T>(sum, Rstd_out[i])){
            printf("row = %d , Rstd_out calc wrong! Rstd_out = %.6f, Real_Rstd = %.6f\n",
                    i,
                    Rstd_out[i],
                    sum);
            return 0;
        }
        for(int j=0;j<numCol;++j){
            uint64_t Off=i*numCol+j;
            float cur_x=(float)X1_in[Off]+X2_in[Off];
            float cur_y=cur_x*sum*(float)Gamma_in[j];
            if(!Eql<T>(cur_y, Y_out[Off])){
                printf("row = %d , Y_out calc wrong! Y_out = %.6f, Real_Y = %.6f , diff = %.6f\n",
                        i,
                        Y_out[Off],
                        cur_y,
                        fabs(cur_y-Y_out[Off]));
                return 0;
            }
        }
    }
    return puts("check success"),1;
}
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
    const char *fn = "add_rms_norm";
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
    test
    */
    AsdOps::TilingTensor xShape,x1Shape,x2Shape,gammaShape,yShape,rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    x1Shape.DimCnt=x2Shape.DimCnt=xShape.DimCnt=yShape.DimCnt=XDIM;
    gammaShape.DimCnt=GAMMADIM;
    rstdShape.DimCnt=XDIM-GAMMADIM;

    //输入向量x的类型DTYPE 0：half 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型
    xShape.dtype=x1Shape.dtype=x2Shape.dtype=gammaShape.dtype=yShape.dtype=DTYPE;
    rstdShape.dtype=1;

    uint32_t *xinfo=(uint32_t*)malloc(3*sizeof(uint32_t));
    uint32_t *gammainfo=(uint32_t*)malloc(2*sizeof(uint32_t));
    uint32_t *rstdinfo=(uint32_t*)malloc(sizeof(uint32_t));
    xinfo[0]=2048;
    xinfo[1]=gammainfo[0]=128;
    xinfo[2]=gammainfo[1]=128;
    rstdinfo[0]=2048;
    xShape.info=xinfo;
    gammaShape.info=gammainfo;
    rstdShape.info=rstdinfo;
    
    const float epsilon=1.0;

    uint64_t TilingSize=sizeof(AsdOps::AddRmsNormForwardTilingData);
    AsdOps::AddRmsNormForwardTilingData *tiling_data_host = (AsdOps::AddRmsNormForwardTilingData*)malloc(TilingSize);
    AsdOps::AddRmsNormForwardTilingData *tiling_data_device;
    if(AsdOps::AddRmsNormTiling(xShape,gammaShape,epsilon,tiling_data_host))puts("Tiling fault!");

    uint64_t InputXSize=xShape.GetNumel()*sizeof(half);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(half);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);
    
    half *InputX1_host=(half*)malloc(InputXSize);
    half *InputX2_host=(half*)malloc(InputXSize);
    half *InputGamma_host=(half*)malloc(InputGammaSize);
    half *OutputX_host=(half*)malloc(InputXSize);
    half *OutputY_host=(half*)malloc(InputXSize);
    float *OutputRstd_host=(float*)malloc(RstdSize);

    // memset(InputX1_host,0,InputXSize);
    // memset(InputX2_host,0,InputXSize);
    // memset(InputGamma_host,0,InputGammaSize);
    // memset(OutputX_host,0,InputXSize);
    // memset(OutputY_host,0,InputXSize);
    // memset(OutputRstd_host,0,RstdSize);

    fill_random<half>(InputX1_host, xShape.GetNumel(), -5.0, 5.0);
    fill_random<half>(InputX2_host, xShape.GetNumel(), -5.0, 5.0);
    fill_random<half>(InputGamma_host, gammaShape.GetNumel(), -5.0, 5.0);
    // fill_bfloat16(InputX1_host, xShape.GetNumel(), -5.0, 5.0);
    // fill_bfloat16(InputX2_host, xShape.GetNumel(), -5.0, 5.0);
    // fill_bfloat16(InputGamma_host, gammaShape.GetNumel(), -5.0, 5.0);
    memset(OutputX_host,0,InputXSize);
    memset(OutputY_host,0,InputXSize);
    memset(OutputRstd_host,0,RstdSize);

    half *InputX1_device;
    half *InputX2_device;
    half *InputGamma_device;
    half *OutputX_device;
    half *OutputY_device;
    float *OutputRstd_device;

    CHECK_ACL(aclrtMalloc((void **)&InputX1_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputX2_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&tiling_data_device, TilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(InputX1_device, InputXSize, InputX1_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputX2_device, InputXSize, InputX2_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host, InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputX_device, InputXSize, OutputX_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputY_device, InputXSize, OutputY_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputRstd_device, RstdSize, OutputRstd_host, RstdSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(tiling_data_device, TilingSize,
                         tiling_data_host, TilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    void *rms_norm_args[7];
    rms_norm_args[0]=(void*)InputX1_device;
    rms_norm_args[1]=(void*)InputX2_device;
    rms_norm_args[2]=(void*)InputGamma_device;
    rms_norm_args[3]=(void*)OutputY_device;
    rms_norm_args[4]=(void*)OutputRstd_device;
    rms_norm_args[5]=(void*)OutputX_device;
    rms_norm_args[6]=(void*)tiling_data_device;
    
    printf("%d\n%d\n%d\n%d\n%d\n%.4f\n%.4f\n%d\n",tiling_data_host->numRow,
    tiling_data_host->numCol,
    tiling_data_host->blockFactor,
    tiling_data_host->rowFactor,
    tiling_data_host->ubFactor,
    tiling_data_host->epsilon,
    tiling_data_host->avgFactor,
    tiling_data_host->tilingkey);
    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = rms_norm_args,
                    .args_size = sizeof(rms_norm_args),
                    .type = 1,
            }
    };
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, libcb_path, rms_norm_args, sizeof(rms_norm_args), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;


    CHECK_ACL(aclrtMemcpy(OutputX_host, InputXSize, OutputX_device, InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputY_host, InputXSize, OutputY_device, InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputRstd_host, RstdSize, OutputRstd_device, RstdSize, ACL_MEMCPY_DEVICE_TO_HOST));

    if(Rms_Norm_Check<half>(tiling_data_host->numRow, tiling_data_host->numCol,
                InputX1_host, InputX2_host, InputGamma_host, epsilon,
                OutputX_host, OutputY_host, OutputRstd_host))puts("add_rms_norm calc success!!! yeah!!");
    else puts("add_rms_norm calc wrong, noooo!! ToT");



    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

