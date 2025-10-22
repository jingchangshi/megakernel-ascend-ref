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
#include "build_tile_graph.h"

#define XDIM 3
#define GAMMADIM 2
#define DTYPE 0

using std::cout;
using std::endl;
using namespace AsdOps;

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
    //输入向量x的类型DTYPE 0：half 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型

    xShape = TilingTensor(2, {2, 2048});
    x1Shape = TilingTensor(2, {2, 2048});
    x2Shape = TilingTensor(2, {2, 2048});
    gammaShape = TilingTensor(1, {2048});
    yShape = TilingTensor(2, {2, 2048});
    rstdShape = TilingTensor(1, {2});

    uint64_t InputXSize=xShape.GetNumel()*sizeof(half);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(half);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);
    
    half *InputX1_host=(half*)malloc(InputXSize);
    half *InputX2_host=(half*)malloc(InputXSize);
    half *InputGamma_host=(half*)malloc(InputGammaSize);
    half *OutputX_host=(half*)malloc(InputXSize);
    half *OutputY_host=(half*)malloc(InputXSize);
    float *OutputRstd_host=(float*)malloc(RstdSize);

    fill_random<half>(InputX1_host, xShape.GetNumel(), -5.0, 5.0);
    fill_random<half>(InputX2_host, xShape.GetNumel(), -5.0, 5.0);
    fill_random<half>(InputGamma_host, gammaShape.GetNumel(), -5.0, 5.0);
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

    CHECK_ACL(aclrtMemcpy(InputX1_device, InputXSize, InputX1_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputX2_device, InputXSize, InputX2_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host, InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputX_device, InputXSize, OutputX_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputY_device, InputXSize, OutputY_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputRstd_device, RstdSize, OutputRstd_host, RstdSize, ACL_MEMCPY_HOST_TO_DEVICE));

    const float epsilon=1.0;

    uint64_t TilingSize=sizeof(AsdOps::AddRmsNormForwardTilingData);
    AsdOps::AddRmsNormForwardTilingData *add_rms_norm_args = (AsdOps::AddRmsNormForwardTilingData*)malloc(TilingSize);
    if(AsdOps::AddRmsNormTiling(InputX1_device, InputX2_device, InputGamma_device, OutputX_device, OutputY_device, OutputRstd_device,
                                xShape, gammaShape, epsilon, add_rms_norm_args, DTYPE))puts("Tiling fault!");

    
    printf("%d\n%d\n%d\n%d\n%d\n%.4f\n%.4f\n%d\n",add_rms_norm_args->numRow,
    add_rms_norm_args->numCol,
    add_rms_norm_args->blockFactor,
    add_rms_norm_args->rowFactor,
    add_rms_norm_args->ubFactor,
    add_rms_norm_args->epsilon,
    add_rms_norm_args->avgFactor,
    add_rms_norm_args->tilingkey);

    auto inputX1Node = std::make_shared<InputNode>(InputX1_device,
                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    
    auto inputX2Node = std::make_shared<InputNode>(InputX2_device,
                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    //InputGamma
    auto inputGammaNode = std::make_shared<InputNode>(InputGamma_device,
                      std::vector<int>{int(gammaShape.info[0])});

    auto AddRmsNormNode = std::make_shared<OpNode>(
                    std::vector<void*>{OutputX_device, OutputY_device, OutputRstd_device},
                    std::vector<void*>{InputX1_device, InputX2_device, InputGamma_device},
                    std::vector<std::vector<int>>{{int(xShape.info[0]), int(xShape.info[1])},
                                                  {int(xShape.info[0]), int(xShape.info[1])},
                                                  {int(xShape.info[0])}},
                    std::vector<TileInfo>{TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                                          TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                                          TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor)})},
                    "add_rms_norm","add_rms_norm_op.o",
                    add_rms_norm_args, sizeof(*add_rms_norm_args), 1);
    
    OpGraphTileConverter AddRmsNormConverter;

    AddRmsNormConverter.addInputNode(inputX1Node);
    AddRmsNormConverter.addInputNode(inputX2Node);
    AddRmsNormConverter.addInputNode(inputGammaNode);
    
    AddRmsNormConverter.addOp(AddRmsNormNode);

    AddRmsNormConverter.process();

    std::vector<OpHandle> op = AddRmsNormConverter.generateOpHandles();
    auto ctx = AddRmsNormConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();


    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;


    CHECK_ACL(aclrtMemcpy(OutputX_host, InputXSize, OutputX_device, InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputY_host, InputXSize, OutputY_device, InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputRstd_host, RstdSize, OutputRstd_device, RstdSize, ACL_MEMCPY_DEVICE_TO_HOST));

    if(Rms_Norm_Check<half>(add_rms_norm_args->numRow, add_rms_norm_args->numCol,
                InputX1_host, InputX2_host, InputGamma_host, epsilon,
                OutputX_host, OutputY_host, OutputRstd_host))puts("add_rms_norm calc success!!! yeah!!");
    else puts("add_rms_norm calc wrong, noooo!! ToT");



    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

