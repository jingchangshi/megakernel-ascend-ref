#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include "megakernel.h"
#include "tiling/rms_norm_tiling_data.h"
#include "build_tile_graph.h"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
#include <fstream>  
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
#define XDIM 3
#define GAMMADIM 2
#define DTYPE 0

using std::cout;
using std::endl;
using namespace Mega;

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
        float cur = static_cast<float>(l) + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * static_cast<float>(r - l);
        des[i]=static_cast<T>(cur);
    }
}

const float eps=1.0/256;

template<typename T>
bool Eql(const T a, const T b)
{
    //计算绝对误差或相对误差
    return fabs(a-b)<fabs(a*eps)||fabs(a-b)<1e-6;
}
template<typename T>
bool Rms_Norm_Check(uint64_t numRow, uint64_t numCol, uint64_t stride, T *X_in, T *Gamma_in, const float epsilon, T *Y_out, float *Rstd_out)
{  
    for(int i=0;i<numRow;++i){
        float sum=0;
        for(int j=0;j<numCol;++j){
            uint64_t Off=i * stride + j + 4096;
            sum+=(float)X_in[Off]*(float)X_in[Off];
            // printf("%.6f ",X_in[Off]);
        }
        // printf("\nsum=%.6f\n",sum);
        sum=sum/numCol+epsilon;
        sum=1.0/sqrt(sum);
        if(!Eql<float>(sum, (float)Rstd_out[i])){
            printf("row = %d , Rstd_out calc wrong! Rstd_out = %.6f, Real_Rstd = %.6f\n",
                    i,
                    Rstd_out[i],
                    sum);
            return 0;
        }
        for(int j=0;j<numCol;++j){
            uint64_t Off=i * stride + j + 4096;
            float cur=(float)X_in[Off]*sum*(float)Gamma_in[j];
            if(!Eql<float>(cur, (float)Y_out[i * numCol + j])){
                printf("row = %d , col = %d , Y_out calc wrong! Y_out = %.6f, Real_Y = %.6f , diff = %.6f\n",
                        i,
                        j,
                        Y_out[i * numCol + j],
                        cur,
                        fabs(cur-(float)Y_out[i * numCol + j]));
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
    Mega::TilingTensor xShape, gammaShape, yShape, rstdShape;

    // //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    // xShape = TilingTensor(2, {1, 2048});
    // gammaShape = TilingTensor(1, {2048});
    // yShape = TilingTensor(2, {1, 2048});
    // rstdShape = TilingTensor(1, {1});

    xShape = TilingTensor(3, {1, 32, 128}); // {5120, 128, 1} -> tiling  1 core -> 0,4096,4618 offset?
    gammaShape = TilingTensor(1, {128}); 
    yShape = TilingTensor(3, {1, 32, 128});
    rstdShape = TilingTensor(2, {1, 32});

    //输入向量x的类型DTYPE 0：bfloat16 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型
    
    const float epsilon=1e-6;

    uint64_t InputXSize=1*5120*sizeof(bfloat16);
    // uint64_t InputXSize=xShape.GetNumel()*sizeof(bfloat16);
    uint64_t InputYSize=yShape.GetNumel()*sizeof(bfloat16);
    uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(bfloat16);
    uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);
    bfloat16 *InputX_host=(bfloat16*)malloc(InputXSize);
    bfloat16 *InputGamma_host=(bfloat16*)malloc(InputGammaSize);
    bfloat16 *OutputY_host=(bfloat16*)malloc(InputYSize);
    float *OutputRstd_host=(float*)malloc(RstdSize);

    // fill_random<bfloat16>(InputX_host, xShape.GetNumel(), -5.0, 5.0);
    // fill_random<bfloat16>(InputGamma_host, gammaShape.GetNumel(), -5.0, 5.0);
    // std::vector<bfloat16> hostAFP32(xShape.GetNumel());          // layernorm_output.bin (FP32)
    // std::vector<bfloat16> hostBFP32(gammaShape.GetNumel());  // qkv_weight.bin (FP32)

   

    std::ifstream bin_file("/home/y00648680/matmul_tp2.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/sglang_decode_inputs.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file("/home/y00648680/result/rms_norm_input1.bin", std::ios::binary | std::ios::ate);
    const size_t file_size_bytes = bin_file.tellg();
    printf("file_size_bytes: %d\n", file_size_bytes);
    std::vector<bfloat16> hostAFP32(file_size_bytes / sizeof(bfloat16)); 
    // printf("file_size_bytes: %zu\n", file_size_bytes);
    // const size_t file_size_bytes = xShape.GetNumel() * sizeof(bfloat16);
    bin_file.seekg(0, std::ios::beg);
    bin_file.read(reinterpret_cast<char*>(hostAFP32.data()), file_size_bytes);

    for (int i = 0; i < hostAFP32.size(); ++i) {
        // 通过 float 进行精确转换
        bfloat16 float_value = static_cast<bfloat16>(hostAFP32[i]);
        // 存储到新的 fp16 数组或原地转换（如果内存布局相同）
        InputX_host[i] = float_value;
        if (i<10){
            std::cout<<"i:"<<InputX_host[i]<<std::endl;
        }
    }

    // std::ifstream bin_file1("/home/y00648680/result/rms_norm_input2.bin", std::ios::binary | std::ios::ate);
    std::ifstream bin_file1("/home/y00648680/q_norm_tp2.bin", std::ios::binary | std::ios::ate);
    // std::ifstream bin_file1("/home/y00648680/result/sglang_layernorm_weight.bin", std::ios::binary | std::ios::ate);
    const size_t file_size_bytes1 = bin_file1.tellg();;
    // const size_t file_size_bytes1 = gammaShape.GetNumel() * sizeof(bfloat16);
    std::vector<bfloat16> hostBFP32(file_size_bytes1 / sizeof(bfloat16));
    bin_file1.seekg(0, std::ios::beg);
    bin_file1.read(reinterpret_cast<char*>(hostBFP32.data()), file_size_bytes1);

    for (int i = 0; i < hostBFP32.size(); ++i) {
        // 通过 float 进行精确转换
        bfloat16 float_value1 = static_cast<bfloat16>(hostBFP32[i]);
        // 存储到新的 fp16 数组或原地转换（如果内存布局相同）
        InputGamma_host[i] = float_value1;
        //hostB[i] = float_value1;
        if (i<10){
            std::cout<<"j:"<<InputGamma_host[i]<<std::endl;
        }
    }


    memset(OutputY_host,0,InputYSize);
    memset(OutputRstd_host,0,RstdSize);

    bfloat16 *InputX_device;
    bfloat16 *InputGamma_device;
    bfloat16 *OutputY_device;
    float *OutputRstd_device;

    CHECK_ACL(aclrtMalloc((void **)&InputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(InputX_device, InputXSize, InputX_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host, InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputY_device, InputYSize, OutputY_host, InputYSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputRstd_device, RstdSize, OutputRstd_host, RstdSize, ACL_MEMCPY_HOST_TO_DEVICE));


    //Mega::RmsNormForwardTilingData rms_norm_args;
    auto rms_norm_args = (Mega::RmsNormForwardTilingData *)malloc(sizeof(Mega::RmsNormForwardTilingData));
    if(Mega::RmsNormTiling((void*)((bfloat16*)InputX_device), InputGamma_device, OutputY_device, OutputRstd_device, 
                            xShape, gammaShape, epsilon, rms_norm_args, 2, 2560, 0, 16)) puts("Tiling fault!");



    printf("[Tiling data] \n numRow: %d\n numCol: %d\n stride: %d\n blockFactor: %d\n rowFactor: %d\n ubFactor: %d\n epsilon: %.6f\n avgFactor: %.5f\n tilingkey: %d\n",
    rms_norm_args->numRow,
    rms_norm_args->numCol,
    rms_norm_args->stride,
    rms_norm_args->blockFactor,
    rms_norm_args->rowFactor,
    rms_norm_args->ubFactor,
    rms_norm_args->epsilon,
    rms_norm_args->avgFactor,
    rms_norm_args->tilingkey);

    // InputX
    auto inputANode = std::make_shared<InputNode>(InputX_device,
                      std::vector<int>(xShape.info.begin(), xShape.info.end()));
    
    //InputGamma
    auto inputBNode = std::make_shared<InputNode>(InputGamma_device,
                      std::vector<int>(gammaShape.info.begin(), gammaShape.info.end()));

    auto RmsNormNode = std::make_shared<OpNode>(
                    std::vector<void*>{OutputY_device, OutputRstd_device},
                    std::vector<void*>{InputX_device, InputGamma_device},
                    std::vector<std::vector<int>>{std::vector<int>(yShape.info.begin(), yShape.info.end()), 
                        std::vector<int>(rstdShape.info.begin(), rstdShape.info.end())},
                    int((yShape.GetNumel() / gammaShape.GetNumel() + rms_norm_args->blockFactor - 1) / rms_norm_args->blockFactor),
                    "rms_norm_forward","rms_norm_op.o",
                    rms_norm_args, sizeof(*rms_norm_args), 1);

    //  //InputX
    // auto inputANode = std::make_shared<InputNode>(InputX_device,
    //                   std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    
    // //InputGamma
    // auto inputBNode = std::make_shared<InputNode>(InputGamma_device,
    //                   std::vector<int>{int(gammaShape.info[0])});

    // auto RmsNormNode = std::make_shared<OpNode>(
    //                 std::vector<void*>{OutputY_device, OutputRstd_device},
    //                 std::vector<void*>{InputX_device, InputGamma_device},
    //                 std::vector<std::vector<int>>{{int(yShape.info[0]), int(yShape.info[1])}, {int(rstdShape.info[0])}},
    //                 int((yShape.info[0] + rms_norm_args->blockFactor - 1) / rms_norm_args->blockFactor),
    //                 "rms_norm_forward","rms_norm_op.o",
    //                 rms_norm_args, sizeof(*rms_norm_args), 1);


    
    OpGraphTileConverter RmsNormConverter;

    RmsNormConverter.addInputNode(inputANode);
    RmsNormConverter.addInputNode(inputBNode);
    
    RmsNormConverter.addOp(RmsNormNode);

    RmsNormConverter.process();

    // RmsNormConverter.printResults();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = RmsNormConverter.generateOpHandles(&opDataPtr);

    auto ctx = RmsNormConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();



    CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 20, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    // CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, libcb_path, rms_norm_args, sizeof(rms_norm_args), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;

    
    CHECK_ACL(aclrtMemcpy(OutputY_host, InputYSize, OutputY_device, InputYSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputRstd_host, RstdSize, OutputRstd_device, RstdSize, ACL_MEMCPY_DEVICE_TO_HOST));

    std::string dataPath = "/home/y00648680/result/"; 
    std::string bin_path1 =  dataPath + "./rms_norm_solo_check_base1.bin";
    bool write_success = static_cast<bool>(
        std::ofstream(bin_path1, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(OutputY_host), yShape.GetNumel() * sizeof(bfloat16))
    );
    

   
    // if(Rms_Norm_Check<bfloat16>(rms_norm_args->numRow, rms_norm_args->numCol, 2048,
    //             InputX_host, InputGamma_host, epsilon,
    //             OutputY_host, OutputRstd_host))puts("rms_norm calc success!!! yeah!!");
    // else puts("rms_norm calc wrong, noooo!! ToT");



    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

