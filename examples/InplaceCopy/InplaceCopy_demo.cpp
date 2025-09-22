#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include "megakernel.h"
#include "tiling/InplaceCopy_tiling.h"

#define XDIM 2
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

const double eps=1.0/256;

template<typename T>
bool Eql(T a, T b)
{
    return fabs(a-b)<1e-8;
}

template<typename T>
bool check(uint32_t TensorNum, TensorShape *xShape, T *InputX, T *OutputY)
{
    T *curX_addr=InputX;
    T *curY_addr=OutputY;
    for(int i=0;i<TensorNum;++i){
        printf("tensor#%d shape : [%d,%d]\n",i,xShape[i].info[0],xShape[i].info[1]);
        for(int a=0;a<xShape[i].info[0];++a)
            for(int b=0;b<xShape[i].info[1];++b){
                T *tmpX_addr = curX_addr+xShape[i].info[1]*a+b;
                T *tmpY_addr = curY_addr+xShape[i].info[1]*a+b;
                // printf("Input = %d , Output = %d\n",*tmpX_addr,*tmpY_addr);
                if(!Eql<T>(*tmpX_addr,*tmpY_addr)){
                    printf("tensor#%d element#(%d,%d) Offset#%d = %.4f , but output = %.4f\n",i, a, b, a*xShape[i].info[1]+b, *tmpX_addr, *tmpY_addr);
                    return false;
                }
                // if((*tmpX_addr)!=(*tmpY_addr)){
                //     printf("tensor#%d element#(%d,%d) Offset#%d = %d , but output = %d\n",i, a, b, a*xShape[i].info[1]+b, *tmpX_addr, *tmpY_addr);
                //     return false;
                // }
            }
        curX_addr=curX_addr+xShape[i].GetNumel();
        curY_addr=curY_addr+xShape[i].GetNumel();
    }
    return puts("check success"),true;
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
    const char *fn = "foreach_copy";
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

    Input :
        X --- [batchsize,tensorShpae]  ---- [20,128,32]
    Output :
        Y --- [batchsize,tensorShape]  ---- [20,128,32]   same as X
    
    */

    uint32_t TensorNum=20;
    //simple test --- tensor number equal to aicore number
    AsdOps::TensorShape *xShape=(AsdOps::TensorShape*)malloc(TensorNum*sizeof(AsdOps::TensorShape));
    for(int i=0;i<TensorNum;++i){
        xShape[i].DimCnt=XDIM;
        xShape[i].dtype=DATA_TYPE::HALF;
        xShape[i].info[0]=2499-i*100;
        xShape[i].info[1]=666+i;
    }

    uint64_t TilingSize=sizeof(AsdOps::ForeachCommonTilingData);
    AsdOps::ForeachCommonTilingData *tiling_data_host = (AsdOps::ForeachCommonTilingData*)malloc(TilingSize);
    AsdOps::ForeachCommonTilingData *tiling_data_device;
    AsdOps::ForeachCommonTiling tiling_;
    tiling_.Init(xShape,TensorNum);
    if(tiling_.RunBigKernelTiling(tiling_data_host))puts("Tiling fault!");

    uint64_t OffsetSize=(TensorNum+1)*8;
    uint64_t InputXSize=OffsetSize;
    for(int i=0;i<TensorNum;++i)InputXSize+=xShape[i].GetNumel()*sizeof(half);
    half *InputX_host=(half*)malloc(InputXSize);
    half *OutputY_host=(half*)malloc(InputXSize);

    fill_random<half>(InputX_host, InputXSize/GetDataTypeSize(DATA_TYPE::HALF), -100, 100);

    half *InputX_device;
    half *OutputY_device;

    //测试初始值是否不为0
    cout<<(int16_t)InputX_host[100];

    CHECK_ACL(aclrtMalloc((void **)&InputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&tiling_data_device, TilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    /*
    输入数据需要进行处理：
    在算子计算的过程中，需要快速得到每个向量的起始地址，得在输入数据的部分处理出每个向量的起始地址
    为此传入Global Memory的数据由两部分拼接组成
    第一部分为每一个向量数据的起始地址，大小为OffsetSize
    第二部分为输入的向量数据(就是向量的所有元素)
    两部分数据直接前后拼接，其中完整数据的前8 Byte用于记录第一部分的起始地址的Offset，用于快速查找每个向量的起始地址
    */

    uint64_t *tmp_hostX_ptr=(uint64_t*)InputX_host;
    uint64_t *tmp_hostY_ptr=(uint64_t*)OutputY_host;
    uint64_t *tmp_deviceX_ptr=(uint64_t*)InputX_device;
    uint64_t *tmp_deviceY_ptr=(uint64_t*)OutputY_device;
    tmp_hostX_ptr[0]=8;
    tmp_hostY_ptr[0]=8;
    uint64_t sum=OffsetSize;
    for(int i=0;i<TensorNum;++i){
        uint64_t Addr_Off=i+1;
        tmp_hostX_ptr[Addr_Off]=(uint64_t)((uint8_t*)tmp_deviceX_ptr+sum);
        tmp_hostY_ptr[Addr_Off]=(uint64_t)((uint8_t*)tmp_deviceY_ptr+sum);
        sum+=xShape[i].GetNumel()*sizeof(half);
    }

    CHECK_ACL(aclrtMemcpy(InputX_device, InputXSize, InputX_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(OutputY_device, InputXSize, OutputY_host, InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(tiling_data_device, TilingSize,
                         tiling_data_host, TilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    
    void *InplaceZero_args[3];
    InplaceZero_args[0]=(void*)InputX_device;
    InplaceZero_args[1]=(void*)OutputY_device;
    InplaceZero_args[2]=(void*)tiling_data_device;
    
    printf("%lu\n%d\n",tiling_data_host->inputsTensorUbSize,tiling_data_host->tilingkey);

    for(int i=0;i<20;++i){
        printf("tile#%d calc from tensor#%d Offset#%d to tensor#%d Offset%d\n",
            i,
            tiling_data_host->tensorStartList[i],
            tiling_data_host->tensorStartOffsetList[i],
            tiling_data_host->tensorEndList[i],
            tiling_data_host->tensorEndOffsetList[i]);
    }

    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = InplaceZero_args,
                    .args_size = sizeof(InplaceZero_args),
                    .type = 1,
            }
    };
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 3, stm, libcb_path, InplaceZero_args, sizeof(InplaceZero_args), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;

    
    CHECK_ACL(aclrtMemcpy(OutputY_host, InputXSize, OutputY_device, InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));

    if(check<half>(TensorNum, xShape, (half*)((uint8_t*)InputX_host+OffsetSize), (half*)((uint8_t*)OutputY_host+OffsetSize)))puts("InplaceCopy success!!! yeah!!");
    else puts("InplaceCopy wrong, noooo!! ToT");



    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

