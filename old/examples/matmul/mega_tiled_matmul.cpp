#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <tuple>

#include "kernel_operator.h"

#include "megakernel.h"

#include "build_tile_graph.h"
#include "data_pack.h"

using std::cout;
using std::endl;

#define KB (1ULL << 10)
#define MB (1ULL << 20)
#define GB (1ULL << 30)

#include "prof_utils.h"

#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

using DataType = bfloat16;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

using MatmulShape = std::tuple<int, int, int>;

constexpr int32_t BUFFER_NUM = 2; 

struct AddCustomTilingData
{
    uint32_t totalLength;
    uint32_t tileNum;
};

class KernelAdd {
public:
    __aicore__ inline KernelAdd(){}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
        // get start index for current core, core parallel
        xGm.SetGlobalBuffer((__gm__ float *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ float *)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ float *)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        // pipe alloc memory to queue, the unit is Bytes
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(float));
    }
    __aicore__ inline void Process(){
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        // tiling strategy, pipeline parallel
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
        AscendC::LocalTensor<float> yLocal = inQueueY.AllocTensor<float>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        AscendC::DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        // deque input tensors from VECIN queue
        AscendC::LocalTensor<float> xLocal = inQueueX.DeQue<float>();
        AscendC::LocalTensor<float> yLocal = inQueueY.DeQue<float>();
        AscendC::LocalTensor<float> zLocal = outQueueZ.AllocTensor<float>();
        // call Add instr for computation
        AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);
        // enque the output tensor to VECOUT queue
        outQueueZ.EnQue<float>(zLocal);
        // free input tensors for reuse
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        // deque output tensor from VECOUT queue
        AscendC::LocalTensor<float> zLocal = outQueueZ.DeQue<float>();
        // copy progress_th tile from local tensor to global tensor
        AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        // free output tensor for reuse
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> yGm;
    AscendC::GlobalTensor<float> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, AddCustomTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);    
    KernelAdd op;

    op.Init(x, y, z, tiling.totalLength, tiling.tileNum);
    op.Process();
}

int main(int argc, char* argv[])
{
    if (argc != 9) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    std::string fn(argv[3]);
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

    struct MatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        uint64_t TM, TN;
    };

    // prepare input data
    void *A, *B, *C;
    uint8_t *cleanCache1, *cleanCache2, *cleanCache3;
    uint64_t m = std::stoi(argv[4]), n = std::stoi(argv[5]), k = std::stoi(argv[6]);
    uint64_t tm = std::stoi(argv[7]), tn = std::stoi(argv[8]); // the shape of out tile

    int warm_up = 3, test_num = 10;

    uint64_t cleanCacheSize = 192 * MB;

    std::vector<DataType> hostA(m * k), hostB(k * n), hostC(m * n);
    std::vector<float> hostCleanCache1(cleanCacheSize / sizeof(float), 1);
    std::vector<float> hostCleanCache2(cleanCacheSize / sizeof(float), 2);
    std::vector<float> hostCleanCache3(cleanCacheSize / sizeof(float), 0);
    // fill matrix with random values
    fill_random<DataType>(hostA, -5.0f, 5.0f);
    fill_random<DataType>(hostB, -5.0f, 5.0f);
    fill_random<DataType>(hostC, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), hostB.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc((void**)&cleanCache1, cleanCacheSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCache1, cleanCacheSize, hostCleanCache1.data(),
                          cleanCacheSize, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc((void**)&cleanCache2, cleanCacheSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCache2, cleanCacheSize, hostCleanCache2.data(),
                          cleanCacheSize, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc((void**)&cleanCache3, cleanCacheSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(cleanCache3, cleanCacheSize, hostCleanCache3.data(),
                          cleanCacheSize, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    AddCustomTilingData tiling = {static_cast<uint32_t>(hostCleanCache1.size()), 1024}; // 24 is tileNum
    
    MatmulArgs args{A, B, C, m, n, k, tm, tn};

    auto inputANode = std::make_shared<InputNode>(A,
                      std::vector<int>{int(m), int(k)});
    
    auto inputBNode = std::make_shared<InputNode>(B,
                      std::vector<int>{int(k), int(n)});

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{C},
                      std::vector<void*>{A, B},
                      std::vector<std::vector<int>>{{int(m), int(n)}},
                      ((m + tm - 1) / tm) * ((n + tn - 1) / tn),
                      fn.c_str(), target_obj.c_str(),
                      &args, sizeof(args), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputANode);
    converter.addInputNode(inputBNode);

    converter.addOp(matmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    // warm up
    for(int i = 0; i < warm_up; i++){
        // CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    }
    CHECK_ACL(aclrtSynchronizeStream(stm));

    // test
    for(int i = 0; i < test_num; i++){
        std::cout << "In the " << i << "-th process!" << std::endl;
        add_custom<<<24, nullptr, stm>>>(cleanCache1, cleanCache2, cleanCache3, tiling);

        CHECK_ACL(aclrtSynchronizeStream(stm));

        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));

        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    CHECK_ACL(aclrtMemcpy(hostCleanCache3.data(), cleanCacheSize, cleanCache3,
                          cleanCacheSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << " the clean cache matmul value is "
              << hostCleanCache3[0] << std::endl;

    // copy result to host
    // CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
    //                       m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));


    // check result with a stride of 16
    // check_gemm_sampled<DataType>(hostA, hostB, hostC, m, n, k);

    // report_time_stats(time_list, M, N, K);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
