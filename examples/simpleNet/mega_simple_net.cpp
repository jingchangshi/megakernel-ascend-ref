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
#include "tiling/swiglu_forward_tiling.h"
#include "tiling/swiglu_forward_backward_common_tiling.h"
#include "fp16_t.h"
#include "bfloat16.h"
#include "prof_utils.h"
using bfloat16 = op::bfloat16;
using DataType = bfloat16;
#define MB (1ULL << 20)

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
    if(argc != 7){
        fprintf(stderr, "Error usage, It should be\n");
        fprintf(stderr, "./%s mm_impl m n k tm tn\n", argv[0]);
        return 1;
    }

    int ret = 0;
    std::string matmul_obj = "tiled_matmul_op.o";
    std::string swiglu_obj = "swiglu_forward.o";
    std::string libcb_path = "libnet_cb.so";
    std::string matmul_fn = argv[1];
    std::string swiglu_fn = "swiglu_forward";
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

    // prepare input data
    uint64_t m = std::stoi(argv[2]), n = std::stoi(argv[3]), k = std::stoi(argv[4]);
    uint64_t tm = std::stoi(argv[5]), tn = std::stoi(argv[6]);
    void *inData, *outData; // swiglu1
    void *weight, *output; // matmul1

    uint8_t *cleanCache1, *cleanCache2, *cleanCache3;
    uint64_t cleanCacheSize = 192 * MB;

    std::vector<DataType> hostInData(m * k * 2), hostOutData(m * k);
    std::vector<DataType> hostWeight(k * n), hostOutput(m * n);

    // fill matrix with random values
    fill_random<DataType>(hostInData, -1.0f, 1.0f);
    fill_random<DataType>(hostOutData, 0.0f, 0.0f);

    fill_random<DataType>(hostWeight, -1.0f, 1.0f);
    fill_random<DataType>(hostOutput, 0.0f, 0.0f);

    std::vector<float> hostCleanCache1(cleanCacheSize / sizeof(float), 1);
    std::vector<float> hostCleanCache2(cleanCacheSize / sizeof(float), 2);
    std::vector<float> hostCleanCache3(cleanCacheSize / sizeof(float), 0);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&inData, m * k * 2 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(inData, m * k * 2 * sizeof(uint16_t), hostInData.data(),
                          m * k * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&weight,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(weight, k * n * sizeof(uint16_t), hostWeight.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&outData, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&output, m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));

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

    struct MatmulArgs{
        void *A, *B, *C;
        uint64_t M, N, K;
        uint64_t TM, TN;
    };
    
    const uint32_t dataType = TENSOR_DTYPE_BF16;
    TileOps::SwiGluForwardTilingData swigluTilingData;
    std::vector<int64_t> inShape1{(int64_t)m, (int64_t)(k * 2)};
    TileOps::SwiGluForwardTiling(inShape1, inData, outData, dataType, swigluTilingData, 48, -1);
    
    MatmulArgs matmulTilingData{outData, weight, output, m, n, k, tm, tn};

    auto inputInDataNode = std::make_shared<InputNode>(inData,
                      std::vector<int>{int(m), int(k * 2)});

    auto inputWeightNode = std::make_shared<InputNode>(weight,
                      std::vector<int>{int(k), int(n)});

    auto swigluNode = std::make_shared<OpNode>(std::vector<void*>{outData},
                       std::vector<void*>{inData},
                       std::vector<std::vector<int>>{{int(m), int(k)}},
                       TileOps::CeilDiv(m, (uint64_t)swigluTilingData.rowLenPerTile) * 
                       TileOps::CeilDiv(k, (uint64_t)swigluTilingData.colLenPerTile), 
                       swiglu_fn.c_str(), swiglu_obj.c_str(), 
                       &swigluTilingData, sizeof(swigluTilingData), 1);

    auto matmulNode = std::make_shared<OpNode>(std::vector<void*>{output},
                      std::vector<void*>{outData, weight},
                      std::vector<std::vector<int>>{{int(m), int(n)}},
                      TileOps::CeilDiv(m, tm) * TileOps::CeilDiv(n, tn),
                      matmul_fn.c_str(), matmul_obj.c_str(),
                      &matmulTilingData, sizeof(matmulTilingData), 0);

    OpGraphTileConverter converter;

    converter.addInputNode(inputInDataNode);
    converter.addInputNode(inputWeightNode);

    converter.addOp(swigluNode);
    converter.addOp(matmulNode);

    converter.process();

    OpHandle *opDataPtr = nullptr;
    uint32_t opSize = converter.generateOpHandles(&opDataPtr);
    
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    int warm_up = 3, test_num = 10;
    for(int i = 0; i < warm_up; i++){
        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    }
    for(int i = 0; i < test_num; i++){
        add_custom<<<24, nullptr, stm>>>(cleanCache1, cleanCache2, cleanCache3, tiling);
        CHECK_ACL(aclrtSynchronizeStream(stm));

        CHECK_ACL(aclrtLaunchMega(opDataPtr, opSize, 24, 4, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

    CHECK_ACL(aclrtMemcpy(hostCleanCache3.data(), cleanCacheSize, cleanCache3,
                          cleanCacheSize, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << "the clean cache matmul value is " << hostCleanCache3[0] << std::endl;

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
