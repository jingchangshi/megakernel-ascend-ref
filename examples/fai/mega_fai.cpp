#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>

#include "megakernel.h"
#include "helper_func.hpp"

#include "build_tile_graph.h"
#include "data_pack.h"

#include "fai_tiling.h"
#include "fai_tiling.cpp"

#include "common_type.hpp"

using std::cout;
using std::endl;

int main(int argc, char *argv[])
{
    if (argc != 8)
    {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);

        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    std::string libcb_path(argv[2]);
    std::string fn = "tiled_fai";
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    ACL_CHECK(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    ACL_CHECK(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    ACL_CHECK(aclrtCreateStream(&stm));

    // prepare input data
    int32_t batch = stoi(argv[3]);
    int32_t qSeqlen = stoi(argv[4]);
    int32_t kvSeqlen = stoi(argv[5]);
    int32_t numHeads = stoi(argv[6]);
    int32_t kvHeads = stoi(argv[7]);
    int32_t embeddingSize = 128;
    int32_t blockSize = 128;
    int32_t maskType = 1;
    string dataType = "fp16";
    string dataPath = "../../../examples/fai/data";

    uint64_t seqArraySize = batch * sizeof(int32_t);

    // 存储每个batch的KV seqlen信息
    uint8_t *kvSeqHost;
    uint8_t *kvSeqDevice;
    AllocMem(&kvSeqHost, &kvSeqDevice, seqArraySize);
    ReadFile(dataPath + "/kv_seqlen.bin", kvSeqHost, seqArraySize);
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, seqArraySize, kvSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    int32_t maxKvSeqlen = 0;
    // 寻找kvSeqlen里的最大值
    int32_t *kvSeqlenInt32Ptr = reinterpret_cast<int32_t *>(kvSeqHost);
    for (int i = 0; i < batch; ++i) {
        if(maxKvSeqlen < kvSeqlenInt32Ptr[i]) {
            maxKvSeqlen = kvSeqlenInt32Ptr[i];
        }
    }
    std::cout << "maxKvSeqlen: " << maxKvSeqlen << std::endl;

    int32_t numBlocks = batch * ((maxKvSeqlen + blockSize - 1) / blockSize);

    void *qNtokens = nullptr;
    ACL_CHECK(aclrtMallocHost(&qNtokens, 1 * sizeof(int32_t)));
    ReadFile(dataPath + "/q_ntokens.bin", qNtokens, 1 * sizeof(int32_t));
    int32_t numTokens = static_cast<int32_t *>(qNtokens)[0];

    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kvSize = (uint64_t)numBlocks * (uint64_t)blockSize *
                      (uint64_t)kvHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t maskSize = 1024 * 1024 * sizeof(fp16_t);
    uint64_t blockTableSize =
        static_cast<uint64_t>(batch * ((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t));
    uint32_t tilingSize = sizeof(FATilingData);

    // 存储每个batch的Q seqlen信息
    uint8_t *qSeqHost;
    uint8_t *qSeqDevice;
    AllocMem(&qSeqHost, &qSeqDevice, seqArraySize);
    ReadFile(dataPath + "/q_seqlen.bin", qSeqHost, seqArraySize);
    ACL_CHECK(aclrtMemcpy(qSeqDevice, seqArraySize, qSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 存储Query矩阵信息
    uint8_t *qHost;
    uint8_t *qDevice;
    AllocMem(&qHost, &qDevice, qoSize);
    ReadFile(dataPath + "/q.bin", qHost, qoSize);
    ACL_CHECK(aclrtMemcpy(qDevice, qoSize, qHost, qoSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 存储Key矩阵信息
    uint8_t *kHost;
    uint8_t *kDevice;
    AllocMem(&kHost, &kDevice, kvSize);
    ReadFile(dataPath + "/k.bin", kHost, kvSize);
    ACL_CHECK(aclrtMemcpy(kDevice, kvSize, kHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 存储Value矩阵信息
    uint8_t *vHost;
    uint8_t *vDevice;
    AllocMem(&vHost, &vDevice, kvSize);
    ReadFile(dataPath + "/v.bin", vHost, kvSize);
    ACL_CHECK(aclrtMemcpy(vDevice, kvSize, vHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 存储mask信息
    uint8_t *maskHost;
    uint8_t *maskDevice;
    if (maskType == 1)
    {
        AllocMem(&maskHost, &maskDevice, maskSize);
        ReadFile(dataPath + "/mask.bin", maskHost, maskSize);
        ACL_CHECK(aclrtMemcpy(maskDevice, maskSize, maskHost, maskSize, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // 存储block_table信息
    uint8_t *blockTableHost;
    uint8_t *blockTableDevice;
    AllocMem(&blockTableHost, &blockTableDevice, blockTableSize);
    ReadFile(dataPath + "/block_table.bin", blockTableHost, blockTableSize);
    // std::cout << "block_table\n";
    // for(int i = 0; i < batch * (maxKvSeqlen + 127) / 128; i++){
    //     std::cout << i << ", " << ((int32_t*)blockTableHost)[i] << "\n";
    // }
    ACL_CHECK(aclrtMemcpy(blockTableDevice, blockTableSize, blockTableHost, blockTableSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // maybe should change 20 to tlie num
    // but the priority is low
    uint64_t mm1OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t smOnlineOutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3;
    uint64_t mm2OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t UpdateSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    uint64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;

    uint8_t *sDevice;
    ACL_CHECK(aclrtMalloc((void **)(&sDevice), mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *pDevice;
    ACL_CHECK(aclrtMalloc((void **)(&pDevice), smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *oTempDevice;
    ACL_CHECK(aclrtMalloc((void **)(&oTempDevice), mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *oUpdateDevice;
    ACL_CHECK(aclrtMalloc((void **)(&oUpdateDevice), UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *oDevice{nullptr};
    ACL_CHECK(aclrtMalloc((void **)(&oDevice), qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *tilingDevice;
    ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    void *tilingHost = nullptr;
    ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));

    uint32_t numHeadsInTile = 8;
    uint32_t group = numHeads / kvHeads;
    assert(group % numHeadsInTile == 0 &&
           "Currently only support evenly division. "
           "Will support arbitrary numHeadsInTile after defined processFAI funcs in tile graph");
    uint32_t numHTilePerGroup = (group + numHeadsInTile - 1) / numHeadsInTile; // 每组的Head Tile数量
    uint32_t kvHeadsInTile = (numHeadsInTile + group - 1) / group;
    uint32_t numSeqlenInTile = 128;
    uint32_t numSeqlenTilesTotal = (qSeqlen + numSeqlenInTile - 1) / numSeqlenInTile;
    FAInfo faInfo;
    faInfo.numSeqlenTilesTotal = numSeqlenTilesTotal;
    faInfo.numTokens = numTokens;
    faInfo.numHeads = numHeadsInTile;
    faInfo.numHeadsTotal = numHeads;
    faInfo.embeddingSize = embeddingSize;
    faInfo.numBlocks = numBlocks;
    faInfo.blockSize = blockSize;
    faInfo.kvHeads = kvHeadsInTile;
    faInfo.kvHeadsTotal = kvHeads;
    faInfo.batch = batch;
    faInfo.maskType = static_cast<MaskType>(maskType);
    // faInfo.qSeqlenList = reinterpret_cast<int64_t *>(qSeqHost);
    // faInfo.kvSeqlenList = reinterpret_cast<int64_t *>(kvSeqHost);

    FATilingData faTilingData;

    FAInferTiling::GetFATilingParam(faInfo, 20, faTilingData, maxKvSeqlen);

    tilingHost = reinterpret_cast<void *>(&faTilingData);

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    fai_args args{qDevice, kDevice, vDevice, oDevice,
                  maskDevice, blockTableDevice,
                  qSeqDevice, kvSeqDevice, sDevice, pDevice, oTempDevice,
                  oUpdateDevice, tilingDevice,
                  numHeadsInTile, kvHeadsInTile, (uint32_t)embeddingSize,
                  numSeqlenInTile, numHTilePerGroup};

    auto inputQNode = std::make_shared<InputNode>((void *)qDevice,
                                                  std::vector<int>{int(numTokens), int(numHeads), int(embeddingSize)});
    auto inputKNode = std::make_shared<InputNode>((void *)kDevice,
                                                  std::vector<int>{int(numBlocks), int(blockSize), int(kvHeads), int(embeddingSize)});
    auto inputVNode = std::make_shared<InputNode>((void *)vDevice,
                                                  std::vector<int>{int(numBlocks), int(blockSize), int(kvHeads), int(embeddingSize)});

    auto faiNode = std::make_shared<OpNode>(std::vector<void *>{oDevice},                                                       // output
                                            std::vector<void *>{qDevice, kDevice, vDevice},                                     // input
                                            std::vector<std::vector<int>>{{int(numTokens), int(numHeads), int(embeddingSize)}}, // output shape
                                            // std::vector<TileInfo>{TileInfo({int(numTokens), int(numHeadsInTile), int(embeddingSize)})}, // tile info
                                            (numHeads / numHeadsInTile) * batch,
                                            fn.c_str(), target_obj.c_str(),
                                            &args, sizeof(fai_args), 2);

    OpGraphTileConverter faiConverter;

    faiConverter.addInputNode(inputQNode);
    faiConverter.addInputNode(inputKNode);
    faiConverter.addInputNode(inputVNode);

    faiConverter.addOp(faiNode);

    faiConverter.process();

    // std::vector<OpHandle> op = faiConverter.generateOpHandles();
    std::vector<OpHandle> op;
    op.push_back(OpHandle(fn, target_obj, &args, sizeof(fai_args), 2));
    auto ctx = faiConverter.buildDepCbCtx();
    void *cbData = ctx.serialize();

    ACL_CHECK(aclrtLaunchMega(op.data(), op.size(), 20, 1, stm, libcb_path,
                              cbData, ctx.getSerializedSize(), 0));
    std::cout << "mega done" << std::endl;
    ACL_CHECK(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    FATilingData faTilingDataHost;

    ACL_CHECK(aclrtMemcpy(&faTilingDataHost, tilingSize, tilingDevice, tilingSize, ACL_MEMCPY_DEVICE_TO_HOST));

    std::cout << "faTilingData " << faTilingData.maxKvSeqlen << "\n";
    std::cout << "faTilingDataHost " << faTilingDataHost.maxKvSeqlen << "\n";

    std::cout << "faTilingData " << faTilingData.numHeads << "\n";
    std::cout << "faTilingDataHost " << faTilingDataHost.numHeads << "\n";

    std::cout << "faTilingData " << faTilingData.batch << "\n";
    std::cout << "faTilingDataHost " << faTilingDataHost.batch << "\n";

    std::vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
    ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> goldenHost(qoSize / sizeof(fp16_t));
    const size_t goldenSize = qoSize * 2;
    ReadFile(dataPath + "/golden.bin", goldenHost.data(), goldenSize);

    std::vector<uint64_t> errorIndices = CompareData(oHostHalf, goldenHost, kvSeqlen);

    if (errorIndices.empty())
    {
        std::cout << "Compare success." << std::endl;
    }
    else
    {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
}