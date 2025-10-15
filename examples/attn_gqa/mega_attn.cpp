#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "build_tile_graph.h"
#include "data_pack.h"

#include "./tiling/rope_tiling_data.h"
#include "./tiling/rope_tiling.h"
#include "./tiling/reshape_and_cache_tiling_data.h"
#include "./tiling/reshape_and_cache_tiling.h"
#include "fai_tiling.cpp"

#include "helper_funcs.hpp"
#include "fp16_t.h"
using fp16_t = op::fp16_t;
#include "../fai/common_type.hpp"
#include "../fai/helper_func.hpp"

using std::cout;
using std::endl;
using std::string;

template <typename T>
bool save_vector_bin(const std::vector<T>& v, const std::string& filename)
{
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cout << "Cannot open file for writing: " << filename << std::endl;
        return false;
    }

    // 获取数据指针和大小（以字节为单位）
    const char* ptr = reinterpret_cast<const char*>(v.data());
    std::streamsize size = static_cast<std::streamsize>(v.size() * sizeof(fp16_t));

    file.write(ptr, size);
    if (!file.good()) {
        std::cout << "Error writing to file: " << filename << std::endl;
        return false;
    }

    file.close();
    return true;
}

int main(int argc, char* argv[]){
   /*  算子说明：
        1. 该算子为Attn GQA算子，包含aclnnRopeWithSinCosCache、ReshapeAndCacheNdKernel和PagedAttentionMaskNdKernel。
    */
    
    if(argc != 2){
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path of data file>\n", argv[0]);
        return 0;
    }

    int ret = 0;
    std::string libcb_path ="./libattn_cb.so";
    const char* devIdEnv = std::getenv("DEVICE_ID");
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
    uint64_t dataType = 1; // fp16
    uint32_t tileNum = 8;
    int32_t batch = 1;
    int32_t qSeqlen = 24;
    int32_t kvSeqlen = 512;
    int32_t numHeads = 32;
    int32_t kvHeads = 8;
    int32_t embeddingSize = 128;
    int32_t blockSize = 128;
    int32_t maskType = 1;
    int32_t maxKvSeqlen = kvSeqlen;
    int32_t numBlocks = 128;
    int32_t numTokens = 24;

    int32_t headSize = embeddingSize;
    int32_t rotaryDim = 32;
    int32_t qStride = numHeads * headSize;
    int32_t kStride = kvHeads * headSize;
    bool isNeoxStyle = true;

    uint64_t seqArraySize = batch * sizeof(int64_t);
    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kvSize = (uint64_t)numBlocks * (uint64_t)blockSize *
                      (uint64_t)kvHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t maskSize = 1024 * 1024 * sizeof(fp16_t);
    uint64_t blockTableSize =
            static_cast<uint64_t>(numBlocks * sizeof(int32_t));
    uint32_t tilingSize = sizeof(FAInferTiling::FATilingData);

    // rope input & output
    std::vector<int64_t> host_position(numTokens);
    std::vector<fp16_t> host_query(numTokens * numHeads * headSize);
    std::vector<fp16_t> host_key(numTokens * kvHeads * headSize);
    std::vector<fp16_t> host_cos_sin_cache(numTokens * rotaryDim);
    void* position, *query, *key, *cosSinCache, *queryOut, *keyOut;
    allocateTensor(host_position, position, numTokens);
    allocateTensor(host_query, query, numTokens * numHeads * headSize);
    allocateTensor(host_key, key, numTokens * kvHeads * headSize);
    allocateTensor(host_cos_sin_cache, cosSinCache, numTokens * rotaryDim);
    std::string dataPath = argv[1];
    readFile(dataPath + "/position.bin", host_position.data(), host_position.size() * sizeof(int64_t));
    copyTensorH2D(host_position, position);
    readFile(dataPath + "/query.bin", host_query.data(), host_query.size() * sizeof(fp16_t));
    copyTensorH2D(host_query, query);
    readFile(dataPath + "/key.bin", host_key.data(), host_key.size() * sizeof(fp16_t));
    copyTensorH2D(host_key, key);
    readFile(dataPath + "/cos_sin_cache.bin", host_cos_sin_cache.data(), host_cos_sin_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_cos_sin_cache, cosSinCache);

    std::vector<fp16_t> host_query_out(numTokens * numHeads * headSize);
    std::vector<fp16_t> host_key_out(numTokens * kvHeads * headSize);
    allocateTensor(host_query_out, queryOut, numTokens * numHeads * headSize);
    allocateTensor(host_key_out, keyOut, numTokens * kvHeads * headSize);
    fill_random<fp16_t>(host_query_out, 0.0f, 0.0f);
    copyTensorH2D(host_query_out, queryOut);
    fill_random<fp16_t>(host_key_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_out, keyOut);


    // reshape cache input & output
    std::vector<fp16_t> host_value(numTokens * kvHeads * headSize);
    std::vector<fp16_t> host_key_cache(numBlocks * blockSize * kvHeads * headSize);
    std::vector<fp16_t> host_value_cache(numBlocks * blockSize * kvHeads * headSize);
    std::vector<int32_t> host_slot_mapping(numTokens);
    void* value, *keyCache, *valueCache, *slotMapping, *keyCacheOut, *valueCacheOut;
    allocateTensor(host_value, value, numTokens * kvHeads * headSize);
    allocateTensor(host_key_cache, keyCache, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_value_cache, valueCache, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_slot_mapping, slotMapping, numTokens);
    readFile(dataPath + "/value.bin", host_value.data(), host_value.size() * sizeof(fp16_t));
    copyTensorH2D(host_value, value);
    readFile(dataPath + "/key_cache.bin", host_key_cache.data(), host_key_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_key_cache, keyCache);
    readFile(dataPath + "/value_cache.bin", host_value_cache.data(), host_value_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_value_cache, valueCache);
    readFile(dataPath + "/slot_mapping.bin", host_slot_mapping.data(), host_slot_mapping.size() * sizeof(int32_t));
    copyTensorH2D(host_slot_mapping, slotMapping);
    
    
    std::vector<fp16_t> host_key_cache_out(numBlocks * blockSize * kvHeads * headSize);
    std::vector<fp16_t> host_value_cache_out(numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_key_cache_out, keyCacheOut, numBlocks * blockSize * kvHeads * headSize);
    allocateTensor(host_value_cache_out, valueCacheOut, numBlocks * blockSize * kvHeads * headSize);
    fill_random<fp16_t>(host_key_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_cache_out, keyCacheOut);
    fill_random<fp16_t>(host_value_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_value_cache_out, valueCacheOut);

    
    // fai input & output
    std::vector<int64_t> host_q_seq = {(int64_t)numTokens}; // batch为1的场景 24
    std::vector<int64_t> host_kv_seq = {(int64_t)kvSeqlen}; // batch为1的场景 512
    std::vector<fp16_t> host_mask(1024 * 1024);
    std::vector<int32_t> host_block_table(numBlocks);  // 128
    void* qSeqDevice, *kvSeqDevice;
    void* maskDevice, *blockTableDevice;
    allocateTensor(host_q_seq, qSeqDevice, batch);
    allocateTensor(host_kv_seq, kvSeqDevice, batch);
    allocateTensor(host_mask, maskDevice, 1024 * 1024);
    allocateTensor(host_block_table, blockTableDevice, numBlocks);
    ACL_CHECK(aclrtMemcpy(qSeqDevice, batch * sizeof(int64_t), host_q_seq.data(), batch * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, batch * sizeof(int64_t), host_kv_seq.data(), batch * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE));
    readFile(dataPath + "/mask.bin", host_mask.data(), host_mask.size() * sizeof(fp16_t));
    copyTensorH2D(host_mask, maskDevice);
    readFile(dataPath + "/block_table.bin", host_block_table.data(), host_block_table.size() * sizeof(int32_t));
    copyTensorH2D(host_block_table, blockTableDevice);

    
    // prepare rope args
    RopeWithSinCosCacheTilingData rope_cache_args;
    std::vector<uint64_t> cosSinCacheShape {(uint64_t)numTokens, (uint64_t)rotaryDim};
    std::vector<uint64_t> queryOutShape {(uint64_t)numTokens, (uint64_t)numHeads * (uint64_t)headSize};
    TilingRopeWithSinCosCache(position, query, key, cosSinCache, queryOut, keyOut, numHeads, kvHeads, headSize,
                            qStride, kStride, isNeoxStyle, {}, queryOutShape, cosSinCacheShape, dataType, tileNum, rope_cache_args);
    
    
    // prepare reshape args
    ReshapeAndCacheTilingData reshape_cache_args;
    std::vector<uint64_t> kShape {(uint64_t)numTokens, (uint64_t)headSize, (uint64_t)kvHeads};
    std::vector<uint64_t> vShape {(uint64_t)numTokens, (uint64_t)headSize, (uint64_t)kvHeads};
    ReshapeAndCacheTilingND(keyOut, value, keyCache, valueCache, slotMapping, keyCacheOut, valueCacheOut, kShape, vShape,
                            dataType, tileNum, reshape_cache_args);
                            

    // prepare attn args
    uint64_t mm1OutSize = 20 * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t smOnlineOutSize = 20 * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * FAInferTiling::NUM3;
    uint64_t mm2OutSize = 20 * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t UpdateSize = 20 * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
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

    uint32_t numHeadsInTile = 4;
    uint32_t group = numHeads / kvHeads;
    uint32_t numHTilePerGroup = (group + numHeadsInTile - 1) / numHeadsInTile;
    uint32_t kvHeadsInTile = (numHeadsInTile + group - 1) / group;
    uint32_t numSeqlenInTile = 128;
    uint32_t numSeqlenTilesTotal = (qSeqlen + numSeqlenInTile - 1) / numSeqlenInTile;
    FAInferTiling::FAInfo faInfo;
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
    faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
    faInfo.qSeqlenList = reinterpret_cast<int64_t *>(host_q_seq.data());
    faInfo.kvSeqlenList = reinterpret_cast<int64_t *>(host_kv_seq.data());

    FAInferTiling::FATilingData faTilingData;

    FAInferTiling::GetFATilingParam(faInfo, 20, faTilingData);

    tilingHost = reinterpret_cast<void *>(&faTilingData);

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    
    // 组建tileGraph
    auto inputPNode = std::make_shared<InputNode>(position, 
                      std::vector<int>{int(numTokens)});

    auto inputQRNode = std::make_shared<InputNode>(query, 
                      std::vector<int>{int(numTokens), int(numHeads * headSize)});

    auto inputKRNode = std::make_shared<InputNode>(key, 
                      std::vector<int>{int(numTokens), int(kvHeads * headSize)});
    
    auto inputCosNode = std::make_shared<InputNode>(cosSinCache, 
                      std::vector<int>{int(numTokens), int(rotaryDim)});
    
    std::vector<std::vector<int>> outputShapes1 = {
        {int(numTokens), int(numHeads) * int(headSize)},
        {int(numTokens), int(kvHeads) * int(headSize)}
    };

    auto ropeCacheNode = std::make_shared<OpNode>(std::vector<void*>{queryOut, keyOut}, /*OpType::RopeCache,*/
                      std::vector<void*>{position, query, key, cosSinCache},
                      outputShapes1, 
                      std::vector<TileInfo>{TileInfo(int(numTokens) / tileNum, int(numHeads) * int(headSize)), 
                      TileInfo(int(numTokens) / tileNum, int(kvHeads) * int(headSize))},
                      "rope_with_sin_cos_cache", "norm_rope.o",
                      &rope_cache_args, sizeof(rope_cache_args), 1);

    
    auto inputVRNode = std::make_shared<InputNode>(value, 
                      std::vector<int>{int(numTokens), int(headSize), int(kvHeads)});

    auto inputKCacheNode = std::make_shared<InputNode>(keyCache, 
                      std::vector<int>{int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)});
    
    auto inputVCacheNode = std::make_shared<InputNode>(valueCache, 
                      std::vector<int>{int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)});

    auto inputSlotNode = std::make_shared<InputNode>(slotMapping, 
                      std::vector<int>{int(numTokens)});
    
    std::vector<std::vector<int>> outputShapes2 = {
        {int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)},
        {int(numBlocks) * int(blockSize) * int(headSize), int(kvHeads)}
    };

    auto reshapeCacheNode = std::make_shared<OpNode>(std::vector<void*>{keyCacheOut, valueCacheOut}, /*OpType::ReshapeCache,*/
                      std::vector<void*>{keyOut, value, keyCache, valueCache, slotMapping},
                      outputShapes2, 
                      std::vector<TileInfo>{TileInfo(int(numBlocks) * int(blockSize) * int(headSize) / tileNum, int(kvHeads)), 
                      TileInfo(int(numBlocks) * int(blockSize) * int(headSize) / tileNum, int(kvHeads))},
                      "reshape_and_cache_nd", "reshape_cache.o",
                      &reshape_cache_args, sizeof(reshape_cache_args), 1);


    fai_args args{queryOut, keyCacheOut, valueCacheOut, oDevice,
                  maskDevice, blockTableDevice,
                  qSeqDevice, kvSeqDevice, sDevice, pDevice, oTempDevice,
                  oUpdateDevice, tilingDevice,
                  numHeadsInTile, kvHeadsInTile, (uint32_t)embeddingSize, numSeqlenInTile};

    auto faiNode = std::make_shared<OpNode>(std::vector<void*>{oDevice}, // output
                   std::vector<void*>{queryOut, keyCacheOut, valueCacheOut}, // input
                   std::vector<std::vector<int>>{{int(numTokens), int(numHeads), int(embeddingSize)}}, // output shape
                   std::vector<TileInfo>{TileInfo({int(numTokens), int(numHeadsInTile), int(embeddingSize)})}, // tile info
                   "tiled_fai", "tiled_fai_op.o",
                   &args, sizeof(fai_args), 2);

    OpGraphTileConverter faiConverter;

    faiConverter.addInputNode(inputPNode);
    faiConverter.addInputNode(inputQRNode);
    faiConverter.addInputNode(inputKRNode);
    faiConverter.addInputNode(inputCosNode);
    faiConverter.addOp(ropeCacheNode);

    faiConverter.addInputNode(inputVRNode);
    faiConverter.addInputNode(inputKCacheNode);
    faiConverter.addInputNode(inputVCacheNode);
    faiConverter.addInputNode(inputSlotNode);
    faiConverter.addOp(reshapeCacheNode);

    faiConverter.addOp(faiNode);

    faiConverter.process();

    // faiConverter.printResults();

    std::vector<OpHandle> op = faiConverter.generateOpHandles();
    auto ctx = faiConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    ACL_CHECK(aclrtLaunchMega(op.data(), op.size(), tileNum, 1, stm, libcb_path,
                              cbData, ctx.getSerializedSize(), 0));
    std::cout << "mega done" << std::endl;
    ACL_CHECK(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    /*
    // print output
    const int64_t totalQ = numTokens * numHeads * headSize;
    copyTensorD2H(host_query_out, queryOut, totalQ);
    printf("host query out value: \n");
    for (int64_t i = 0; i < 128 * 32 * 24; ++i) {
        if (i % (128 * 32) == 0) {
            printf("\n\n");
        }
        printf("%f, ", float(host_query_out[i]));
    }

    const int64_t totalV = numBlocks * blockSize * kvHeads * headSize;
    copyTensorD2H(host_key_cache_out, keyCacheOut, totalV);
    copyTensorD2H(host_value_cache_out, valueCacheOut, totalV);

    printf("\nkey cache out value: \n");
    for (int64_t i = 0; i < 128 * 8 * 48; ++i) {
        if (i % (128 * 8) == 0) {
            printf("\n\n");
        }
        printf("%f, ", float(host_key_cache_out[i]));
    }

    // copyTensorD2H(host_value_cache, valueCache, totalV);
    // printf("\nvalue cache after megakernel: \n");
    // for (int64_t i = 0; i < 128 * 8 * 48; ++i) {
    //     if (i % (128 * 8) == 0) {
    //         printf("\n\n");
    //     }
    //     printf("%f, ", float(host_value_cache[i]));
    // }
    
    printf("\nvalue cache out after megakernel: \n");
    for (int64_t i = 0; i < 128 * 8 * 48; ++i) {
        if (i % (128 * 8) == 0) {
            printf("\n\n");
        }
        printf("%f, ", float(host_value_cache_out[i]));
    }

    // if (save_vector_bin(host_query_out, dataPath + "/query_out_1015.bin")) {
    //     std::cout << "write OK\n";
    // }

    // if (save_vector_bin(host_key_cache_out, dataPath + "/key_out_1015.bin")) {
    //     std::cout << "write OK\n";
    // }

    // if (save_vector_bin(host_value_cache_out, dataPath + "/value_out_1015.bin")) {
    //     std::cout << "write OK\n";
    // }

    
    std::vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
    ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    printf("\nattn out value: \n");
    for (int64_t i = 0; i < 128 * 8 * 24; ++i) {
        if (i % (128 * 8) == 0) {
            printf("\n\n");
        }
        printf("%f, ", float(oHostHalf[i]));
    }

    std::vector<float> goldenHost(qoSize / sizeof(fp16_t));
    const size_t goldenSize = qoSize * 2;
    ReadFile(dataPath + "/attn_out_1015.bin", goldenHost.data(), goldenSize);

    std::vector<uint64_t> errorIndices = CompareData(oHostHalf, goldenHost, kvSeqlen);

    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    // if (save_vector_bin(oHostHalf, dataPath + "/attn_out.bin")) {
    //     std::cout << "write OK\n";
    // }
    */

    ACL_CHECK(aclrtDestroyStream(stm));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
}