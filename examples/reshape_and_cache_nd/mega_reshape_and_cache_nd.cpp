#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>

#include "megakernel.h"
#include "../../include/data_pack.h"
#include "../../include/build_tile_graph.h"

#include "tiling/reshape_and_cache_tiling_data.h"
#include "tiling/reshape_and_cache_tiling.h"

using std::cout;
using std::endl;
using std::string;

// #include "prof_utils.h"

#include "helper_funcs.hpp"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

int main(int argc, char* argv[])
{
    /*  算子说明：
        1. 该算子属于AIV算子。
        2. 该算子当前支持half（float16）、bfloat16和int8数据类型。
        3. 目前由于输入输出分配内存是连续的，因此暂时只适配了连续内存分配的模式。
           如后续要适配key非连续内存，则需要修改tiling和kernel代码。
    */
    
    if(argc != 2){
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path of data file>\n", argv[0]);
        return 0;
    }
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./libreshape_cache_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸&参数
    uint32_t batch = 50;
    uint32_t seqLen = 1;
    uint32_t numTokens = batch * seqLen;
    uint32_t numHeads = 64;
    uint32_t headSizeK = 32;
    uint32_t headSizeV = 32;
    uint32_t blockSize = 32;
    uint32_t numBlocks = 128;

    // 输入tensor
    std::vector<fp16_t> host_key(numTokens * numHeads * headSizeK);
    std::vector<fp16_t> host_value(numTokens * numHeads * headSizeV);
    std::vector<fp16_t> host_key_cache(numBlocks * blockSize * numHeads * headSizeK);
    std::vector<fp16_t> host_value_cache(numBlocks * blockSize * numHeads * headSizeV);
    std::vector<int32_t> host_slot_mapping(numTokens);
    // 输出tensor
    std::vector<fp16_t> host_key_cache_out(numBlocks * blockSize * numHeads * headSizeK);
    std::vector<fp16_t> host_value_cache_out(numBlocks * blockSize * numHeads * headSizeV);

    // 分配显存，并搬移数据
    void* key, *value, *keyCache, *valueCache, *slotMapping, *keyCacheOut, *valueCacheOut;
    // input
    allocateTensor(host_key, key, numTokens * numHeads * headSizeK);
    allocateTensor(host_value, value, numTokens * numHeads * headSizeV);
    allocateTensor(host_key_cache, keyCache, numBlocks * blockSize * numHeads * headSizeK);
    allocateTensor(host_value_cache, valueCache, numBlocks * blockSize * numHeads * headSizeV);
    allocateTensor(host_slot_mapping, slotMapping, numTokens);
    std::string data_path = argv[1];
    readFile(data_path + "/key.bin", host_key.data(), host_key.size() * sizeof(fp16_t));
    copyTensorH2D(host_key, key);
    readFile(data_path + "/value.bin", host_value.data(), host_value.size() * sizeof(fp16_t));
    copyTensorH2D(host_value, value);
    readFile(data_path + "/key_cache.bin", host_key_cache.data(), host_key_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_key_cache, keyCache);
    readFile(data_path + "/value_cache.bin", host_value_cache.data(), host_value_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_value_cache, valueCache);
    readFile(data_path + "/slot_mapping_contious.bin", host_slot_mapping.data(), host_slot_mapping.size() * sizeof(int32_t));
    copyTensorH2D(host_slot_mapping, slotMapping);
    
    // output
    allocateTensor(host_key_cache_out, keyCacheOut, numBlocks * blockSize * numHeads * headSizeK);
    allocateTensor(host_value_cache_out, valueCacheOut, numBlocks * blockSize * numHeads * headSizeV);
    fill_random<fp16_t>(host_key_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_cache_out, keyCacheOut);
    fill_random<fp16_t>(host_value_cache_out, 0.0f, 0.0f);
    copyTensorH2D(host_value_cache_out, valueCacheOut);

    // prepare args
    uint64_t dataType = 1; // bf16
    uint32_t tileNum = 16;
    ReshapeAndCacheTilingData reshape_cache_args;
    std::vector<uint64_t> kShape {numTokens, numHeads, headSizeK};
    std::vector<uint64_t> vShape {numTokens, numHeads, headSizeV};
    ReshapeAndCacheTilingND(key, value, keyCache, valueCache, slotMapping, keyCacheOut, valueCacheOut, kShape, vShape,
                            dataType, tileNum, reshape_cache_args);

    auto inputKNode = std::make_shared<InputNode>(key, 
                      std::vector<int>{int(numTokens), int(numHeads), int(headSizeK)});

    auto inputVNode = std::make_shared<InputNode>(value, 
                      std::vector<int>{int(numTokens), int(numHeads), int(headSizeV)});

    auto inputKCacheNode = std::make_shared<InputNode>(keyCache, 
                      std::vector<int>{int(numBlocks) * int(blockSize) * int(numHeads), int(headSizeK)});
    
    auto inputVCacheNode = std::make_shared<InputNode>(valueCache, 
                      std::vector<int>{int(numBlocks) * int(blockSize) * int(numHeads), int(headSizeV)});

    auto inputSlotNode = std::make_shared<InputNode>(slotMapping, 
                      std::vector<int>{int(numTokens)});

    std::vector<std::vector<int>> outputShapes = {
        {int(numBlocks) * int(blockSize) * int(numHeads), int(headSizeK)},
        {int(numBlocks) * int(blockSize) * int(numHeads), int(headSizeV)}
    };

    auto reshapeCacheNode = std::make_shared<OpNode>(std::vector<void*>{keyCacheOut, valueCacheOut}, /*OpType::ReshapeCache,*/
                      std::vector<void*>{key, value, keyCache, valueCache, slotMapping},
                      outputShapes, 
                      std::vector<TileInfo>{TileInfo(int(numBlocks) * int(blockSize) * int(numHeads) / tileNum, int(headSizeK)), 
                      TileInfo(int(numBlocks) * int(blockSize) * int(numHeads) / tileNum, int(headSizeV))},
                      "reshape_and_cache_nd", "reshape_cache.o",
                      &reshape_cache_args, sizeof(reshape_cache_args), 1);
    

    OpGraphTileConverter reshapeCacheConverter;

    reshapeCacheConverter.addInputNode(inputKNode);
    reshapeCacheConverter.addInputNode(inputVNode);
    reshapeCacheConverter.addInputNode(inputKCacheNode);
    reshapeCacheConverter.addInputNode(inputVCacheNode);
    reshapeCacheConverter.addInputNode(inputSlotNode);
    reshapeCacheConverter.addOp(reshapeCacheNode);

    reshapeCacheConverter.process();

    // reshapeCacheConverter.printResults();

    std::vector<OpHandle> op = reshapeCacheConverter.generateOpHandles();
    auto ctx = reshapeCacheConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), tileNum, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done reshape cache"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;
    
    
    /*
    // print output
    const int64_t totalK = numBlocks * blockSize * numHeads * headSizeK;
    const int64_t totalV = numBlocks * blockSize * numHeads * headSizeV;
    copyTensorD2H(host_key_cache_out, keyCacheOut, totalK);
    copyTensorD2H(host_value_cache_out, valueCacheOut, totalV);

    
    printf("shape=(%u,%u,%u,%u)  total=%ld\n", numBlocks, blockSize, numHeads, headSizeK, totalK);
    printf("key cache out value: \n");
    // for (int64_t i = 0; i < 32 * 64; ++i) {
    //     if (i % 32 == 0) {
    //         printf("\n");
    //     }
    //     printf("%f, ", float(host_key_cache_out[i]));
    // }

    // compare output
    std::vector<fp16_t> host_key_out_golden(totalK);
    readFile(data_path + "/key_out_16core_bf16.bin", host_key_out_golden.data(), totalK * sizeof(fp16_t));
    int count = 0;
    for (int64_t i = 0; i < totalK; ++i) {
        float actualValue = static_cast<float>(host_key_cache_out[i]);
        float expectValue = static_cast<float>(host_key_out_golden[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff != 0.0f) {
            std::cout << "  Mismatch at (" << i 
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "\n";
            count += 1;
        }
    }
    printf("\ntotalK=%ld, mismatch count=%d\n", totalK, count);

    std::vector<fp16_t> host_value_out_golden(totalV);
    readFile(data_path + "/value_out_16core_bf16.bin", host_value_out_golden.data(), totalV * sizeof(fp16_t));
    count = 0;
    for (int64_t i = 0; i < totalV; ++i) {
        float actualValue = static_cast<float>(host_value_cache_out[i]);
        float expectValue = static_cast<float>(host_value_out_golden[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff != 0.0f) {
            std::cout << "  Mismatch at (" << i 
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "\n";
            count += 1;
        }
    }
    printf("\ntotalV=%ld, mismatch count=%d\n", totalV, count);
    
    cout << "Compare success\n";
    */
    

    return ret;
}