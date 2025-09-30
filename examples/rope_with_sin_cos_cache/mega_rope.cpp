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

#include "./tiling/rope_tiling_data.h"
#include "./tiling/rope_tiling.h"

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
        1. 该算子为AIV算子，当前支持half（float16）、bfloat16和float32数据类型。
        2. 输入position，用于选取位置编码张量。shape为 (numTokens)或(3, numTokens)，1D维度输入是rope模式，2D维度输入是mrope模式。
        3. 当输入是BFLOAT16或FLOAT16时，rotary_dim要求是32的倍数，当输入是FLOAT32时，rotary_dim要求是16的倍数。
        4. 当输入tensor positions中值域超过cosSinCache的0维maxSeqLen，会有越界报错。
    */
    
    if(argc != 2){
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path of data file>\n", argv[0]);
        return 0;
    }
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./librope_cache_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸&参数
    uint64_t numTokens = 24;
    uint64_t numQHeads = 2;
    uint64_t numKHeads = 4;
    uint64_t headSize = 32;
    uint64_t rotaryDim = 32;
    uint64_t qStride = numQHeads * headSize;
    uint64_t kStride = numKHeads * headSize;
    bool isNeoxStyle = true;

    // 输入tensor
    std::vector<int64_t> host_position(numTokens);
    std::vector<fp16_t> host_query(numTokens * numQHeads * headSize);
    std::vector<fp16_t> host_key(numTokens * numKHeads * headSize);
    std::vector<fp16_t> host_cos_sin_cache(numTokens * rotaryDim);
    // 输出tensor
    std::vector<fp16_t> host_query_out(numTokens * numQHeads * headSize);
    std::vector<fp16_t> host_key_out(numTokens * numKHeads * headSize);

    // 分配显存，并搬移数据
    void* position, *query, *key, *cosSinCache, *queryOut, *keyOut;
    // input
    allocateTensor(host_position, position, numTokens);
    allocateTensor(host_query, query, numTokens * numQHeads * headSize);
    allocateTensor(host_key, key, numTokens * numKHeads * headSize);
    allocateTensor(host_cos_sin_cache, cosSinCache, numTokens * rotaryDim);
    std::string data_path = argv[1];
    readFile(data_path + "/position.bin", host_position.data(), host_position.size() * sizeof(int64_t));
    copyTensorH2D(host_position, position);
    readFile(data_path + "/query.bin", host_query.data(), host_query.size() * sizeof(fp16_t));
    copyTensorH2D(host_query, query);
    readFile(data_path + "/key.bin", host_key.data(), host_key.size() * sizeof(fp16_t));
    copyTensorH2D(host_key, key);
    readFile(data_path + "/cos_sin_cache.bin", host_cos_sin_cache.data(), host_cos_sin_cache.size() * sizeof(fp16_t));
    copyTensorH2D(host_cos_sin_cache, cosSinCache);
    
    // output
    allocateTensor(host_query_out, queryOut, numTokens * numQHeads * headSize);
    allocateTensor(host_key_out, keyOut, numTokens * numKHeads * headSize);
    fill_random<fp16_t>(host_query_out, 0.0f, 0.0f);
    copyTensorH2D(host_query_out, queryOut);
    fill_random<fp16_t>(host_key_out, 0.0f, 0.0f);
    copyTensorH2D(host_key_out, keyOut);

    // prepare args
    uint64_t dataType = 1; // bf16
    uint32_t tileNum = 20;
    RopeWithSinCosCacheTilingData rope_cache_args;
    std::vector<uint64_t> cosSinCacheShape {numTokens, rotaryDim};
    std::vector<uint64_t> queryOutShape {numTokens, numQHeads * headSize};
    TilingRopeWithSinCosCache(position, query, key, cosSinCache, queryOut, keyOut, numQHeads, numKHeads, headSize,
                            qStride, kStride, isNeoxStyle, {}, queryOutShape, cosSinCacheShape, dataType, tileNum, rope_cache_args);

    auto inputPNode = std::make_shared<InputNode>(position, 
                      std::vector<int>{int(numTokens)});

    auto inputQNode = std::make_shared<InputNode>(query, 
                      std::vector<int>{int(numTokens), int(numQHeads * headSize)});

    auto inputKNode = std::make_shared<InputNode>(key, 
                      std::vector<int>{int(numTokens), int(numKHeads * headSize)});
    
    auto inputCosNode = std::make_shared<InputNode>(cosSinCache, 
                      std::vector<int>{int(numTokens), int(rotaryDim)});
    
    std::vector<std::vector<int>> outputShapes = {
        {int(numTokens), int(numQHeads) * int(headSize)},
        {int(numTokens), int(numKHeads) * int(headSize)}
    };

    auto ropeCacheNode = std::make_shared<OpNode>(std::vector<void*>{queryOut, keyOut}, /*OpType::RopeCache,*/
                      std::vector<void*>{position, query, key, cosSinCache},
                      outputShapes, 
                      std::vector<TileInfo>{TileInfo(int(numTokens) / tileNum, int(numQHeads) * int(headSize)), 
                      TileInfo(int(numTokens) / tileNum, int(numKHeads) * int(headSize))},
                      "rope_with_sin_cos_cache", "norm_rope.o",
                      &rope_cache_args, sizeof(rope_cache_args), 1);


    OpGraphTileConverter ropeConverter;

    ropeConverter.addInputNode(inputPNode);
    ropeConverter.addInputNode(inputQNode);
    ropeConverter.addInputNode(inputKNode);
    ropeConverter.addInputNode(inputCosNode);
    ropeConverter.addOp(ropeCacheNode);

    ropeConverter.process();

    // ropeConverter.printResults();

    std::vector<OpHandle> op = ropeConverter.generateOpHandles();
    auto ctx = ropeConverter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), tileNum, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done rope---"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;

    /*
    // print output
    const int64_t totalQ = numTokens * numQHeads * headSize;
    copyTensorD2H(host_query_out, queryOut, totalQ);
    const int64_t totalK = numTokens * numKHeads * headSize;
    copyTensorD2H(host_key_out, keyOut, totalK);

    printf("shape=(%ld,%ld,%ld)  total=%ld\n", numTokens, numQHeads, headSize, totalQ);
    printf("query out value: \n");
    for (int64_t i = 0; i < 64 * 12; ++i) {
        if (i % 64 == 0) {
            printf("\n");
        }
        printf("%f, ", float(host_query_out[i]));
        // if (float(host_out[i]) > 0.0f || float(host_out[i]) < 0.0f) {
        //     printf("%ld, %f, ", i, float(host_out[i]));   // fp16_t → float
        // }
    }

    // compare output
    std::vector<fp16_t> host_query_out_golden(totalQ);
    readFile(data_path + "/query_out_20core_bf16.bin", host_query_out_golden.data(), totalQ * sizeof(fp16_t));
    int count = 0;
    for (int64_t i = 0; i < totalQ; ++i) {
        float actualValue = static_cast<float>(host_query_out[i]);
        float expectValue = static_cast<float>(host_query_out_golden[i]);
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
    printf("\ntotalQ=%ld, mismatch count=%d\n", totalQ, count);

    std::vector<fp16_t> host_key_out_golden(totalK);
    readFile(data_path + "/key_out_20core_bf16.bin", host_key_out_golden.data(), totalK * sizeof(fp16_t));
    count = 0;
    for (int64_t i = 0; i < totalK; ++i) {
        float actualValue = static_cast<float>(host_key_out[i]);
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
    
    cout << "Compare success\n";
    */
    
    return ret;
}