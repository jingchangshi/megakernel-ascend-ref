//
// Created by j50054405 on 2025/10/29.
//
#include "op_fai.h"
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
#include "data_pack.h"

#include "rope_tiling_data.h"
#include "rope_tiling.h"
#include "reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_tiling.h"
#include "fai_tiling.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
#include "../fai/common_type.hpp"
#include "../fai/helper_func.hpp"
namespace Mega {
Result OpRunnerFAI::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // prepare input data
    int32_t batch = OpArgs.num_token;
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t numTokens = OpArgs.num_token;

    int32_t headSize = embeddingSize;

    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint32_t tilingSize = sizeof(FAInferTiling::FATilingData);

    std::string dataPath = OpArgs.DataPath;

    // fai input & output
    std::vector<int64_t> host_q_seq (batch, (int64_t)1);  // batch为1的场景 24
    std::vector<int64_t> host_kv_seq (batch, (int64_t)kvSeqlen);  // batch为1的场景 512
    void *queryOut = OpInput_[0], *keyCacheOut = OpInput_[1], *valueCacheOut = OpInput_[2];
    void *maskDevice = OpInput_[3], *blockTableDevice = OpInput_[4];
    GenerateOutput();
    void *oDevice = OpOutput_[0];
    // ACL_CHECK(aclrtMalloc((void **)(&oDevice), qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));


    void *qSeqDevice = OpWorkSpace_[0];
    void *kvSeqDevice = OpWorkSpace_[1];
    allocateTensor(host_q_seq, qSeqDevice, batch);
    allocateTensor(host_kv_seq, kvSeqDevice, batch);
    ACL_CHECK(aclrtMemcpy(qSeqDevice, batch * sizeof(int64_t), host_q_seq.data(), batch * sizeof(int64_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, batch * sizeof(int64_t), host_kv_seq.data(), batch * sizeof(int64_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare attn args
//    uint64_t mm1OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
//    uint64_t smOnlineOutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t) * NUM3;
//    uint64_t mm2OutSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
//    uint64_t UpdateSize = 20 * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
//    uint64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;



    void *sDevice = OpWorkSpace_[2];
    //ACL_CHECK(aclrtMalloc((void **)(&sDevice), mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    void *pDevice = OpWorkSpace_[3];
    //ACL_CHECK(aclrtMalloc((void **)(&pDevice), smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    void *oTempDevice = OpWorkSpace_[4];
    //ACL_CHECK(aclrtMalloc((void **)(&oTempDevice), mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    void *oUpdateDevice = OpWorkSpace_[5];
    //ACL_CHECK(aclrtMalloc((void **)(&oUpdateDevice), UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));

    void *tilingDevice = OpWorkSpace_[6];
    //ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    //void *tilingHost = nullptr;
    //ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));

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

    void *tilingHost = reinterpret_cast<void *>(&faTilingData);

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    fai_args args_{queryOut,       keyCacheOut,      valueCacheOut, oDevice,
                   maskDevice,     blockTableDevice, qSeqDevice,    kvSeqDevice,
                   sDevice,        pDevice,          oTempDevice,   oUpdateDevice,
                   tilingDevice,   numHeadsInTile,   kvHeadsInTile, (uint32_t)embeddingSize,
                   numSeqlenInTile, numHTilePerGroup};

    auto args = (fai_args *)malloc(sizeof(fai_args));
    *args = args_;

    auto faiNode = std::make_shared<OpNode>(layerId,
                                            OpOutput_,                                                                // output
        std::vector<void *>{queryOut, keyCacheOut, valueCacheOut},                                   // input
        std::vector<std::vector<int>>{{int(numTokens), int(numHeads), int(embeddingSize)}},          // output shape
        int((numHeads + numHeadsInTile - 1) / numHeadsInTile),
        // std::vector<TileInfo>{TileInfo({int(numTokens), int(numHeadsInTile), int(embeddingSize)})},  // tile info
        "tiled_fai", "tiled_fai_op.o", args, sizeof(fai_args), 2);

    Converter.addOp(faiNode);

    //OpOutput_.push_back(oDevice);

    return 0;
}

// 初始化 Python 解释器并导入模块/函数
bool OpRunnerFAI::init_python(const char* module_name, const char* func_name) {
    std::lock_guard<std::mutex> lock(g_python_mutex);  // 加锁，保证线程安全

    // 防止重复初始化
    if (Py_IsInitialized() && g_python_module && g_python_func) {
        std::cout << "[OpRunnerFAI] Python 已初始化，无需重复执行！" << std::endl;
        return true;
    }

    // 1. 初始化 Python 解释器
    if (!Py_IsInitialized()) {
        Py_Initialize();
        if (!Py_IsInitialized()) {
            std::cerr << "[OpRunnerFAI 错误] Python 解释器初始化失败！" << std::endl;
            return false;
        }
        import_array();  // 导入 numpy 模块（必需）
    }

    // 2. 导入 Python 模块（.py 文件需在运行目录）
    const std::string relative_script_path = "examples/qwen3-30B/op_fai/";
    // 用工程根目录（MK_SOURCE_DIR）拼接相对路径，生成完整路径
    const std::string script_path = std::string(MK_SOURCE_DIR) + "/" + relative_script_path;
    PyObject* sys_module = PyImport_ImportModule("sys");
    PyObject* sys_path = PyObject_GetAttrString(sys_module, "path");
    PyList_Append(sys_path, PyUnicode_FromString(script_path.c_str()));
    Py_DECREF(sys_path);
    Py_DECREF(sys_module);

    if (!g_python_module) {
        g_python_module = PyImport_ImportModule(module_name);
        if (!g_python_module) {
            std::cerr << "[OpRunnerFAI 错误] 导入 Python 模块 " << module_name << " 失败！" << std::endl;
            PyErr_Print();
            Py_Finalize();
            return false;
        }
    }

    // 3. 导入 Python 函数
    if (!g_python_func) {
        g_python_func = PyObject_GetAttrString(g_python_module, func_name);
        if (!g_python_func || !PyCallable_Check(g_python_func)) {
            std::cerr << "[OpRunnerFAI 错误] 获取 Python 函数 " << func_name << " 失败！" << std::endl;
            PyErr_Print();
            Py_DECREF(g_python_module);
            g_python_module = nullptr;
            Py_Finalize();
            return false;
        }
    }

    std::cout << "[OpRunnerFAI] Python 模块和函数导入成功！" << std::endl;
    return true;
}


Mega::Result Mega::OpRunnerFAI::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        std::cout << "OpRunnerFAI GenerateOutput" << std::endl;
        int32_t batch = OpArgs.num_token;
        int32_t numTokens = OpArgs.num_token;
        int32_t numHeads = OpArgs.num_head;
        int32_t kvHeads = OpArgs.kvHeads;
        int32_t embeddingSize = OpArgs.head_dim;
        uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);

        std::vector<int64_t> host_q_seq = {(int64_t)numTokens};  // batch为1的场景 24
        std::vector<int64_t> host_kv_seq = {(int64_t)kvSeqlen};  // batch为1的场景 512
        void *qSeqDevice, *kvSeqDevice;
        allocateTensor(host_q_seq, qSeqDevice, batch);
        allocateTensor(host_kv_seq, kvSeqDevice, batch);
//        ACL_CHECK(aclrtMemcpy(qSeqDevice, batch * sizeof(int64_t), host_q_seq.data(), batch * sizeof(int64_t),
//                              ACL_MEMCPY_HOST_TO_DEVICE));
//        ACL_CHECK(aclrtMemcpy(kvSeqDevice, batch * sizeof(int64_t), host_kv_seq.data(), batch * sizeof(int64_t),
//                              ACL_MEMCPY_HOST_TO_DEVICE));

        // prepare attn args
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
        ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), sizeof(FAInferTiling::FATilingData), ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(oDevice);
        OpWorkSpace_.push_back(qSeqDevice);
        OpWorkSpace_.push_back(kvSeqDevice);
        OpWorkSpace_.push_back(sDevice);
        OpWorkSpace_.push_back(pDevice);
        OpWorkSpace_.push_back(oTempDevice);
        OpWorkSpace_.push_back(oUpdateDevice);
        OpWorkSpace_.push_back(tilingDevice);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        std::cout << "OpRunnerFAI GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}
}