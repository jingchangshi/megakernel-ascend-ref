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

#include <Python.h>
#include <numpy/arrayobject.h>  // 处理 numpy 数组的 API（需安装 numpy）
#include <cassert>

#include "rope_tiling_data.h"
#include "rope_tiling.h"
#include "reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_tiling.h"
#include "fai_tiling.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"

#include <sys/stat.h>  // 需添加头文件
bool file_exists(const std::string& path) {
    struct stat buf;
    return (stat(path.c_str(), &buf) == 0 && S_ISREG(buf.st_mode));
}

// 替代 std::filesystem::remove（删除文件）
#include <cstdio>  // 需添加头文件
void file_remove(const std::string& path) {
    std::remove(path.c_str());  // 系统调用 remove
}

// 2. 定义获取文件大小的辅助函数（替代 std::filesystem::file_size）
std::uintmax_t get_file_size(const std::string& file_path) {
    struct stat file_stat;
    // 调用 stat 函数获取文件信息
    if (stat(file_path.c_str(), &file_stat) != 0) {
        throw std::runtime_error("获取文件大小失败：" + file_path);
    }
    // st_size 是文件大小（字节数），转为 uintmax_t 与原逻辑兼容
    return static_cast<std::uintmax_t>(file_stat.st_size);
}

using fp16_t = op::fp16_t;
#include "../fai/common_type.hpp"
#include "../fai/helper_func.hpp"
namespace Mega {
    PyObject* OpRunnerFAI::g_python_module = nullptr;
    PyObject* OpRunnerFAI::g_python_func = nullptr;
    std::mutex OpRunnerFAI::g_python_mutex;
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
                   numSeqlenInTile};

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

// 调用 Python 函数 softmax_topk_renorm
std::string  OpRunnerFAI::call_python_fai(const std::vector<std::string>& input_bin_paths, int32_t num_files, int32_t batch,int32_t numHeads,int32_t kvHeads, int32_t embeddingSize,int32_t blockSize, std::string DataPath) {
    std::lock_guard<std::mutex> lock(g_python_mutex);  // 加锁，保证线程安全

    std::string result_bin_path;  // 存储返回的结果 Bin 文件路径
    
    // 校验：输入路径列表非空
    if (input_bin_paths.empty()) {
        std::cerr << "[OpRunnerFAI 错误] 输入 Bin 文件路径列表为空！" << std::endl;
        return result_bin_path;  // 返回空字符串表示失败
    }
    try {
        // 1. 构造 Python 函数的参数（4 个参数：输入路径列表、每行行数、列数、topk）
        PyObject* args = PyTuple_New(7);
        if (!args) throw std::runtime_error("创建参数元组失败");
        // 2. 参数 1：将 C++ vector<string> 转为 Python list（输入路径列表）
        PyObject* py_input_paths = PyList_New(input_bin_paths.size());
        if (!py_input_paths) throw std::runtime_error("创建输入路径列表失败");
        for (size_t i = 0; i < input_bin_paths.size(); ++i) {
            PyList_SetItem(
                py_input_paths,
                i,
                PyUnicode_FromString(input_bin_paths[i].c_str())
            );
        }
        PyTuple_SetItem(args, 0, py_input_paths);
        // 3. 参数 2~4：行列数、topk
        PyTuple_SetItem(args, 1, PyLong_FromLong(static_cast<long>(batch)));
        PyTuple_SetItem(args, 2, PyLong_FromLong(static_cast<long>(numHeads)));
        PyTuple_SetItem(args, 3, PyLong_FromLong(static_cast<long>(kvHeads)));
        PyTuple_SetItem(args, 4, PyLong_FromLong(static_cast<long>(embeddingSize)));
        PyTuple_SetItem(args, 5, PyLong_FromLong(static_cast<long>(blockSize)));

        PyObject* py_data_path = PyUnicode_FromString(DataPath.c_str());
        PyTuple_SetItem(args, 6, py_data_path);

        // 4. 调用 Python 函数（返回结果 Bin 文件路径字符串）
        std::cout << "[OpRunnerFAI] 调用 Python 函数，共 " << input_bin_paths.size() << " 个输入 Bin 文件" << std::endl;
        PyObject* py_result = PyObject_CallObject(g_python_func, args);

        Py_DECREF(args);  // 释放参数元组

        // 6. 处理 Python 返回结果（字符串 → C++ string）
        if (!py_result) {
            std::cerr << "[OpRunnerFAI 错误] Python 函数调用失败！" << std::endl;
            PyErr_Print();
            return result_bin_path;
        }

        // 校验返回值是字符串类型
        if (!PyUnicode_Check(py_result)) {
            std::cerr << "[OpRunnerFAI 错误] Python 返回值不是字符串（应为结果 Bin 文件路径）！" << std::endl;
            Py_DECREF(py_result);
            return result_bin_path;
        }
        // 将 Python 字符串转为 C++ string（结果 Bin 文件路径）
        const char* result_path_cstr = PyUnicode_AsUTF8(py_result);
        if (result_path_cstr) {
            result_bin_path = std::string(result_path_cstr);
            std::cout << "[OpRunnerFAI] Python 返回结果 Bin 文件路径：" << result_bin_path << std::endl;
        } else {
            std::cerr << "[OpRunnerFAI 错误] 转换 Python 返回字符串失败！" << std::endl;
        }
        // 7. 释放 Python 返回对象
        Py_DECREF(py_result);
    } catch (const std::exception& e) {
        std::cerr << "[OpRunnerFAI 异常] " << e.what() << std::endl;
        PyErr_Print();
    }
    return result_bin_path;  // 返回结果 Bin 文件路径（空字符串表示失败）
}

// 释放 Python 资源
void OpRunnerFAI::release_python() {
    std::lock_guard<std::mutex> lock(g_python_mutex);  // 加锁，保证线程安全

    if (g_python_func) {
        Py_DECREF(g_python_func);
        g_python_func = nullptr;
    }
    if (g_python_module) {
        Py_DECREF(g_python_module);
        g_python_module = nullptr;
    }
    if (Py_IsInitialized()) {
        Py_Finalize();
    }

    std::cout << "[OpRunnerFAI] Python 资源释放完成！" << std::endl;
}


Result OpRunnerFAI::Check()
{
    
    const char* module_name = "fai_check";
    const char* func_name = "attention_cpu";

    // 1. 初始化 Python
    if (!init_python(module_name, func_name)) {
        return -1;  // 适配 Ascend 的 Result 类型（根据实际枚举值调整）
    }
    // 2. 将需要传入的输入参数进行确定
    
    int32_t batch = OpArgs.num_token; //这个是batch的个数：batch_size:所以这里batch_size：因为decode是1
    int32_t numHeads = OpArgs.num_head;
    int32_t kvHeads = OpArgs.kvHeads;
    int32_t embeddingSize = OpArgs.head_dim;
    int32_t numTokens = OpArgs.num_token; //这个应该是batch内所有sequence的seq_length的总数值之后，也就是总共的token数：这个最长就是q_seqlen*batchSize


    /**
    qCache 应该是 batch_size * 1 : 然后得到的是num_tokens
    而kvCache 应该是 batch_size * kvLenghth (这里最大应该是batch_size * 2048) 的 bfloat值
    
    
    **/

    int32_t headSize = embeddingSize;
    uint64_t qlength = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize ; //这个是Bs*1*num_heads*embedding_size
    uint64_t qoSize = qlength * sizeof(fp16_t);
    
    int32_t maxKvSeqlen = kvSeqlen;
    int32_t numBlocks = batch * ((maxKvSeqlen + blockSize - 1) / blockSize);
    uint64_t seqArraySize = batch * sizeof(int64_t);

    uint64_t kvLength = (uint64_t)numBlocks * (uint64_t)blockSize * (uint64_t)kvHeads * (uint64_t)embeddingSize;
    uint64_t kvSize = kvLength * sizeof(fp16_t);


   

    uint64_t blockLength = static_cast<uint64_t>(batch * ((maxKvSeqlen + blockSize - 1) / blockSize)); //
    
    uint64_t maskSize = numTokens * maxKvSeqlen * sizeof(fp16_t);
    
    //uint64_t blockTableSize = static_cast<uint64_t>(maxKvSeqlen * sizeof(int32_t));
    uint64_t blockTableSize =
        static_cast<uint64_t>(batch * ((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t)); //16

    //初始化其中的值
    //std::vector<int64_t> host_q_seq(batch); //bs的长度, 然后每个里面的值是1. 所以num_tokens = BS*1
    //std::vector<int64_t> host_kv_seq(batch); //bs的长度，每个里面的kv_len不定：对应的是np.array(gen_data_params.k_seqlen_list)这个

    //将device侧的输入数据全部拷贝到host侧
    std::vector<bfloat16>queryOut(qlength);
    std::vector<bfloat16>keyCacheOut(kvLength);//这个是拿的最大的，但是并不是有效的kv_tokens。是maxKvSeqlen*BS的。实际的有效的个数是
    std::vector<bfloat16>valueCacheOut(kvLength);
    
    std::vector<int32_t>blockTableOut(blockLength);

    //将device侧的输出数据全部拷贝到host侧
    std::vector<bfloat16>oOut(qlength);
    std::vector<float>GoldenOut(qlength); //python侧生成的实际的输出：也就是每个bs的输出
    /*
    printf("拿的地址 %p\n", (void*)OpWorkSpace_[0]);
    CHECK_ACL(aclrtMemcpy(host_q_seq.data(), seqArraySize, OpWorkSpace_[0], seqArraySize, ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i =0; i<batch; i++) {
        printf("host_q_seq is %ld",host_q_seq[i]);
    }

    CHECK_ACL(aclrtMemcpy(host_kv_seq.data(), seqArraySize, OpWorkSpace_[1], seqArraySize, ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i =0; i<batch; i++) {
        printf("host_kv_seq is %ld",host_kv_seq[i]);
    }
    */
    std::vector<int64_t> host_q_seq = {(int64_t)numTokens};  // batch为1的场景 24
    std::vector<int64_t> host_kv_seq = {(int64_t)kvSeqlen};  // batch为1的场景 512

    CHECK_ACL(aclrtMemcpy(queryOut.data(), qoSize, OpInput_[0], qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(keyCacheOut.data(), kvSize, OpInput_[1], kvSize, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(valueCacheOut.data(), kvSize, OpInput_[2], kvSize, ACL_MEMCPY_DEVICE_TO_HOST));

    int32_t maskType = 1;
    std::vector<bfloat16>maskOut(1024*1024);
    if (maskType == 1) {
        CHECK_ACL(aclrtMemcpy(maskOut.data(), maskSize, OpInput_[3], maskSize, ACL_MEMCPY_DEVICE_TO_HOST));
    }

    CHECK_ACL(aclrtMemcpy(blockTableOut.data(), blockTableSize, OpInput_[4], blockTableSize, ACL_MEMCPY_DEVICE_TO_HOST));
    
    CHECK_ACL(aclrtMemcpy(oOut.data(), qoSize, OpOutput_[0], qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    
    void *oDevice = OpOutput_[0];
    std::vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
    ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
    
    
    /*
    std::vector<float> goldenHost(qoSize / sizeof(fp16_t));
    const size_t goldenSize = qoSize * 2;
    ReadFile("/home/y00648680/megakernel/examples/fai/data/golden.bin", goldenHost.data(), goldenSize);
    */
    //声明所有输入数据的路径
    int num_files = 0;  // 可动态调整文件数量
    std::vector<std::string> all_bin_paths;  // 存储所有 Bin 文件路径
    //生成第一个bin文件
    std::string dataPath = std::string(MK_SOURCE_DIR) +"/examples/qwen3-30B/op_fai/";
    std::string bin_path1 =  dataPath + "./q_seqlen.bin";
    // 写入 Bin 文件（复用之前的写入逻辑）
    bool write_success = static_cast<bool>(
        std::ofstream(bin_path1, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(host_q_seq.data()), seqArraySize)
    );
    if (write_success) {
        all_bin_paths.push_back(bin_path1);  // 写入成功，添加路径
        std::cout << "[成功] q_seqlen 数据写入 Bin 文件：" << bin_path1 << std::endl;
    } else {
        std::cerr << "[错误] q_seqlen 写入 Bin 文件失败：" << bin_path1 << std::endl;
        return -1;
        // 可选：删除创建失败的空文件（避免残留）
        if (file_exists(bin_path1)) {
            file_remove(bin_path1);
        }
    }
    // 生成第 2 个 Bin 文件（示例：元素值不同，模拟不同输入）
    std::string bin_path2 =  dataPath + "./kv_seqlen.bin";
    write_success = static_cast<bool>((std::ofstream(bin_path2, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(host_kv_seq.data()), seqArraySize)));
    if (write_success) {
        all_bin_paths.push_back(bin_path2);  // 写入成功，添加路径
        num_files ++;
        std::cout << "[成功] kv_seqlen 数据写入 Bin 文件：" << bin_path2 << std::endl;
    } else {
        std::cerr << "[错误] kv_seqlen 写入 Bin 文件失败：" << bin_path2 << std::endl;
        return -1;
        // 可选：删除创建失败的空文件（避免残留）
      // 调用修改
        if (file_exists(bin_path2)) {
            file_remove(bin_path2);
        }
    }

    //qcache
    std::string bin_path3 =  dataPath + "./q.bin";
    std::vector<fp16_t>fp16_qarray(qlength);
    for (int i = 0; i < queryOut.size(); ++i) {
        // 通过 float 进行精确转换
        float float_value = static_cast<float>(queryOut[i]);
        fp16_t f16_value = static_cast<fp16_t>(float_value);
        // 存储到新的 fp16 数组或原地转换（如果内存布局相同）
        fp16_qarray[i] = f16_value;
    }
    std::vector<uint64_t> KeyerrorIndices = CompareData(fp16_qarray, queryOut, kvSeqlen); //
    if (KeyerrorIndices.empty()) {
        std::cout << "q transfer  success." << std::endl;
    } else {
        std::cerr << "q transfer failed. Error count: " << KeyerrorIndices.size() << std::endl;
        return -1;
    }

    write_success = static_cast<bool>((std::ofstream(bin_path3, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(fp16_qarray.data()), qoSize)));
    if (write_success) {
        all_bin_paths.push_back(bin_path3);  // 写入成功，添加路径
        num_files ++;
        std::cout << "[成功] qcache 数据写入 Bin 文件：" << bin_path3 << std::endl;
    } else {
        std::cerr << "[错误] qcache 写入 Bin 文件失败：" << bin_path3 << std::endl;
        return -1;
       // 调用修改
        if (file_exists(bin_path3)) {
            file_remove(bin_path3);
        }
    }

    std::string bin_path4 =  dataPath + "./k.bin";
    std::vector<fp16_t>fp16_karray(kvLength);
    for (int i = 0; i < keyCacheOut.size(); ++i) {
        // 通过 float 进行精确转换
        float float_value = static_cast<float>(keyCacheOut[i]);
        fp16_t f16_value = static_cast<fp16_t>(float_value);
        // 存储到新的 fp16 数组或原地转换（如果内存布局相同）
        fp16_karray[i] = f16_value;
    }

    std::vector<uint64_t> KeyerrorIndices1 = CompareData(fp16_karray, keyCacheOut, kvSeqlen); //
    if (KeyerrorIndices1.empty()) {
        std::cout << "key transfer success." << std::endl;
    } else {
        std::cerr << "key transfer failed. Error count: " << KeyerrorIndices1.size() << std::endl;
        return -1;
    }

    write_success = static_cast<bool>((std::ofstream(bin_path4, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(fp16_karray.data()), kvSize)));
    if (write_success) {
        all_bin_paths.push_back(bin_path4);  // 写入成功，添加路径
        num_files ++;
        std::cout << "[成功] kcache 数据写入 Bin 文件：" << bin_path4 << std::endl;
    } else {
        std::cerr << "[错误] kcache 写入 Bin 文件失败：" << bin_path4 << std::endl;
        return -1;
        // 可选：删除创建失败的空文件（避免残留）
       // 调用修改
        if (file_exists(bin_path4)) {
            file_remove(bin_path4);
        }
    }


    std::string bin_path5 =  dataPath + "./v.bin";
    std::vector<fp16_t>fp16_varray(kvLength);
    for (int i = 0; i < valueCacheOut.size(); ++i) {
        // 通过 float 进行精确转换
        float float_value = static_cast<float>(valueCacheOut[i]);
        fp16_t f16_value = static_cast<fp16_t>(float_value);
        // 存储到新的 fp16 数组或原地转换（如果内存布局相同）
        fp16_varray[i] = f16_value;
    }

    std::vector<uint64_t> KeyerrorIndices2 = CompareData(fp16_karray, keyCacheOut, kvSeqlen); //
    if (KeyerrorIndices2.empty()) {
        std::cout << "v transfer success." << std::endl;
    } else {
        std::cerr << "v transfer failed. Error count: " << KeyerrorIndices2.size() << std::endl;
        return -1;
    }
    write_success = static_cast<bool>((std::ofstream(bin_path5, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(fp16_varray.data()), kvSize)));
    if (write_success) {
        all_bin_paths.push_back(bin_path5);  // 写入成功，添加路径
        num_files ++;
        std::cout << "[成功] vcache 数据写入 Bin 文件：" << bin_path5 << std::endl;
    } else {
        std::cerr << "[错误] vcache 写入 Bin 文件失败：" << bin_path5 << std::endl;
        return -1;
       // 调用修改
        if (file_exists(bin_path5)) {
            file_remove(bin_path5);
        }
    }

    if (maskType == 1) {
        std::string bin_path6 =  dataPath + "./mask.bin";
        write_success = static_cast<bool>((std::ofstream(bin_path6, std::ios::out | std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(maskOut.data()), maskSize)));
        if (write_success) {
            all_bin_paths.push_back(bin_path6);  // 写入成功，添加路径
            num_files ++;
            std::cout << "[成功] mask 数据写入 Bin 文件：" << bin_path6 << std::endl;
        } else {
            std::cerr << "[错误] mask 写入 Bin 文件失败：" << bin_path6 << std::endl;
            return -1;
           // 调用修改
            if (file_exists(bin_path6)) {
                file_remove(bin_path6);
            }
        }
    }

    std::string bin_path7 =  dataPath + "./block_table.bin";
    write_success = static_cast<bool>((std::ofstream(bin_path7, std::ios::out | std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(blockTableOut.data()), blockTableSize)));
    if (write_success) {
        all_bin_paths.push_back(bin_path7);  // 写入成功，添加路径
        num_files ++;
        std::cout << "[成功] blocktable 数据写入 Bin 文件：" << bin_path7 << std::endl;
    } else {
        std::cerr << "[错误] blocktable 写入 Bin 文件失败：" << bin_path7 << std::endl;
        return -1;
        // 调用修改
        if (file_exists(bin_path7)) {
            file_remove(bin_path7);
        }
    }

    // 3. 调用 Python 函数:然后将生成的output_bin文件读取会python然后。
    std::string result_bin_path = call_python_fai(all_bin_paths,num_files,batch,numHeads,kvHeads,embeddingSize,blockSize, dataPath); //这里仅仅传bin数据文件的路径，以及一些基础的size值:其余的信息使用别的形式计算
    
    //输出结果进行判断
    if (!result_bin_path.empty() && file_exists(result_bin_path)) 
    {   
        // 打开结果 Bin 文件
        std::ifstream result_file(result_bin_path, std::ios::in | std::ios::binary);
        if (result_file.is_open()) 
        {
            // 获取文件大小（字节）
            std::uintmax_t file_size = get_file_size(result_bin_path);
            // 计算元素个数（每个 float 占 4 字节）
            size_t result_element_count = file_size / sizeof(float);
            if (result_element_count == 0 || result_element_count != qlength) {
                std::cerr << "[OpRunnerFAI 警告] 结果 Bin 文件为空！或者golden的数量不匹配" << std::endl;
                return -1;
            } else {
                // 读取所有数据到 vector
                result_file.read(reinterpret_cast<char*>(GoldenOut.data()), file_size);
                std::cout << "[成功] 导入输出数据：" << result_bin_path << std::endl;
                result_file.close();
            }
        } else {
            std::cerr << "[OpRunnerFAI 错误] 无法打开结果 Bin 文件：" << result_bin_path << std::endl;
            return -1;
        }
    } else {
            std::cerr << "[OpRunnerFAI 错误] 结果 Bin 文件路径为空或不存在！" << std::endl;
            return -1;
    }
    //删除临时文件
    for (const auto& input_path : all_bin_paths) {
        if (file_exists(input_path)) {
            file_remove(input_path);
            std::cout << "[OpRunnerFAI] 删除输入临时文件：" << input_path << std::endl;
        }
    }
    if (file_exists(result_bin_path)) {
        file_remove(result_bin_path);
        std::cout << "[OpRunnerFAI] 删除结果临时文件：" << result_bin_path << std::endl;
    }
    //判断cpu侧数值和device侧拷贝数值的相等性
    std::vector<uint64_t> errorIndices = CompareData(oOut, GoldenOut, kvSeqlen); //
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
        return 0;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
        return -1;
    }
}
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
