//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_FAI_H
#define MEGAKERNEL_OP_FAI_H
#include "common.h"
#include "op_runner.h"
#include <Python.h>
#include <numpy/arrayobject.h>
#include <vector>
#include <mutex>
#include <string>
#include <numeric>
#include <iostream>
#include <cassert>

namespace Mega {
class OpRunnerFAI : public OpRunner {
public:
    OpRunnerFAI(std::string &name, OpsInputAddr &OpInput, LayerWorkSpace *workSpace, ModelArgs &opArgs) : OpRunner(name), OpArgs(opArgs) {
        OpInput_ = OpInput;
        LayerWorkSpace_ = workSpace;
        kvSeqlen = OpArgs.kvSeqLens;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;
    Result Check();

private:
    ModelArgs OpArgs;
    int32_t kvSeqlen = 1200;
    int32_t qSeqlen = 1;
    int32_t blockSize = 128;
    int32_t maskType = 1;
    int32_t numBlocks = 128;
        
    // 静态成员变量：存储 Python 模块/函数指针（全局共享，避免重复初始化）
    
    static PyObject* g_python_module;
    static PyObject* g_python_func;
    // 静态互斥锁：保护 Python 调用的线程安全（Ascend 多线程场景必需）
    static std::mutex g_python_mutex;

    // 初始化 Python 解释器并导入模块/函数（私有成员函数）
    bool init_python(const char* module_name, const char* func_name);
    std::string call_python_fai(const std::vector<std::string>& input_bin_paths, int num_files,int32_t batch,int32_t numHeads,int32_t kvHeads, int32_t embeddingSize,int32_t blockSize, std::string DataPath);
    // 释放 Python 资源（私有成员函数）
    void release_python();
};
}
#endif  //MEGAKERNEL_OP_FAI_H
