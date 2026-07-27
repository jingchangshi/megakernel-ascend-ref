/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MegaKernel arg_max_v2 测试程序
 */

#include "blade.h"
#include "megakernel.h"
#include "bfloat16.h"

using bfloat16 = op::bfloat16;
using namespace std;
#include "register_arg_max_v2.h"

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>

int main() {
    using namespace mk;

    const char* dtypeEnv = std::getenv("TEST_DTYPE");
    std::string testDtype = dtypeEnv ? std::string(dtypeEnv) : "BF16";
    std::cout << "TEST_DTYPE=" << testDtype << std::endl;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    std::cout << "DEVICE_ID=" << deviceId << std::endl;
    
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    // ===== 配置参数 =====
    int64_t batch = 1;
    int64_t vocabSize = 154880;
    int64_t coreNum = 24;

    DType inputType;
    if (testDtype == "FP32") {
        inputType = DType::F32;
    } else if (testDtype == "BF16") {
        inputType = DType::BF16;
    } else {
        inputType = DType::FP16;
    }

    std::cout << "========================================" << std::endl;
    std::cout << " Testing Config: DType = " << testDtype 
              << " | Batch = " << batch << " | Vocab = " << vocabSize << std::endl;
    std::cout << "========================================" << std::endl;

    GraphBuilder gb;

    // workspace 大小计算（一维 tensor）
    uint64_t outAAlign = ((static_cast<uint64_t>(batch) + 7) / 8) * 8;
    if (outAAlign == 0) outAAlign = 8;
    uint64_t workspaceFloats = coreNum * outAAlign * 2;
    size_t workspaceBytes = workspaceFloats * sizeof(float);
    workspaceBytes = ((workspaceBytes + 255) / 256) * 256;
    if (workspaceBytes < 256) workspaceBytes = 256;
    workspaceFloats = workspaceBytes / sizeof(float);
    int64_t N = static_cast<int64_t>(workspaceFloats);

    GraphTensor logits = gb.tensor("logits", {batch, vocabSize}, inputType).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {N}, DType::F32).pool(MemoryPool::Recyclable);

    OpAttributes attrs;
    attrs.items["dim"] = static_cast<int64_t>(-1);
    attrs.items["keepdim"] = static_cast<int64_t>(0);

    GraphTensor tokenIds = ops::arg_max_v2(attrs, logits, workspace);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    for (size_t i = 0; i < plan.opHandles.size(); i++) {
        const auto& h = plan.opHandles[i];
        std::cout << "OpHandle[" << i << "] kernel=" << h.kernelName
                  << " tilingDataSize=" << h.tilingDataSize << std::endl;
    }

    // ===== 生成测试数据 =====
    size_t totalElements = batch * vocabSize;
    std::random_device rd;
    std::mt19937 gen(rd());  
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    std::vector<float> hostLogitsFP32;
    std::vector<half> hostLogitsFP16;
    std::vector<bfloat16> hostLogitsBF16;
    std::vector<float> hostWorkspace(N, 0.0f);
    std::vector<int32_t> expectedTokenIds(batch);
    std::vector<int32_t> hostOut(batch, 0);

    if (inputType == DType::F32) {
        hostLogitsFP32.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) hostLogitsFP32[i] = dist(gen);
        for (int64_t b = 0; b < batch; b++) {
            auto rowStart = hostLogitsFP32.begin() + (b * vocabSize);
            expectedTokenIds[b] = static_cast<int32_t>(
                std::distance(rowStart, std::max_element(rowStart, rowStart + vocabSize)));
        }
    } else if (inputType == DType::BF16) {
        hostLogitsBF16.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) hostLogitsBF16[i] = bfloat16(dist(gen));
        for (int64_t b = 0; b < batch; b++) {
            int32_t maxIdx = 0;
            float maxVal = -1e10f;
            for (int64_t i = 0; i < vocabSize; i++) {
                float val = static_cast<float>(hostLogitsBF16[b * vocabSize + i]);
                if (val > maxVal) { maxVal = val; maxIdx = static_cast<int32_t>(i); }
            }
            expectedTokenIds[b] = maxIdx;
        }
    } else {
        hostLogitsFP16.resize(totalElements);
        for (size_t i = 0; i < totalElements; i++) hostLogitsFP16[i] = static_cast<half>(dist(gen));
        for (int64_t b = 0; b < batch; b++) {
            int32_t maxIdx = 0;
            float maxVal = -1e10f;
            for (int64_t i = 0; i < vocabSize; i++) {
                float val = static_cast<float>(hostLogitsFP16[b * vocabSize + i]);
                if (val > maxVal) { maxVal = val; maxIdx = static_cast<int32_t>(i); }
            }
            expectedTokenIds[b] = maxIdx;
        }
    }

    // 清零 workspace
    for (int64_t i = 0; i < N; i++) hostWorkspace[i] = 0.0f;

    std::cout << "Expected token IDs: ";
    for (int64_t i = 0; i < batch; i++) std::cout << expectedTokenIds[i] << " ";
    std::cout << std::endl;

    // ===== BufferManager =====
    BufferManager bufferManager(plan);
    bufferManager.allocate();

    if (inputType == DType::F32) {
        bufferManager.copyToTensor("logits", hostLogitsFP32.data());
    } else if (inputType == DType::BF16) {
        bufferManager.copyToTensor("logits", hostLogitsBF16.data());
    } else {
        bufferManager.copyToTensor("logits", hostLogitsFP16.data());
    }
    bufferManager.copyToTensor("workspace", hostWorkspace.data());
    bufferManager.bindOpHandles();

    // ===== 启动 =====
    std::string callbackPath = compileOpts.mega_kernel_home + "/libprint_callback.so";
    
    std::cout << "\n=== Launching MegaKernel (" << testDtype << ") ===" << std::endl;
    std::cout << "numBlocks=" << coreNum << " N=" << N << std::endl;

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    coreNum, 1, stm,
                    callbackPath.c_str(),
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
    aclrtSynchronizeStream(stm);

    int outId = tokenIds.id();
    bufferManager.copyFromTensor(hostOut.data(), outId);

    std::cout << "Predicted token IDs: ";
    for (int64_t i = 0; i < batch; i++) std::cout << hostOut[i] << " ";
    std::cout << std::endl;

    bool passed = true;
    for (int64_t i = 0; i < batch; i++) {
        if (hostOut[i] != expectedTokenIds[i]) { passed = false; break; }
    }

    if (passed) {
        std::cout << "Test Pass!" << std::endl;
    } else {
        std::cout << "Failed!" << std::endl;
        std::cout << "Expected: ";
        for (int64_t i = 0; i < batch; i++) std::cout << expectedTokenIds[i] << " ";
        std::cout << std::endl;
    }

    aclrtDestroyStream(stm);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return passed ? 0 : 1;
}