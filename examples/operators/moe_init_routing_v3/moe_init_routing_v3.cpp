#include "blade.h"
#include "megakernel.h"
#include "logger.h"

namespace mk::operators {
struct MoeInitRoutingOpArgs;
}

#include "register_moe_init_routing_v3.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstdio>
#include <fstream>
#include "bfloat16.h"
using bfloat16 = op::bfloat16;
#include "fp8.h"
using namespace std;
using fp8_e4m3fn_t = fp8_e4m3;
using fp8_e8m0_t = fp8_e8m0;

bool ReadFile(const string &filePath, void *buffer, size_t bufferSize)
{
    if (buffer == nullptr) {
        printf("Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }

    // Open file
    ifstream fd(filePath, ios::binary);
    if (!fd) {
        printf("Open file failed. path = %s.\n", filePath.c_str());
        return false;
    }

    // Load file data in buffer
    filebuf *buf = fd.rdbuf();
    size_t size = buf->pubseekoff(0, ios::end, ios::in);
    if (size == 0) {
        printf("File %s size is 0\n", filePath.c_str());
        return false;
    }
    if (size > bufferSize) {
        printf("File %s size is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    buf->pubseekpos(0, ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    return true;
}

int main() {
    using namespace mk;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stm = nullptr;
    aclrtCreateStream(&stm);

    GraphBuilder gb;

    int64_t numTokens = 8;
    int64_t numExperts = 256;
    int64_t k = 8;
    int64_t hiddenSize = 6144;
    int64_t activeRows = numTokens;
    int64_t expandedLen = numTokens * k;

    // Allocate device memory for workspace before adding tensor
    void *workspacePtr = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&workspacePtr, 32 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST));


    GraphTensor x = gb.tensor("x", {numTokens, hiddenSize}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor expertx = gb.tensor("expertIdx", {numTokens, k}, DType::I32).pool(MemoryPool::Recyclable);
    GraphTensor workspace = gb.tensor("workspace", {8 * 1024 * 1024}, DType::I32).pool(MemoryPool::External).addr(workspacePtr);

    OpAttributes attrs;
    attrs.items["active_rows"] = std::vector<int64_t>{activeRows};

    auto op_result = gb.addOpWithShapeInfer("moe_init_routing_v3", "moe_init_routing_v3",
        {x.id(), expertx.id(), workspace.id()}, attrs);

    OpGraph graph = gb.buildOpGraph();
    LaunchPlanner compiler;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    LaunchPlan plan = compiler.buildLaunchPlan(graph, compileOpts);

    int64_t xSize = numTokens * hiddenSize;
    int64_t expertIdxSize = numTokens * k;
    int64_t workspaceSize = numTokens * k * 1024 * 1024;
    int64_t expandXSize = numTokens * k * hiddenSize;
    int64_t expandedRowIdxSize = numTokens * k;
    int64_t expertTokensCountOrCumsumSize = 256;
    int64_t expandedScaleSize = numTokens * k * hiddenSize / 32;

    std::vector<bfloat16> hostX(xSize);
    std::vector<int32_t> hostExpertIdx(expertIdxSize);
    std::vector<int32_t> hostWorkspace(workspaceSize);
    std::vector<fp8_e4m3fn_t> hostExpandedX(expandXSize);
    std::vector<int32_t> hostExpandedRowIdx(expandedRowIdxSize);
    std::vector<int64_t> hostExpertTokensCountOrCumsum(expertTokensCountOrCumsumSize);
    std::vector<fp8_e8m0_t> hostExpandedScale(expandedScaleSize);
    std::vector<fp8_e4m3fn_t> hostExpandedXGolden(expandXSize);
    std::vector<int32_t> hostExpandedRowIdxGolden(expandedRowIdxSize);
    std::vector<int64_t> hostExpertTokensCountOrCumsumGolden(expertTokensCountOrCumsumSize);
    std::vector<fp8_e8m0_t> hostExpandedScaleGolden(expandedScaleSize);
    ReadFile("/home/w30042267/megakernel/moe_golden_data/input_x_bf16.bin", hostX.data(), xSize*sizeof(bfloat16));
    ReadFile("/home/w30042267/megakernel/moe_golden_data/input_expertidx_int32.bin", hostExpertIdx.data(), expertIdxSize*sizeof(int32_t));
    ReadFile("/home/w30042267/megakernel/moe_golden_data/output1_expandedx_fp8.bin", hostExpandedXGolden.data(), expandXSize);
    ReadFile("/home/w30042267/megakernel/moe_golden_data/output2_expandedRowIdx_int32.bin", hostExpandedRowIdxGolden.data(), expandedRowIdxSize*sizeof(int32_t));
    ReadFile("/home/w30042267/megakernel/moe_golden_data/output3_expertTokensCountOrCumsum_int64.bin", hostExpertTokensCountOrCumsumGolden.data(), expertTokensCountOrCumsumSize*sizeof(int64_t));
    ReadFile("/home/w30042267/megakernel/moe_golden_data/output4_expandedScale_fp8.bin", hostExpandedScaleGolden.data(), expandedScaleSize);

    // std::mt19937 rng(42);
    // std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // for (size_t i = 0; i < hostX.size(); i++) {
    //     hostX[i] = bfloat16(dist(rng));
    // }
    // for (int64_t i = 0; i < numTokens; i++) {
    //     for (int64_t j = 0; j < k; j++) {
    //         hostRowIdx[i * k + j] = static_cast<int32_t>(i);
    //         hostExpertIdx[i * k + j] = static_cast<int32_t>(j % numExperts);
    //     }
    // }

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("x", hostX.data());
    bufferManager.copyToTensor("expertIdx", hostExpertIdx.data());
    bufferManager.bindOpHandles();

    aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                    28, 1, stm,
                    compileOpts.mega_kernel_home + "/libprint_callback.so",
                    plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);

    aclrtSynchronizeStream(stm);

    int expanded_x_id = op_result.output(0);
    int expanded_row_idx_id = op_result.output(1);
    int expert_tokens_count_or_cumsum_id = op_result.output(2);
    int expanded_scale_id = op_result.output(3);

    bufferManager.copyFromTensor(hostExpandedX.data(), op_result.output(0));
    bufferManager.copyFromTensor(hostExpandedRowIdx.data(), op_result.output(1));
    bufferManager.copyFromTensor(hostExpertTokensCountOrCumsum.data(), op_result.output(2));
    bufferManager.copyFromTensor(hostExpandedScale.data(), op_result.output(3));
    std::cout << "=== MoeInitRoutingV3 Test Results ===" << std::endl;
    std::cout << "Shape: numTokens=" << numTokens << ", numExperts=" << numExperts
              << ", k=" << k << ", hiddenSize=" << hiddenSize << std::endl;

    int err_cnt = 0;
    for(uint32_t i = 0; i < hostExpandedX.size(); ++i){
        if(hostExpandedX[i] != hostExpandedXGolden[i]) {
            if(err_cnt<10) {
            std::cout << "err: " << i << ", " << hostExpandedX[i] << ", " << hostExpandedXGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "norm: " << 0 << ", " << (fp8_e4m3fn_t)hostExpandedX[0] << ", " << (fp8_e4m3fn_t)hostExpandedXGolden[0] << std::endl;
        std::cout << "norm: " << 1 << ", " << (fp8_e4m3fn_t)hostExpandedX[1] << ", " << (fp8_e4m3fn_t)hostExpandedXGolden[1] << std::endl;
        std::cout << "hostExpandedX Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpandedX error count is " << err_cnt << std::endl;
    }

    err_cnt = 0;
    for(uint32_t i = 0; i < hostExpandedRowIdx.size(); ++i){
        if(hostExpandedRowIdx[i] != hostExpandedRowIdxGolden[i]) {
            if(err_cnt<64) {
            std::cout << "err: " << i << ", " << (float)hostExpandedRowIdx[i] << ", " << (float)hostExpandedRowIdxGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "hostExpandedRowIdx Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpandedRowIdx error count is " << err_cnt << std::endl;
    }

    err_cnt = 0;
    for(uint32_t i = 0; i < hostExpertTokensCountOrCumsum.size(); ++i){
        if(hostExpertTokensCountOrCumsum[i] != hostExpertTokensCountOrCumsumGolden[i]) {
            if(err_cnt<256) {
            std::cout << "err: " << i << ", " << (float)hostExpertTokensCountOrCumsum[i] << ", " << (float)hostExpertTokensCountOrCumsumGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "hostExpertTokensCountOrCumsum Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpertTokensCountOrCumsum error count is " << err_cnt << std::endl;
    }

    err_cnt = 0;
    for(uint32_t i = 0; i < hostExpandedScale.size(); ++i){
        if(hostExpandedScale[i] != hostExpandedScaleGolden[i]) {
            if(err_cnt<10) {
            std::cout << "err: " << i << ", " << (float)hostExpandedScale[i] << ", " << (float)hostExpandedScaleGolden[i] << std::endl;
            }
            err_cnt++;
        }
    }

    if(!err_cnt){
        std::cout << "norm: " << 0 << ", " << (fp8_e8m0_t)hostExpandedScale[0] << ", " << (fp8_e8m0_t)hostExpandedScaleGolden[0] << std::endl;
        std::cout << "norm: " << 1 << ", " << (fp8_e8m0_t)hostExpandedScale[1] << ", " << (fp8_e8m0_t)hostExpandedScaleGolden[1] << std::endl;

        std::cout << "hostExpandedScale Successed" << std::endl;
    }
    else{
        std::cout << "Total hostExpandedScale error count is " << err_cnt << std::endl;
    }

    MK_ASSERT(ACL_ERROR_NONE == aclrtFree(workspacePtr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    return err_cnt ? 1 : 0;
}
