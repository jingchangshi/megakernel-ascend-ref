#include <vector>
#include <unistd.h>
#include <limits.h>
#include <acl/acl.h>
#include "fp16_t.h"
#include "build_tile_graph.h"
#include "prof_utils.h"
#include "../../../include/acl_check.h"
#include "../../../include/kernel_dispatcher.h"
#include "../../../include/utils.h"

#include "tiling/swiglu_forward_tiling.h"
#include "tiling/swiglu_forward_backward_common_tiling.h"

using fp16_t = op::fp16_t;
using namespace TileOps;

void AllocateSpaceMegaswiglufloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    uint64_t m = shapes[0], n = shapes[1];

    // prepare input data
    void *data[2];

    std::vector<fp16_t> hostA(m * n), hostC(m * n / 2);
    // fill matrix with random values
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    CHECK_ACL(aclrtMalloc(&data[0],  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[0], m * n * sizeof(uint16_t), hostA.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&data[1],  m * n * sizeof(uint16_t) / 2, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(data[1], m * n * sizeof(uint16_t) / 2, hostC.data(),
                          m * n * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    hostDatas.push_back(hostA);
    hostDatas.push_back(hostC);

    devicePtrs.push_back(data[0]);
    devicePtrs.push_back(data[1]);
}


void LaunchMegaswiglufloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes
)
{
    void *A = devicePtrs[0], *C = devicePtrs[1];

    uint64_t m = shapes[0], n = shapes[1];
    uint64_t tileCount = tileShapes[0];

    CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t) / 2, 0, m * n * sizeof(uint16_t) / 2));

    //--- 初始化megakernel上下文 ---//
    const char *fn = "swiglu_forward";
    std::string exeDir = GetExecutableDir();
    std::string target_obj = exeDir + "/../examples/swiglu_forward/swiglu_forward.o";

    SwiGluForwardTilingData tilingData;
    std::vector<int64_t> inShape {(int64_t)m, (int64_t)n};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, A, C, dataType, tilingData, tileCount, -1);

    auto inputNode = std::make_shared<InputNode>(tilingData.inData,
                     std::vector<int>{int(tilingData.rowLen), int(tilingData.colLen)});
    
    auto swigluNode = std::make_shared<OpNode>(std::vector<void*>{tilingData.outData},
                      std::vector<void*>{tilingData.outData},
                      std::vector<std::vector<int>>{{int(m), int(n/2)}},
                      int(m / tilingData.rowLenPerTile) * int(n / 2 / tilingData.colLenPerTile),
                      fn, target_obj.c_str(),
                      &tilingData, sizeof(tilingData), 1);

    OpGraphTileConverter converter;

    converter.addInputNode(inputNode);

    converter.addOp(swigluNode);

    converter.process();

    std::vector<OpHandle> op = converter.generateOpHandles();
    auto ctx = converter.buildDepCbCtx();
    void* cbData = ctx.serialize();

    std::string libcb_path = exeDir + "/../examples/swiglu_forward/libswiglu_cb.so";
    CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 20, 3, stm, libcb_path, cbData, ctx.getSerializedSize(), 0));
    CHECK_ACL(aclrtSynchronizeStream(stm));
}


void CheckResultMegaswiglufloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    std::vector<fp16_t> &hostA = hostDatas[0], &hostC = hostDatas[1];
    void *C = devicePtrs[1];
    uint64_t m = shapes[0], n = shapes[1];

    // copy result to host
    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t) / 2, C,
                          m * n * sizeof(uint16_t) / 2, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    
    float beta = 1.0f;     // Swish激活参数β，默认为1.0
    float rtol = 1.0f/256.0f;
    int max_report = 10;
    const int col = n / 2;
    int reported = 0;
    long long checked = 0;
    auto as_float = [](auto v) { return static_cast<float>(v); };
    // 并行处理所有元素（实际实现中应使用并行化优化）
    for (int i = 0; i < m; i ++) {
        for (int j = 0; j < col; ++j) {
            // 分割输入为A和B两部分
            const fp16_t a = hostA[i * n + j];
            const fp16_t b = hostA[i * n + col + j];

            // 计算Swish(A) = A * σ(βA)
            const fp16_t swish_a = as_float(a) * (1.0f / (1.0f + expf(-beta * as_float(a))));

            // 计算输出元素：Swish(A) * B
            float ref = as_float(swish_a) * as_float(b);
            uint32_t idxC = i * col + j;
            float got = as_float( hostC[idxC] );
            float err = std::abs(got - ref);
            float tol = rtol * std::abs(ref);
            if (err > tol) {
                if (reported < max_report) {
                    std::cout << "[" << "swiglu " << "] Mismatch at ("
                              << i << "," << j << ") idx=" << idxC
                              << "  got=" << got
                              << "  ref=" << ref
                              << "  |diff|=" << err
                              << "  tol=" << tol << "\n";
                }
                ++reported;
            }
            ++checked;
        }
    }
}

REGISTER_MEGA_KERNEL_FUNCS(swiglu, float16);