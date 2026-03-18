#include <vector>
#include <acl/acl.h>
#include <system_error>
#include "bfloat16.h"
#undef FP16_MAX
#undef FP16_MIN
#include "prof_utils.h"
#include "../../../include/acl_check.h"
#include "../../../include/kernel_dispatcher.h"
#include "../../../include/host_datatype.h"
#include "../../../include/binary_register.h"
#include "../../../include/utils.h"

using bfloat16 = op::bfloat16;

void AllocateSpacepreload_async_matmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    std::vector<bfloat16> hostA(m * k), hostB(k * n), hostC(m * n);
    fill_random<bfloat16>(hostA, -5.0f, 5.0f);
    fill_random<bfloat16>(hostB, -5.0f, 5.0f);
    fill_random<bfloat16>(hostC, 0.0f, 0.0f);

    void *A, *B, *C;
    CHECK_ACL(aclrtMalloc(&A, m * k * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(A, m * k * sizeof(uint16_t), hostA.data(),
                          m * k * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&B,  k * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(B, k * n * sizeof(uint16_t), hostB.data(),
                          k * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&C,  m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(C, m * n * sizeof(uint16_t), hostC.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    hostDatas.emplace_back(std::move(hostA));
    hostDatas.emplace_back(std::move(hostB));
    hostDatas.emplace_back(std::move(hostC));

    devicePtrs.push_back(A);
    devicePtrs.push_back(B);
    devicePtrs.push_back(C);
}

void Launchpreload_async_matmulbfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes,
    uint32_t testCycleTimes
)
{
    uint8_t *A = reinterpret_cast<uint8_t *>(devicePtrs[0]);
    uint8_t *B = reinterpret_cast<uint8_t *>(devicePtrs[1]);
    uint8_t *C = reinterpret_cast<uint8_t *>(devicePtrs[2]);

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];
    uint64_t l1m = tileShapes[0], l1n = tileShapes[1], l1k = tileShapes[2];
    uint64_t uintflag = tileShapes[3], shufflek = tileShapes[4];
    uint64_t preloadstages = tileShapes[5];
    uint64_t l1stages = tileShapes[6], l0astages = tileShapes[7], l0bstages = tileShapes[8], l0cstages = tileShapes[9];

    char *buffer = nullptr;

    std::string s = "standard_preload_async_matmul_" +
                    std::string("l1m") + std::to_string(l1m) + "_" +
                    std::string("l1n") + std::to_string(l1n) + "_" +
                    std::string("l1k") + std::to_string(l1k) + "_" +
                    std::string("unitflag") + (uintflag == 1 ? "true" : "false") + "_" +
                    std::string("shufflek") + (shufflek == 1 ? "true" : "false") + "_" +
                    std::string("preloadstages") + std::to_string(preloadstages) + "_" +
                    std::string("l1stages") + std::to_string(l1stages) + "_" +
                    std::string("l0astages") + std::to_string(l0astages) + "_" +
                    std::string("l0bstages") + std::to_string(l0bstages) + "_" +
                    std::string("l0cstages") + std::to_string(l0cstages);
    const char *matmul_name = strdup(s.c_str());
    std::cout << "[lxj] :" << "matmul name: " << matmul_name << std::endl;
    std::string exeDir = GetExecutableDir();
    std::string matmul_bin_file = exeDir + "/standard_op_obj/preload_async_matmul/matmul.o";
    void *stubFunc;
    rtError_t res = rtGetFunctionByName(matmul_name, &stubFunc);
    if(res != RT_ERROR_NONE) {
        std::string ret = RegisterBinaryKernel(matmul_name, matmul_bin_file.c_str(), &buffer, 0); // 0表示cube算子
        if (ret != "true") {
            printf("RegisterBinaryKernel Failed!\n");
            return;
        }
        CHECK_ACL(rtGetFunctionByName(matmul_name, &stubFunc));
    }

    struct MatmulArgs {
        uint8_t *A;
        uint8_t *B;
        uint8_t *C;
        uint32_t m;
        uint32_t n;
        uint32_t k;
    } matmul_args;

    matmul_args.A = A;
    matmul_args.B = B;
    matmul_args.C = C;
    matmul_args.m = m;
    matmul_args.n = n;
    matmul_args.k = k;

    for (uint32_t i = 0; i < testCycleTimes; ++i) {
        CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));
        CHECK_ACL(rtKernelLaunch(stubFunc, 24, &matmul_args, sizeof(matmul_args), NULL, stm));
        CHECK_ACL(aclrtSynchronizeStream(stm));
    }

}

void CheckResultpreload_async_matmulbfloat16(
    HostDatasType &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    auto &hostA         = std::get<std::vector<bfloat16>>(hostDatas[0]);
    auto &hostB         = std::get<std::vector<bfloat16>>(hostDatas[1]);
    auto &hostC         = std::get<std::vector<bfloat16>>(hostDatas[2]);

    void *C = devicePtrs[2];
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    check_gemm_sampled<bfloat16>(hostA, hostB, hostC, m, n, k); // TODO(lxj): 记得在prof_utils.h里修改为col major
}

bool CheckTileShapepreload_async_matmulbfloat16(
    const std::vector<uint64_t>& shape,
    const std::vector<uint64_t>& tileShape
)
{
    uint64_t m = shape[0], n = shape[1], k = shape[2];
    uint64_t l1m = tileShape[0], l1n = tileShape[1], l1k = tileShape[2], uintflag = tileShape[3], shufflek = tileShape[4];
    uint64_t preloadstages = tileShape[5], l1stages = tileShape[6], l0astages = tileShape[7], l0bstages = tileShape[8], l0cstages = tileShape[9];

    static const std::unordered_map<int, int> L1K_TO_L0K = {
        {2048, 512},
        {1024, 256},
        {768,  128},
        {512,  128},
        {256,  64},
        {128,  32},
        {64,   16},
    };

    uint64_t l0m = l1m, l0n = l1n, l0k = L1K_TO_L0K.at(l1k);

    if (preloadstages > l1stages ||
        l1stages*(l1m*l1k+l1k*l1n)*sizeof(uint16_t) > 512 * 1024 ||
        l0astages*l0m*l0k*sizeof(uint16_t) > 64*1024 ||
        l0bstages*l0k*l0n*sizeof(uint16_t) > 64*1024 ||
        l0cstages*l0m*l0n*sizeof(float) > 128*1024 ||
        l1m > m || l1n > n || l1k > k
    ) 
        return false;

    return true;
}

REGISTER_STANDARD_KERNEL_FUNCS(preload_async_matmul, bfloat16);