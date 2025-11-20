#include <vector>
#include <acl/acl.h>
#include <system_error>
#include "fp16_t.h"
#undef FP16_MAX
#undef FP16_MIN
#include "prof_utils.h"
#include "../../../include/acl_check.h"
#include "../../../include/kernel_dispatcher.h"
#include "kernel/matmul_forward.h"

using fp16_t = op::fp16_t;

void AllocateSpacematmulfloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    std::vector<fp16_t> hostA(m * k), hostB(k * n), hostC(m * n);
    fill_random<fp16_t>(hostA, -5.0f, 5.0f);
    fill_random<fp16_t>(hostB, -5.0f, 5.0f);
    fill_random<fp16_t>(hostC, 0.0f, 0.0f);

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

    hostDatas.push_back(hostA);
    hostDatas.push_back(hostB);
    hostDatas.push_back(hostC);

    devicePtrs.push_back(A);
    devicePtrs.push_back(B);
    devicePtrs.push_back(C);
}

void Launchmatmulfloat16(
    aclrtStream stm,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes,
    const std::vector<uint64_t> &tileShapes
)
{
    uint8_t *A = reinterpret_cast<uint8_t *>(devicePtrs[0]);
    uint8_t *B = reinterpret_cast<uint8_t *>(devicePtrs[1]);
    uint8_t *C = reinterpret_cast<uint8_t *>(devicePtrs[2]);

    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];
    uint64_t tm = tileShapes[0], tn = tileShapes[1];

    CHECK_ACL(aclrtMemset(C, m * n * sizeof(uint16_t), 0, m * n * sizeof(uint16_t)));

    standard_matmul<<<20, nullptr, stm>>>(A, B, C, m, n, k, tm, tn);

    CHECK_ACL(aclrtSynchronizeStream(stm));

}


void CheckResultmatmulfloat16(
    std::vector<std::vector<fp16_t>> &hostDatas,
    std::vector<void *> &devicePtrs,
    const std::vector<uint64_t> &shapes
)
{
    std::vector<fp16_t> &hostA = hostDatas[0], &hostB = hostDatas[1], &hostC = hostDatas[2];
    void *C = devicePtrs[2];
    uint64_t m = shapes[0], n = shapes[1], k = shapes[2];

    CHECK_ACL(aclrtMemcpy(hostC.data(), m * n * sizeof(uint16_t), C,
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    check_gemm_sampled<fp16_t>(hostA, hostB, hostC, m, n, k);
}

REGISTER_STANDARD_KERNEL_FUNCS(matmul, float16);