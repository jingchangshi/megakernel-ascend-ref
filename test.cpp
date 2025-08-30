#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include "megakernel.h"

using std::cout;
using std::endl;

#include "fp16_t.h"

using fp16_t = op::fp16_t;

//#define GM 4096
//#define GN 4096
//#define GK 4096
#ifndef MatrixM
#define MatrixM 1024
#endif

#ifndef MatrixN
#define MatrixN 1024
#endif

#ifndef MatrixK
#define MatrixK 1024
#endif

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main()
{
    int ret = 0;
    std::string target_obj = "./kernels/tile_up_proj.o";
    const char *fn = "adapter";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
//    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 常规流程测试
    if(0){
        printf("start %ld \n", (long)getpid());
        void *buf = NULL;
        long size = 0;
        FILE *fp = fopen(target_obj.c_str(), "r");
        fseek(fp, 0, SEEK_END);
        buf = malloc(size = ftell(fp));
        fseek(fp, 0, SEEK_SET);
        fread(buf, size, 1, fp);
        fclose(fp);

        rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF,.version=0,
                .data = buf, .length = (uint64_t)size,  };
        void *binHdl = NULL;
        CHECK_ACL(rtDevBinaryRegister(&binary, &binHdl));

        const size_t ms =  8 * 2048 * sizeof(uint16_t);
        void *arr[3];
        CHECK_ACL(aclrtMalloc(arr,  ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[0], ms, 1, ms));
        CHECK_ACL(aclrtMalloc(arr+1,  ms, ACL_MEM_MALLOC_HUGE_FIRST) && aclrtMemset(arr[1], ms, 2, ms));
        CHECK_ACL(aclrtMalloc(arr+2,  ms, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<void *> args(std::begin(arr), std::end(arr));
        CHECK_ACL(rtFunctionRegister(binHdl, fn ,fn, fn , 0));
        CHECK_ACL(rtKernelLaunch(fn, 10,args.data(), args.size() * sizeof(args[0]), NULL, stm));
        CHECK_ACL(aclrtSynchronizeStream(stm));

        /*char* result = (char *)malloc(ms);
        CHECK_ACL(aclrtMemcpy(result, ms, arr[2], ms, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
        printf("result %d\n", (int)result[0]);*/
        CHECK_ACL(aclrtDestroyStream(stm));
        CHECK_ACL(aclrtResetDevice(deviceId));
        CHECK_ACL(aclFinalize());
        printf("if(1) done\n");
        return 0;
    }


    void *up_proj_args[3];
    uint64_t M = MatrixM, N = MatrixN, K = MatrixK;
    uint64_t TI = 256, TJ = 512;

    float low = -5.0f, high = 5.0f;

    std::vector<fp16_t> hostA(M * K), hostB(K * N), hostC(M * N);
    for(int i = 0; i < M; i++){
        for(int j = 0; j < K; j++){
            float randomValue = low + (static_cast<float>(rand()) / static_cast<float>(RAND_MAX)) * (high - low);
            hostA[i * K + j] = static_cast<fp16_t>(randomValue);
        }
    }
    for(int i = 0; i < K; i++){
        for(int j = 0; j < M; j++){
            float randomValue = low + (static_cast<float>(rand()) / static_cast<float>(RAND_MAX)) * (high - low);
            hostB[i * M + j] = static_cast<fp16_t>(randomValue);
        }
    }

    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            hostC[i * M + j] = static_cast<fp16_t>(0.0f);
        }
    }

//    golden::FillRandomData<fp16_t>(hostA, -5.0f, 5.0f);
//    golden::FillRandomData<fp16_t>(hostB, -5.0f, 5.0f);

    CHECK_ACL(aclrtMalloc(&up_proj_args[0], M * K * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(up_proj_args[0], M * K * sizeof(uint16_t), hostA.data(), M * K * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&up_proj_args[1],  K * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(up_proj_args[1], K * N * sizeof(uint16_t), hostB.data(), K * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&up_proj_args[2],  M * N * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(up_proj_args[2], M * N * sizeof(uint16_t), hostC.data(), M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<void *> args(std::begin(up_proj_args), std::end(up_proj_args));

    args.push_back((void *)M);
    args.push_back((void *)N);
    args.push_back((void *)K);
    args.push_back((void *)TI);
    args.push_back((void *)TJ);

    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = args.data(),
                    .args_size = sizeof(args),
                    .type = 0,
            }
    };

    int warm_up = 0, test_num = 1;

    for(int i = 0; i < warm_up; i++) {
        CHECK_ACL(
                aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3, stm, "/home/l00944123/clion_mega_proj/libcb.so",
                                NULL));
//    std::cout<<"mega done"<<std::endl;
        CHECK_ACL(aclrtSynchronizeStream(stm));
        std::cout << "mega sync done" << std::endl;
    }

    aclrtEvent evStart = nullptr, evStop = nullptr;
    CHECK_ACL(aclrtCreateEvent(&evStart));
    CHECK_ACL(aclrtCreateEvent(&evStop));

    std::vector<double> time_list;
    for(int i = 0; i < test_num; i++){
        CHECK_ACL(aclrtRecordEvent(evStart, stm));
        CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 3,
                                  stm, "/home/l00944123/clion_mega_proj/libcb.so", nullptr));
        CHECK_ACL(aclrtRecordEvent(evStop, stm));
        CHECK_ACL(aclrtSynchronizeEvent(evStop));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, evStart, evStop));
        time_list.push_back(static_cast<double>(ms));
    }
    CHECK_ACL(aclrtDestroyEvent(evStart));
    CHECK_ACL(aclrtDestroyEvent(evStop));

    auto n = time_list.size();
    double sum = std::accumulate(time_list.begin(), time_list.end(), 0.0);
    double avg = sum / (n ? n : 1);
    double minv = *std::min_element(time_list.begin(), time_list.end());
    double maxv = *std::max_element(time_list.begin(), time_list.end());

    // p50/p90/p99
    std::vector<double> sorted = time_list;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double p) {
        if (sorted.empty()) return 0.0;
        double idx = p * (sorted.size() - 1);
        size_t lo = static_cast<size_t>(idx);
        size_t hi = std::min(lo + 1, sorted.size() - 1);
        double w = idx - lo;
        return sorted[lo] * (1.0 - w) + sorted[hi] * w; // 线性插值
    };

    double p50 = pct(0.50);
    double p90 = pct(0.90);
    double p99 = pct(0.99);

    // 打印结果
    std::cout << "M= " << M << " N= " << N << " K= " << K << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[Mega] iters=" << n
              << "  min= " << minv << " ms"
              << "  p50= " << p50 << " ms"
              << "  avg= " << avg << " ms"
              << "  p90= " << p90 << " ms"
              << "  p99= " << p99 << " ms"
              << "  max= " << maxv << " ms"
              << std::endl;

    std::vector<float> hostGolden(M * N);
    CHECK_ACL(aclrtMemcpy(hostC.data(), M * N * sizeof(uint16_t), up_proj_args[2], M * N * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    for(int i = 0; i < std::min((uint64_t)10, M); i++){
        for(int j = 0; j < std::min((uint64_t)10, N); j++){
            for(int k = 0; k < K; k++){
                hostGolden[i * N + j] += static_cast<float>(hostA[i * K + k]) * static_cast<float>(hostB[k * N + j]);
            }
        }
    }

    float rtol = 1.0f / 256;
    size_t err_cnt = 0;
    for(int i = 0; i < std::min((uint64_t)10, M); i++) {
        for (int j = 0; j < std::min((uint64_t)10, N); j++) {
            float diff = std::fabs(static_cast<float>(hostC[i * N + j]) - hostGolden[i * N + j]);
            if (diff > rtol * std::fabs(hostGolden[i * N + j])) {
                err_cnt++;
                cout << "Error: " << static_cast<float>(hostC[i * N + j]) << " " << hostGolden[i * N + j] << endl;
            }
        }
    }

    cout << "Total error count is " << err_cnt << endl;

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}