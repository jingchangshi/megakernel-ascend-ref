#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <fstream>

#include "megakernel.h"
#include "../tiling/norm_and_rope_tiling_data.h"
#include "../tiling/norm_and_rope_tiling.h"

using std::cout;
using std::endl;

#include "prof_utils.h"


#include "fp16_t.h"
using fp16_t = op::fp16_t;

static constexpr float ABS_TOL = 1e-3f;

#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <fstream>

using std::to_string;
using std::string;

using bf16 = uint16_t;   // 占位 bfloat16

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

bool write_fp16_vector(const std::string& filename,
                       const std::vector<fp16_t>& host6)
{
    FILE* fp = std::fopen(filename.c_str(), "wb");
    if (!fp) return false;

    // 一次性写入整个向量
    std::size_t n = host6.size();
    std::size_t written = std::fwrite(host6.data(), sizeof(fp16_t), n, fp);
    std::fclose(fp);

    return written == n;
}

int main(int argc, char* argv[])
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of data file>\n", argv[0]);
        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);
    const char *fn = "rms_norm_and_rope_and_reshape_and_cache_normal";
    const char *devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    uint64_t input_token_num = 64;
    uint64_t head_num = 1;
    uint64_t head_dim_x = 512;
    uint64_t head_dim_rope = 64;
    uint64_t head_dim_RAC = 576;
    uint64_t rope_hidden_size = head_num * head_dim_rope;
    uint64_t block_num = 193;
    uint64_t block_size = 512;
    std::vector<fp16_t> host0(input_token_num * head_num * head_dim_x); // x
    std::vector<fp16_t> host1(head_dim_x);                              // gamma
    std::vector<fp16_t> host2(input_token_num * rope_hidden_size);      // keyRope
    std::vector<fp16_t> host3(input_token_num * head_dim_rope);         // cos
    std::vector<fp16_t> host4(input_token_num * head_dim_rope);         // sin
    std::vector<int32_t> host5(input_token_num);                        // slotMapping, 数据必须为不重复的值
    std::vector<fp16_t> host6(block_num * block_size * head_num * head_dim_RAC); // keycacheout
    fill_random<fp16_t>(host6, 0.0f, 0.0f);

    // read golden data
    std::string data_path = argv[2];
    string matrix_x = data_path + "/x.bin";
    string matrix_gamma = data_path + "/gamma.bin";
    string matrix_keyrope = data_path + "/key_rope.bin";
    string matrix_cos = data_path + "/cos.bin";
    string matrix_sin = data_path + "/sin.bin";
    string matrix_slot = data_path + "/slot_mapping_continuous.bin";
    readFile(matrix_x, host0.data(), input_token_num * head_num * head_dim_x * sizeof(uint16_t));
    readFile(matrix_gamma, host1.data(), head_dim_x * sizeof(uint16_t));
    readFile(matrix_keyrope, host2.data(), input_token_num * rope_hidden_size * sizeof(uint16_t));
    readFile(matrix_cos, host3.data(), input_token_num * head_dim_rope * sizeof(uint16_t));
    readFile(matrix_sin, host4.data(), input_token_num * head_dim_rope * sizeof(uint16_t));
    readFile(matrix_slot, host5.data(), input_token_num * sizeof(int32_t));

    void *data[7];
    CHECK_ACL(aclrtMalloc(&data[0],  input_token_num * head_num * head_dim_x * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[1],  head_dim_x * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[2],  input_token_num * rope_hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[3],  input_token_num * head_dim_rope * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[4],  input_token_num * head_dim_rope * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[5],  input_token_num * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&data[6],  block_num * block_size * head_num * head_dim_RAC * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST)); // output
    
    CHECK_ACL(aclrtMemcpy(data[0], input_token_num * head_num * head_dim_x * sizeof(uint16_t), host0.data(),
                          input_token_num * head_num * head_dim_x * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[1], head_dim_x * sizeof(uint16_t), host1.data(),
                          head_dim_x * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[2], input_token_num * rope_hidden_size * sizeof(uint16_t), host2.data(),
                          input_token_num * rope_hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[3], input_token_num * head_dim_rope * sizeof(uint16_t), host3.data(),
                          input_token_num * head_dim_rope * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[4], input_token_num * head_dim_rope * sizeof(uint16_t), host4.data(),
                          input_token_num * head_dim_rope * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[5], input_token_num * sizeof(int32_t), host5.data(),
                          input_token_num * sizeof(int32_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(data[6], block_num * block_size * head_num * head_dim_RAC * sizeof(uint16_t), host6.data(),
                          block_num * block_size * head_num * head_dim_RAC * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    
    uint32_t tileNum = 16;
    RmsNormAndRopeAndReshapeAndCacheTilingData tilingData;
    std::vector<int64_t> xShape {(int64_t)input_token_num, (int64_t)head_num, (int64_t)head_dim_x};
    std::vector<int64_t> keyRopeShape {(int64_t)input_token_num, (int64_t)rope_hidden_size};
    std::vector<int64_t> cosShape {(int64_t)input_token_num, (int64_t)head_dim_rope};
    std::vector<int64_t> slotMappingShape {(int64_t)input_token_num};
    RmsNormAndRopeAndReshapeAndCacheTiling(data[0], data[1], data[2], data[3], data[4], data[5], data[6], xShape,
                                            keyRopeShape, cosShape, slotMappingShape, tileNum, tilingData);

    printf("start %ld \n", (long)getpid());
    void *buf = NULL;
    long size = 0;
    FILE *fp = fopen(target_obj.c_str(), "r");
    fseek(fp, 0, SEEK_END);
    buf = malloc(size = ftell(fp));
    fseek(fp, 0, SEEK_SET);
    fread(buf, size, 1, fp);
    fclose(fp);

    rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC,.version=0,
                            .data = buf, .length = (uint64_t)size,  };
    void *binHdl = NULL;
    CHECK_ACL(rtDevBinaryRegister(&binary, &binHdl));

    std::vector<void *> args(std::begin(data), std::end(data));
    CHECK_ACL(rtFunctionRegister(binHdl, fn ,fn, fn , 0));
    CHECK_ACL(rtKernelLaunch(fn, tileNum, args.data(), args.size() * sizeof(args[0]), NULL, stm));
    CHECK_ACL(aclrtSynchronizeStream(stm));
    printf("sync done\n");

    
    // 1) save output result
    // CHECK_ACL(aclrtMemcpy(host6.data(), block_num * block_size * head_num * head_dim_RAC * sizeof(uint16_t), data[6],
    //                       block_num * block_size * head_num * head_dim_RAC *sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    // if (write_fp16_vector(data_path + "/out_16core_ok.bin", host6)) {
    //     std::cout << "write ok\n";
    // } else {
    //     std::cout << "write failed\n";
    // }
    
    // 2) print output result
    // const int64_t total = block_num * block_size * head_num * head_dim_RAC;
    // printf("shape=(%ld,%ld,%ld,%ld)  total=%ld\n", block_num, block_size, head_num, head_dim_RAC, total);
    // printf("npu value: \n");
    // for (int64_t i = 0; i < 576 * 64; ++i) {
    //     if (i % 576 == 0) {
    //         printf("\n");
    //     }
    //     printf("%f, ", float(host6[i]));
    // }
    
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
    printf("if(1) done\n");
    return 0;
    
}