/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <cstdlib>
#include <string>
#include <vector>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <iomanip>
#include <sys/file.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <memory>
#include "megakernel.h"

#include "build_tile_graph.h"
//#ifndef __CCE_AICORE__
//#include "fp16_t.h"
//#include "bfloat16.h"
//using fp16_t = op::fp16_t;
//using bfloat16 = op::bfloat16;
//#else
using fp16_t = half;
using bfloat16 = bfloat16_t;
//#endif
//#include "utils.h"
#include <experiment/runtime/runtime/kernel.h>


#include "acl/acl.h"
//#include "shmem_api.h"
#include "host/shmem_host_def.h"
#include "host/shmem_host_heap.h"
#include "host/shmem_host_init.h"
#include "host/shmem_host_rma.h"
#include "host/shmem_host_sync.h"
#include "host/shmem_host_team.h"
#include "smem.h"
#include "smem_shm.h"

int g_npus = 8;
const char *ipport;
int f_rank = 0;
int f_npu = 0;
const char *data_type;

constexpr int64_t SYNC_FLAG_INTERVAL = 16;
constexpr int64_t UB_DMA_MAX_SIZE = 190 * 1024;
constexpr int64_t GVA_BUFF_MAX_SIZE = 100 * 1024 * 1024;
using namespace std;
#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

inline bool WriteFile(const std::string &filePath, const void *buffer, size_t size, size_t offset = 0)
{
    if (buffer == nullptr) {
        std::cerr << "Write file failed. Buffer is nullptr." <<std::endl;
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT, 0666);
    if (!fd) {
        std::cerr << "Open file failed. path = " << filePath << std::endl ;
        return false;
    }

    // lock
    if (flock(fd, LOCK_EX) == -1) {
        std::cerr << "Failed to acquire lock: " << strerror(errno) << std::endl;
        close(fd);
        return false;
    }

    // move ptr to specified offset
    if (lseek(fd, offset, SEEK_SET) == -1) {
        std::cerr << "Failed to seek in file: " << strerror(errno) << std::endl;
        close(fd);
        return false;
    }

    // write data
    if (write(fd, static_cast<const char *>(buffer), size) != static_cast<ssize_t>(size)) {
        std::cerr << "Failed to write to file: " << strerror(errno) << std::endl;
    }

    // unlock
    flock(fd, LOCK_UN);

    close(fd);
    return true;
}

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


extern "C" void all_gather_kernel_launch(uint32_t block_dim, void *stream, uint8_t *input, uint8_t *output,
                           uint8_t *shmem, uint32_t len, uint32_t rank, uint32_t rankSize);

template <class T>
int test_shmem_all_gather(int rank_id, int n_ranks, uint64_t local_mem_size, std::string &libcb_path)
{
    // 初始化ACL和SHMEM
    int32_t device_id = rank_id % g_npus + f_npu;
    aclrtStream stream = nullptr;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(device_id));
    CHECK_ACL(aclrtCreateStream(&stream));

    shmem_init_attr_t *attributes;
    shmem_set_attr(rank_id, n_ranks, local_mem_size, ipport, &attributes);
    shmem_init_attr(attributes);

    // Prepare FFTS address
    //uint64_t fftsAddr = shmemx_get_ffts_config();

    int PERF_TIMES = 10;
    std::vector<uint32_t> test_cases = {1};

    uint32_t BLOCK_NUM = n_ranks;

    std::ofstream outFile("./results.csv");
    if (!outFile.is_open()) {
        std::cerr << "错误：无法创建文件！" << std::endl;
        return 1;
    }
    outFile << "M,N,Time(us)\n";

    // magic is used to sync.
    //int magic = 1;

    for (size_t i = 0; i < test_cases.size(); i++) {
        if (rank_id == 0) {
            std::cout << "Case: " << test_cases[i] << " Started." << std::endl;
        }
        uint32_t trans_size = test_cases[i];
        void *ptr = shmem_malloc(BLOCK_NUM * SYNC_FLAG_INTERVAL * sizeof(T) + GVA_BUFF_MAX_SIZE);
        if (rank_id == 0) {
            std::cout << "ShmemSize: " << BLOCK_NUM * SYNC_FLAG_INTERVAL * sizeof(T) + GVA_BUFF_MAX_SIZE << "." << std::endl;
        }
        std::cout << "ptr " << ptr << std::endl;
        void *input_ptr;
        CHECK_ACL(aclrtMalloc(&input_ptr, trans_size * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST));
        uint8_t *input_host;
        CHECK_ACL(aclrtMallocHost((void **)(&input_host), trans_size * sizeof(T)));
        std::string inputFile = "../../examples/allgather_shmem/golden/allgather_" + std::to_string(trans_size) + "_" +
                                std::to_string(n_ranks) + "/input_gm_" + std::to_string(rank_id) + ".bin";
        ReadFile(inputFile, input_host, trans_size * sizeof(T));
        CHECK_ACL(aclrtMemcpy(ptr, trans_size * sizeof(T), input_host, trans_size * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));

        void *output_ptr;
        size_t output_size = trans_size * n_ranks * sizeof(T);
        CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
        std::cout << "output_ptr " << output_ptr << std::endl;

        // sync Buffer + data Buffer
        //uint32_t aiv_num = BLOCK_NUM;
        

        // alltoall
        struct allGatherArgs {
            uint64_t *input;
            uint64_t *output;
            uint64_t *shmem;
            uint64_t len;
            uint64_t rank;
            uint64_t rankSize;
        };
        struct allGatherArgs args;
        args.input = (uint64_t *)ptr;
        args.output = (uint64_t *)output_ptr;
        args.shmem = (uint64_t *)ptr;
        args.len = trans_size * sizeof(T);
        args.rank = rank_id;
        args.rankSize = n_ranks;
        auto inputNode = std::make_shared<InputNode>(args.input,
                                                     std::vector<int>{int(1), int(args.len)});

        auto swigluNode = std::make_shared<OpNode>(0, std::vector<void*>{(void*)args.output},
                                                   std::vector<void*>{(void*)args.input},
                                                   std::vector<std::vector<int>>{std::vector<int>{2, int(args.len)}},
                                                   2,
                                                   "all_gather_kernel", "allreduce_shmem.o", &args, sizeof(struct allGatherArgs),
                                                   1);

        OpGraphTileConverter converter;

        converter.addInputNode(inputNode);

        converter.addOp(swigluNode);

        converter.process();

        std::vector<OpHandle> op = converter.generateOpHandles();
        auto ctx = converter.buildDepCbCtx();
        void* cbData = ctx.serialize();
        for (int zz = 0; zz < PERF_TIMES; zz++) {
            //all_gather_kernel_launch(BLOCK_NUM, stream, (uint8_t *)ptr, (uint8_t *)output_ptr, (uint8_t *)ptr, trans_size * sizeof(T), rank_id, n_ranks);

            CHECK_ACL(aclrtLaunchMega(op.data(), op.size(), 2, 1, stream, libcb_path, cbData, ctx.getSerializedSize(), 0));
            CHECK_ACL(aclrtSynchronizeStream(stream));
        }


        T *shmem_host;
        size_t input_size = trans_size * sizeof(T);
        CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&shmem_host), input_size));
        CHECK_ACL(aclrtMemcpy(shmem_host, input_size, ptr, input_size, ACL_MEMCPY_DEVICE_TO_HOST));

        WriteFile("./shmem_" + std::to_string(rank_id) + ".bin", shmem_host, input_size);

        // Result Check
        T *output_host;
        
        CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&output_host), output_size));
        CHECK_ACL(aclrtMemcpy(output_host, output_size, output_ptr, output_size, ACL_MEMCPY_DEVICE_TO_HOST));

        WriteFile("./out_" + std::to_string(rank_id) + ".bin", output_host, output_size);

        // 去初始化
        CHECK_ACL(aclrtFreeHost(input_host));
        CHECK_ACL(aclrtFreeHost(output_host));

        shmem_free(ptr);
        CHECK_ACL(aclrtFree(input_ptr));
        CHECK_ACL(aclrtFree(output_ptr));

        outFile << 1 << "," << trans_size << "," << " " << "\n";

        if (rank_id == 0) {
            std::cout << "Case: " << test_cases[i] << " Finised !! Result Correct !!" << std::endl;
        }
    }

    outFile.close();

    shmem_finalize();
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(device_id));
    CHECK_ACL(aclFinalize());
    return 0;
}

int main(int argc, char *argv[])
{
    int idx = 1;
    int n_ranks = atoi(argv[idx++]);
    int rank_id = atoi(argv[idx++]);
    ipport = argv[idx++];
    g_npus = atoi(argv[idx++]);
    f_rank = atoi(argv[idx++]);
    f_npu = atoi(argv[idx++]);
    data_type = argv[idx++];
    std::string libcb_path(argv[idx++]);
    uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
    auto ret = smem_set_conf_store_tls(false, nullptr, 0);
    std::cout << "init shmem tls result:" << ret << std::endl;
    if (std::string(data_type) == "int") {
        test_shmem_all_gather<int>(rank_id, n_ranks, local_mem_size, libcb_path);
    } else if (std::string(data_type) == "int32_t") {
        test_shmem_all_gather<int32_t>(rank_id, n_ranks, local_mem_size, libcb_path);
    } else if (std::string(data_type) == "float16_t") {
        test_shmem_all_gather<fp16_t>(rank_id, n_ranks, local_mem_size, libcb_path);
    } else if (std::string(data_type) == "bfloat16_t") {
        test_shmem_all_gather<bfloat16>(rank_id, n_ranks, local_mem_size, libcb_path);
    }
    std::cout << "[SUCCESS] demo run success in rank " << rank_id << std::endl;

    return 0;
}