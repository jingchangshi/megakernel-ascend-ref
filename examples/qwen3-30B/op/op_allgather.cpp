//
// Created by x00464572 on 2025/11/20.
//
#include "op_allgather.h"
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
#include <mutex>

#include "megakernel.h"
#include "data_pack.h"
#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "add_rms_norm_tiling.h"
#include "data_type.h"
#include "logger.h"
#include "../../allreduce_shmem/tiling/allreduce_tiling.h"

namespace Mega {
template <typename DataType>
Result OpAllGather<DataType>::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{
    uint32_t BLOCK_NUM = n_ranks;
    constexpr int64_t SYNC_FLAG_INTERVAL = 16;
    constexpr int64_t UB_DMA_MAX_SIZE = 190 * 1024;
    constexpr int64_t GVA_BUFF_MAX_SIZE = 100 * 1024 * 1024;

    // magic is used to sync.
    //int magic = 1;

    //        if (rank_id == 0) {
    //            std::cout << "Case: " << rank_id << " Started." << std::endl;
    //        }
    //        void *ptr = shmem_malloc(BLOCK_NUM * SYNC_FLAG_INTERVAL * sizeof(DataType) + GVA_BUFF_MAX_SIZE);
    //        if (rank_id == 0) {
    //            std::cout << "ShmemSize: " << BLOCK_NUM * SYNC_FLAG_INTERVAL * sizeof(DataType) + GVA_BUFF_MAX_SIZE << "." << std::endl;
    //        }
    //        std::cout << "ptr " << ptr << std::endl;
    //        void *input_ptr;
    //        CHECK_ACL(aclrtMalloc(&input_ptr, trans_size * sizeof(DataType), ACL_MEM_MALLOC_HUGE_FIRST));
    //        uint8_t *input_host;
    //        CHECK_ACL(aclrtMallocHost((void **)(&input_host), trans_size * sizeof(DataType)));
    //        CHECK_ACL(aclrtMemcpy(ptr, trans_size * sizeof(DataType), input_host, trans_size * sizeof(DataType), ACL_MEMCPY_HOST_TO_DEVICE));

//    void* output_ptr;
//    size_t output_size = trans_size_ * n_ranks * sizeof(DataType);
//    CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
//    std::cout << "output_ptr " << output_ptr << std::endl;

    // sync Buffer + data Buffer
    //uint32_t aiv_num = BLOCK_NUM;

    // alltoall
    std::string op_path = "allgather";
    GenerateOutput();
    auto* argsPtr = (AllGatherTilingData*)malloc(sizeof(AllGatherTilingData));
    argsPtr->inData = (uint64_t*)OpInput_[0];
    argsPtr->outData = (uint64_t*)OpOutput_[0];
    argsPtr->shmemPtr = (uint64_t*)OpInput_[0];
    argsPtr->len = trans_size_ * sizeof(DataType);
    argsPtr->rank = rank_id;
    argsPtr->rankSize = n_ranks;
    auto allGather = std::make_shared<OpNode>(
        layerId,
        std::vector<void*>{(void*)argsPtr->outData},
        std::vector<void*>{(void*)argsPtr->inData},
        std::vector<std::vector<int>>{std::vector<int>{OpArgs.batch_size * OpArgs.seq_len, int(OpArgs.vocab_size / OpArgs.ranks)}},
        //std::vector<std::vector<int>>{std::vector<int>{int(OpArgs.num_token), int(argsPtr->vocab_size / 2)}},
        (int)argsPtr->rankSize,
        "all_gather_kernel",
        OpArgs.OpPath[op_path].c_str(),
        argsPtr,
        sizeof(struct AllGatherTilingData),
        1);

    Converter.addOp(allGather);
    return MEGA_OK;
}
template <typename DataType>
Result OpAllGather<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        // DUMP_INPUT(input, GetName(), 0, trans_size_ * sizeof(DataType));
        DUMP(output, GetName(), 0, trans_size_ * n_ranks * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}

template <typename DataType>
Result OpAllGather<DataType>::GenerateOutput()
{
    void* output_ptr;
    size_t output_size = trans_size_ * n_ranks * sizeof(DataType);
    CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
    OpOutput_.push_back(output_ptr);
    return 0;
}
template class OpAllGather<bfloat16>;  // 实例化整个类
}  // namespace Mega