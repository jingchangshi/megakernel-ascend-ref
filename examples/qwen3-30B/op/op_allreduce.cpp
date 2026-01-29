//
// Created by x00464572 on 2025/11/20.
//
#include "op_allreduce.h"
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
#include "host/shmem_host_def.h"
#include "host/shmem_host_heap.h"
#include "host/shmem_host_init.h"
#include "host/shmem_host_rma.h"
#include "host/shmem_host_sync.h"
#include "host/shmem_host_team.h"
#include "smem.h"
#include "smem_shm.h"
#include "allreduce_tiling.h"
namespace Mega {
template<typename DataType>
Result OpAllReduce<DataType>::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{
    GenerateOutput();
    // alltoall
    std::string op_path = "allreduce";
    if (tilingData_== nullptr) {
        auto *argsPtr = (AllGatherTilingData *) malloc(sizeof(AllGatherTilingData));
        argsPtr->inData = (uint64_t *) OpInput_[0];
        argsPtr->outData = (uint64_t *) OpOutput_[0];
        argsPtr->shmemPtr = (uint64_t *) OpInput_[0];
        argsPtr->len = trans_size_;
        argsPtr->rank = rank_id;
        argsPtr->rankSize = n_ranks;
        tilingData_ = argsPtr;
    }
    AllGatherTilingData *argsPtr = (AllGatherTilingData *)tilingData_;
    auto reduceScatterNode = std::make_shared<OpNode>(layerId, OpOutput_, OpInput_,
                                                std::vector<std::vector<int>>{std::vector<int>{OpArgs.batch_size * OpArgs.seq_len, OpArgs.hidden_size}},
                                                argsPtr->rankSize,
                                                "allreduce_kernel", OpArgs.OpPath[op_path].c_str(), argsPtr, sizeof(struct AllGatherTilingData),
                                                1);

    Converter.addOp(reduceScatterNode);
    return MEGA_OK;
}

template<typename DataType>
Result OpAllReduce<DataType>::GenerateOutput()
{
    // 分配内存的函数
    auto allocateMemory = [&]() {
        void *output_ptr;
        size_t output_size = trans_size_ * n_ranks * sizeof(DataType) * 2;
        CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(output_ptr);
    };

    // 检查 LayerWorkSpace_ 是否为空
    if (LayerWorkSpace_ == nullptr) {
        allocateMemory();
        return MEGA_OK;
    }

    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        allocateMemory();
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }

    return MEGA_OK;
}

template<typename DataType>
Result OpAllReduce<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP_INPUT(input, GetName(), 0, trans_size_ * sizeof(DataType));
        DUMP(output, GetName(), 0, trans_size_ * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}

template class OpAllReduce<bfloat16>;  // 实例化整个类
}