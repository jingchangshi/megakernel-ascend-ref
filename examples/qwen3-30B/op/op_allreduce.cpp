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

        // sync Buffer + data Buffer
        //uint32_t aiv_num = BLOCK_NUM;
        GenerateOutput();


        // alltoall
        auto *argsPtr = (AllGatherTilingData *)malloc(sizeof(AllGatherTilingData));
        argsPtr->inData = (uint64_t *)OpInput_[0];
        argsPtr->outData = (uint64_t *)OpOutput_[0];
        argsPtr->shmemPtr = (uint64_t *)OpInput_[0];
        argsPtr->len = trans_size_ * sizeof(DataType);
        argsPtr->rank = rank_id;
        argsPtr->rankSize = n_ranks;
        auto reduceScatterNode = std::make_shared<OpNode>(layerId, std::vector<void*>{(void*)argsPtr->outData},
                                                   std::vector<void*>{(void*)argsPtr->inData},
                                                   std::vector<std::vector<int>>{std::vector<int>{2, int(argsPtr->len)}},
                                                   2,
                                                   "allreduce_kernel", "allreduce.o", argsPtr, sizeof(struct AllGatherTilingData),
                                                   1);

        Converter.addOp(reduceScatterNode);
        return MEGA_OK;
    }
    template<typename DataType>
    Result OpAllReduce<DataType>::Check()
    {
        return 0;
    }

    template<typename DataType>
    Result OpAllReduce<DataType>::GenerateOutput()
    {
        auto iter = LayerWorkSpace_->find(name_);
        if (iter == LayerWorkSpace_->end()) {
            std::cout << "OpAllReduce GenerateOutput" << std::endl;
            void *output_ptr;
            size_t output_size = trans_size_ * n_ranks * sizeof(DataType);
            CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
            OpOutput_.push_back(output_ptr);
            LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
        } else {
            std::cout << "OpAllReduce GetOutput" << std::endl;
            OpWorkSpace_ = iter->second.workSpace_;
            OpOutput_ = iter->second.outputAddr_;
        }
        return MEGA_OK;
    }
    template class OpAllReduce<bfloat16>;  // 实例化整个类
}