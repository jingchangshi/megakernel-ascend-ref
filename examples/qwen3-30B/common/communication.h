//
// Created by x00464572 on 2025/11/20.
//

#ifndef MEGAKERNEL_COMMUNICATION_H
#define MEGAKERNEL_COMMUNICATION_H
#include "host/shmem_host_def.h"
#include "host/shmem_host_heap.h"
#include "host/shmem_host_init.h"
#include "host/shmem_host_rma.h"
#include "host/shmem_host_sync.h"
#include "host/shmem_host_team.h"
#include "smem.h"
#include "smem_shm.h"
#include "common.h"
namespace Mega {
    inline Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size = 1024UL * 1024UL * 1024UL,
                     std::string ipport = "tcp://127.0.0.1:8766")
    {
        auto ret = smem_set_conf_store_tls(false, nullptr, 0);
        std::cout << "init shmem tls result:" << ret << std::endl;
        shmem_init_attr_t* attributes;
        shmem_set_attr(rank_id, n_ranks, local_mem_size, ipport.c_str(), &attributes);
        shmem_init_attr(attributes);
        std::cout << "init shmem success rand id " << rank_id << std::endl;
        return MEGA_OK;
    }

    inline Result ShmemUninit()
    {
        shmem_finalize();
        return MEGA_OK;
    }
}
#endif //MEGAKERNEL_COMMUNICATION_H
