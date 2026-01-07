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
    Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size = 1024UL * 1024UL * 1024UL,
                 std::string ipport = "tcp://127.0.0.1:8789");
    Result ShmemUninit();

//    void *GetShmem(uint32_t i);
    void *AllocShmem();
}
#endif //MEGAKERNEL_COMMUNICATION_H
