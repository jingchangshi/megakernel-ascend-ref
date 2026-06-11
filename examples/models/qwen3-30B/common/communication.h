//
// Created by x00464572 on 2025/11/20.
//

#ifndef MEGAKERNEL_COMMUNICATION_H
#define MEGAKERNEL_COMMUNICATION_H
#include "host/shmem_host_def.h"
#include "host/mem/shmem_host_heap.h"
#include "host/init/shmem_host_init.h"
#include "host/data_plane/shmem_host_rma.h"
#include "host/data_plane/shmem_host_p2p_sync.h"
#include "host/team/shmem_host_team.h"
// #include "smem.h"
// #include "smem_shm.h"
#include "common.h"
namespace Mega {
    constexpr size_t BLOCK_MB_SIZE = 100 * 1024 * 1024;
    extern uint64_t g_local_mem_block;
    extern void *shmemPtr_g;
    Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size = 1024UL * 1024UL * 1024UL,
                 std::string ipport = "tcp://127.0.0.1:8789");
    Result ShmemUninit();

    void *AllocShmem();
}
#endif //MEGAKERNEL_COMMUNICATION_H
