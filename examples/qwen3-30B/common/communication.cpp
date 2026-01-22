//
// Created by x00464572 on 2025/11/22.
//
#include <iostream>
#include "communication.h"
namespace Mega {
void *shmemPtr_g = nullptr;
constexpr size_t
BLOCK_MB_SIZE = 100 * 1024 * 1024;
uint64_t g_local_mem_block = 0;

Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size, std::string ipport)
{
    auto ret = smem_set_conf_store_tls(false, nullptr, 0);
    std::cout << "init shmem tls result:" << ret << std::endl;
    shmem_init_attr_t *attributes;
    g_local_mem_block = local_mem_size  / (BLOCK_MB_SIZE);
    shmem_set_attr(rank_id, n_ranks, g_local_mem_block * (BLOCK_MB_SIZE), ipport.c_str(), &attributes);
    shmem_init_attr(attributes);

    shmemPtr_g = shmem_malloc(g_local_mem_block * (BLOCK_MB_SIZE));
    std::cout << "init shmem success rand id " << rank_id << std::endl;
    return MEGA_OK;
}

Result ShmemUninit()
{
    shmem_finalize();
    return MEGA_OK;
}

//void *GetShmem(uint32_t i)
//{
//    return (char *)shmemPtr_g + (i * 100 * MB_SIZE);
//}

void *AllocShmem()
{
    static uint32_t index = 0;
    return (char *) shmemPtr_g + ((index++) % g_local_mem_block) * BLOCK_MB_SIZE;
}
}