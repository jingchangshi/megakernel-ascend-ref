//
// Created by x00464572 on 2025/11/22.
//
#include <iostream>
#include "communication.h"
namespace Mega {
//    void *shmemPtr_g = nullptr;
    constexpr size_t MB_SIZE = 1024 * 1024;

    Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size, std::string ipport)
{
    auto ret = smem_set_conf_store_tls(false, nullptr, 0);
    std::cout << "init shmem tls result:" << ret << std::endl;
    shmem_init_attr_t* attributes;
    shmem_set_attr(rank_id, n_ranks, local_mem_size, ipport.c_str(), &attributes);
    shmem_init_attr(attributes);

//    shmemPtr_g = shmem_malloc(200 * MB_SIZE);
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
//    return (char *)shmemPtr_g + (i *200 * MB_SIZE);
//}

void *AllocShmem()
{
    return (char *)shmem_malloc(100 * MB_SIZE);
}
}