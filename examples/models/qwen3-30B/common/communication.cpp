//
// Created by x00464572 on 2025/11/22.
//
#include <iostream>
#include <stdio.h>
#include <string.h>
#include "communication.h"
#include "logger.h"
namespace Mega {
void *shmemPtr_g = nullptr;
uint64_t g_local_mem_block = 0;

Result ShmemInit(uint32_t rank_id, uint32_t n_ranks, uint64_t local_mem_size, std::string ipport)
{
    printf("[ShmemInit] rank_id=%d n_ranks=%u local_mem_size=%lu ipport=%s", rank_id, n_ranks, local_mem_size, ipport.c_str());
    auto ret = shmem_set_conf_store_tls(false, nullptr, 0);
    std::cout << "init shmem tls result:" << ret << std::endl;
    shmem_init_attr_t attributes;
    g_local_mem_block = local_mem_size  / (BLOCK_MB_SIZE);

    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;

    int attr_version = (1 << 16) + sizeof(aclshmemx_init_attr_t);
    attributes.my_pe = rank_id;
    attributes.n_pes = n_ranks;
    int ip_len = std::min(strlen(ipport.c_str()), sizeof(attributes.ip_port) - 1);
    strncpy(attributes.ip_port, ipport.c_str(), ip_len);
    attributes.ip_port[ip_len] = '\0';
    attributes.local_mem_size = local_mem_size;
    attributes.option_attr = {attr_version, ACLSHMEM_DATA_OP_MTE, DEFAULT_TIMEOUT, 
                               DEFAULT_TIMEOUT, DEFAULT_TIMEOUT};
    int status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);
    if (status != ACLSHMEM_SUCCESS) {
        mk_err("aclshmemx_init_attr fail");
        return MEGA_ERROR;
    }
    shmemPtr_g = aclshmem_malloc(g_local_mem_block * (BLOCK_MB_SIZE));
    std::cout << "init shmem success rank_id: " << rank_id;
    std::cout << " shmemPtr_g: " << shmemPtr_g << std::endl;
    return MEGA_OK;
}

Result ShmemUninit()
{
    shmem_finalize();
    return MEGA_OK;
}

}