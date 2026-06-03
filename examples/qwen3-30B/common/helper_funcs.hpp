#ifndef MEGAKERNEL_OP_ATTENTION_HELPER_FUNCS_H
#define MEGAKERNEL_OP_ATTENTION_HELPER_FUNCS_H
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <fstream>
#include <acl/acl.h>
#include "util/logger.h"
#include "fp16_t.h"
using fp16_t = op::fp16_t;

template <typename T>
inline void allocateTensor(std::vector<T> &host_tensor, void *&dev_tensor, size_t size)
{
    host_tensor.resize(size);
    // fill_random(host_tensor, low, high);
    MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&dev_tensor, size * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST));
    // MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dev_tensor, size * sizeof(T), host_tensor.data(), size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
}

template <typename T>
inline void copyTensorH2D(std::vector<T> &host_tensor, void *&dev_tensor)
{
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(dev_tensor, host_tensor.size() * sizeof(T), host_tensor.data(),
                          host_tensor.size() * sizeof(T), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
}

template <typename T>
inline void copyTensorD2H(std::vector<T> &host_tensor, void *&dev_tensor, size_t size)
{
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(host_tensor.data(), size * sizeof(T), dev_tensor, size * sizeof(T),
                          aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
}
inline bool readFile(const std::string &filePath, void *buffer, size_t bufferSize){
    if(buffer == nullptr){
        fprintf(stderr, "Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }
    std::ifstream fd(filePath, std::ios::binary);
    if(!fd){
        fprintf(stderr, "Open file %s failed.\n", filePath.c_str());
        return false;
    }

    fd.seekg(0, std::ios::end);
    size_t size = fd.tellg();
    if(size == 0){
        fprintf(stderr, "File size of %s is 0.\n", filePath.c_str());
        return false;
    }
    if(size > bufferSize){
        fprintf(stderr, "File size of %s is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    fd.seekg(0, std::ios::beg);
    fd.read(static_cast<char*>(buffer), size);
    return true;
}
#endif  //MEGAKERNEL_OP_ATTENTION_HELPER_FUNCS_H