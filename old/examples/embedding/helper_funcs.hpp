#pragma once

#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <fstream>

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

struct ProjArgs{
    void* hidden_states_;
    void* up_and_gate_weight_;
    void* up_and_gate_out_;
    uint64_t M_, N_, K_;
    uint64_t projTM_, projTN_;

    ProjArgs(void* hidden_states, void* up_and_gate_weight, void* up_and_gate_out, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN):hidden_states_(hidden_states), up_and_gate_weight_(up_and_gate_weight), up_and_gate_out_(up_and_gate_out), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
};

template <typename T>
void fill_random(std::vector<T> &data, float low = 0.0f, float high = 1.0f){
    for (auto& v : data) {
        float r = low + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (high - low);
        v = static_cast<T>(r);
    }
}

template<class ElementResult, class ElementCompare>
bool CompareData(const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect,
                                  uint32_t M, uint32_t N, uint32_t K, const std::vector<ElementResult> &X)
{
    bool success = true;
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;
    float rtol = K < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = static_cast<float>(expect[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            success = false;
            std::cout << "  Mismatch at (" << i / N
                      << "," << i % N << ") idx=" << i
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "  X=" << static_cast<float>(X[i])
                      << "  rtol=" << rtol << "\n";
        }
    }
    return success;
}

template<class ElementResult, class ElementCompare>
bool CompareData(const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect, uint32_t K)
{
    bool success = true;
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;
    int printed_num = 0;
    float rtol = K < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    for (uint64_t i = 0; i < 10; ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = static_cast<float>(expect[i]);
        float diff = std::fabs(actualValue - expectValue);
        float ddd = static_cast<float>(actualValue);
        // if (ddd == 0) {
        //     continue;
        // }
        std::cout << "  Show at idx=" << i
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "  tol=" << rtol * std::max(1.0f, std::fabs(expectValue)) << "\n";
    }
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = static_cast<float>(expect[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            success = false;
            printed_num += 1;
            // std::cout << "  Mismatch at idx=" << i
            //           << "  total dif num= "<< printed_num
            //           << "  got=" << static_cast<float>(actualValue)
            //           << "  ref=" << static_cast<float>(expectValue)
            //           << "  |diff|=" << static_cast<float>(diff)
            //           << "  tol=" << rtol * std::max(1.0f, std::fabs(expectValue)) << "\n";
        }
    }
    return success;
}

template <typename T>
void allocateTensor(std::vector<T> &host_tensor, void* &dev_tensor, size_t size){
    host_tensor.resize(size);
    // fill_random(host_tensor, low, high);
    CHECK_ACL(aclrtMalloc(&dev_tensor, size * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(dev_tensor, size * sizeof(T), host_tensor.data(), size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
}

template <typename T>
void copyTensorH2D(std::vector<T> &host_tensor, void* &dev_tensor){
    CHECK_ACL(aclrtMemcpy(dev_tensor, host_tensor.size() * sizeof(T), 
        host_tensor.data(), host_tensor.size() * sizeof(T), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
}

template <typename T>
void copyTensorD2H(std::vector<T> &host_tensor, void* &dev_tensor, size_t size){
    CHECK_ACL(aclrtMemcpy(host_tensor.data(), size * sizeof(T), 
        dev_tensor, size * sizeof(T), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
}

bool readFile(const string &filePath, void *buffer, size_t bufferSize){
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