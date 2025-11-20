#pragma once

#include <string>
#include "fp16_t.h"
using fp16_t = op::fp16_t;

class KernelDispatcher {
private:
    using AllocateSpaceFuncPtr = void (*)(std::vector<std::vector<fp16_t>> &, std::vector<void *> &, 
                                        const std::vector<uint64_t> &);
    using LaunchFuncPtr = void (*)(void *, std::vector<void *> &, 
                                        const std::vector<uint64_t> &, const std::vector<uint64_t> &);
    using CheckResultFuncPtr = void (*)(std::vector<std::vector<fp16_t>> &, 
                                        std::vector<void *> &, const std::vector<uint64_t> &);                                    

    struct KernelKey {
        std::string a;
        std::string b;
        bool operator==(const KernelKey& other) const noexcept {
            return a == other.a && b == other.b;
        }
    };

    struct KernelKeyHash {
        size_t operator()(const KernelKey& k) const noexcept {
            size_t h1 = std::hash<std::string>{}(k.a);
            size_t h2 = std::hash<std::string>{}(k.b);
            // 常见的 hash_combine 实现
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
        }
    };

    struct KernelFuncs {
        AllocateSpaceFuncPtr allocate{nullptr};
        LaunchFuncPtr launch{nullptr};
        CheckResultFuncPtr check{nullptr};
    };

    using KernelMap = std::unordered_map<KernelKey, KernelFuncs, KernelKeyHash>;

    static KernelMap& GetKernelMap()
    {
        static KernelMap kernelMap;
        return kernelMap;
    }

public:
    static AllocateSpaceFuncPtr GetAllocateSpaceFunc(const std::string& a, const std::string& b)
    {
        auto &kernelMap = GetKernelMap();
        if (auto it = kernelMap.find(KernelKey{a, b}); it != kernelMap.end()) {
            return it->second.allocate;
        }
        return nullptr;
    }

    static LaunchFuncPtr GetLaunchFunc(const std::string& a, const std::string& b)
    {
        auto &kernelMap = GetKernelMap();
        if (auto it = kernelMap.find(KernelKey{a, b}); it != kernelMap.end()) {
            return it->second.launch;
        }
        return nullptr;
    }

    static CheckResultFuncPtr GetCheckResultFunc(const std::string& a, const std::string& b)
    {
        auto &kernelMap = GetKernelMap();
        if (auto it = kernelMap.find(KernelKey{a, b}); it != kernelMap.end()) {
            return it->second.check;
        }
        return nullptr;
    }

    static void RegisterKernelFuncs(const std::string& a, const std::string& b, 
                                    AllocateSpaceFuncPtr allocate,
                                    LaunchFuncPtr launch,
                                    CheckResultFuncPtr check)
    {
        GetKernelMap()[KernelKey{a, b}] = {allocate, launch, check};  // 允许覆盖
    }
};

#define REGISTER_STANDARD_KERNEL_FUNCS(kernelName, dataType)                                                 \
    namespace {                                                                                     \
        struct AutoRegister##kernelName##dataType {                                                 \
            AutoRegister##kernelName##dataType() {                                                  \
                KernelDispatcher::RegisterKernelFuncs(                                              \
                    #kernelName, #dataType,                                                         \
                    &AllocateSpace##kernelName##dataType,                                           \
                    &Launch##kernelName##dataType,                                                  \
                    &CheckResult##kernelName##dataType);                                            \
            }                                                                                       \
        } s_autoRegister##kernelName##dataType;                                                     \
    }

#define REGISTER_MEGA_KERNEL_FUNCS(kernelName, dataType)                          \
    namespace {                                                                   \
        struct AutoRegisterMega##kernelName##dataType {                           \
            AutoRegisterMega##kernelName##dataType() {                            \
                KernelDispatcher::RegisterKernelFuncs(                            \
                    "mega" #kernelName,                                           \
                    #dataType,                                                    \
                    &AllocateSpaceMega##kernelName##dataType,                         \
                    &LaunchMega##kernelName##dataType,                                \
                    &CheckResultMega##kernelName##dataType);                          \
            }                                                                     \
        } s_autoRegisterMega##kernelName##dataType;                               \
    }
