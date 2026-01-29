#pragma once

#include <string>
#include <unordered_map>
#include "host_datatype.h"


class KernelDispatcher {
private:
    using AllocateSpaceFuncPtr = void (*)(HostDatasType &, std::vector<void *> &, 
                                        const std::vector<uint64_t> &);
    using LaunchFuncPtr = void (*)(void *, std::vector<void *> &, 
                                        const std::vector<uint64_t> &, const std::vector<uint64_t> &, uint32_t);
    using CheckResultFuncPtr = void (*)(HostDatasType &, 
                                        std::vector<void *> &, const std::vector<uint64_t> &);                                    
    using CheckTileShapeFuncPtr = bool (*)(const std::vector<uint64_t> &, const std::vector<uint64_t> &);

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
        CheckResultFuncPtr checkResult{nullptr};
        CheckTileShapeFuncPtr checkTileShape{nullptr};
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
            return it->second.checkResult;
        }
        return nullptr;
    }
    static CheckTileShapeFuncPtr GetCheckTileShapeFunc(const std::string& a, const std::string& b)
    {
        auto &kernelMap = GetKernelMap();
        if (auto it = kernelMap.find(KernelKey{a, b}); it != kernelMap.end()) {
            return it->second.checkTileShape;
        }
        return nullptr;
    }

    static void RegisterKernelFuncs(const std::string& a, const std::string& b, 
                                    AllocateSpaceFuncPtr allocate,
                                    LaunchFuncPtr launch,
                                    CheckResultFuncPtr checkResult,
                                    CheckTileShapeFuncPtr checkTileShape)
    {
        GetKernelMap()[KernelKey{a, b}] = {allocate, launch, checkResult, checkTileShape};  // 允许覆盖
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
                    &CheckResult##kernelName##dataType,                                         \
                    &CheckTileShape##kernelName##dataType);                                     \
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
                    &CheckResultMega##kernelName##dataType,                          \
                    &CheckTileShapeMega##kernelName##dataType);                          \
            }                                                                     \
        } s_autoRegisterMega##kernelName##dataType;                               \
    }
