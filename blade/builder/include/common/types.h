#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mk {

enum class DType : uint8_t {
    FP16 = 0,
    BF16 = 1,
    F32 = 2,
    I32 = 3,
    I64 = 4,
    FP8_E4M3 = 5,
    FP8_E8M0 = 6,
    I8 = 7,
    U8 = 8,
    UNKNOWN,
};

enum class MemoryPool : uint8_t {
    Persistent = 0,
    Recyclable = 1,
    External = 2,
    ShmemRecyclable = 3,
    ShmemPersistent = 4,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
    case DType::FP16:
        return 2;
    case DType::BF16:
        return 2;
    case DType::F32:
        return 4;
    case DType::I32:
        return 4;
    case DType::I64:
        return 8;
    case DType::FP8_E4M3:
    case DType::FP8_E8M0:
    case DType::I8:
    case DType::U8:
        return 1;
    default:
        return 0;
    }
}

inline std::string dtype_name(DType dt) {
    switch (dt) {
    case DType::FP16:
        return "fp16";
    case DType::BF16:
        return "bf16";
    case DType::F32:
        return "f32";
    case DType::I32:
        return "i32";
    case DType::I64:
        return "i64";
    case DType::FP8_E4M3:
        return "fp8_e4m3";
    case DType::FP8_E8M0:
        return "fp8_e8m0";
    case DType::I8:
        return "i8";
    case DType::U8:
        return "u8";
    default:
        return "unknown";
    }
}

using Shape = std::vector<int64_t>;
using Stride = std::vector<int64_t>;

} // namespace mk
