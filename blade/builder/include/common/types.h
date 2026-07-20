#ifndef COMMON_TYPES_H
#define COMMON_TYPES_H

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
    
    // ===== FP8 相关（避免与 CANN 宏 DT_FLOAT8_E4M3FN 冲突） =====
    FP8 = 5,
    FP8_E4M3FN = 6,     // DT_FLOAT8_E4M3FN
    FP8_E5M2 = 7,       // DT_FLOAT8_E5M2
    FP8_E4M3 = 8,       // DT_FLOAT8_E4M3
    
    // ===== INT8 相关 =====
    I8 = 9,
    U8 = 10,
    
    UNKNOWN = 255,
};

enum class MemoryPool : uint8_t {
    Persistent = 0,
    Recyclable = 1,
    External = 2,
    ShmemRecyclable = 3,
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
    case DType::FP8:
    case DType::FP8_E4M3FN:
    case DType::FP8_E5M2:
    case DType::FP8_E4M3:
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
    case DType::FP8:
        return "fp8";
    case DType::FP8_E4M3FN:
        return "fp8_e4m3fn";
    case DType::FP8_E5M2:
        return "fp8_e5m2";
    case DType::FP8_E4M3:
        return "fp8_e4m3";
    case DType::I8:
        return "i8";
    case DType::U8:
        return "u8";
    default:
        return "unknown";
    }
}

inline bool is_fp8(DType dt) {
    return dt == DType::FP8 ||
           dt == DType::FP8_E4M3FN ||
           dt == DType::FP8_E5M2 ||
           dt == DType::FP8_E4M3;
}

inline bool is_int8(DType dt) {
    return dt == DType::I8 || dt == DType::U8;
}

using Shape = std::vector<int64_t>;
using Stride = std::vector<int64_t>;

} // namespace mk

#endif // COMMON_TYPES_H