#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mk {

enum class DType : uint8_t {
    F16,
    F32,
    I32,
    UNKNOWN,
};

enum class MemoryPool : uint8_t {
    Persistent = 0,
    Recyclable = 1,
    External = 2,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
    case DType::F16:
        return 2;
    case DType::F32:
        return 4;
    case DType::I32:
        return 4;
    default:
        return 0;
    }
}

inline std::string dtype_name(DType dt) {
    switch (dt) {
    case DType::F16:
        return "f16";
    case DType::F32:
        return "f32";
    case DType::I32:
        return "i32";
    default:
        return "unknown";
    }
}

using Shape = std::vector<int64_t>;
using Stride = std::vector<int64_t>;

} // namespace mk
