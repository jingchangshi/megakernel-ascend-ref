#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atrt/common/types.h"

namespace mk {

enum class LayoutTag : uint8_t {
    RowMajor,
    ColMajor,
    Unknown,
};

enum class TensorStorageKind : uint8_t {
    Managed,
    External,
};

struct TensorDesc {
    Shape shape;
    Stride stride;
    DType dtype{DType::UNKNOWN};
    LayoutTag layout{LayoutTag::Unknown};
    MemoryPool poolHint{MemoryPool::Persistent};
    TensorStorageKind storageKind{TensorStorageKind::Managed};

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape)
            n *= d;
        return n;
    }

    size_t bytes() const {
        return static_cast<size_t>(numel()) * dtype_size(dtype);
    }

    static Stride defaultStride(const Shape &s, LayoutTag layout = LayoutTag::RowMajor) {
        Stride st(s.size(), 0);
        if (s.empty())
            return st;
        if (layout == LayoutTag::RowMajor || layout == LayoutTag::Unknown) {
            st.back() = 1;
            for (int i = static_cast<int>(s.size()) - 2; i >= 0; --i) {
                st[i] = st[i + 1] * s[i + 1];
            }
        } else {
            st.front() = 1;
            for (size_t i = 1; i < s.size(); ++i) {
                st[i] = st[i - 1] * s[i - 1];
            }
        }
        return st;
    }

    static TensorDesc make(Shape s, DType dt, LayoutTag lt = LayoutTag::RowMajor,
        MemoryPool pool = MemoryPool::Persistent,
        TensorStorageKind storage = TensorStorageKind::Managed) {
        TensorDesc t;
        t.shape = std::move(s);
        t.dtype = dt;
        t.layout = lt;
        t.stride = defaultStride(t.shape, t.layout);
        t.poolHint = pool;
        t.storageKind = storage;
        return t;
    }

    static TensorDesc rowMajor(Shape s, DType dt, MemoryPool pool = MemoryPool::Persistent,
        TensorStorageKind storage = TensorStorageKind::Managed) {
        return make(std::move(s), dt, LayoutTag::RowMajor, pool, storage);
    }

    static TensorDesc colMajor(Shape s, DType dt, MemoryPool pool = MemoryPool::Persistent,
        TensorStorageKind storage = TensorStorageKind::Managed) {
        return make(std::move(s), dt, LayoutTag::ColMajor, pool, storage);
    }

    static TensorDesc externalRowMajor(Shape s, DType dt,
        MemoryPool pool = MemoryPool::Persistent) {
        return make(std::move(s), dt, LayoutTag::RowMajor, pool, TensorStorageKind::External);
    }

    static TensorDesc externalColMajor(Shape s, DType dt,
        MemoryPool pool = MemoryPool::Persistent) {
        return make(std::move(s), dt, LayoutTag::ColMajor, pool, TensorStorageKind::External);
    }
};

struct Tensor {
    int id{-1};
    std::string name;
    TensorDesc desc;
};

} // namespace mk
