#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atrt/common/types.h"

namespace mk {

enum class LayoutTag : uint8_t {
    RowMajor,
    ColMajor,
};

enum class TensorStorageKind : uint8_t {
    Managed,
    External,
};

struct TensorDesc {
    Shape shape;
    Stride stride;
    DType dtype{DType::UNKNOWN};
    LayoutTag layout{LayoutTag::RowMajor};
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
        if (layout == LayoutTag::RowMajor) {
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

    static TensorDesc make(Shape s, DType dt) {
        TensorDesc t;
        t.shape = std::move(s);
        t.dtype = dt;
        t.layout = LayoutTag::RowMajor;
        t.stride = defaultStride(t.shape, t.layout);
        return t;
    }

    TensorDesc &withDtype(DType dt) { dtype = dt; return *this; }
    TensorDesc &pool(MemoryPool p) { poolHint = p; return *this; }
    TensorDesc &storage(TensorStorageKind s) { storageKind = s; return *this; }
    TensorDesc &withLayout(LayoutTag lt) {
        layout = lt;
        stride = defaultStride(shape, layout);
        return *this;
    }
};

struct Tensor {
    int id{-1};
    std::string name;
    TensorDesc desc;
};

} // namespace mk
