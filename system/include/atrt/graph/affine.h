#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace mk {

enum class AffineExprKind : uint8_t { Dim,
    Symbol,
    Constant,
    Add,
    Mul,
    FloorDiv,
    Mod };

struct AffineExpr {
    AffineExprKind kind{AffineExprKind::Constant};
    int64_t value{0};       // Constant
    int32_t dim_or_sym{-1}; // Dim/Symbol
    std::shared_ptr<AffineExpr> a;
    std::shared_ptr<AffineExpr> b;
};

struct AffineMap {
    int32_t num_dims{0};
    int32_t num_symbols{0};
    std::vector<AffineExpr> results; // size = tensor rank
};

namespace affine {

inline AffineExpr dim(int32_t i) {
    AffineExpr e;
    e.kind = AffineExprKind::Dim;
    e.dim_or_sym = i;
    return e;
}

inline AffineExpr sym(int32_t i) {
    AffineExpr e;
    e.kind = AffineExprKind::Symbol;
    e.dim_or_sym = i;
    return e;
}

inline AffineExpr cst(int64_t v) {
    AffineExpr e;
    e.kind = AffineExprKind::Constant;
    e.value = v;
    return e;
}

inline AffineExpr add(const AffineExpr &x, const AffineExpr &y) {
    AffineExpr e;
    e.kind = AffineExprKind::Add;
    e.a = std::make_shared<AffineExpr>(x);
    e.b = std::make_shared<AffineExpr>(y);
    return e;
}

inline AffineExpr mul(const AffineExpr &x, const AffineExpr &y) {
    AffineExpr e;
    e.kind = AffineExprKind::Mul;
    e.a = std::make_shared<AffineExpr>(x);
    e.b = std::make_shared<AffineExpr>(y);
    return e;
}

inline AffineExpr floordiv(const AffineExpr &x, const AffineExpr &y) {
    AffineExpr e;
    e.kind = AffineExprKind::FloorDiv;
    e.a = std::make_shared<AffineExpr>(x);
    e.b = std::make_shared<AffineExpr>(y);
    return e;
}

inline AffineExpr mod(const AffineExpr &x, const AffineExpr &y) {
    AffineExpr e;
    e.kind = AffineExprKind::Mod;
    e.a = std::make_shared<AffineExpr>(x);
    e.b = std::make_shared<AffineExpr>(y);
    return e;
}

} // namespace affine

} // namespace mk
