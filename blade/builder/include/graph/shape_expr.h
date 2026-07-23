#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace mk {

// ShapeDimExpr is a tiny symbolic expression language for referring to a
// schema-level tensor shape dimension (e.g. "input's axis 1 divided by 2").
// It is evaluated at planning time once the real tensor descriptors are
// available — both for output shape inference and for shape-derived
// axismap offsets in reads() declarations.
struct ShapeDimExpr {
    enum class Kind : uint8_t {
        Constant,
        TensorDim,
        Attribute,
        Add,
        Sub,
        Mul,
        Div,
    };

    Kind kind{Kind::Constant};
    int64_t constant{0};
    std::string tensorName;
    size_t axis{0};
    std::shared_ptr<ShapeDimExpr> lhs;
    std::shared_ptr<ShapeDimExpr> rhs;

    static ShapeDimExpr constantValue(int64_t value) {
        ShapeDimExpr expr;
        expr.kind = Kind::Constant;
        expr.constant = value;
        return expr;
    }

    static ShapeDimExpr tensorDim(std::string name, size_t axisIndex) {
        ShapeDimExpr expr;
        expr.kind = Kind::TensorDim;
        expr.tensorName = std::move(name);
        expr.axis = axisIndex;
        return expr;
    }
};

inline ShapeDimExpr cst(int64_t value) {
    return ShapeDimExpr::constantValue(value);
}

inline ShapeDimExpr dim(std::string_view tensorName, size_t axis) {
    return ShapeDimExpr::tensorDim(std::string(tensorName), axis);
}

inline ShapeDimExpr attr(std::string_view name) {
    ShapeDimExpr expr;
    expr.kind = ShapeDimExpr::Kind::Attribute;
    expr.tensorName = std::string(name);
    return expr;
}

inline ShapeDimExpr makeBinaryExpr(ShapeDimExpr::Kind kind, ShapeDimExpr lhs, ShapeDimExpr rhs) {
    ShapeDimExpr expr;
    expr.kind = kind;
    expr.lhs = std::make_shared<ShapeDimExpr>(std::move(lhs));
    expr.rhs = std::make_shared<ShapeDimExpr>(std::move(rhs));
    return expr;
}

inline ShapeDimExpr operator+(ShapeDimExpr lhs, ShapeDimExpr rhs) {
    return makeBinaryExpr(ShapeDimExpr::Kind::Add, std::move(lhs), std::move(rhs));
}

inline ShapeDimExpr operator-(ShapeDimExpr lhs, ShapeDimExpr rhs) {
    return makeBinaryExpr(ShapeDimExpr::Kind::Sub, std::move(lhs), std::move(rhs));
}

inline ShapeDimExpr operator*(ShapeDimExpr lhs, ShapeDimExpr rhs) {
    return makeBinaryExpr(ShapeDimExpr::Kind::Mul, std::move(lhs), std::move(rhs));
}

inline ShapeDimExpr operator/(ShapeDimExpr lhs, ShapeDimExpr rhs) {
    return makeBinaryExpr(ShapeDimExpr::Kind::Div, std::move(lhs), std::move(rhs));
}

inline ShapeDimExpr operator+(ShapeDimExpr lhs, int64_t rhs) {
    return std::move(lhs) + cst(rhs);
}

inline ShapeDimExpr operator-(ShapeDimExpr lhs, int64_t rhs) {
    return std::move(lhs) - cst(rhs);
}

inline ShapeDimExpr operator*(ShapeDimExpr lhs, int64_t rhs) {
    return std::move(lhs) * cst(rhs);
}

inline ShapeDimExpr operator/(ShapeDimExpr lhs, int64_t rhs) {
    return std::move(lhs) / cst(rhs);
}

} // namespace mk
