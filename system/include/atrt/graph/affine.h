#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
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
    int32_t dimOrSym{-1}; // Dim/Symbol
    std::shared_ptr<AffineExpr> a;
    std::shared_ptr<AffineExpr> b;
};

struct AffineMap {
    int32_t numDims{0};
    int32_t numSymbols{0};
    std::vector<AffineExpr> results; // size = tensor rank
};

namespace affine {

inline AffineExpr dim(int32_t i) {
    AffineExpr e;
    e.kind = AffineExprKind::Dim;
    e.dimOrSym = i;
    return e;
}

inline AffineExpr sym(int32_t i) {
    AffineExpr e;
    e.kind = AffineExprKind::Symbol;
    e.dimOrSym = i;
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

class NamedAffineSpace {
public:
    NamedAffineSpace(std::initializer_list<const char *> dims,
        std::initializer_list<const char *> symbols = {}) {
        registerNames(dims, dimIndices_, "dimension");
        registerNames(symbols, symbolIndices_, "symbol");
        for (const auto &[name, _] : symbolIndices_) {
            (void)_;
            if (dimIndices_.find(name) != dimIndices_.end()) {
                throw std::runtime_error("duplicate affine name across dimensions and symbols: " + name);
            }
        }
    }

    AffineExpr dim(const std::string &name) const {
        auto it = dimIndices_.find(name);
        if (it == dimIndices_.end()) {
            throw std::runtime_error("unknown affine dimension name: " + name);
        }
        return affine::dim(it->second);
    }

    AffineExpr sym(const std::string &name) const {
        auto it = symbolIndices_.find(name);
        if (it == symbolIndices_.end()) {
            throw std::runtime_error("unknown affine symbol name: " + name);
        }
        return affine::sym(it->second);
    }

    AffineMap map(std::initializer_list<const char *> results) const {
        std::vector<AffineExpr> exprs;
        exprs.reserve(results.size());
        for (const char *name : results) {
            exprs.push_back(resolveName(name ? std::string(name) : std::string{}));
        }
        return map(exprs);
    }

    AffineMap map(std::initializer_list<AffineExpr> results) const {
        return map(std::vector<AffineExpr>(results));
    }

    AffineMap map(std::vector<AffineExpr> results) const {
        AffineMap map;
        map.numDims = static_cast<int32_t>(dimIndices_.size());
        map.numSymbols = static_cast<int32_t>(symbolIndices_.size());
        map.results = std::move(results);
        return map;
    }

private:
    static void registerNames(std::initializer_list<const char *> names,
        std::unordered_map<std::string, int32_t> &dst, const char *kind) {
        int32_t index = 0;
        for (const char *raw_name : names) {
            const std::string name = raw_name ? std::string(raw_name) : std::string{};
            if (name.empty()) {
                throw std::runtime_error(std::string("empty affine ") + kind + " name");
            }
            if (!dst.emplace(name, index).second) {
                throw std::runtime_error(std::string("duplicate affine ") + kind + " name: " + name);
            }
            ++index;
        }
    }

    AffineExpr resolveName(const std::string &name) const {
        if (auto it = dimIndices_.find(name); it != dimIndices_.end()) {
            return affine::dim(it->second);
        }
        if (auto it = symbolIndices_.find(name); it != symbolIndices_.end()) {
            return affine::sym(it->second);
        }
        throw std::runtime_error("unknown affine name: " + name);
    }

    std::unordered_map<std::string, int32_t> dimIndices_;
    std::unordered_map<std::string, int32_t> symbolIndices_;
};

inline NamedAffineSpace space(std::initializer_list<const char *> dims,
    std::initializer_list<const char *> symbols = {}) {
    return NamedAffineSpace(dims, symbols);
}

inline AffineMap identityMap(size_t rank) {
    AffineMap map;
    map.numDims = static_cast<int32_t>(rank);
    map.numSymbols = 0;
    map.results.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
        map.results.push_back(dim(static_cast<int32_t>(i)));
    }
    return map;
}

} // namespace affine

} // namespace mk
