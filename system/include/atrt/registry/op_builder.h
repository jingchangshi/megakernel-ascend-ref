#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atrt/graph/affine.h"
#include "atrt/graph/op_public.h"
#include "atrt/graph/tensor.h"

namespace mk {

enum TileOpType : int {
    TileOpTypeCube = 0,
    TileOpTypeVector = 1,
    TileOpTypeMix = 2,
};

struct OpTilingContext {
    const std::string &type;
    const std::vector<TensorDesc> &inputs;
    const std::vector<TensorDesc> &outputs;
    const OpAttributes &attrs;
};

std::vector<int64_t> defaultTilingSizes(const OpTilingContext &ctx);

struct ShapeDimExpr {
    enum class Kind : uint8_t {
        Constant,
        TensorDim,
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

struct LoopVar {
    std::string name;
    bool reduction{false};
};

inline LoopVar P(std::string_view name) {
    return LoopVar{std::string(name), false};
}

inline LoopVar R(std::string_view name) {
    return LoopVar{std::string(name), true};
}

struct TileAxisExpr {
    enum class Kind : uint8_t {
        LoopSpan,
        Full,
        Point,
        OffsetSpan,
    };

    Kind kind{Kind::LoopSpan};
    std::string loopName;
    int64_t point{0};
    int64_t offset{0};

    TileAxisExpr() = default;
    TileAxisExpr(const char *loop) : kind(Kind::LoopSpan), loopName(loop) {}
    TileAxisExpr(std::string_view loop) : kind(Kind::LoopSpan), loopName(loop) {}
};

inline TileAxisExpr span(std::string_view loop) {
    return TileAxisExpr(loop);
}

inline TileAxisExpr full() {
    TileAxisExpr axis;
    axis.kind = TileAxisExpr::Kind::Full;
    return axis;
}

inline TileAxisExpr point(int64_t value) {
    TileAxisExpr axis;
    axis.kind = TileAxisExpr::Kind::Point;
    axis.point = value;
    return axis;
}

inline TileAxisExpr offsetSpan(std::string_view loop, int64_t offset) {
    TileAxisExpr axis(loop);
    axis.kind = TileAxisExpr::Kind::OffsetSpan;
    axis.offset = offset;
    return axis;
}

namespace detail {

struct SchemaBuilderState;
struct TensorHandleAccess;

struct ErasedTilingPayload {
    std::vector<int64_t> tileSizes;
    std::vector<uint8_t> tilingData;
    size_t tilingDataAlign{alignof(std::max_align_t)};
};

struct ErasedOpDefinition;

void registerOpErased(ErasedOpDefinition def);

} // namespace detail

class TensorHandle {
public:
    TensorHandle() = default;

    TensorHandle slice(int64_t index) const;
    TensorHandle slice(size_t axis, int64_t index) const;
    TensorHandle offset(size_t axis, ShapeDimExpr delta) const;
    TensorHandle take(size_t axis, ShapeDimExpr extent) const;
    TensorHandle affineView(std::string_view name,
        std::vector<ShapeDimExpr> shape,
        AffineMap sourceMap) const;

    TensorHandle &shapeLike(const TensorHandle &other);
    TensorHandle &like(const TensorHandle &other);
    TensorHandle &dtype(DType dtype);
    TensorHandle &layout(LayoutTag layout);
    TensorHandle &poolHint(MemoryPool pool);
    TensorHandle &storageKind(TensorStorageKind storage);
    TensorHandle &shape(std::initializer_list<ShapeDimExpr> dims);
    TensorHandle &shape(std::vector<ShapeDimExpr> dims);

    const std::string &name() const;
    bool valid() const { return static_cast<bool>(state_); }

private:
    enum class Kind : uint8_t {
        Input,
        Output,
        View,
    };

    TensorHandle(std::shared_ptr<detail::SchemaBuilderState> state, Kind kind, size_t index)
        : state_(std::move(state)), kind_(kind), index_(index) {}

    std::shared_ptr<detail::SchemaBuilderState> state_;
    Kind kind_{Kind::Input};
    size_t index_{0};

    friend class SchemaBuilder;
    friend class TileOpBuilder;
    friend struct detail::TensorHandleAccess;
    friend struct detail::ErasedOpDefinition;
};

using InputHandle = TensorHandle;
using OutputHandle = TensorHandle;
using ViewHandle = TensorHandle;

class TileOpBuilder {
public:
    TileOpBuilder &loops(std::initializer_list<LoopVar> loops);

    template <class... Vars>
    TileOpBuilder &loops(Vars... vars) {
        return loops({std::move(vars)...});
    }

    TileOpBuilder &read(
        const TensorHandle &handle,
        std::initializer_list<TileAxisExpr> axes);
    TileOpBuilder &write(
        const TensorHandle &handle,
        std::initializer_list<TileAxisExpr> axes);

private:
    explicit TileOpBuilder(std::shared_ptr<detail::SchemaBuilderState> state)
        : state_(std::move(state)) {}

    std::shared_ptr<detail::SchemaBuilderState> state_;

    friend class SchemaBuilder;
};

class SchemaBuilder {
public:
    explicit SchemaBuilder(std::string opType);

    SchemaBuilder &inputs(std::initializer_list<std::string_view> names);
    SchemaBuilder &outputs(std::initializer_list<std::string_view> names);
    SchemaBuilder &elementwiseLike();
    SchemaBuilder &coarse();

    template <class... Names>
    SchemaBuilder &inputs(Names... names) {
        return inputs({std::string_view(names)...});
    }

    template <class... Names>
    SchemaBuilder &outputs(Names... names) {
        return outputs({std::string_view(names)...});
    }

    InputHandle input(std::string_view name) const;
    OutputHandle output(std::string_view name) const;
    TileOpBuilder tileOp();

    const std::string &opType() const;

private:
    std::shared_ptr<detail::SchemaBuilderState> state_;

    friend struct detail::ErasedOpDefinition;
    friend void detail::registerOpErased(detail::ErasedOpDefinition def);
};

inline SchemaBuilder schemaBuilder(std::string opType) {
    return SchemaBuilder(std::move(opType));
}

template <class TilingData>
using TilingFunc = std::function<std::vector<int64_t>(const OpTilingContext &, TilingData &)>;

template <class TilingData>
struct OpDefinition {
    SchemaBuilder schema;
    std::string kernelName;
    std::string libraryPath;
    int tileOpType{TileOpTypeCube};
    TilingFunc<TilingData> tilingFunc;
};

namespace detail {

struct ErasedOpDefinition {
    SchemaBuilder schema;
    std::string kernelName;
    std::string libraryPath;
    int tileOpType{TileOpTypeCube};
    std::function<ErasedTilingPayload(const OpTilingContext &)> tilingFunc;
};

} // namespace detail

template <class TilingData>
void registerOp(OpDefinition<TilingData> def) {
    static_assert(std::is_trivially_copyable_v<TilingData>,
        "TilingData must be trivially copyable");

    detail::ErasedOpDefinition erased{
        .schema = std::move(def.schema),
        .kernelName = std::move(def.kernelName),
        .libraryPath = std::move(def.libraryPath),
        .tileOpType = def.tileOpType,
        .tilingFunc =
            [tilingFunc = std::move(def.tilingFunc)](
                const OpTilingContext &ctx) -> detail::ErasedTilingPayload {
            TilingData tilingData{};
            std::vector<int64_t> tileSizes = tilingFunc(ctx, tilingData);
            detail::ErasedTilingPayload payload;
            payload.tileSizes = std::move(tileSizes);
            payload.tilingData.resize(sizeof(TilingData));
            payload.tilingDataAlign = alignof(TilingData);
            std::memcpy(payload.tilingData.data(), &tilingData, sizeof(TilingData));
            return payload;
        },
    };
    detail::registerOpErased(std::move(erased));
}

} // namespace mk
