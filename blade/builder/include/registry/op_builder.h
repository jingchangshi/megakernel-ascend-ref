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
#include <iostream>

#include "utils.h"
#include "graph/affine.h"
#include "graph/op_public.h"
#include "graph/shape_expr.h"
#include "graph/tensor.h"
#include "graph/tile_spec.h"

namespace mk {

inline constexpr MK_KernelType TileOpTypeCube = MK_KernelType::CUBE;
inline constexpr MK_KernelType TileOpTypeVector = MK_KernelType::VEC;
inline constexpr MK_KernelType TileOpTypeMix = MK_KernelType::MIX;

struct OpTilingContext {
    const std::string &type;
    const std::vector<TensorDesc> &inputs;
    const std::vector<TensorDesc> &outputs;
    const OpAttributes &attrs;
};

std::vector<int64_t> defaultTilingSizes(const OpTilingContext &ctx);

struct OpStaticFusionInfo {
    bool enabled{false};
    MK_KernelType tileOpType{MK_KernelType::CUBE};
};

OpStaticFusionInfo getOpStaticFusionInfo(const std::string &opType);

namespace detail {

struct SchemaBuilderState;
struct TensorHandleAccess;

struct SerializedTilingPayload {
    std::vector<TileSize> tileSizes;
    std::vector<uint8_t> tilingData;
    size_t tilingDataAlign{alignof(std::max_align_t)};
};

struct SerializedOpDefinition;

void registerOpSerialized(SerializedOpDefinition def);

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
    TensorHandle &shape(std::initializer_list<ShapeDimExpr> dims);
    TensorHandle &shape(std::vector<ShapeDimExpr> dims);

    const std::string &name() const;
    bool valid() const { return static_cast<bool>(state_); }

private:
    enum class Kind : uint8_t {
        Input,
        Output,
        Workspace,
        View,
    };

    TensorHandle(std::shared_ptr<detail::SchemaBuilderState> state, Kind kind, size_t index)
        : state_(std::move(state)), kind_(kind), index_(index) {}

    std::shared_ptr<detail::SchemaBuilderState> state_;
    Kind kind_{Kind::Input};
    size_t index_{0};

    friend class SchemaBuilder;
    friend class OutputTileBuilder;
    friend struct detail::TensorHandleAccess;
    friend struct detail::SerializedOpDefinition;
};

using InputHandle = TensorHandle;
using OutputHandle = TensorHandle;
using WorkspaceHandle = TensorHandle;
using ViewHandle = TensorHandle;

class OutputTileBuilder {
public:
    OutputTileBuilder &tileDims(std::vector<std::string_view> dims);

    template <class... Names>
    OutputTileBuilder &tileDims(Names... names) {
        return tileDims({std::string_view(names)...});
    }

    OutputTileBuilder &reads(std::string_view inputName,
        std::initializer_list<AxisMap> axes);
    OutputTileBuilder &reads(std::string_view inputName,
        std::vector<AxisMap> axes);

private:
    explicit OutputTileBuilder(
        std::shared_ptr<detail::SchemaBuilderState> state,
        size_t outputIndex)
        : state_(std::move(state)), outputIndex_(outputIndex) {}

    std::shared_ptr<detail::SchemaBuilderState> state_;
    size_t outputIndex_{0};

    friend class SchemaBuilder;
    friend class TensorHandle;
};

class SchemaBuilder {
public:
    explicit SchemaBuilder(std::string opType);

    SchemaBuilder &inputs(std::vector<std::string_view> names);
    SchemaBuilder &outputs(std::vector<std::string_view> names);
    SchemaBuilder &workspaces(std::vector<std::string_view> names);
    SchemaBuilder &coarse();
    SchemaBuilder &skipPreDispatch();
    SchemaBuilder &inlineSync();

    template <class... Names>
    SchemaBuilder &inputs(Names... names) {
        return inputs({std::string_view(names)...});
    }

    template <class... Names>
    SchemaBuilder &outputs(Names... names) {
        return outputs({std::string_view(names)...});
    }

    template <class... Names>
    SchemaBuilder &workspaces(Names... names) {
        return workspaces({std::string_view(names)...});
    }

    InputHandle input(std::string_view name) const;
    OutputHandle output(std::string_view name) const;
    WorkspaceHandle workspace(std::string_view name) const;
    OutputTileBuilder outputTile(std::string_view name) const;

    const std::string &opType() const;

private:
    std::shared_ptr<detail::SchemaBuilderState> state_;

    friend struct detail::SerializedOpDefinition;
    friend void detail::registerOpSerialized(detail::SerializedOpDefinition def);
};

inline SchemaBuilder schemaBuilder(std::string opType) {
    return SchemaBuilder(std::move(opType));
}

template <class TilingData>
using TilingFunc = std::function<std::vector<TileSize>(const OpTilingContext &, TilingData &)>;

template <class TilingData>
struct OpDefinition {
    SchemaBuilder schema;
    std::string opRegName;
    std::string kernelName;
    std::string objectName;
    std::string sourcePath;
    // int tileOpType{TileOpTypeCube};
    MK_KernelType tileOpType{MK_KernelType::CUBE};
    bool staticFusion{false};
    TilingFunc<TilingData> tilingFunc;
    size_t expectedOutputCount{0};
};

namespace detail {

struct SerializedOpDefinition {
    SchemaBuilder schema;
    std::string opRegName;
    std::string kernelName;
    std::string objectName;
    std::string sourcePath;
    // int tileOpType{TileOpTypeCube};
    MK_KernelType tileOpType{MK_KernelType::CUBE};
    bool staticFusion{false};
    std::function<SerializedTilingPayload(const OpTilingContext &)> tilingFunc;
    size_t expectedOutputCount{0};
};

} // namespace detail

template <class TilingData>
void registerOp(OpDefinition<TilingData> def) {
    static_assert(std::is_trivially_copyable_v<TilingData>,
        "TilingData must be trivially copyable");

    detail::SerializedOpDefinition erased{
        .schema = std::move(def.schema),
        .opRegName = std::move(def.opRegName),
        .kernelName = std::move(def.kernelName),
        .objectName = std::move(def.objectName),
        .sourcePath = std::move(def.sourcePath),
        .tileOpType = def.tileOpType,
        .staticFusion = def.staticFusion,
        .tilingFunc =
            [tilingFunc = std::move(def.tilingFunc)](
                const OpTilingContext &ctx) -> detail::SerializedTilingPayload {
            TilingData tilingData{};
            std::vector<TileSize> tileSizes = tilingFunc(ctx, tilingData);
            detail::SerializedTilingPayload payload;
            payload.tileSizes = std::move(tileSizes);
            payload.tilingData.resize(sizeof(TilingData));
            payload.tilingDataAlign = alignof(TilingData);
            std::memcpy(payload.tilingData.data(), &tilingData, sizeof(TilingData));
            return payload;
        },
        .expectedOutputCount = def.expectedOutputCount,
    };
    std::cout<<"registerOp:"<<erased.kernelName<<std::endl;
    detail::registerOpSerialized(std::move(erased));
}

} // namespace mk
