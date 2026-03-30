#include "atrt/registry/op_builder.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "graph/op_ir.h"
#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"

namespace mk::detail {

enum class ViewTransformKind : uint8_t {
    Slice,
    Offset,
    Take,
    Affine,
};

struct ViewTransform {
    ViewTransformKind kind{ViewTransformKind::Slice};
    size_t axis{0};
    int64_t index{0};
    ShapeDimExpr expr;
    std::vector<ShapeDimExpr> shapeExprs;
    AffineMap affineMap;
};

struct ViewSpec {
    TensorHandle parent;
    ViewTransform transform;
    std::string name;
};

struct OutputSpec {
    std::optional<TensorHandle> templateHandle;
    std::vector<ShapeDimExpr> explicitShape;
    bool shapeLikeFlag{false};
    std::optional<DType> explicitDtype;
    std::optional<LayoutTag> explicitLayout;
    std::optional<MemoryPool> explicitPoolHint;
    std::optional<TensorStorageKind> explicitStorageKind;
};

struct AccessSpec {
    TensorHandle handle;
    std::vector<TileAxisExpr> axes;
};

struct TileOpSpecBuilder {
    std::vector<LoopVar> loops;
    std::vector<AccessSpec> reads;
    std::vector<AccessSpec> writes;
};

struct SchemaBuilderState {
    std::string opType;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::unordered_map<std::string, size_t> inputByName;
    std::unordered_map<std::string, size_t> outputByName;
    std::unordered_set<std::string> allNames;
    std::vector<OutputSpec> outputSpecs;
    std::vector<ViewSpec> views;
    std::optional<TileOpSpecBuilder> tileOp;
    bool elementwiseLike{false};
    bool coarse{false};
    size_t autoViewCounter{0};
};

struct TensorHandleAccess {
    static size_t index(const TensorHandle &handle) { return handle.index_; }
    static bool is_input(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::Input;
    }
    static bool is_output(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::Output;
    }
    static bool is_view(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::View;
    }
};

struct ResolvedHandle {
    TileViewSourceKind sourceKind{TileViewSourceKind::Input};
    uint16_t sourceIndex{0};
    TensorDesc desc;
    AffineMap sourceMap;
};

static void require(bool cond, const std::string &message) {
    if (!cond) {
        throw std::runtime_error(message);
    }
}

static std::string reserveViewName(
    const std::shared_ptr<SchemaBuilderState> &state, std::string preferred_name) {
    require(!preferred_name.empty(), "view name must not be empty");
    if (state->allNames.insert(preferred_name).second) {
        return preferred_name;
    }

    std::string base = std::move(preferred_name);
    for (;;) {
        std::string candidate = base + "_" + std::to_string(state->autoViewCounter++);
        if (state->allNames.insert(candidate).second) {
            return candidate;
        }
    }
}

static const TensorDesc *lookup_desc_by_name(const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolved_outputs,
    const std::string &name) {
    if (auto it = state.inputByName.find(name); it != state.inputByName.end()) {
        return &inputs[it->second];
    }
    if (auto it = state.outputByName.find(name); it != state.outputByName.end()) {
        if (it->second >= resolved_outputs.size() || !resolved_outputs[it->second].has_value()) {
            throw std::runtime_error("shape expression references unresolved output: " + name);
        }
        return &*resolved_outputs[it->second];
    }
    throw std::runtime_error("unknown tensor name in shape expression: " + name);
}

static int64_t evalShapeDimExpr(const ShapeDimExpr &expr,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolved_outputs) {
    switch (expr.kind) {
    case ShapeDimExpr::Kind::Constant:
        return expr.constant;
    case ShapeDimExpr::Kind::TensorDim: {
        const TensorDesc *desc =
            lookup_desc_by_name(state, inputs, resolved_outputs, expr.tensorName);
        require(expr.axis < desc->shape.size(),
            "shape expression axis out of range for tensor: " + expr.tensorName);
        return desc->shape[expr.axis];
    }
    case ShapeDimExpr::Kind::Add:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolved_outputs) +
               evalShapeDimExpr(*expr.rhs, state, inputs, resolved_outputs);
    case ShapeDimExpr::Kind::Sub:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolved_outputs) -
               evalShapeDimExpr(*expr.rhs, state, inputs, resolved_outputs);
    case ShapeDimExpr::Kind::Mul:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolved_outputs) *
               evalShapeDimExpr(*expr.rhs, state, inputs, resolved_outputs);
    case ShapeDimExpr::Kind::Div: {
        const int64_t rhs = evalShapeDimExpr(*expr.rhs, state, inputs, resolved_outputs);
        require(rhs != 0, "shape expression division by zero");
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolved_outputs) / rhs;
    }
    }
    throw std::runtime_error("unsupported shape expression kind");
}

static Shape evalShapeExprs(const std::vector<ShapeDimExpr> &exprs,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolved_outputs) {
    Shape shape;
    shape.reserve(exprs.size());
    for (const auto &expr : exprs) {
        const int64_t dim_value = evalShapeDimExpr(expr, state, inputs, resolved_outputs);
        require(dim_value >= 0, "shape expression produced negative dimension");
        shape.push_back(dim_value);
    }
    return shape;
}

static AffineExpr substitute_dims(
    const AffineExpr &expr, const std::vector<AffineExpr> &replacements) {
    switch (expr.kind) {
    case AffineExprKind::Dim: {
        const int32_t idx = expr.dimOrSym;
        require(idx >= 0 && static_cast<size_t>(idx) < replacements.size(),
            "affine dim out of range during builder lowering");
        return replacements[static_cast<size_t>(idx)];
    }
    case AffineExprKind::Add:
    case AffineExprKind::Mul:
    case AffineExprKind::FloorDiv:
    case AffineExprKind::Mod: {
        AffineExpr out = expr;
        if (expr.a) {
            out.a = std::make_shared<AffineExpr>(substitute_dims(*expr.a, replacements));
        }
        if (expr.b) {
            out.b = std::make_shared<AffineExpr>(substitute_dims(*expr.b, replacements));
        }
        return out;
    }
    default:
        return expr;
    }
}

static AffineMap compose_affine_maps(const AffineMap &outer, const AffineMap &inner) {
    require(outer.numDims == static_cast<int32_t>(inner.results.size()),
        "tile view rank mismatch during affine composition");
    require(outer.numSymbols == inner.numSymbols,
        "tile view symbol mismatch during affine composition");
    AffineMap composed;
    composed.numDims = inner.numDims;
    composed.numSymbols = inner.numSymbols;
    composed.results.reserve(outer.results.size());
    for (const auto &expr : outer.results) {
        composed.results.push_back(substitute_dims(expr, inner.results));
    }
    return composed;
}

static TensorDesc makeViewDesc(const TensorDesc &src, const Shape &shape) {
    TensorDesc desc = src;
    desc.shape = shape;
    desc.stride = TensorDesc::defaultStride(desc.shape, desc.layout);
    return desc;
}

static std::string handleName(const TensorHandle &handle) {
    return handle.name();
}

static ResolvedHandle resolveHandle(const TensorHandle &handle,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolved_outputs) {
    if (!handle.valid()) {
        throw std::runtime_error("invalid tensor handle in schema builder");
    }

    if (TensorHandleAccess::is_input(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < inputs.size(), "input handle out of range");
        ResolvedHandle resolved;
        resolved.sourceKind = TileViewSourceKind::Input;
        resolved.sourceIndex = static_cast<uint16_t>(index);
        resolved.desc = inputs[index];
        resolved.sourceMap = affine::identityMap(inputs[index].shape.size());
        return resolved;
    }
    if (TensorHandleAccess::is_output(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < resolved_outputs.size() && resolved_outputs[index].has_value(),
            "output handle referenced before output shape resolution");
        ResolvedHandle resolved;
        resolved.sourceKind = TileViewSourceKind::Output;
        resolved.sourceIndex = static_cast<uint16_t>(index);
        resolved.desc = *resolved_outputs[index];
        resolved.sourceMap = affine::identityMap(resolved.desc.shape.size());
        return resolved;
    }
    if (TensorHandleAccess::is_view(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < state.views.size(), "view handle out of range");
        const auto &view = state.views[index];
        ResolvedHandle parent = resolveHandle(view.parent, state, inputs, resolved_outputs);
        const size_t parent_rank = parent.desc.shape.size();
        AffineMap local_map;
        Shape view_shape;

        switch (view.transform.kind) {
        case ViewTransformKind::Slice: {
            require(view.transform.axis < parent_rank, "slice axis out of range");
            const int64_t index_value = view.transform.index;
            require(index_value >= 0 && index_value < parent.desc.shape[view.transform.axis],
                "slice index out of range");
            view_shape = parent.desc.shape;
            view_shape.erase(view_shape.begin() +
                             static_cast<std::ptrdiff_t>(view.transform.axis));
            local_map.numDims = static_cast<int32_t>(view_shape.size());
            local_map.numSymbols = 0;
            local_map.results.reserve(parent_rank);
            int32_t dim_index = 0;
            for (size_t axis = 0; axis < parent_rank; ++axis) {
                if (axis == view.transform.axis) {
                    local_map.results.push_back(affine::cst(index_value));
                } else {
                    local_map.results.push_back(affine::dim(dim_index++));
                }
            }
            break;
        }
        case ViewTransformKind::Offset: {
            require(view.transform.axis < parent_rank, "offset axis out of range");
            const int64_t delta =
                evalShapeDimExpr(view.transform.expr, state, inputs, resolved_outputs);
            require(delta >= 0 && delta <= parent.desc.shape[view.transform.axis],
                "offset exceeds source extent");
            view_shape = parent.desc.shape;
            view_shape[view.transform.axis] -= delta;
            local_map.numDims = static_cast<int32_t>(parent_rank);
            local_map.numSymbols = 0;
            local_map.results.reserve(parent_rank);
            for (size_t axis = 0; axis < parent_rank; ++axis) {
                if (axis == view.transform.axis) {
                    local_map.results.push_back(
                        affine::add(affine::dim(static_cast<int32_t>(axis)), affine::cst(delta)));
                } else {
                    local_map.results.push_back(affine::dim(static_cast<int32_t>(axis)));
                }
            }
            break;
        }
        case ViewTransformKind::Take: {
            require(view.transform.axis < parent_rank, "take axis out of range");
            const int64_t extent =
                evalShapeDimExpr(view.transform.expr, state, inputs, resolved_outputs);
            require(extent >= 0 && extent <= parent.desc.shape[view.transform.axis],
                "take extent exceeds source extent");
            view_shape = parent.desc.shape;
            view_shape[view.transform.axis] = extent;
            local_map.numDims = static_cast<int32_t>(parent_rank);
            local_map.numSymbols = 0;
            local_map.results = affine::identityMap(parent_rank).results;
            break;
        }
        case ViewTransformKind::Affine: {
            view_shape =
                evalShapeExprs(view.transform.shapeExprs, state, inputs, resolved_outputs);
            local_map = view.transform.affineMap;
            require(local_map.numDims == static_cast<int32_t>(view_shape.size()),
                "affineView numDims mismatch");
            require(local_map.numSymbols == 0, "affineView symbols are not supported");
            require(local_map.results.size() == parent_rank,
                "affineView result rank must match source rank");
            break;
        }
        }

        ResolvedHandle resolved;
        resolved.sourceKind = parent.sourceKind;
        resolved.sourceIndex = parent.sourceIndex;
        resolved.desc = makeViewDesc(parent.desc, view_shape);
        resolved.sourceMap = compose_affine_maps(parent.sourceMap, local_map);
        return resolved;
    }

    throw std::runtime_error("unsupported handle kind");
}

static std::vector<TensorDesc> inferOutputsFromBuilder(
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs) {
    std::vector<std::optional<TensorDesc>> resolved_outputs(state.outputNames.size());
    std::vector<TensorDesc> outputs;
    outputs.reserve(state.outputNames.size());

    for (size_t i = 0; i < state.outputNames.size(); ++i) {
        const auto &spec = state.outputSpecs[i];
        require(spec.shapeLikeFlag || !spec.explicitShape.empty(),
            "output shape must be declared explicitly: " + state.outputNames[i]);
        const bool has_explicit_descriptor =
            spec.explicitDtype.has_value() || spec.explicitLayout.has_value() ||
            spec.explicitPoolHint.has_value() || spec.explicitStorageKind.has_value();
        require(spec.templateHandle.has_value() || has_explicit_descriptor,
            "output descriptor template must be declared explicitly via like()/shapeLike() or explicit descriptor fields: " +
                state.outputNames[i]);
        TensorDesc out_desc;
        if (spec.templateHandle.has_value()) {
            const ResolvedHandle resolved_template =
                resolveHandle(*spec.templateHandle, state, inputs, resolved_outputs);
            out_desc = resolved_template.desc;
        } else {
            out_desc.layout = LayoutTag::RowMajor;
        }

        if (spec.shapeLikeFlag) {
            const ResolvedHandle resolved_shape =
                resolveHandle(*spec.templateHandle, state, inputs, resolved_outputs);
            out_desc.shape = resolved_shape.desc.shape;
        } else {
            out_desc.shape = evalShapeExprs(spec.explicitShape, state, inputs, resolved_outputs);
        }
        if (spec.explicitDtype.has_value()) {
            out_desc.dtype = *spec.explicitDtype;
        }
        if (spec.explicitLayout.has_value()) {
            out_desc.layout = *spec.explicitLayout;
        }
        if (spec.explicitPoolHint.has_value()) {
            out_desc.poolHint = *spec.explicitPoolHint;
        }
        if (spec.explicitStorageKind.has_value()) {
            out_desc.storageKind = *spec.explicitStorageKind;
        }
        require(out_desc.dtype != DType::UNKNOWN,
            "output dtype must be declared explicitly for output: " + state.outputNames[i]);
        require(out_desc.layout != LayoutTag::Unknown,
            "output layout must be declared explicitly for output: " + state.outputNames[i]);
        out_desc.stride = TensorDesc::defaultStride(out_desc.shape, out_desc.layout);
        resolved_outputs[i] = out_desc;
        outputs.push_back(out_desc);
    }
    return outputs;
}

static TileAxisBinding buildAxisBinding(const TileAxisExpr &expr,
    const std::unordered_map<std::string, int32_t> &loopIndex,
    const std::string &ownerName) {
    switch (expr.kind) {
    case TileAxisExpr::Kind::LoopSpan: {
        auto it = loopIndex.find(expr.loopName);
        if (it == loopIndex.end()) {
            throw std::runtime_error("unknown loop variable in tileOp access: " + expr.loopName);
        }
        return tileop::loopSpan(static_cast<uint16_t>(it->second));
    }
    case TileAxisExpr::Kind::Full:
        return tileop::fullAxis();
    case TileAxisExpr::Kind::Point:
        return tileop::pointAxis(expr.point);
    case TileAxisExpr::Kind::OffsetSpan: {
        auto it = loopIndex.find(expr.loopName);
        if (it == loopIndex.end()) {
            throw std::runtime_error("unknown loop variable in tileOp access: " + expr.loopName);
        }
        if (expr.offset < 0) {
            throw std::runtime_error(
                "offsetSpan() only supports non-negative offsets in tileOp: " + ownerName);
        }
        return tileop::offsetSpan(static_cast<uint16_t>(it->second), expr.offset);
    }
    }
    throw std::runtime_error("unsupported tile axis expression");
}

static TileOpSpec makeElementwiseTileOpSpec(
    const std::vector<TensorDesc> &inputs, const std::vector<TensorDesc> &outputs) {
    TileOpSpec spec;
    const size_t rank = outputs.empty() ? 0 : outputs.front().shape.size();
    spec.iteratorTypes.assign(rank, IteratorType::Parallel);
    spec.views.reserve(inputs.size() + outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        spec.views.push_back(tileop::inputView(
            static_cast<uint16_t>(i), inputs[i].shape, affine::identityMap(inputs[i].shape.size())));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        spec.views.push_back(tileop::outputView(static_cast<uint16_t>(i),
            outputs[i].shape,
            affine::identityMap(outputs[i].shape.size())));
    }
    std::vector<TileAxisBinding> axes;
    axes.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
        axes.push_back(tileop::loopSpan(static_cast<uint16_t>(i)));
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        spec.inputs.push_back(tileop::bind(static_cast<uint16_t>(i), axes));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        spec.outputs.push_back(tileop::bind(static_cast<uint16_t>(inputs.size() + i), axes));
    }
    return spec;
}

static TileOpSpec lowerAsTileOpSpec(const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs) {
    require(state.tileOp.has_value(), "schema builder tileOp is missing");

    std::vector<std::optional<TensorDesc>> resolved_outputs;
    resolved_outputs.reserve(outputs.size());
    for (const auto &output : outputs) {
        resolved_outputs.push_back(output);
    }

    TileOpSpec spec;
    std::unordered_map<std::string, uint16_t> viewIndexByName;

    auto ensure_view = [&](const TensorHandle &handle) -> uint16_t {
        const std::string key = handleName(handle);
        if (auto it = viewIndexByName.find(key); it != viewIndexByName.end()) {
            return it->second;
        }
        const ResolvedHandle resolved = resolveHandle(handle, state, inputs, resolved_outputs);
        const uint16_t viewIndex = static_cast<uint16_t>(spec.views.size());
        if (resolved.sourceKind == TileViewSourceKind::Input) {
            spec.views.push_back(tileop::inputView(
                resolved.sourceIndex, resolved.desc.shape, resolved.sourceMap));
        } else {
            spec.views.push_back(tileop::outputView(
                resolved.sourceIndex, resolved.desc.shape, resolved.sourceMap));
        }
        viewIndexByName.emplace(key, viewIndex);
        return viewIndex;
    };

    const auto &tileOp = *state.tileOp;
    spec.iteratorTypes.reserve(tileOp.loops.size());
    std::unordered_map<std::string, int32_t> loopIndex;
    for (size_t i = 0; i < tileOp.loops.size(); ++i) {
        const auto &loop = tileOp.loops[i];
        require(!loop.name.empty(), "tileOp loop name must not be empty");
        require(loopIndex.emplace(loop.name, static_cast<int32_t>(i)).second,
            "duplicate loop name in tileOp: " + loop.name);
        spec.iteratorTypes.push_back(loop.reduction ? IteratorType::Reduction
                                                     : IteratorType::Parallel);
    }

    auto lower_access = [&](const AccessSpec &access, bool expect_output) -> TileTensorBinding {
        const ResolvedHandle resolved = resolveHandle(access.handle, state, inputs, resolved_outputs);
        if (expect_output) {
            require(resolved.sourceKind == TileViewSourceKind::Output,
                "tileOp write() must target a declared output");
        } else {
            require(resolved.sourceKind == TileViewSourceKind::Input,
                "tileOp read() must target an input or input-derived view");
        }
        require(access.axes.size() == resolved.desc.shape.size(),
            "tileOp access rank mismatch for handle: " + handleName(access.handle));
        std::vector<TileAxisBinding> axisBindings;
        axisBindings.reserve(access.axes.size());
        for (const auto &axis : access.axes) {
            axisBindings.push_back(buildAxisBinding(axis, loopIndex, state.opType));
        }
        return tileop::bind(ensure_view(access.handle), std::move(axisBindings));
    };

    spec.inputs.reserve(tileOp.reads.size());
    spec.outputs.reserve(tileOp.writes.size());
    for (const auto &access : tileOp.reads) {
        spec.inputs.push_back(lower_access(access, false));
    }
    for (const auto &access : tileOp.writes) {
        spec.outputs.push_back(lower_access(access, true));
    }
    return spec;
}

} // namespace mk::detail

namespace mk {

TensorHandle TensorHandle::slice(int64_t index) const {
    return slice(0, index);
}

TensorHandle TensorHandle::slice(size_t axis, int64_t index) const {
    detail::require(valid(), "slice() requires a valid tensor handle");
    detail::ViewSpec spec;
    spec.parent = *this;
    spec.name = detail::reserveViewName(
        state_, name() + "_slice" + std::to_string(state_->autoViewCounter++));
    spec.transform.kind = detail::ViewTransformKind::Slice;
    spec.transform.axis = axis;
    spec.transform.index = index;
    state_->views.push_back(std::move(spec));
    return TensorHandle(state_, Kind::View, state_->views.size() - 1);
}

TensorHandle TensorHandle::offset(size_t axis, ShapeDimExpr delta) const {
    detail::require(valid(), "offset() requires a valid tensor handle");
    detail::ViewSpec spec;
    spec.parent = *this;
    spec.name = detail::reserveViewName(
        state_, name() + "_offset" + std::to_string(state_->autoViewCounter++));
    spec.transform.kind = detail::ViewTransformKind::Offset;
    spec.transform.axis = axis;
    spec.transform.expr = std::move(delta);
    state_->views.push_back(std::move(spec));
    return TensorHandle(state_, Kind::View, state_->views.size() - 1);
}

TensorHandle TensorHandle::take(size_t axis, ShapeDimExpr extent) const {
    detail::require(valid(), "take() requires a valid tensor handle");
    detail::ViewSpec spec;
    spec.parent = *this;
    spec.name = detail::reserveViewName(
        state_, name() + "_take" + std::to_string(state_->autoViewCounter++));
    spec.transform.kind = detail::ViewTransformKind::Take;
    spec.transform.axis = axis;
    spec.transform.expr = std::move(extent);
    state_->views.push_back(std::move(spec));
    return TensorHandle(state_, Kind::View, state_->views.size() - 1);
}

TensorHandle TensorHandle::affineView(std::string_view view_name,
    std::vector<ShapeDimExpr> shape,
    AffineMap sourceMap) const {
    detail::require(valid(), "affineView() requires a valid tensor handle");
    detail::ViewSpec spec;
    spec.parent = *this;
    if (view_name.empty()) {
        spec.name = detail::reserveViewName(
            state_, name() + "_view" + std::to_string(state_->autoViewCounter++));
    } else {
        spec.name = std::string(view_name);
        detail::require(state_->allNames.insert(spec.name).second,
            "duplicate view name in schema builder: " + spec.name);
    }
    spec.transform.kind = detail::ViewTransformKind::Affine;
    spec.transform.shapeExprs = std::move(shape);
    spec.transform.affineMap = std::move(sourceMap);
    state_->views.push_back(std::move(spec));
    return TensorHandle(state_, Kind::View, state_->views.size() - 1);
}

TensorHandle &TensorHandle::shapeLike(const TensorHandle &other) {
    detail::require(valid() && kind_ == Kind::Output, "shapeLike() requires an output handle");
    detail::require(other.valid() && other.state_ == state_,
        "shapeLike() requires a handle from the same schema");
    auto &spec = state_->outputSpecs.at(index_);
    spec.templateHandle = other;
    spec.shapeLikeFlag = true;
    spec.explicitShape.clear();
    return *this;
}

TensorHandle &TensorHandle::like(const TensorHandle &other) {
    detail::require(valid() && kind_ == Kind::Output, "like() requires an output handle");
    detail::require(other.valid() && other.state_ == state_,
        "like() requires a handle from the same schema");
    auto &spec = state_->outputSpecs.at(index_);
    spec.templateHandle = other;
    spec.shapeLikeFlag = false;
    return *this;
}

TensorHandle &TensorHandle::dtype(DType dtype_value) {
    detail::require(valid() && kind_ == Kind::Output, "dtype() requires an output handle");
    state_->outputSpecs.at(index_).explicitDtype = dtype_value;
    return *this;
}

TensorHandle &TensorHandle::layout(LayoutTag layout_value) {
    detail::require(valid() && kind_ == Kind::Output, "layout() requires an output handle");
    state_->outputSpecs.at(index_).explicitLayout = layout_value;
    return *this;
}

TensorHandle &TensorHandle::poolHint(MemoryPool pool) {
    detail::require(valid() && kind_ == Kind::Output, "poolHint() requires an output handle");
    state_->outputSpecs.at(index_).explicitPoolHint = pool;
    return *this;
}

TensorHandle &TensorHandle::storageKind(TensorStorageKind storage) {
    detail::require(valid() && kind_ == Kind::Output, "storageKind() requires an output handle");
    state_->outputSpecs.at(index_).explicitStorageKind = storage;
    return *this;
}

TensorHandle &TensorHandle::shape(std::initializer_list<ShapeDimExpr> dims) {
    return shape(std::vector<ShapeDimExpr>(dims));
}

TensorHandle &TensorHandle::shape(std::vector<ShapeDimExpr> dims) {
    detail::require(valid() && kind_ == Kind::Output, "shape() requires an output handle");
    auto &spec = state_->outputSpecs.at(index_);
    spec.shapeLikeFlag = false;
    spec.explicitShape = std::move(dims);
    return *this;
}

const std::string &TensorHandle::name() const {
    detail::require(valid(), "name() requires a valid tensor handle");
    switch (kind_) {
    case Kind::Input:
        return state_->inputNames.at(index_);
    case Kind::Output:
        return state_->outputNames.at(index_);
    case Kind::View:
        return state_->views.at(index_).name;
    }
    throw std::runtime_error("unsupported handle kind");
}

TileOpBuilder &TileOpBuilder::loops(std::initializer_list<LoopVar> loops_in) {
    detail::require(static_cast<bool>(state_), "tileOp builder is not bound to a schema");
    detail::require(state_->tileOp.has_value(), "tileOp builder is missing tileOp state");
    auto &tileOp = *state_->tileOp;
    tileOp.loops.assign(loops_in.begin(), loops_in.end());
    return *this;
}

TileOpBuilder &TileOpBuilder::read(
    const TensorHandle &handle, std::initializer_list<TileAxisExpr> axes) {
    detail::require(static_cast<bool>(state_), "tileOp builder is not bound to a schema");
    detail::require(state_->tileOp.has_value(), "tileOp builder is missing tileOp state");
    detail::require(handle.valid() && handle.state_ == state_,
        "read() requires a handle declared in the same schema");
    std::vector<TileAxisExpr> axisExprs(axes.begin(), axes.end());
    state_->tileOp->reads.push_back(detail::AccessSpec{handle, std::move(axisExprs)});
    return *this;
}

TileOpBuilder &TileOpBuilder::write(
    const TensorHandle &handle, std::initializer_list<TileAxisExpr> axes) {
    detail::require(static_cast<bool>(state_), "tileOp builder is not bound to a schema");
    detail::require(state_->tileOp.has_value(), "tileOp builder is missing tileOp state");
    detail::require(handle.valid() && handle.state_ == state_,
        "write() requires a handle declared in the same schema");
    detail::require(detail::TensorHandleAccess::is_output(handle),
        "write() must target a declared output handle");
    std::vector<TileAxisExpr> axisExprs(axes.begin(), axes.end());
    state_->tileOp->writes.push_back(detail::AccessSpec{handle, std::move(axisExprs)});
    return *this;
}

SchemaBuilder::SchemaBuilder(std::string opType)
    : state_(std::make_shared<detail::SchemaBuilderState>()) {
    state_->opType = std::move(opType);
}

SchemaBuilder &SchemaBuilder::inputs(std::initializer_list<std::string_view> names) {
    for (auto nameView : names) {
        std::string name(nameView);
        detail::require(!name.empty(), "input name must not be empty");
        detail::require(state_->allNames.insert(name).second,
            "duplicate tensor name in schema builder: " + name);
        state_->inputByName.emplace(name, state_->inputNames.size());
        state_->inputNames.push_back(std::move(name));
    }
    return *this;
}

SchemaBuilder &SchemaBuilder::outputs(std::initializer_list<std::string_view> names) {
    for (auto nameView : names) {
        std::string name(nameView);
        detail::require(!name.empty(), "output name must not be empty");
        detail::require(state_->allNames.insert(name).second,
            "duplicate tensor name in schema builder: " + name);
        state_->outputByName.emplace(name, state_->outputNames.size());
        state_->outputNames.push_back(std::move(name));
        state_->outputSpecs.emplace_back();
    }
    return *this;
}

SchemaBuilder &SchemaBuilder::elementwiseLike() {
    detail::require(!state_->tileOp.has_value(),
        "elementwiseLike() cannot be combined with explicit tileOp()");
    detail::require(!state_->coarse,
        "elementwiseLike() cannot be combined with coarse()");
    state_->elementwiseLike = true;
    return *this;
}

SchemaBuilder &SchemaBuilder::coarse() {
    detail::require(!state_->tileOp.has_value(),
        "coarse() cannot be combined with explicit tileOp()");
    detail::require(!state_->elementwiseLike,
        "coarse() cannot be combined with elementwiseLike()");
    state_->coarse = true;
    return *this;
}

InputHandle SchemaBuilder::input(std::string_view name) const {
    auto it = state_->inputByName.find(std::string(name));
    detail::require(it != state_->inputByName.end(),
        "unknown input name in schema builder: " + std::string(name));
    return TensorHandle(state_, TensorHandle::Kind::Input, it->second);
}

OutputHandle SchemaBuilder::output(std::string_view name) const {
    auto it = state_->outputByName.find(std::string(name));
    detail::require(it != state_->outputByName.end(),
        "unknown output name in schema builder: " + std::string(name));
    return TensorHandle(state_, TensorHandle::Kind::Output, it->second);
}

TileOpBuilder SchemaBuilder::tileOp() {
    detail::require(!state_->elementwiseLike,
        "explicit tileOp() cannot be combined with elementwiseLike()");
    detail::require(!state_->coarse,
        "explicit tileOp() cannot be combined with coarse()");
    if (!state_->tileOp.has_value()) {
        state_->tileOp.emplace();
    }
    return TileOpBuilder(state_);
}

const std::string &SchemaBuilder::opType() const {
    return state_->opType;
}

namespace detail {

void registerOpErased(ErasedOpDefinition def) {
    const auto state = def.schema.state_;
    require(static_cast<bool>(state), "registerOp requires a valid schema builder");
    require(!state->inputNames.empty(), "schema must declare at least one input");
    require(!state->outputNames.empty(), "schema must declare at least one output");

    OpSchema schema;
    schema.category = state->opType;
    schema.inferOutputs = [state](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        return inferOutputsFromBuilder(*state, inputs);
    };

    if (state->elementwiseLike) {
        schema.tileOpSpec = [state](const std::vector<TensorDesc> &inputs,
                                  const std::vector<TensorDesc> &outputs,
                                  const OpAttributes &attrs) {
            (void)state;
            (void)attrs;
            return makeElementwiseTileOpSpec(inputs, outputs);
        };
    } else if (state->tileOp.has_value()) {
        schema.tileOpSpec = [state](const std::vector<TensorDesc> &inputs,
                                  const std::vector<TensorDesc> &outputs,
                                  const OpAttributes &attrs) {
            (void)attrs;
            return lowerAsTileOpSpec(*state, inputs, outputs);
        };
    } else if (state->coarse) {
        schema.coarse = true;
    } else {
        throw std::runtime_error("schema must declare tileOp(), helper semantics, or coarse()");
    }

    defaultOpSchemaRegistry().registerSchema(schema);
    globalOpRegistry().registerEntry(
        state->opType,
        OpRegistryEntry{
            state->opType,
            std::move(def.libraryPath),
            std::move(def.kernelName),
            def.tileOpType,
            [tilingFunc = std::move(def.tilingFunc)](
                const OpTilingContext &ctx) -> InternalOpTilingResult {
                ErasedTilingPayload payload = tilingFunc(ctx);
                OpHandle handle;
                if (!payload.tilingData.empty()) {
                    handle.assignTilingDataBytes(
                        payload.tilingData.data(),
                        payload.tilingData.size(),
                        payload.tilingDataAlign);
                }
                return InternalOpTilingResult{std::move(payload.tileSizes), std::move(handle)};
            },
        });
}

} // namespace detail

} // namespace mk
