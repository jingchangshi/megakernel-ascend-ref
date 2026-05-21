#include "atrt/registry/op_builder.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "atrt/graph/tile_spec.h"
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

struct OutputTileBuilderState {
    std::string outputName;
    size_t outputIndex{0};
    std::vector<std::string> tileDimNames;
    std::vector<std::pair<std::string, std::vector<AxisMap>>> reads;
};

struct SchemaBuilderState {
    std::string opType;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::vector<std::string> workspaceNames;
    std::unordered_map<std::string, size_t> inputByName;
    std::unordered_map<std::string, size_t> outputByName;
    std::unordered_map<std::string, size_t> workspaceByName;
    std::unordered_set<std::string> allNames;
    std::vector<OutputSpec> outputSpecs;
    std::vector<OutputSpec> workspaceSpecs;
    std::vector<ViewSpec> views;
    std::vector<OutputTileBuilderState> outputTileStates;
    bool elementwiseLike{false};
    bool coarse{false};
    size_t autoViewCounter{0};
};

struct TensorHandleAccess {
    static size_t index(const TensorHandle &handle) { return handle.index_; }
    static bool isInput(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::Input;
    }
    static bool isOutput(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::Output;
    }
    static bool isWorkspace(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::Workspace;
    }
    static bool isView(const TensorHandle &handle) {
        return handle.kind_ == TensorHandle::Kind::View;
    }
};

static void require(bool cond, const std::string &message) {
    if (!cond) {
        throw std::runtime_error(message);
    }
}

static std::string reserveViewName(
    const std::shared_ptr<SchemaBuilderState> &state, std::string preferredName) {
    require(!preferredName.empty(), "view name must not be empty");
    if (state->allNames.insert(preferredName).second) {
        return preferredName;
    }

    std::string base = std::move(preferredName);
    for (;;) {
        std::string candidate = base + "_" + std::to_string(state->autoViewCounter++);
        if (state->allNames.insert(candidate).second) {
            return candidate;
        }
    }
}

static const TensorDesc *lookupDescByName(const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolvedOutputs,
    const std::string &name) {
    if (auto it = state.inputByName.find(name); it != state.inputByName.end()) {
        return &inputs[it->second];
    }
    if (auto it = state.outputByName.find(name); it != state.outputByName.end()) {
        if (it->second >= resolvedOutputs.size() || !resolvedOutputs[it->second].has_value()) {
            throw std::runtime_error("shape expression references unresolved output: " + name);
        }
        return &*resolvedOutputs[it->second];
    }
    throw std::runtime_error("unknown tensor name in shape expression: " + name);
}

static int64_t evalShapeDimExpr(const ShapeDimExpr &expr,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolvedOutputs) {
    switch (expr.kind) {
    case ShapeDimExpr::Kind::Constant:
        return expr.constant;
    case ShapeDimExpr::Kind::TensorDim: {
        const TensorDesc *desc =
            lookupDescByName(state, inputs, resolvedOutputs, expr.tensorName);
        require(expr.axis < desc->shape.size(),
            "shape expression axis out of range for tensor: " + expr.tensorName);
        return desc->shape[expr.axis];
    }
    case ShapeDimExpr::Kind::Add:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolvedOutputs) +
               evalShapeDimExpr(*expr.rhs, state, inputs, resolvedOutputs);
    case ShapeDimExpr::Kind::Sub:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolvedOutputs) -
               evalShapeDimExpr(*expr.rhs, state, inputs, resolvedOutputs);
    case ShapeDimExpr::Kind::Mul:
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolvedOutputs) *
               evalShapeDimExpr(*expr.rhs, state, inputs, resolvedOutputs);
    case ShapeDimExpr::Kind::Div: {
        const int64_t rhs = evalShapeDimExpr(*expr.rhs, state, inputs, resolvedOutputs);
        require(rhs != 0, "shape expression division by zero");
        return evalShapeDimExpr(*expr.lhs, state, inputs, resolvedOutputs) / rhs;
    }
    }
    throw std::runtime_error("unsupported shape expression kind");
}

static Shape evalShapeExprs(const std::vector<ShapeDimExpr> &exprs,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolvedOutputs) {
    Shape shape;
    shape.reserve(exprs.size());
    for (const auto &expr : exprs) {
        const int64_t dimValue = evalShapeDimExpr(expr, state, inputs, resolvedOutputs);
        require(dimValue >= 0, "shape expression produced negative dimension");
        shape.push_back(dimValue);
    }
    return shape;
}

static AffineExpr substituteDims(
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
            out.a = std::make_shared<AffineExpr>(substituteDims(*expr.a, replacements));
        }
        if (expr.b) {
            out.b = std::make_shared<AffineExpr>(substituteDims(*expr.b, replacements));
        }
        return out;
    }
    default:
        return expr;
    }
}

static AffineMap composeAffineMaps(const AffineMap &outer, const AffineMap &inner) {
    require(outer.numDims == static_cast<int32_t>(inner.results.size()),
        "tile view rank mismatch during affine composition");
    require(outer.numSymbols == inner.numSymbols,
        "tile view symbol mismatch during affine composition");
    AffineMap composed;
    composed.numDims = inner.numDims;
    composed.numSymbols = inner.numSymbols;
    composed.results.reserve(outer.results.size());
    for (const auto &expr : outer.results) {
        composed.results.push_back(substituteDims(expr, inner.results));
    }
    return composed;
}

static TensorDesc makeViewDesc(const TensorDesc &src, const Shape &shape) {
    TensorDesc desc = src;
    desc.shape = shape;
    desc.stride = TensorDesc::defaultStride(desc.shape, desc.layout);
    return desc;
}

struct ResolvedHandle {
    enum class SourceKind : uint8_t { Input, Output };
    SourceKind sourceKind{SourceKind::Input};
    uint16_t sourceIndex{0};
    TensorDesc desc;
    AffineMap sourceMap;
};

static ResolvedHandle resolveHandle(const TensorHandle &handle,
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<std::optional<TensorDesc>> &resolvedOutputs) {
    if (!handle.valid()) {
        throw std::runtime_error("invalid tensor handle in schema builder");
    }

    if (TensorHandleAccess::isInput(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < inputs.size(), "input handle out of range");
        ResolvedHandle resolved;
        resolved.sourceKind = ResolvedHandle::SourceKind::Input;
        resolved.sourceIndex = static_cast<uint16_t>(index);
        resolved.desc = inputs[index];
        resolved.sourceMap = affine::identityMap(inputs[index].shape.size());
        return resolved;
    }
    if (TensorHandleAccess::isOutput(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < resolvedOutputs.size() && resolvedOutputs[index].has_value(),
            "output handle referenced before output shape resolution");
        ResolvedHandle resolved;
        resolved.sourceKind = ResolvedHandle::SourceKind::Output;
        resolved.sourceIndex = static_cast<uint16_t>(index);
        resolved.desc = *resolvedOutputs[index];
        resolved.sourceMap = affine::identityMap(resolved.desc.shape.size());
        return resolved;
    }
    if (TensorHandleAccess::isView(handle)) {
        const size_t index = TensorHandleAccess::index(handle);
        require(index < state.views.size(), "view handle out of range");
        const auto &view = state.views[index];
        ResolvedHandle parent = resolveHandle(view.parent, state, inputs, resolvedOutputs);
        const size_t parentRank = parent.desc.shape.size();
        AffineMap localMap;
        Shape viewShape;

        switch (view.transform.kind) {
        case ViewTransformKind::Slice: {
            require(view.transform.axis < parentRank, "slice axis out of range");
            const int64_t indexValue = view.transform.index;
            require(indexValue >= 0 && indexValue < parent.desc.shape[view.transform.axis],
                "slice index out of range");
            viewShape = parent.desc.shape;
            viewShape.erase(viewShape.begin() +
                             static_cast<std::ptrdiff_t>(view.transform.axis));
            localMap.numDims = static_cast<int32_t>(viewShape.size());
            localMap.numSymbols = 0;
            localMap.results.reserve(parentRank);
            int32_t dimIndex = 0;
            for (size_t axis = 0; axis < parentRank; ++axis) {
                if (axis == view.transform.axis) {
                    localMap.results.push_back(affine::cst(indexValue));
                } else {
                    localMap.results.push_back(affine::dim(dimIndex++));
                }
            }
            break;
        }
        case ViewTransformKind::Offset: {
            require(view.transform.axis < parentRank, "offset axis out of range");
            const int64_t delta =
                evalShapeDimExpr(view.transform.expr, state, inputs, resolvedOutputs);
            require(delta >= 0 && delta <= parent.desc.shape[view.transform.axis],
                "offset exceeds source extent");
            viewShape = parent.desc.shape;
            viewShape[view.transform.axis] -= delta;
            localMap.numDims = static_cast<int32_t>(parentRank);
            localMap.numSymbols = 0;
            localMap.results.reserve(parentRank);
            for (size_t axis = 0; axis < parentRank; ++axis) {
                if (axis == view.transform.axis) {
                    localMap.results.push_back(
                        affine::add(affine::dim(static_cast<int32_t>(axis)), affine::cst(delta)));
                } else {
                    localMap.results.push_back(affine::dim(static_cast<int32_t>(axis)));
                }
            }
            break;
        }
        case ViewTransformKind::Take: {
            require(view.transform.axis < parentRank, "take axis out of range");
            const int64_t extent =
                evalShapeDimExpr(view.transform.expr, state, inputs, resolvedOutputs);
            require(extent >= 0 && extent <= parent.desc.shape[view.transform.axis],
                "take extent exceeds source extent");
            viewShape = parent.desc.shape;
            viewShape[view.transform.axis] = extent;
            localMap.numDims = static_cast<int32_t>(parentRank);
            localMap.numSymbols = 0;
            localMap.results = affine::identityMap(parentRank).results;
            break;
        }
        case ViewTransformKind::Affine: {
            viewShape =
                evalShapeExprs(view.transform.shapeExprs, state, inputs, resolvedOutputs);
            localMap = view.transform.affineMap;
            require(localMap.numDims == static_cast<int32_t>(viewShape.size()),
                "affineView numDims mismatch");
            require(localMap.numSymbols == 0, "affineView symbols are not supported");
            require(localMap.results.size() == parentRank,
                "affineView result rank must match source rank");
            break;
        }
        }

        ResolvedHandle resolved;
        resolved.sourceKind = parent.sourceKind;
        resolved.sourceIndex = parent.sourceIndex;
        resolved.desc = makeViewDesc(parent.desc, viewShape);
        resolved.sourceMap = composeAffineMaps(parent.sourceMap, localMap);
        return resolved;
    }

    throw std::runtime_error("unsupported handle kind");
}

static std::vector<TensorDesc> inferOutputsFromBuilder(
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs) {
    std::vector<std::optional<TensorDesc>> resolvedOutputs(state.outputNames.size());
    std::vector<TensorDesc> outputs;
    outputs.reserve(state.outputNames.size());

    for (size_t i = 0; i < state.outputNames.size(); ++i) {
        const auto &spec = state.outputSpecs[i];
        require(spec.shapeLikeFlag || !spec.explicitShape.empty(),
            "output shape must be declared explicitly: " + state.outputNames[i]);
        const bool hasExplicitDescriptor =
            spec.explicitDtype.has_value() || spec.explicitLayout.has_value() ||
            spec.explicitPoolHint.has_value() || spec.explicitStorageKind.has_value();
        require(spec.templateHandle.has_value() || hasExplicitDescriptor,
            "output descriptor template must be declared explicitly via like()/shapeLike() or explicit descriptor fields: " +
                state.outputNames[i]);
        TensorDesc outDesc;
        if (spec.templateHandle.has_value()) {
            const ResolvedHandle resolvedTemplate =
                resolveHandle(*spec.templateHandle, state, inputs, resolvedOutputs);
            outDesc = resolvedTemplate.desc;
        }
        // otherwise outDesc is default-initialized (layout defaults to RowMajor)

        if (spec.shapeLikeFlag) {
            const ResolvedHandle resolvedShape =
                resolveHandle(*spec.templateHandle, state, inputs, resolvedOutputs);
            outDesc.shape = resolvedShape.desc.shape;
        } else {
            outDesc.shape = evalShapeExprs(spec.explicitShape, state, inputs, resolvedOutputs);
        }
        if (spec.explicitDtype.has_value()) {
            outDesc.dtype = *spec.explicitDtype;
        }
        if (spec.explicitLayout.has_value()) {
            outDesc.layout = *spec.explicitLayout;
        }
        if (spec.explicitPoolHint.has_value()) {
            outDesc.poolHint = *spec.explicitPoolHint;
        }
        if (spec.explicitStorageKind.has_value()) {
            outDesc.storageKind = *spec.explicitStorageKind;
        }
        require(outDesc.dtype != DType::UNKNOWN,
            "output dtype must be declared explicitly for output: " + state.outputNames[i]);
        outDesc.stride = TensorDesc::defaultStride(outDesc.shape, outDesc.layout);
        resolvedOutputs[i] = outDesc;
        outputs.push_back(outDesc);
    }
    return outputs;
}

static std::vector<TensorDesc> inferWorkspacesFromBuilder(
    const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs) {
    std::vector<std::optional<TensorDesc>> resolvedOutputs(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        resolvedOutputs[i] = outputs[i];
    }

    std::vector<TensorDesc> workspaces;
    workspaces.reserve(state.workspaceNames.size());
    for (size_t i = 0; i < state.workspaceNames.size(); ++i) {
        const auto &spec = state.workspaceSpecs[i];
        require(spec.shapeLikeFlag || !spec.explicitShape.empty(),
            "workspace shape must be declared explicitly: " + state.workspaceNames[i]);
        const bool hasExplicitDescriptor =
            spec.explicitDtype.has_value() || spec.explicitLayout.has_value() ||
            spec.explicitPoolHint.has_value() || spec.explicitStorageKind.has_value();
        require(spec.templateHandle.has_value() || hasExplicitDescriptor,
            "workspace descriptor template must be declared explicitly via like()/shapeLike() or explicit descriptor fields: " +
                state.workspaceNames[i]);

        TensorDesc desc;
        if (spec.templateHandle.has_value()) {
            const ResolvedHandle resolvedTemplate =
                resolveHandle(*spec.templateHandle, state, inputs, resolvedOutputs);
            desc = resolvedTemplate.desc;
        }

        if (spec.shapeLikeFlag) {
            const ResolvedHandle resolvedShape =
                resolveHandle(*spec.templateHandle, state, inputs, resolvedOutputs);
            desc.shape = resolvedShape.desc.shape;
        } else {
            desc.shape = evalShapeExprs(spec.explicitShape, state, inputs, resolvedOutputs);
        }
        if (spec.explicitDtype.has_value()) {
            desc.dtype = *spec.explicitDtype;
        }
        if (spec.explicitLayout.has_value()) {
            desc.layout = *spec.explicitLayout;
        }
        if (spec.explicitPoolHint.has_value()) {
            desc.poolHint = *spec.explicitPoolHint;
        }
        if (spec.explicitStorageKind.has_value()) {
            desc.storageKind = *spec.explicitStorageKind;
        }
        require(desc.dtype != DType::UNKNOWN,
            "workspace dtype must be declared explicitly for workspace: " + state.workspaceNames[i]);
        desc.stride = TensorDesc::defaultStride(desc.shape, desc.layout);
        workspaces.push_back(desc);
    }
    return workspaces;
}

static OpTileSpec lowerAsOpTileSpec(const SchemaBuilderState &state,
    const std::vector<TensorDesc> &inputs) {
    // Pre-cached — resolvedOutputs stays empty since axismap offsets only
    // depend on input shapes (outputs aren't materialized yet at this point).
    std::vector<std::optional<TensorDesc>> resolvedOutputs(state.outputNames.size());

    OpTileSpec spec;
    spec.outputs.reserve(state.outputNames.size());
    std::vector<const OutputTileBuilderState *> tileStateByOutput(state.outputNames.size(), nullptr);
    for (const auto &ots : state.outputTileStates) {
        if (ots.outputIndex < tileStateByOutput.size()) {
            tileStateByOutput[ots.outputIndex] = &ots;
        }
    }
    for (size_t outputIndex = 0; outputIndex < state.outputNames.size(); ++outputIndex) {
        const auto *ots = tileStateByOutput[outputIndex];
        if (!ots) {
            throw std::runtime_error("missing outputTile() for output '" +
                                    state.outputNames[outputIndex] +
                                    "' in op schema '" + state.opType + "'");
        }
        OutputTileSpec outSpec;
        outSpec.outputName = ots->outputName;
        outSpec.tileDimNames = ots->tileDimNames;
        for (const auto &[inputName, axes] : ots->reads) {
            auto it = state.inputByName.find(inputName);
            if (it == state.inputByName.end()) {
                throw std::runtime_error(
                    "reads() references unknown input name '" + inputName +
                    "' in op schema '" + state.opType + "'");
            }
            InputRegionMap region;
            region.inputIndex = static_cast<int>(it->second);
            region.axes = axes;
            // Resolve any shape-derived offsets to concrete int64_t values
            // now that the real input shapes are known. After this pass the
            // offsetExpr pointers are cleared — the tile graph builder only
            // ever sees plain int64_t offsets.
            for (auto &axisMap : region.axes) {
                if (axisMap.offsetExpr) {
                    axisMap.offset = evalShapeDimExpr(
                        *axisMap.offsetExpr, state, inputs, resolvedOutputs);
                    axisMap.offsetExpr.reset();
                }
            }
            outSpec.inputRegions.push_back(std::move(region));
        }
        spec.outputs.push_back(std::move(outSpec));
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

TensorHandle TensorHandle::affineView(std::string_view viewName,
    std::vector<ShapeDimExpr> shape,
    AffineMap sourceMap) const {
    detail::require(valid(), "affineView() requires a valid tensor handle");
    detail::ViewSpec spec;
    spec.parent = *this;
    if (viewName.empty()) {
        spec.name = detail::reserveViewName(
            state_, name() + "_view" + std::to_string(state_->autoViewCounter++));
    } else {
        spec.name = std::string(viewName);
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
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "shapeLike() requires an output or workspace handle");
    detail::require(other.valid() && other.state_ == state_,
        "shapeLike() requires a handle from the same schema");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.templateHandle = other;
    spec.shapeLikeFlag = true;
    spec.explicitShape.clear();
    return *this;
}

TensorHandle &TensorHandle::like(const TensorHandle &other) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "like() requires an output or workspace handle");
    detail::require(other.valid() && other.state_ == state_,
        "like() requires a handle from the same schema");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.templateHandle = other;
    spec.shapeLikeFlag = false;
    return *this;
}

TensorHandle &TensorHandle::dtype(DType dtypeValue) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "dtype() requires an output or workspace handle");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.explicitDtype = dtypeValue;
    return *this;
}

TensorHandle &TensorHandle::layout(LayoutTag layoutValue) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "layout() requires an output or workspace handle");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.explicitLayout = layoutValue;
    return *this;
}

TensorHandle &TensorHandle::poolHint(MemoryPool pool) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "poolHint() requires an output or workspace handle");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.explicitPoolHint = pool;
    return *this;
}

TensorHandle &TensorHandle::storageKind(TensorStorageKind storage) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "storageKind() requires an output or workspace handle");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
    spec.explicitStorageKind = storage;
    return *this;
}

TensorHandle &TensorHandle::shape(std::initializer_list<ShapeDimExpr> dims) {
    return shape(std::vector<ShapeDimExpr>(dims));
}

TensorHandle &TensorHandle::shape(std::vector<ShapeDimExpr> dims) {
    detail::require(valid() && (kind_ == Kind::Output || kind_ == Kind::Workspace), "shape() requires an output or workspace handle");
    auto &spec = (kind_ == Kind::Output)
                     ? state_->outputSpecs.at(index_)
                     : state_->workspaceSpecs.at(index_);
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
    case Kind::Workspace:
        return state_->workspaceNames.at(index_);
    case Kind::View:
        return state_->views.at(index_).name;
    }
    throw std::runtime_error("unsupported handle kind");
}

OutputTileBuilder &OutputTileBuilder::tileDims(std::initializer_list<std::string_view> dims) {
    detail::require(static_cast<bool>(state_), "OutputTileBuilder is not bound to a schema");
    detail::require(outputIndex_ < state_->outputTileStates.size(),
        "OutputTileBuilder output index out of range");
    auto &ots = state_->outputTileStates[outputIndex_];
    ots.tileDimNames.clear();
    for (auto d : dims) {
        ots.tileDimNames.emplace_back(d);
    }
    return *this;
}

OutputTileBuilder &OutputTileBuilder::reads(std::string_view inputName,
    std::initializer_list<AxisMap> axes) {
    return reads(inputName, std::vector<AxisMap>(axes));
}

OutputTileBuilder &OutputTileBuilder::reads(std::string_view inputName,
    std::vector<AxisMap> axes) {
    detail::require(static_cast<bool>(state_), "OutputTileBuilder is not bound to a schema");
    detail::require(outputIndex_ < state_->outputTileStates.size(),
        "OutputTileBuilder output index out of range");
    auto &ots = state_->outputTileStates[outputIndex_];
    ots.reads.emplace_back(std::string(inputName), std::move(axes));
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

SchemaBuilder &SchemaBuilder::workspaces(std::initializer_list<std::string_view> names) {
    for (auto nameView : names) {
        std::string name(nameView);
        detail::require(!name.empty(), "workspace name must not be empty");
        detail::require(state_->allNames.insert(name).second,
            "duplicate tensor name in schema builder: " + name);
        state_->workspaceByName.emplace(name, state_->workspaceNames.size());
        state_->workspaceNames.push_back(std::move(name));
        state_->workspaceSpecs.emplace_back();
    }
    return *this;
}

SchemaBuilder &SchemaBuilder::elementwiseLike() {
    detail::require(state_->outputTileStates.empty(),
        "elementwiseLike() cannot be combined with explicit outputTile()");
    detail::require(!state_->coarse,
        "elementwiseLike() cannot be combined with coarse()");
    state_->elementwiseLike = true;
    return *this;
}

SchemaBuilder &SchemaBuilder::coarse() {
    detail::require(state_->outputTileStates.empty(),
        "coarse() cannot be combined with explicit outputTile()");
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

WorkspaceHandle SchemaBuilder::workspace(std::string_view name) const {
    std::string key(name);
    auto it = state_->workspaceByName.find(key);
    if (it == state_->workspaceByName.end()) {
        detail::require(!key.empty(), "workspace name must not be empty");
        detail::require(state_->allNames.insert(key).second,
            "duplicate tensor name in schema builder: " + key);
        state_->workspaceByName.emplace(key, state_->workspaceNames.size());
        state_->workspaceNames.push_back(std::move(key));
        state_->workspaceSpecs.emplace_back();
        it = state_->workspaceByName.find(state_->workspaceNames.back());
    }
    return TensorHandle(state_, TensorHandle::Kind::Workspace, it->second);
}

OutputTileBuilder SchemaBuilder::outputTile(std::string_view name) const {
    detail::require(!state_->elementwiseLike,
        "explicit outputTile() cannot be combined with elementwiseLike()");
    detail::require(!state_->coarse,
        "explicit outputTile() cannot be combined with coarse()");
    auto it = state_->outputByName.find(std::string(name));
    detail::require(it != state_->outputByName.end(),
        "unknown output name in outputTile(): " + std::string(name));
    const size_t outputIndex = it->second;

    // Check if we already have a state for this output, otherwise create one
    for (size_t i = 0; i < state_->outputTileStates.size(); ++i) {
        if (state_->outputTileStates[i].outputIndex == outputIndex) {
            return OutputTileBuilder(state_, i);
        }
    }
    detail::OutputTileBuilderState ots;
    ots.outputName = std::string(name);
    ots.outputIndex = outputIndex;
    state_->outputTileStates.push_back(std::move(ots));
    return OutputTileBuilder(state_, state_->outputTileStates.size() - 1);
}

const std::string &SchemaBuilder::opType() const {
    return state_->opType;
}

namespace detail {

void registerOpSerialized(SerializedOpDefinition def) {
    const auto state = def.schema.state_;
    require(static_cast<bool>(state), "registerOp requires a valid schema builder");
    require(!state->inputNames.empty(), "schema must declare at least one input");
    require(!state->outputNames.empty(), "schema must declare at least one output");
    if (def.expectedOutputCount != 0) {
        require(state->outputNames.size() == def.expectedOutputCount,
            "schema output count mismatch for op '" + state->opType + "': declared " +
                std::to_string(def.expectedOutputCount) + " outputs in op wrapper, but schema has " +
                std::to_string(state->outputNames.size()));
    }

    OpSchema schema;
    schema.category = state->opType;
    schema.workspaceNames = state->workspaceNames;
    schema.inferOutputs = [state](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        return inferOutputsFromBuilder(*state, inputs);
    };
    schema.inferWorkspaces = [state](const std::vector<TensorDesc> &inputs,
                                      const std::vector<TensorDesc> &outputs,
                                      const OpAttributes &) {
        return inferWorkspacesFromBuilder(*state, inputs, outputs);
    };

    if (state->elementwiseLike) {
        schema.tileSpec = [state](const std::vector<TensorDesc> &inputs,
                                  const std::vector<TensorDesc> &outputs,
                                  const OpAttributes &attrs) {
            (void)attrs;
            return mk::makeElementwiseOpTileSpec(state->outputNames, inputs, outputs);
        };
    } else if (!state->outputTileStates.empty()) {
        require(state->outputTileStates.size() == state->outputNames.size(),
            "explicit outputTile() schemas must declare one outputTile() per output in op '" +
                state->opType + "': got " + std::to_string(state->outputTileStates.size()) +
                ", expected " + std::to_string(state->outputNames.size()));
        schema.tileSpec = [state](const std::vector<TensorDesc> &inputs,
                                  const std::vector<TensorDesc> &outputs,
                                  const OpAttributes &attrs) {
            (void)attrs;
            OpTileSpec spec = lowerAsOpTileSpec(*state, inputs);
            for (size_t oi = 0; oi < spec.outputs.size(); ++oi) {
                const auto &outSpec = spec.outputs[oi];
                // tileDims count must match the actual output rank.
                if (oi < outputs.size()) {
                    const size_t outRank = outputs[oi].shape.size();
                    require(outSpec.tileDimNames.size() == outRank,
                        "tileDims count mismatch for output '" + outSpec.outputName +
                            "' in op '" + state->opType + "': got " +
                            std::to_string(outSpec.tileDimNames.size()) +
                            ", expected " + std::to_string(outRank) +
                            " (== output tensor rank)");
                }
                // Each reads() axes count must match the real input rank.
                for (const auto &region : outSpec.inputRegions) {
                    require(region.inputIndex >= 0 &&
                                static_cast<size_t>(region.inputIndex) < inputs.size(),
                        "reads() inputIndex out of range in op '" + state->opType + "'");
                    const size_t expected =
                        inputs[static_cast<size_t>(region.inputIndex)].shape.size();
                    require(region.axes.size() == expected,
                        "reads() axes count mismatch for input '" +
                            state->inputNames[static_cast<size_t>(region.inputIndex)] +
                            "' in op '" + state->opType + "': got " +
                            std::to_string(region.axes.size()) +
                            ", expected " + std::to_string(expected) +
                            " (== input tensor rank)");
                }
            }
            return spec;
        };
    } else if (state->coarse) {
        schema.coarse = true;
        // Coarse ops don't declare reads(), so there are no inputRegions.
        // We still emit an OutputTileSpec per output so the partitioner can
        // consult the user's tilingFunc. If the tilingFunc returns a matching
        // TileSize, the coarse op gets split accordingly; otherwise it falls
        // back to a single tile covering the whole output. Dependency edges
        // remain Conservative either way.
        schema.tileSpec = [state](const std::vector<TensorDesc> &inputs,
                                  const std::vector<TensorDesc> &outputs,
                                  const OpAttributes &) {
            (void)inputs;
            OpTileSpec spec;
            for (size_t oi = 0; oi < outputs.size(); ++oi) {
                OutputTileSpec outSpec;
                outSpec.outputName = (oi < state->outputNames.size())
                                         ? state->outputNames[oi]
                                         : ("out" + std::to_string(oi));
                for (size_t d = 0; d < outputs[oi].shape.size(); ++d) {
                    outSpec.tileDimNames.push_back("dim" + std::to_string(d));
                }
                // No inputRegions — coarse relies on conservative connectivity.
                spec.outputs.push_back(std::move(outSpec));
            }
            return spec;
        };
    } else {
        throw std::runtime_error("schema must declare outputTile(), helper semantics, or coarse()");
    }

    defaultOpSchemaRegistry().registerSchema(schema);
    globalOpRegistry().registerEntry(
        state->opType,
        OpRegistryEntry{
            state->opType,
            std::move(def.libraryPath),
            std::move(def.kernelName),
            std::move(def.sourcePath),
            def.tileOpType,
            [tilingFunc = std::move(def.tilingFunc)](
                const OpTilingContext &ctx) -> InternalOpTilingResult {
                SerializedTilingPayload payload = tilingFunc(ctx);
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
