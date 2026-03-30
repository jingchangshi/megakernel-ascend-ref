#include "registry/op_schema_private.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace mk {

namespace {

struct AffineSpec {
    std::vector<IteratorType> iteratorTypes;
    std::vector<AffineMap> inputMaps;
    std::vector<AffineMap> outputMaps;
};

bool matchConstant(const AffineExpr &expr, int64_t *value) {
    if (expr.kind != AffineExprKind::Constant) {
        return false;
    }
    if (value) {
        *value = expr.value;
    }
    return true;
}

bool matchDim(const AffineExpr &expr, int32_t *dim_index) {
    if (expr.kind != AffineExprKind::Dim) {
        return false;
    }
    if (dim_index) {
        *dim_index = expr.dimOrSym;
    }
    return true;
}

bool matchOffsetDim(const AffineExpr &expr, int32_t *dim_index, int64_t *offset) {
    if (expr.kind != AffineExprKind::Add || !expr.a || !expr.b) {
        return false;
    }

    int32_t dim = -1;
    int64_t constant = 0;
    if (matchDim(*expr.a, &dim) && matchConstant(*expr.b, &constant)) {
        if (dim_index) {
            *dim_index = dim;
        }
        if (offset) {
            *offset = constant;
        }
        return true;
    }
    if (matchConstant(*expr.a, &constant) && matchDim(*expr.b, &dim)) {
        if (dim_index) {
            *dim_index = dim;
        }
        if (offset) {
            *offset = constant;
        }
        return true;
    }
    return false;
}

TileAxisBinding axisBindingFromExpr(const AffineExpr &expr, const std::string &category) {
    int32_t dim_index = -1;
    int64_t constant = 0;
    if (matchDim(expr, &dim_index)) {
        return tileop::loopSpan(static_cast<uint16_t>(dim_index));
    }
    if (matchOffsetDim(expr, &dim_index, &constant)) {
        if (constant < 0) {
            throw std::runtime_error(
                "negative affine offsets are not supported in tile-op schema: " + category);
        }
        return tileop::offsetSpan(static_cast<uint16_t>(dim_index), constant);
    }
    if (matchConstant(expr, &constant)) {
        return tileop::pointAxis(constant);
    }
    throw std::runtime_error(
        "unsupported affine indexing in built-in schema category: " + category);
}

std::vector<int64_t> normalizeAxes(size_t rank, const OpAttributes &attrs) {
    auto axes = attrs.get<std::vector<int64_t>>("reduceAxes", {});
    std::vector<int64_t> normalized;
    normalized.reserve(axes.size());
    for (auto ax : axes) {
        if (ax < 0) {
            ax += static_cast<int64_t>(rank);
        }
        if (ax < 0 || ax >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("reduce axis out of range");
        }
        normalized.push_back(ax);
    }
    std::sort(normalized.begin(), normalized.end());
    normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());
    return normalized;
}

TensorDesc inferMap(const std::vector<TensorDesc> &inputs) {
    if (inputs.empty()) {
        throw std::runtime_error("map op needs at least 1 input");
    }
    return inputs.front();
}

TensorDesc inferReduce(const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
    if (inputs.empty()) {
        throw std::runtime_error("reduce op needs 1 input");
    }
    auto axes = attrs.get<std::vector<int64_t>>("reduceAxes", {});
    TensorDesc out = inputs.front();
    for (auto ax : axes) {
        if (ax >= 0 && ax < static_cast<int64_t>(out.shape.size())) {
            out.shape[ax] = 1;
        }
    }
    out.stride = TensorDesc::defaultStride(out.shape, out.layout);
    return out;
}

AffineSpec identityAffineSpec(size_t rank, size_t input_count, size_t output_count) {
    AffineSpec spec;
    spec.iteratorTypes.assign(rank, IteratorType::Parallel);
    AffineMap map;
    map.numDims = static_cast<int32_t>(rank);
    map.numSymbols = 0;
    map.results.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
        map.results.push_back(affine::dim(static_cast<int32_t>(i)));
    }
    spec.inputMaps.assign(input_count, map);
    spec.outputMaps.assign(output_count, map);
    return spec;
}

AffineSpec reduceAffineSpec(size_t rank, const OpAttributes &attrs) {
    AffineSpec spec;
    spec.iteratorTypes.assign(rank, IteratorType::Parallel);
    const auto axes = normalizeAxes(rank, attrs);
    for (auto ax : axes) {
        spec.iteratorTypes[static_cast<size_t>(ax)] = IteratorType::Reduction;
    }

    AffineMap input_map;
    input_map.numDims = static_cast<int32_t>(rank);
    input_map.numSymbols = 0;
    input_map.results.reserve(rank);
    AffineMap output_map = input_map;
    for (size_t i = 0; i < rank; ++i) {
        input_map.results.push_back(affine::dim(static_cast<int32_t>(i)));
        if (std::binary_search(axes.begin(), axes.end(), static_cast<int64_t>(i))) {
            output_map.results.push_back(affine::cst(0));
        } else {
            output_map.results.push_back(affine::dim(static_cast<int32_t>(i)));
        }
    }
    spec.inputMaps = {input_map};
    spec.outputMaps = {output_map};
    return spec;
}

TileOpSpec tileOpSpecFromAffineSpec(const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const AffineSpec &affine,
    const std::string &category) {
    TileOpSpec spec;
    spec.iteratorTypes = affine.iteratorTypes;
    spec.views.reserve(inputs.size() + outputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        spec.views.push_back(tileop::inputView(
            static_cast<uint16_t>(i),
            inputs[i].shape,
            affine::identityMap(inputs[i].shape.size())));
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        spec.views.push_back(tileop::outputView(
            static_cast<uint16_t>(i),
            outputs[i].shape,
            affine::identityMap(outputs[i].shape.size())));
    }

    spec.inputs.reserve(affine.inputMaps.size());
    for (size_t i = 0; i < affine.inputMaps.size(); ++i) {
        std::vector<TileAxisBinding> axisBindings;
        axisBindings.reserve(affine.inputMaps[i].results.size());
        for (const auto &expr : affine.inputMaps[i].results) {
            axisBindings.push_back(axisBindingFromExpr(expr, category));
        }
        spec.inputs.push_back(tileop::bind(static_cast<uint16_t>(i), std::move(axisBindings)));
    }

    spec.outputs.reserve(affine.outputMaps.size());
    for (size_t i = 0; i < affine.outputMaps.size(); ++i) {
        std::vector<TileAxisBinding> axisBindings;
        axisBindings.reserve(affine.outputMaps[i].results.size());
        for (const auto &expr : affine.outputMaps[i].results) {
            axisBindings.push_back(axisBindingFromExpr(expr, category));
        }
        spec.outputs.push_back(tileop::bind(
            static_cast<uint16_t>(inputs.size() + i), std::move(axisBindings)));
    }
    return spec;
}

struct ContractAxisClassification {
    std::vector<int32_t> batchDims;
    std::vector<int32_t> freeADims;
    std::vector<int32_t> freeBDims;
    std::vector<int32_t> contractDims;
    std::vector<int32_t> aAxisToLoop;
    std::vector<int32_t> bAxisToLoop;
};

std::vector<std::pair<int64_t, int64_t>> parseContractionDims(
    const OpAttributes &attrs, size_t rank_a, size_t rank_b) {
    auto flat = attrs.get<std::vector<int64_t>>("contractionDims", {});
    if (flat.empty()) {
        return {{static_cast<int64_t>(rank_a) - 1, 0}};
    }
    if (flat.size() % 2 != 0) {
        throw std::runtime_error("contractionDims must have even number of elements");
    }
    std::vector<std::pair<int64_t, int64_t>> pairs;
    for (size_t i = 0; i < flat.size(); i += 2) {
        int64_t a_ax = flat[i];
        int64_t b_ax = flat[i + 1];
        if (a_ax < 0) {
            a_ax += static_cast<int64_t>(rank_a);
        }
        if (b_ax < 0) {
            b_ax += static_cast<int64_t>(rank_b);
        }
        if (a_ax < 0 || a_ax >= static_cast<int64_t>(rank_a)) {
            throw std::runtime_error("contractionDims: A axis out of range");
        }
        if (b_ax < 0 || b_ax >= static_cast<int64_t>(rank_b)) {
            throw std::runtime_error("contractionDims: B axis out of range");
        }
        pairs.push_back({a_ax, b_ax});
    }
    return pairs;
}

ContractAxisClassification classifyContractAxes(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    const auto &a = inputs[0];
    const auto &b = inputs[1];
    const size_t rank_a = a.shape.size();
    const size_t rank_b = b.shape.size();

    auto contract_pairs = parseContractionDims(attrs, rank_a, rank_b);

    std::set<int64_t> a_contracted;
    std::set<int64_t> b_contracted;
    for (const auto &[ca, cb] : contract_pairs) {
        a_contracted.insert(ca);
        b_contracted.insert(cb);
    }

    std::set<int64_t> a_batch;
    std::set<int64_t> b_batch;
    const size_t min_rank = std::min(rank_a, rank_b);
    for (size_t i = 0; i < min_rank; ++i) {
        if (a_contracted.count(static_cast<int64_t>(i)) == 0 &&
            b_contracted.count(static_cast<int64_t>(i)) == 0 &&
            a.shape[i] == b.shape[i]) {
            a_batch.insert(static_cast<int64_t>(i));
            b_batch.insert(static_cast<int64_t>(i));
        }
    }

    ContractAxisClassification cls;
    cls.aAxisToLoop.resize(rank_a, -1);
    cls.bAxisToLoop.resize(rank_b, -1);
    int32_t loop_idx = 0;

    for (size_t i = 0; i < min_rank; ++i) {
        if (a_batch.count(static_cast<int64_t>(i))) {
            cls.batchDims.push_back(loop_idx);
            cls.aAxisToLoop[i] = loop_idx;
            cls.bAxisToLoop[i] = loop_idx;
            ++loop_idx;
        }
    }
    for (size_t i = 0; i < rank_a; ++i) {
        if (a_batch.count(static_cast<int64_t>(i)) == 0 &&
            a_contracted.count(static_cast<int64_t>(i)) == 0) {
            cls.freeADims.push_back(loop_idx);
            cls.aAxisToLoop[i] = loop_idx;
            ++loop_idx;
        }
    }
    for (size_t i = 0; i < rank_b; ++i) {
        if (b_batch.count(static_cast<int64_t>(i)) == 0 &&
            b_contracted.count(static_cast<int64_t>(i)) == 0) {
            cls.freeBDims.push_back(loop_idx);
            cls.bAxisToLoop[i] = loop_idx;
            ++loop_idx;
        }
    }
    for (const auto &[ca, cb] : contract_pairs) {
        cls.contractDims.push_back(loop_idx);
        cls.aAxisToLoop[static_cast<size_t>(ca)] = loop_idx;
        cls.bAxisToLoop[static_cast<size_t>(cb)] = loop_idx;
        ++loop_idx;
    }

    return cls;
}

TensorDesc inferContractGeneral(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    if (inputs.size() < 2) {
        throw std::runtime_error("contract op needs 2 inputs");
    }

    const auto &a = inputs[0];
    const auto &b = inputs[1];
    auto cls = classifyContractAxes(inputs, attrs);

    Shape out_shape;
    for (int32_t loop : cls.batchDims) {
        for (size_t i = 0; i < cls.aAxisToLoop.size(); ++i) {
            if (cls.aAxisToLoop[i] == loop) {
                out_shape.push_back(a.shape[i]);
                break;
            }
        }
    }
    for (int32_t loop : cls.freeADims) {
        for (size_t i = 0; i < cls.aAxisToLoop.size(); ++i) {
            if (cls.aAxisToLoop[i] == loop) {
                out_shape.push_back(a.shape[i]);
                break;
            }
        }
    }
    for (int32_t loop : cls.freeBDims) {
        for (size_t i = 0; i < cls.bAxisToLoop.size(); ++i) {
            if (cls.bAxisToLoop[i] == loop) {
                out_shape.push_back(b.shape[i]);
                break;
            }
        }
    }

    TensorDesc out;
    out.shape = out_shape;
    out.dtype = a.dtype;
    out.layout = LayoutTag::RowMajor;
    out.stride = TensorDesc::defaultStride(out.shape, out.layout);
    return out;
}

AffineSpec contractAffineSpecGeneral(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    if (inputs.size() < 2) {
        throw std::runtime_error("contract op needs 2 inputs");
    }

    auto cls = classifyContractAxes(inputs, attrs);
    const int32_t num_loops = static_cast<int32_t>(
        cls.batchDims.size() + cls.freeADims.size() +
        cls.freeBDims.size() + cls.contractDims.size());

    AffineSpec spec;
    spec.iteratorTypes.resize(static_cast<size_t>(num_loops), IteratorType::Parallel);
    for (int32_t loop : cls.contractDims) {
        spec.iteratorTypes[static_cast<size_t>(loop)] = IteratorType::Reduction;
    }

    AffineMap map_a;
    map_a.numDims = num_loops;
    map_a.numSymbols = 0;
    for (auto loop : cls.aAxisToLoop) {
        map_a.results.push_back(affine::dim(loop));
    }

    AffineMap map_b;
    map_b.numDims = num_loops;
    map_b.numSymbols = 0;
    for (auto loop : cls.bAxisToLoop) {
        map_b.results.push_back(affine::dim(loop));
    }

    AffineMap map_c;
    map_c.numDims = num_loops;
    map_c.numSymbols = 0;
    for (int32_t loop : cls.batchDims) {
        map_c.results.push_back(affine::dim(loop));
    }
    for (int32_t loop : cls.freeADims) {
        map_c.results.push_back(affine::dim(loop));
    }
    for (int32_t loop : cls.freeBDims) {
        map_c.results.push_back(affine::dim(loop));
    }

    spec.inputMaps = {map_a, map_b};
    spec.outputMaps = {map_c};
    return spec;
}

OpSchema makeContractSchema() {
    OpSchema schema;
    schema.category = "contract";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{inferContractGeneral(inputs, attrs)};
    };
    schema.tileOpSpec = [](const std::vector<TensorDesc> &inputs,
                              const std::vector<TensorDesc> &outputs,
                              const OpAttributes &attrs) {
        return tileOpSpecFromAffineSpec(
            inputs, outputs, contractAffineSpecGeneral(inputs, attrs), "contract");
    };
    return schema;
}

OpSchema makeElementwiseSchema() {
    OpSchema schema;
    schema.category = "elementwise";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        return std::vector<TensorDesc>{inferMap(inputs)};
    };
    schema.tileOpSpec = [](const std::vector<TensorDesc> &inputs,
                              const std::vector<TensorDesc> &outputs,
                              const OpAttributes &) {
        return tileOpSpecFromAffineSpec(
            inputs,
            outputs,
            identityAffineSpec(inputs.front().shape.size(), inputs.size(), outputs.size()),
            "elementwise");
    };
    return schema;
}

OpSchema makeReduceSchema() {
    OpSchema schema;
    schema.category = "reduce";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{inferReduce(inputs, attrs)};
    };
    schema.tileOpSpec = [](const std::vector<TensorDesc> &inputs,
                              const std::vector<TensorDesc> &outputs,
                              const OpAttributes &attrs) {
        return tileOpSpecFromAffineSpec(
            inputs, outputs, reduceAffineSpec(inputs.front().shape.size(), attrs), "reduce");
    };
    return schema;
}

} // namespace

void OpSchemaRegistry::registerSchema(const OpSchema &schema) {
    map_[schema.category] = schema;
    ++version_;
}

const OpSchema *OpSchemaRegistry::find(const std::string &category) const {
    auto it = map_.find(category);
    if (it == map_.end()) {
        return nullptr;
    }
    return &it->second;
}

OpSchemaRegistry &defaultOpSchemaRegistry() {
    static OpSchemaRegistry reg;
    static bool init = false;
    if (!init) {
        reg.registerSchema(makeContractSchema());
        reg.registerSchema(makeElementwiseSchema());
        reg.registerSchema(makeReduceSchema());
        init = true;
    }
    return reg;
}

} // namespace mk
