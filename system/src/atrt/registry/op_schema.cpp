#include "registry/op_schema_private.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace mk {

namespace {

// --- helpers ----------------------------------------------------------------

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

std::string dimName(size_t i) { return "d" + std::to_string(i); }

// --- output shape inference -------------------------------------------------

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

// --- elementwise tile spec --------------------------------------------------

OpTileSpec makeElementwiseOpTileSpec(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &) {
    OpTileSpec spec;
    for (size_t oi = 0; oi < outputs.size(); ++oi) {
        OutputTileSpec ots;
        ots.outputName = "out" + std::to_string(oi);
        const size_t rank = outputs[oi].shape.size();
        for (size_t d = 0; d < rank; ++d) {
            ots.tileDimNames.push_back(dimName(d));
        }
        for (size_t ii = 0; ii < inputs.size(); ++ii) {
            InputRegionMap irm;
            irm.inputName = "in" + std::to_string(ii);
            for (size_t d = 0; d < inputs[ii].shape.size(); ++d) {
                irm.axes.push_back(axismap::dim(dimName(d)));
            }
            ots.inputRegions.push_back(std::move(irm));
        }
        spec.outputs.push_back(std::move(ots));
    }
    return spec;
}

// --- reduce tile spec -------------------------------------------------------

OpTileSpec makeReduceOpTileSpec(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs) {
    if (inputs.empty() || outputs.empty()) {
        throw std::runtime_error("reduce op needs 1 input and 1 output");
    }
    const size_t in_rank = inputs[0].shape.size();
    auto reduceAxes = normalizeAxes(in_rank, attrs);

    // Build output tile dim names: one per non-reduced axis.
    std::vector<std::string> outDimNames;
    for (size_t d = 0; d < in_rank; ++d) {
        if (!std::binary_search(reduceAxes.begin(), reduceAxes.end(), static_cast<int64_t>(d))) {
            outDimNames.push_back(dimName(d));
        }
    }

    OpTileSpec spec;
    OutputTileSpec ots;
    ots.outputName = "out0";
    ots.tileDimNames = outDimNames;

    // Input reads: non-reduced axes follow the output dim, reduced axes read all.
    InputRegionMap irm;
    irm.inputName = "in0";
    for (size_t d = 0; d < in_rank; ++d) {
        if (std::binary_search(reduceAxes.begin(), reduceAxes.end(), static_cast<int64_t>(d))) {
            irm.axes.push_back(axismap::all());
        } else {
            irm.axes.push_back(axismap::dim(dimName(d)));
        }
    }
    ots.inputRegions.push_back(std::move(irm));
    spec.outputs.push_back(std::move(ots));
    return spec;
}

// --- contract helpers -------------------------------------------------------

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

// --- contract tile spec -----------------------------------------------------

OpTileSpec makeContractOpTileSpec(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs) {
    if (inputs.size() < 2) {
        throw std::runtime_error("contract op needs 2 inputs");
    }

    auto cls = classifyContractAxes(inputs, attrs);

    // Build output tile dim names from batch + freeA + freeB loop indices.
    std::vector<std::string> outDimNames;
    for (int32_t loop : cls.batchDims) {
        outDimNames.push_back(dimName(static_cast<size_t>(loop)));
    }
    for (int32_t loop : cls.freeADims) {
        outDimNames.push_back(dimName(static_cast<size_t>(loop)));
    }
    for (int32_t loop : cls.freeBDims) {
        outDimNames.push_back(dimName(static_cast<size_t>(loop)));
    }

    OpTileSpec spec;
    OutputTileSpec ots;
    ots.outputName = "out0";
    ots.tileDimNames = outDimNames;

    // Input A: each axis maps to its loop dim. Contract dims read "all".
    {
        InputRegionMap irm;
        irm.inputName = "in0";
        for (size_t i = 0; i < cls.aAxisToLoop.size(); ++i) {
            int32_t loop = cls.aAxisToLoop[i];
            bool isContract = false;
            for (int32_t cd : cls.contractDims) {
                if (cd == loop) {
                    isContract = true;
                    break;
                }
            }
            if (isContract) {
                irm.axes.push_back(axismap::all());
            } else {
                irm.axes.push_back(axismap::dim(dimName(static_cast<size_t>(loop))));
            }
        }
        ots.inputRegions.push_back(std::move(irm));
    }

    // Input B: same logic.
    {
        InputRegionMap irm;
        irm.inputName = "in1";
        for (size_t i = 0; i < cls.bAxisToLoop.size(); ++i) {
            int32_t loop = cls.bAxisToLoop[i];
            bool isContract = false;
            for (int32_t cd : cls.contractDims) {
                if (cd == loop) {
                    isContract = true;
                    break;
                }
            }
            if (isContract) {
                irm.axes.push_back(axismap::all());
            } else {
                irm.axes.push_back(axismap::dim(dimName(static_cast<size_t>(loop))));
            }
        }
        ots.inputRegions.push_back(std::move(irm));
    }

    spec.outputs.push_back(std::move(ots));
    (void)outputs;
    return spec;
}

// --- schema builders --------------------------------------------------------

OpSchema makeContractSchema() {
    OpSchema schema;
    schema.category = "contract";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{inferContractGeneral(inputs, attrs)};
    };
    schema.tileSpec = [](const std::vector<TensorDesc> &inputs,
                         const std::vector<TensorDesc> &outputs,
                         const OpAttributes &attrs) {
        return makeContractOpTileSpec(inputs, outputs, attrs);
    };
    return schema;
}

OpSchema makeElementwiseSchema() {
    OpSchema schema;
    schema.category = "elementwise";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        return std::vector<TensorDesc>{inferMap(inputs)};
    };
    schema.tileSpec = [](const std::vector<TensorDesc> &inputs,
                         const std::vector<TensorDesc> &outputs,
                         const OpAttributes &attrs) {
        return makeElementwiseOpTileSpec(inputs, outputs, attrs);
    };
    return schema;
}

OpSchema makeReduceSchema() {
    OpSchema schema;
    schema.category = "reduce";
    schema.inferOutputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{inferReduce(inputs, attrs)};
    };
    schema.tileSpec = [](const std::vector<TensorDesc> &inputs,
                         const std::vector<TensorDesc> &outputs,
                         const OpAttributes &attrs) {
        return makeReduceOpTileSpec(inputs, outputs, attrs);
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
