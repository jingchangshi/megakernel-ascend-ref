#include "atrt/registry/op_schema.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace mk {

void OpSchemaRegistry::register_schema(const OpSchema &schema) {
    map_[schema.category] = schema;
}

const OpSchema *OpSchemaRegistry::find(const std::string &category) const {
    auto it = map_.find(category);
    if (it == map_.end())
        return nullptr;
    return &it->second;
}

static std::vector<int64_t> normalize_axes(size_t rank, const OpAttributes &attrs) {
    auto axes = attrs.get<std::vector<int64_t>>("reduce_axes", {});
    std::vector<int64_t> normalized;
    normalized.reserve(axes.size());
    for (auto ax : axes) {
        if (ax < 0)
            ax += static_cast<int64_t>(rank);
        if (ax < 0 || ax >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("reduce axis out of range");
        }
        normalized.push_back(ax);
    }
    std::sort(normalized.begin(), normalized.end());
    normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());
    return normalized;
}

static TensorDesc infer_map(const std::vector<TensorDesc> &inputs) {
    if (inputs.empty())
        throw std::runtime_error("map op needs at least 1 input");
    return inputs.front();
}

static TensorDesc infer_reduce(const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
    if (inputs.empty())
        throw std::runtime_error("reduce op needs 1 input");
    auto axes = attrs.get<std::vector<int64_t>>("reduce_axes", {});
    TensorDesc out = inputs.front();
    for (auto ax : axes) {
        if (ax >= 0 && ax < static_cast<int64_t>(out.shape.size())) {
            out.shape[ax] = 1;
        }
    }
    out.stride = TensorDesc::default_stride(out.shape, out.layout);
    return out;
}

static LinalgOpInfo identity_linalg(size_t rank, size_t input_count, size_t output_count) {
    LinalgOpInfo spec;
    spec.iterator_types.assign(rank, IteratorType::Parallel);
    AffineMap map;
    map.num_dims = static_cast<int32_t>(rank);
    map.num_symbols = 0;
    map.results.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
        map.results.push_back(affine::dim(static_cast<int32_t>(i)));
    }
    spec.input_maps.assign(input_count, map);
    spec.output_maps.assign(output_count, map);
    return spec;
}

static LinalgOpInfo reduce_linalg(size_t rank, const OpAttributes &attrs) {
    LinalgOpInfo spec;
    spec.iterator_types.assign(rank, IteratorType::Parallel);
    const auto axes = normalize_axes(rank, attrs);
    for (auto ax : axes) {
        spec.iterator_types[static_cast<size_t>(ax)] = IteratorType::Reduction;
    }

    AffineMap input_map;
    input_map.num_dims = static_cast<int32_t>(rank);
    input_map.num_symbols = 0;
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
    spec.input_maps = {input_map};
    spec.output_maps = {output_map};
    return spec;
}

// ---------------------------------------------------------------------------
// General contract op: arbitrary-rank tensor contraction
// ---------------------------------------------------------------------------

struct ContractAxisClassification {
    std::vector<int32_t> batch_dims;    // loop indices for batch dimensions
    std::vector<int32_t> free_a_dims;   // loop indices for free-A dimensions
    std::vector<int32_t> free_b_dims;   // loop indices for free-B dimensions
    std::vector<int32_t> contract_dims; // loop indices for contraction dimensions
    // Mapping from A/B tensor axes to loop indices
    std::vector<int32_t> a_axis_to_loop; // size = rank(A)
    std::vector<int32_t> b_axis_to_loop; // size = rank(B)
};

static std::vector<std::pair<int64_t, int64_t>> parse_contraction_dims(
    const OpAttributes &attrs, size_t rank_a, size_t rank_b) {
    auto flat = attrs.get<std::vector<int64_t>>("contraction_dims", {});
    if (flat.empty()) {
        // Default: last axis of A contracts with first axis of B
        int64_t a_ax = static_cast<int64_t>(rank_a) - 1;
        int64_t b_ax = 0;
        return {{a_ax, b_ax}};
    }
    if (flat.size() % 2 != 0) {
        throw std::runtime_error("contraction_dims must have even number of elements");
    }
    std::vector<std::pair<int64_t, int64_t>> pairs;
    for (size_t i = 0; i < flat.size(); i += 2) {
        int64_t a_ax = flat[i];
        int64_t b_ax = flat[i + 1];
        if (a_ax < 0)
            a_ax += static_cast<int64_t>(rank_a);
        if (b_ax < 0)
            b_ax += static_cast<int64_t>(rank_b);
        if (a_ax < 0 || a_ax >= static_cast<int64_t>(rank_a))
            throw std::runtime_error("contraction_dims: A axis out of range");
        if (b_ax < 0 || b_ax >= static_cast<int64_t>(rank_b))
            throw std::runtime_error("contraction_dims: B axis out of range");
        pairs.push_back({a_ax, b_ax});
    }
    return pairs;
}

static ContractAxisClassification classify_contract_axes(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    const auto &a = inputs[0];
    const auto &b = inputs[1];
    size_t rank_a = a.shape.size();
    size_t rank_b = b.shape.size();

    auto contract_pairs = parse_contraction_dims(attrs, rank_a, rank_b);

    std::set<int64_t> a_contracted, b_contracted;
    for (const auto &[ca, cb] : contract_pairs) {
        a_contracted.insert(ca);
        b_contracted.insert(cb);
    }

    // Find batch dimensions: free in both A and B at the same original index with same shape
    // A batch dim is one that: same index in A and B, not contracted, same shape
    std::set<int64_t> a_batch, b_batch;
    size_t min_rank = std::min(rank_a, rank_b);
    for (size_t i = 0; i < min_rank; ++i) {
        if (a_contracted.count(static_cast<int64_t>(i)) == 0 &&
            b_contracted.count(static_cast<int64_t>(i)) == 0 &&
            a.shape[i] == b.shape[i]) {
            a_batch.insert(static_cast<int64_t>(i));
            b_batch.insert(static_cast<int64_t>(i));
        }
    }

    // Assign loop indices: batch, free_a, free_b, contract
    ContractAxisClassification cls;
    cls.a_axis_to_loop.resize(rank_a, -1);
    cls.b_axis_to_loop.resize(rank_b, -1);
    int32_t loop_idx = 0;

    // Batch dims
    for (size_t i = 0; i < min_rank; ++i) {
        if (a_batch.count(static_cast<int64_t>(i))) {
            cls.batch_dims.push_back(loop_idx);
            cls.a_axis_to_loop[i] = loop_idx;
            cls.b_axis_to_loop[i] = loop_idx;
            ++loop_idx;
        }
    }

    // Free A dims (not batch, not contracted)
    for (size_t i = 0; i < rank_a; ++i) {
        if (a_batch.count(static_cast<int64_t>(i)) == 0 &&
            a_contracted.count(static_cast<int64_t>(i)) == 0) {
            cls.free_a_dims.push_back(loop_idx);
            cls.a_axis_to_loop[i] = loop_idx;
            ++loop_idx;
        }
    }

    // Free B dims (not batch, not contracted)
    for (size_t i = 0; i < rank_b; ++i) {
        if (b_batch.count(static_cast<int64_t>(i)) == 0 &&
            b_contracted.count(static_cast<int64_t>(i)) == 0) {
            cls.free_b_dims.push_back(loop_idx);
            cls.b_axis_to_loop[i] = loop_idx;
            ++loop_idx;
        }
    }

    // Contraction dims
    for (const auto &[ca, cb] : contract_pairs) {
        cls.contract_dims.push_back(loop_idx);
        cls.a_axis_to_loop[static_cast<size_t>(ca)] = loop_idx;
        cls.b_axis_to_loop[static_cast<size_t>(cb)] = loop_idx;
        ++loop_idx;
    }

    return cls;
}

static TensorDesc infer_contract_general(const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    if (inputs.size() < 2)
        throw std::runtime_error("contract op needs 2 inputs");

    const auto &a = inputs[0];
    const auto &b = inputs[1];
    auto cls = classify_contract_axes(inputs, attrs);

    // Output shape = batch_dims + free_A_dims + free_B_dims
    Shape out_shape;
    for (int32_t loop : cls.batch_dims) {
        (void)loop;
        // Find the A axis that maps to this batch loop
        for (size_t i = 0; i < cls.a_axis_to_loop.size(); ++i) {
            if (cls.a_axis_to_loop[i] == loop) {
                out_shape.push_back(a.shape[i]);
                break;
            }
        }
    }
    for (int32_t loop : cls.free_a_dims) {
        for (size_t i = 0; i < cls.a_axis_to_loop.size(); ++i) {
            if (cls.a_axis_to_loop[i] == loop) {
                out_shape.push_back(a.shape[i]);
                break;
            }
        }
    }
    for (int32_t loop : cls.free_b_dims) {
        for (size_t i = 0; i < cls.b_axis_to_loop.size(); ++i) {
            if (cls.b_axis_to_loop[i] == loop) {
                out_shape.push_back(b.shape[i]);
                break;
            }
        }
    }

    TensorDesc out;
    out.shape = out_shape;
    out.dtype = a.dtype;
    out.layout = LayoutTag::RowMajor;
    out.stride = TensorDesc::default_stride(out.shape, out.layout);
    return out;
}

static LinalgOpInfo contract_linalg_general(const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs) {
    if (inputs.size() < 2)
        throw std::runtime_error("contract op needs 2 inputs");

    auto cls = classify_contract_axes(inputs, attrs);
    int32_t num_loops = static_cast<int32_t>(
        cls.batch_dims.size() + cls.free_a_dims.size() +
        cls.free_b_dims.size() + cls.contract_dims.size());

    LinalgOpInfo spec;
    spec.iterator_types.resize(static_cast<size_t>(num_loops), IteratorType::Parallel);
    for (int32_t d : cls.contract_dims) {
        spec.iterator_types[static_cast<size_t>(d)] = IteratorType::Reduction;
    }

    // Build affine map for A: each A axis maps to its assigned loop
    AffineMap map_a;
    map_a.num_dims = num_loops;
    map_a.num_symbols = 0;
    for (size_t i = 0; i < cls.a_axis_to_loop.size(); ++i) {
        map_a.results.push_back(affine::dim(cls.a_axis_to_loop[i]));
    }

    // Build affine map for B: each B axis maps to its assigned loop
    AffineMap map_b;
    map_b.num_dims = num_loops;
    map_b.num_symbols = 0;
    for (size_t i = 0; i < cls.b_axis_to_loop.size(); ++i) {
        map_b.results.push_back(affine::dim(cls.b_axis_to_loop[i]));
    }

    // Build affine map for C (output): batch + free_A + free_B loops
    AffineMap map_c;
    map_c.num_dims = num_loops;
    map_c.num_symbols = 0;
    for (int32_t d : cls.batch_dims)
        map_c.results.push_back(affine::dim(d));
    for (int32_t d : cls.free_a_dims)
        map_c.results.push_back(affine::dim(d));
    for (int32_t d : cls.free_b_dims)
        map_c.results.push_back(affine::dim(d));

    spec.input_maps = {map_a, map_b};
    spec.output_maps = {map_c};
    return spec;
}

static OpSchema make_contract_schema() {
    OpSchema schema;
    schema.category = "contract";
    schema.infer_outputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{infer_contract_general(inputs, attrs)};
    };
    schema.linalg_spec = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return contract_linalg_general(inputs, attrs);
    };
    return schema;
}

static OpSchema make_elementwise_schema() {
    OpSchema schema;
    schema.category = "elementwise";
    schema.infer_outputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        return std::vector<TensorDesc>{infer_map(inputs)};
    };
    schema.linalg_spec = [](const std::vector<TensorDesc> &inputs, const OpAttributes &) {
        if (inputs.empty())
            throw std::runtime_error("elementwise op needs at least 1 input");
        return identity_linalg(inputs.front().shape.size(), inputs.size(), 1);
    };
    return schema;
}

static OpSchema make_reduce_schema() {
    OpSchema schema;
    schema.category = "reduce";
    schema.infer_outputs = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        return std::vector<TensorDesc>{infer_reduce(inputs, attrs)};
    };
    schema.linalg_spec = [](const std::vector<TensorDesc> &inputs, const OpAttributes &attrs) {
        if (inputs.empty())
            throw std::runtime_error("reduce op needs 1 input");
        return reduce_linalg(inputs.front().shape.size(), attrs);
    };
    return schema;
    return schema;
}

OpSchemaRegistry &default_op_schema_registry() {
    static OpSchemaRegistry reg;
    static bool init = false;
    if (!init) {
        reg.register_schema(make_contract_schema());
        reg.register_schema(make_elementwise_schema());
        reg.register_schema(make_reduce_schema());
        init = true;
    }
    return reg;
}

} // namespace mk
