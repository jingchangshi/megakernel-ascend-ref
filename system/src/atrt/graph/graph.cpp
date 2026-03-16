#include "atrt/graph/graph.h"

#include <stdexcept>

#include "atrt/registry/op_registry.h"
#include "atrt/registry/op_schema.h"

namespace mk {

GraphBuilder::GraphBuilder() = default;

int GraphBuilder::add_tensor(const std::string &name, const TensorDesc &desc) {
    int id = static_cast<int>(g_.tensors.size());
    Tensor t;
    t.id = id;
    t.name = name;
    t.desc = desc;
    if (t.desc.stride.empty()) {
        t.desc.stride = TensorDesc::default_stride(t.desc.shape, t.desc.layout);
    }
    g_.tensors.push_back(t);
    return id;
}

int GraphBuilder::add_op(const std::string &type, const std::string &name,
    const std::vector<int> &inputs,
    const std::vector<int> &outputs,
    const OpAttributes &attrs) {
    const auto *entry = global_op_registry().find(type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + type);
    }
    const auto *schema = default_op_schema_registry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + type + ")");
    }

    int id = static_cast<int>(g_.ops.size());
    OpNode op;
    op.id = id;
    op.type = type;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputs;
    op.attrs = attrs;

    g_.ops.push_back(op);
    return id;
}

int GraphBuilder::add_op_auto(const std::string &op_type, const std::string &name,
    const std::vector<int> &inputs,
    const OpAttributes &attrs) {
    std::vector<TensorDesc> input_descs;
    input_descs.reserve(inputs.size());
    for (int tid : inputs) {
        input_descs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }

    const auto *entry = global_op_registry().find(op_type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + op_type);
    }
    const auto *schema = default_op_schema_registry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + op_type + ")");
    }

    std::vector<TensorDesc> outs;
    if (!schema->infer_outputs) {
        throw std::runtime_error("schema missing infer_outputs for op type: " + op_type);
    }
    outs = schema->infer_outputs(input_descs, attrs);

    std::vector<int> output_ids;
    output_ids.reserve(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        std::string oname = name + ".out";
        if (i > 0)
            oname += std::to_string(i);
        output_ids.push_back(add_tensor(oname, outs[i]));
    }

    int id = static_cast<int>(g_.ops.size());
    OpNode op;
    op.id = id;
    op.type = op_type;
    op.name = name;
    op.inputs = inputs;
    op.outputs = output_ids;
    op.attrs = attrs;

    g_.ops.push_back(op);
    return id;
}

int GraphBuilder::op_output(int op_id, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(op_id));
    return op.outputs.at(idx);
}

int GraphBuilder::op_input(int op_id, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(op_id));
    return op.inputs.at(idx);
}

OpGraph GraphBuilder::build() const { return g_; }

} // namespace mk
