#include "atrt/graph/graph.h"

#include <stdexcept>

#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"

namespace mk {

GraphBuilder::GraphBuilder() = default;

int GraphBuilder::addTensor(const std::string &name, const TensorDesc &desc) {
    if (tensorIdByName_.find(name) != tensorIdByName_.end()) {
        throw std::runtime_error("duplicate tensor name in graph builder: " + name);
    }
    int id = static_cast<int>(g_.tensors.size());
    Tensor t;
    t.id = id;
    t.name = name;
    t.desc = desc;
    if (t.desc.stride.empty()) {
        t.desc.stride = TensorDesc::defaultStride(t.desc.shape, t.desc.layout);
    }
    g_.tensors.push_back(t);
    tensorIdByName_.emplace(name, id);
    return id;
}

OpResult GraphBuilder::addOp(const std::string &type, const std::string &name,
    const std::vector<int> &inputs,
    const std::vector<int> &outputs,
    const OpAttributes &attrs) {
    const auto *entry = globalOpRegistry().find(type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + type);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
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
    return OpResult{id, outputs};
}

OpResult GraphBuilder::addOpWithShapeInfer(const std::string &opType, const std::string &name,
    const std::vector<int> &inputs,
    const OpAttributes &attrs) {
    std::vector<TensorDesc> inputDescs;
    inputDescs.reserve(inputs.size());
    for (int tid : inputs) {
        inputDescs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }

    const auto *entry = globalOpRegistry().find(opType);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + opType);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + opType + ")");
    }

    std::vector<TensorDesc> outs;
    if (!schema->inferOutputs) {
        throw std::runtime_error("schema missing inferOutputs for op type: " + opType);
    }
    outs = schema->inferOutputs(inputDescs, attrs);

    std::vector<int> outputIds;
    outputIds.reserve(outs.size());
    int id = static_cast<int>(g_.ops.size());

    for (size_t i = 0; i < outs.size(); ++i) {
        std::string oname = name + std::to_string(id) + ".out";
        if (i > 0)
            oname += std::to_string(i);
        outputIds.push_back(addTensor(oname, outs[i]));
    }

    OpNode op;
    op.id = id;
    op.type = opType;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputIds;
    op.attrs = attrs;

    g_.ops.push_back(op);
    return OpResult{id, outputIds};
}

int GraphBuilder::getOutputFromOpId(int opId, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.outputs.at(idx);
}

int GraphBuilder::getInputFromOpId(int opId, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.inputs.at(idx);
}

void GraphBuilder::setGraphInputs(const std::vector<int> &graphInputs) {
    g_.inputs = graphInputs;
}

void GraphBuilder::setGraphOutputs(const std::vector<int> &graphOutputs) {
    g_.outputs = graphOutputs;
}

OpGraph GraphBuilder::buildOpGraph() const { return g_; }

} // namespace mk
