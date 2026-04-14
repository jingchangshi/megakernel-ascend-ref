#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/graph/op_public.h"
#include "atrt/graph/tensor.h"

namespace mk {

struct OpResult {
    int opId;
    std::vector<int> outputs;
    int output(size_t idx = 0) const { return outputs.at(idx); }
    operator int() const { return outputs.at(0); }
};

struct OpGraph {
    std::vector<Tensor> tensors;
    std::vector<OpNode> ops;
    std::vector<int> inputs;
    std::vector<int> outputs;

    const Tensor &tensor(int id) const { return tensors.at(static_cast<size_t>(id)); }
    const OpNode &op(int id) const { return ops.at(static_cast<size_t>(id)); }
};

class GraphBuilder {
public:
    GraphBuilder();

    int addTensor(const std::string &name, const TensorDesc &desc);
    OpResult addOp(const std::string &type, const std::string &name,
        const std::vector<int> &inputs,
        const std::vector<int> &outputs,
        const OpAttributes &attrs = {});

    OpResult addOpWithShapeInfer(const std::string &opType, const std::string &name,
        const std::vector<int> &inputs,
        const OpAttributes &attrs = {});

    int getOutputFromOpId(int opId, size_t idx = 0) const;
    int getInputFromOpId(int opId, size_t idx = 0) const;

    void setGraphInputs(const std::vector<int> &graphInputs);
    void setGraphOutputs(const std::vector<int> &graphInputs);

    OpGraph buildOpGraph() const;

private:
    OpGraph g_;
    std::unordered_map<std::string, int> tensorIdByName_;
};

} // namespace mk
