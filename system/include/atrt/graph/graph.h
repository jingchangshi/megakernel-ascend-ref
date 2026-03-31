#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/graph/op_public.h"
#include "atrt/graph/tensor.h"

namespace mk {

struct OpGraph {
    std::vector<Tensor> tensors;
    std::vector<OpNode> ops;

    const Tensor &tensor(int id) const { return tensors.at(static_cast<size_t>(id)); }
    const OpNode &op(int id) const { return ops.at(static_cast<size_t>(id)); }
};

class GraphBuilder {
public:
    GraphBuilder();

    int addTensor(const std::string &name, const TensorDesc &desc);
    int addOp(const std::string &type, const std::string &name,
        const std::vector<int> &inputs,
        const std::vector<int> &outputs,
        const OpAttributes &attrs = {});

    int addOpWithShapeInfer(const std::string &opType, const std::string &name,
        const std::vector<int> &inputs,
        const OpAttributes &attrs = {});

    int getOutputFromOpId(int opId, size_t idx = 0) const;
    int getInputFromOpId(int opId, size_t idx = 0) const;

    OpGraph buildOpGraph() const;

private:
    OpGraph g_;
    std::unordered_map<std::string, int> tensorIdByName_;
};

} // namespace mk
