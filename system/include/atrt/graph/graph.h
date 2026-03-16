#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/graph/op.h"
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

    int add_tensor(const std::string &name, const TensorDesc &desc);
    int add_op(const std::string &type, const std::string &name,
        const std::vector<int> &inputs,
        const std::vector<int> &outputs,
        const OpAttributes &attrs = {});

    int add_op_auto(const std::string &op_type, const std::string &name,
        const std::vector<int> &inputs,
        const OpAttributes &attrs = {});

    int op_output(int op_id, size_t idx = 0) const;
    int op_input(int op_id, size_t idx = 0) const;

    OpGraph build() const;

private:
    OpGraph g_;
};

} // namespace mk
