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
    std::unordered_map<int, std::vector<uint8_t>> tensorInitData;

    const Tensor &tensor(int id) const { return tensors.at(static_cast<size_t>(id)); }
    const OpNode &op(int id) const { return ops.at(static_cast<size_t>(id)); }
};

struct FusionOptions {
    uint32_t numCores{24};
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
        const OpAttributes &attrs = {},
        MemoryPool outputMemoryPool = MemoryPool::Recyclable);

    void fuseOps(const std::vector<int> &opIds, const FusionOptions &opts = {});

    int getOutputFromOpId(int opId, size_t idx = 0) const;
    int getInputFromOpId(int opId, size_t idx = 0) const;

    OpGraph buildOpGraph();

private:
    struct FusionGroup {
        std::vector<int> opIds;
        FusionOptions opts;
    };

    OpGraph g_;
    std::unordered_map<std::string, int> tensorIdByName_;
    std::vector<FusionGroup> fusionGroups_;
};

} // namespace mk
