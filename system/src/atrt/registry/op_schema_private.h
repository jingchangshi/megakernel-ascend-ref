#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/common/types.h"
#include "atrt/graph/op_public.h"
#include "atrt/graph/tensor.h"
#include "atrt/graph/tile_spec.h"

namespace mk {

using InferOutputsFn = std::function<std::vector<TensorDesc>(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs)>;
using InferWorkspacesFn = std::function<std::vector<TensorDesc>(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs)>;
using TileSpecFn = std::function<OpTileSpec(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs)>;

struct OpSchema {
    std::string category;
    std::vector<std::string> workspaceNames;
    InferOutputsFn inferOutputs;
    InferWorkspacesFn inferWorkspaces;
    TileSpecFn tileSpec;
    bool coarse{false};
};

class OpSchemaRegistry {
public:
    void registerSchema(const OpSchema &schema);
    const OpSchema *find(const std::string &category) const;
    uint64_t version() const { return version_; }

private:
    std::unordered_map<std::string, OpSchema> map_;
    uint64_t version_{0};
};

OpSchemaRegistry &defaultOpSchemaRegistry();

OpTileSpec makeElementwiseOpTileSpec(
    const std::vector<std::string> &outputNames,
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs);

} // namespace mk
