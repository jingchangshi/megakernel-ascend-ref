#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/common/types.h"
#include "atrt/graph/tensor.h"
#include "graph/op_ir.h"

namespace mk {

using InferOutputsFn = std::function<std::vector<TensorDesc>(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs)>;
using TileOpSpecFn = std::function<TileOpSpec(
    const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs)>;

struct OpSchema {
    std::string category;
    InferOutputsFn inferOutputs;
    TileOpSpecFn tileOpSpec;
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

} // namespace mk
