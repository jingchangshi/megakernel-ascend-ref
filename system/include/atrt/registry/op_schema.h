#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "atrt/common/types.h"
#include "atrt/graph/op.h"
#include "atrt/graph/tensor.h"

namespace mk {

using InferOutputsFn = std::function<std::vector<TensorDesc>(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs)>;
using LinalgSpecFn = std::function<LinalgOpInfo(
    const std::vector<TensorDesc> &inputs,
    const OpAttributes &attrs)>;

struct OpSchema {
    std::string category; // e.g. "contract", "elementwise", "reduce"
    InferOutputsFn infer_outputs;
    // Optional linalg-style iterator + indexing maps for dependency construction.
    LinalgSpecFn linalg_spec;
};

class OpSchemaRegistry {
public:
    void register_schema(const OpSchema &schema);
    const OpSchema *find(const std::string &category) const;

private:
    std::unordered_map<std::string, OpSchema> map_;
};

OpSchemaRegistry &default_op_schema_registry();

} // namespace mk
