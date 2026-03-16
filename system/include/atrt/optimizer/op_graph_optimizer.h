#pragma once

#include "atrt/graph/graph.h"

namespace mk {

struct OpGraphOptimizeOptions {
    bool enable_transitive_reduction{true};
};

void optimize_op_graph(OpGraph &g, const OpGraphOptimizeOptions &opts = {});

} // namespace mk
