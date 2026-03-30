#pragma once

#include "atrt/graph/graph.h"

namespace mk {

struct OpGraphOptimizeOptions {
    bool enableTransitiveReduction{true};
};

void optimizeOpGraph(OpGraph &g, const OpGraphOptimizeOptions &opts = {});

} // namespace mk
