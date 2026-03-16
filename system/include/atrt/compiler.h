#pragma once

#include <type_traits>
#include <utility>

#include "atrt/graph_cache.h"
#include "atrt/graph/graph.h"
#include "atrt/runtime/launch_plan.h"

namespace mk {

struct CompileOptions {
    bool enable_cache{true};
    bool enable_op_opt{true};
    bool enable_tile_opt{true};
};

class Compiler {
public:
    explicit Compiler(GraphCache *cache = nullptr);

    LaunchPlan compile(OpGraph g, const CompileOptions &opts = {});

    template <class Ctx = CbCtxBase>
    LaunchPlanWithCtx<Ctx> compile_with_ctx(OpGraph g, const CompileOptions &opts = {}) {
        static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
        static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
        LaunchPlan plan = compile(std::move(g), opts);
        LaunchPlanWithCtx<Ctx> out;
        static_cast<LaunchPlan &>(out) = std::move(plan);
        out.bind_ctx_host();
        return out;
    }

    GraphCache *cache_{nullptr};
};

} // namespace mk
