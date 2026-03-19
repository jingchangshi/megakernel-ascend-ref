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

    template <class Ctx = CbCtxBase>
    LaunchPlan<Ctx> compile(OpGraph g, const CompileOptions &opts = {}) {
        static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
        static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");
        LaunchPlan<> plan = compile_base(std::move(g), opts);
        if constexpr (std::is_same_v<Ctx, CbCtxBase>) {
            return plan;
        }

        LaunchPlan<Ctx> out;
        out.tile_graph = std::move(plan.tile_graph);
        out.memory_plan = std::move(plan.memory_plan);
        out.op_handles = std::move(plan.op_handles);
        out.tile_op_io_by_op = std::move(plan.tile_op_io_by_op);
        out.serialized_cb_ctx = std::move(plan.serialized_cb_ctx);
        out.bind_ctx_from_serialized_cb_ctx();
        return out;
    }

private:
    GraphCache *cache_{nullptr};
    LaunchPlan<> compile_base(OpGraph g, const CompileOptions &opts);
};

} // namespace mk
