// Host-only validation of real fused schemas, tiling ABI and graph edges.
#include <cassert>
#include <array>
#include <iostream>
#include "blade.h"
#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"

static void check(const char *home, int64_t tokens, int64_t topk, bool dump, bool skip,
                  int64_t depth = 2, int64_t gateN = 256, int64_t downN = 256) {
    using namespace mk;
    GraphBuilder gb;
    constexpr int64_t experts = 256, hidden = 6144, intermediate = 256;
    const int64_t m = tokens * topk;
    auto x = gb.tensor("x", {m, hidden}, DType::FP8_E4M3);
    auto scale = gb.tensor("scale", {m, hidden / 64, 2}, DType::FP8_E8M0);
    auto groups = gb.tensor("groups", {experts}, DType::I64);
    auto active = gb.tensor("active", {experts + 1}, DType::I32);
    auto w13 = gb.tensor("w13", {experts, hidden / 32, intermediate * 2 / 16, 16, 32}, DType::U8);
    auto s13 = gb.tensor("s13", {experts, intermediate * 2, hidden / 64, 2}, DType::FP8_E8M0);
    auto w2 = gb.tensor("w2", {experts, intermediate / 32, hidden / 16, 16, 32}, DType::U8);
    auto s2 = gb.tensor("s2", {experts, hidden, intermediate / 64, 2}, DType::FP8_E8M0);
    auto rowMap = gb.tensor("rowMap", {m}, DType::I32);
    auto ids = gb.tensor("ids", {tokens, topk}, DType::I32);
    auto weights = gb.tensor("weights", {tokens, topk}, DType::F32);
    auto residual = gb.tensor("residual", {skip ? tokens : 0, hidden}, DType::BF16);
    OpAttributes attrs;
    attrs.items["fused_tile_count"] = int64_t{32};
    attrs.items["dump_intermediates"] = int64_t{dump};
    attrs.items["routed_scale"] = 2.5;
    attrs.items["pipeline_depth"] = depth;
    attrs.items["fused_tile_n"] = gateN;
    auto up = ops::tiled_grouped_matmul_gateup_swiglu_ub_w4a8(
        attrs, x, w13, groups, scale, s13, active, active);
    attrs.items["fused_tile_n"] = downN;
    ops::tiled_grouped_matmul_finalize_ub_w4a8(
        attrs, up[1], w2, groups, up[2], s2, active, up[4], rowMap, ids, weights, residual);
    CompileOptions options;
    options.mega_kernel_home = home;
    options.enableCache = false;
    options.enableOpOpt = false;
    options.enableTileOpt = false;
    auto plan = LaunchPlanner().buildLaunchPlan(gb.buildOpGraph(), options);
    assert(plan.opHandles.size() == 2);
    assert(plan.ctx.ops[0].totalTiles == 32 && plan.ctx.ops[1].totalTiles == 32);
    const auto *args = plan.opHandles[1].tilingDataAs<GroupedMatmulFusedArgs>();
    assert(args->m == m && args->k == intermediate && args->n == hidden);
    assert(args->topk == topk && args->routedScale == 2.5f);
    assert(args->dumpIntermediates == dump && args->hasSkip == skip);
    assert(args->pipelineDepth == depth && args->tileN == downN);
    assert(plan.opHandles[0].tilingDataAs<GroupedMatmulFusedArgs>()->tileN == gateN);
    bool edges[32][32]{};
    for (const auto &edge : plan.tileGraph.edges) {
        const auto &src = plan.tileGraph.nodes[edge.src];
        const auto &dst = plan.tileGraph.nodes[edge.dst];
        if (src.opId == 0 && dst.opId == 1) edges[dst.tileId][src.tileId] = true;
    }
    for (const auto &lane : edges) for (bool dependency : lane) assert(dependency);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    for (int64_t tokens : {1, 3, 9}) {
        for (bool dump : {false, true}) {
            for (bool skip : {false, true}) check(argv[1], tokens, 8, dump, skip);
        }
    }
    bool rejected = false;
    try { check(argv[1], 1, 17, false, false); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
    for (int64_t depth : {1, 2}) {
        for (int64_t gateN : {128, 256}) {
            for (int64_t downN : {128, 256, 512})
                check(argv[1], 8, 8, false, true, depth, gateN, downN);
        }
    }
    for (auto invalid : {std::array<int64_t, 3>{0, 256, 256}, {3, 256, 256},
                         {2, 512, 256}, {2, 256, 384}}) {
        bool failed = false;
        try { check(argv[1], 8, 8, false, true, invalid[0], invalid[1], invalid[2]); }
        catch (const std::invalid_argument &) { failed = true; }
        assert(failed);
    }
    std::cout << "UB fusion schemas, routing ABI, dump flags and all-producer dependencies passed\n";
}
