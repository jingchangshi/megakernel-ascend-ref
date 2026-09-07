// CPU-only regression: exercise the real tiling functions and graph lowering.
#include <cassert>
#include <iostream>
#include "blade.h"
#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"
#include "swiglu_group_quant/register/register_swiglu_group_quant.h"

static void check(int64_t experts, int64_t width, const char *megaHome) {
    using namespace mk;
    GraphBuilder gb;
    auto x = gb.tensor("x", {16, 256}, DType::FP8_E4M3);
    auto upW = gb.tensor("upW", {experts, 8, 32, 16, 32}, DType::U8);
    auto downW = gb.tensor("downW", {experts, 8, 16, 16, 32}, DType::U8);
    auto groups = gb.tensor("groups", {experts}, DType::I64);
    auto ready = gb.tensor("ready", {experts}, DType::I64);
    auto scale = gb.tensor("scale", {16, 4, 2}, DType::FP8_E8M0);
    auto upScale = gb.tensor("upScale", {experts, 512, 4, 2}, DType::FP8_E8M0);
    auto downScale = gb.tensor("downScale", {experts, 256, 4, 2}, DType::FP8_E8M0);
    OpAttributes attrs;
    if (width != 0) attrs.items["experts_per_tile"] = width;
    auto up = ops::tiled_grouped_matmul_gateup_w4a8(attrs, x, upW, groups, scale, upScale, ready);
    auto act = ops::swiglu_group_quant(attrs, up[0], groups, up[1]);
    auto down = ops::tiled_grouped_matmul_down_w4a8(attrs, act[0], downW, groups, act[1], downScale, act[3]);
    CompileOptions options;
    options.enableCache = false;
    options.enableOpOpt = false;
    options.enableTileOpt = false;
    options.mega_kernel_home = megaHome;
    auto plan = LaunchPlanner().buildLaunchPlan(gb.buildOpGraph(), options);
    const int64_t effective = std::min(experts, width == 0 ? 1 : width);
    const uint32_t count = (experts + effective - 1) / effective;
    assert(plan.opHandles.size() == 3);
    assert(plan.tileGraph.nodes.size() == 3 * count);
    for (size_t op = 0; op < 3; ++op) {
        assert(plan.ctx.ops[op].totalTiles == count);
    }
    assert(plan.opHandles[0].tilingDataAs<operators::GroupedMatmulOpArgs>()->expertsPerTile == effective);
    assert(plan.opHandles[1].tilingDataAs<operators::SwigluGroupQuantOpArgs>()->expertsPerTile == effective);
    assert(plan.opHandles[2].tilingDataAs<operators::GroupedMatmulOpArgs>()->expertsPerTile == effective);
    // Every consumer must wait for the matching expert range, without
    // introducing all-to-all edges between adjacent MoE stages.
    uint32_t chainEdges = 0;
    for (const auto &edge : plan.tileGraph.edges) {
        const auto &src = plan.tileGraph.nodes[edge.src];
        const auto &dst = plan.tileGraph.nodes[edge.dst];
        if (src.opId + 1 == dst.opId) {
            assert(src.tileId == dst.tileId);
            ++chainEdges;
        }
    }
    assert(chainEdges == 2 * count);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    for (int64_t experts : {1, 7, 256}) {
        for (int64_t width : {0, 1, 2, 3, 4, 8, 512}) check(experts, width, argv[1]);
    }
    bool rejected = false;
    try { check(7, -1, argv[1]); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
    std::cout << "MoE expert tile counts, tail groups, and dependency edges passed\n";
}
