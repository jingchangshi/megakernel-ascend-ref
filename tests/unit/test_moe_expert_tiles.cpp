// CPU-only regression: exercise the real tiling functions and graph lowering.
#include <cassert>
#include <algorithm>
#include <iostream>
#include <vector>
#include "blade.h"
#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"
#include "swiglu_group_quant/register/register_swiglu_group_quant.h"

static void check(int64_t experts, int64_t requestedTiles, const char *megaHome) {
    using namespace mk;
    GraphBuilder gb;
    auto x = gb.tensor("x", {16, 256}, DType::FP8_E4M3);
    auto upW = gb.tensor("upW", {experts, 8, 32, 16, 32}, DType::U8);
    auto downW = gb.tensor("downW", {experts, 8, 16, 16, 32}, DType::U8);
    auto groups = gb.tensor("groups", {experts}, DType::I64);
    auto ready = gb.tensor("ready", {experts}, DType::I64);
    auto active = gb.tensor("active", {experts + 1}, DType::I32);
    auto scale = gb.tensor("scale", {16, 4, 2}, DType::FP8_E8M0);
    auto upScale = gb.tensor("upScale", {experts, 512, 4, 2}, DType::FP8_E8M0);
    auto downScale = gb.tensor("downScale", {experts, 256, 4, 2}, DType::FP8_E8M0);
    OpAttributes attrs;
    if (requestedTiles != 0) attrs.items["expert_tile_count"] = requestedTiles;
    auto up = ops::tiled_grouped_matmul_gateup_w4a8(attrs, x, upW, groups, scale, upScale, active, ready);
    auto act = ops::swiglu_group_quant(attrs, up[0], groups, up[1]);
    auto down = ops::tiled_grouped_matmul_down_w4a8(attrs, act[0], downW, groups, act[1], downScale, active, act[3]);
    CompileOptions options;
    options.enableCache = false;
    options.enableOpOpt = false;
    options.enableTileOpt = false;
    options.mega_kernel_home = megaHome;
    auto plan = LaunchPlanner().buildLaunchPlan(gb.buildOpGraph(), options);
    const int64_t effective = std::min(experts, requestedTiles == 0 ? 32 : requestedTiles);
    const uint32_t count = static_cast<uint32_t>(effective);
    assert(plan.opHandles.size() == 3);
    assert(plan.tileGraph.nodes.size() == 3 * count);
    for (size_t op = 0; op < 3; ++op) {
        assert(plan.ctx.ops[op].totalTiles == count);
    }
    assert(plan.opHandles[0].tilingDataAs<operators::GroupedMatmulOpArgs>()->expertTileCount == effective);
    assert(plan.opHandles[1].tilingDataAs<operators::SwigluGroupQuantOpArgs>()->expertTileCount == effective);
    assert(plan.opHandles[2].tilingDataAs<operators::GroupedMatmulOpArgs>()->expertTileCount == effective);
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

static void checkNSplit(const char *megaHome, bool fusedUp, bool optimize, int64_t upLanes) {
    using namespace mk;
    GraphBuilder gb;
    auto x = gb.tensor("x", {8, 256}, DType::FP8_E4M3);
    auto upW = gb.tensor("upW", {256, 8, 32, 16, 32}, DType::U8);
    auto downW = gb.tensor("downW", {256, 8, 16, 16, 32}, DType::U8);
    auto groups = gb.tensor("groups", {256}, DType::I64);
    auto active = gb.tensor("active", {257}, DType::I32);
    auto scale = gb.tensor("scale", {8, 4, 2}, DType::FP8_E8M0);
    auto upScale = gb.tensor("upScale", {256, 512, 4, 2}, DType::FP8_E8M0);
    auto downScale = gb.tensor("downScale", {256, 256, 4, 2}, DType::FP8_E8M0);
    OpAttributes upAttrs, downAttrs;
    upAttrs.items["expert_tile_count"] = upLanes;
    downAttrs.items["expert_tile_count"] = int64_t{32};
    if (fusedUp) {
        auto up = ops::tiled_grouped_matmul_gateup_swiglu_w4a8(
            upAttrs, x, upW, groups, scale, upScale, active, groups);
        ops::tiled_grouped_matmul_down_nsplit_w4a8(
            downAttrs, up[1], downW, groups, up[2], downScale, active, up[4]);
    } else {
        auto up = ops::tiled_grouped_matmul_gateup_w4a8(
            upAttrs, x, upW, groups, scale, upScale, active, groups);
        auto act = ops::swiglu_group_quant(upAttrs, up[0], groups, up[1]);
        ops::tiled_grouped_matmul_down_nsplit_w4a8(
            downAttrs, act[0], downW, groups, act[1], downScale, active, act[3]);
    }
    CompileOptions options;
    options.enableCache = false;
    options.enableOpOpt = optimize;
    options.enableTileOpt = optimize;
    options.mega_kernel_home = megaHome;
    auto plan = LaunchPlanner().buildLaunchPlan(gb.buildOpGraph(), options);
    const uint32_t producer = fusedUp ? 0 : 1;
    assert(plan.ctx.ops[producer].totalTiles == upLanes);
    assert(plan.ctx.ops[producer + 1].totalTiles == 32);
    std::vector<std::vector<bool>> dependencies(32, std::vector<bool>(upLanes, false));
    std::vector<std::vector<uint32_t>> parents(plan.tileGraph.nodes.size());
    for (const auto &edge : plan.tileGraph.edges) {
        parents[edge.dst].push_back(edge.src);
    }
    // The optimizer may replace all-to-all edges with a virtual join. Check
    // reachability so both direct and optimized synchronization are covered.
    for (uint32_t index = 0; index < plan.tileGraph.nodes.size(); ++index) {
        const auto &dst = plan.tileGraph.nodes[index];
        if (dst.opId != producer + 1) continue;
        std::vector<uint32_t> pending{index};
        std::vector<bool> visited(plan.tileGraph.nodes.size(), false);
        while (!pending.empty()) {
            const auto current = pending.back();
            pending.pop_back();
            if (visited[current]) continue;
            visited[current] = true;
            const auto &src = plan.tileGraph.nodes[current];
            if (src.opId == producer) dependencies[dst.tileId][src.tileId] = true;
            for (auto parent : parents[current]) pending.push_back(parent);
        }
    }
    // Every down lane can choose any expert: all producers must complete.
    for (const auto &lane : dependencies) {
        for (bool ready : lane) assert(ready);
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    for (bool fusedUp : {false, true}) {
        for (bool optimize : {false, true}) {
            for (int64_t upLanes : {8, 32}) checkNSplit(argv[1], fusedUp, optimize, upLanes);
        }
    }
    for (int64_t experts : {1, 7, 256}) {
        for (int64_t tiles : {0, 1, 2, 3, 4, 8, 32, 512}) check(experts, tiles, argv[1]);
    }
    bool rejected = false;
    try { check(7, -1, argv[1]); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
    // Runtime striping covers each active expert exactly once and differs by
    // at most one expert between the 32 AICore lanes.
    for (uint32_t active : {1U, 8U, 31U, 32U, 33U, 64U, 255U}) {
        const uint32_t tiles = std::min(active, 32U);
        std::vector<uint32_t> seen(active, 0), work(tiles, 0);
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            for (uint32_t ordinal = tile; ordinal < active; ordinal += tiles) {
                ++seen[ordinal];
                ++work[tile];
            }
        }
        for (uint32_t count : seen) assert(count == 1);
        const auto bounds = std::minmax_element(work.begin(), work.end());
        assert(*bounds.second - *bounds.first <= 1);
    }
    std::cout << "MoE 32-lane expert striping and dependency edges passed\n";
}
