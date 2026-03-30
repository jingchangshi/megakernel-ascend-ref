#include "tiling/partition_private.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

#include "tiling/affine_utils_private.h"

namespace mk {

namespace {

void validateTileSizes(
    const std::vector<int64_t> &tileSizes,
    size_t expected,
    const std::string &category) {
    if (tileSizes.size() != expected) {
        throw std::runtime_error("tileSizes size mismatch for category: " + category +
                                 " got=" + std::to_string(tileSizes.size()) +
                                 " expected=" + std::to_string(expected));
    }
    for (auto size : tileSizes) {
        if (size <= 0) {
            throw std::runtime_error("tileSizes must be positive for category: " + category);
        }
    }
}

void validatePositiveExtents(
    const std::vector<int64_t> &extents, const std::string &category) {
    for (auto extent : extents) {
        if (extent <= 0) {
            throw std::runtime_error(
                "partition extents must be positive for category: " + category);
        }
    }
}

std::vector<std::vector<TileSpan>> buildAxisSpans(const std::vector<int64_t> &extents,
    const std::vector<int32_t> &tileLoops,
    const std::vector<int64_t> &tileSizes) {
    std::vector<std::vector<TileSpan>> spansByLoop(tileLoops.size());
    for (size_t i = 0; i < tileLoops.size(); ++i) {
        const int32_t loop = tileLoops[i];
        const int64_t extent = extents[static_cast<size_t>(loop)];
        const int64_t tile = tileSizes[i];
        for (int64_t off = 0; off < extent; off += tile) {
            spansByLoop[i].push_back(TileSpan{off, std::min<int64_t>(tile, extent - off)});
        }
    }
    return spansByLoop;
}

} // namespace

TilePartitionPlan makeRegularLoopPartition(const std::vector<int64_t> &loopBounds,
    const std::vector<int32_t> &tileLoops,
    const std::vector<int64_t> &tileSizes) {
    TilePartitionPlan plan;
    plan.space = TilePartitionSpace::LoopSpace;

    if (loopBounds.empty()) {
        plan.tiles.push_back(TileDescriptor{});
        return plan;
    }

    validatePositiveExtents(loopBounds, "regularLoopPartition");
    if (!tileLoops.empty()) {
        validateTileSizes(tileSizes, tileLoops.size(), "regularLoopPartition");
    }

    TileDescriptor full;
    full.spans.resize(loopBounds.size());
    for (size_t i = 0; i < loopBounds.size(); ++i) {
        full.spans[i] = TileSpan{0, loopBounds[i]};
    }

    if (tileLoops.empty()) {
        plan.tiles.push_back(full);
        return plan;
    }

    auto spansByLoop = buildAxisSpans(loopBounds, tileLoops, tileSizes);
    std::function<void(size_t, TileDescriptor &)> walk = [&](size_t axis, TileDescriptor &current) {
        if (axis == tileLoops.size()) {
            plan.tiles.push_back(current);
            return;
        }
        const int32_t loop = tileLoops[axis];
        for (const auto &span : spansByLoop[axis]) {
            current.spans[static_cast<size_t>(loop)] = span;
            walk(axis + 1, current);
        }
    };

    TileDescriptor current = full;
    walk(0, current);
    return plan;
}

TilePartitionPlan makeCoarsePartition() {
    TilePartitionPlan plan;
    plan.space = TilePartitionSpace::Coarse;
    plan.tiles.push_back(TileDescriptor{});
    return plan;
}

TilePartitionPlan partitionTileOp(const TilePartitionContext &ctx) {
    std::vector<int64_t> tileSizes = ctx.tileSizes;
    if (tileSizes.empty()) {
        tileSizes = defaultTileSizesForRank(ctx.tileLoops.size());
    }
    return makeRegularLoopPartition(ctx.loopBounds, ctx.tileLoops, tileSizes);
}

} // namespace mk
