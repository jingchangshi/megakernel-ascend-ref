#include "tiling/tile_partition_private.h"
#include "../registry/op_registry_private.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace mk {

namespace {

void validatePositive(const std::vector<int64_t> &values, const char *label) {
    for (auto v : values) {
        if (v <= 0) {
            throw std::runtime_error(std::string(label) + " must be positive");
        }
    }
}

std::vector<std::vector<TileSpan>> buildRegularSpans(
    const std::vector<int64_t> &extents,
    const std::vector<int64_t> &tileSizes) {
    std::vector<std::vector<TileSpan>> spansByDim(extents.size());
    for (size_t i = 0; i < extents.size(); ++i) {
        const int64_t ext = extents[i];
        const int64_t tile = tileSizes[i];
        for (int64_t off = 0; off < ext; off += tile) {
            spansByDim[i].push_back(TileSpan{off, std::min(tile, ext - off)});
        }
    }
    return spansByDim;
}

std::vector<std::vector<TileSpan>> buildIrregularSpans(
    const std::vector<int64_t> &extents,
    const std::vector<std::vector<int64_t>> &splitsByDim) {
    std::vector<std::vector<TileSpan>> spansByDim(extents.size());
    for (size_t i = 0; i < extents.size(); ++i) {
        int64_t off = 0;
        for (auto splitSize : splitsByDim[i]) {
            if (splitSize <= 0) {
                throw std::runtime_error("irregular split size must be positive");
            }
            int64_t actual = std::min(splitSize, extents[i] - off);
            if (actual <= 0) break;
            spansByDim[i].push_back(TileSpan{off, actual});
            off += actual;
        }
        if (spansByDim[i].empty()) {
            spansByDim[i].push_back(TileSpan{0, extents[i]});
        }
    }
    return spansByDim;
}

TilePartitionPlan buildFromSpans(
    const std::vector<std::vector<TileSpan>> &spansByDim,
    TilePartitionSpace space) {
    TilePartitionPlan plan;
    plan.space = space;

    if (spansByDim.empty()) {
        plan.tiles.push_back(TileDescriptor{});
        return plan;
    }

    const size_t rank = spansByDim.size();
    std::function<void(size_t, TileDescriptor &)> walk =
        [&](size_t dim, TileDescriptor &current) {
            if (dim == rank) {
                plan.tiles.push_back(current);
                return;
            }
            for (const auto &span : spansByDim[dim]) {
                current.spans[dim] = span;
                walk(dim + 1, current);
            }
        };

    TileDescriptor seed;
    seed.spans.resize(rank);
    walk(0, seed);
    return plan;
}

} // namespace

TilePartitionPlan makeRegularPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<int64_t> &tileSizes) {
    if (dimExtents.size() != tileSizes.size()) {
        throw std::runtime_error("dimExtents/tileSizes size mismatch");
    }
    validatePositive(dimExtents, "dimExtents");
    validatePositive(tileSizes, "tileSizes");
    auto spans = globalOpRegistry().isTritonFlag() ?
        globalOpRegistry().getTileSpan() : buildRegularSpans(dimExtents, tileSizes);
    return buildFromSpans(spans, TilePartitionSpace::Regular);
}

TilePartitionPlan makeIrregularPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<std::vector<int64_t>> &splitsByDim) {
    if (dimExtents.size() != splitsByDim.size()) {
        throw std::runtime_error("dimExtents/splitsByDim size mismatch");
    }
    validatePositive(dimExtents, "dimExtents");
    auto spans = buildIrregularSpans(dimExtents, splitsByDim);
    return buildFromSpans(spans, TilePartitionSpace::Irregular);
}

TilePartitionPlan makeRepeatedPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<int64_t> &tileSizes,
    uint32_t repeat)
{
    if (repeat == 0) {
        throw std::runtime_error("repeated partition repeat must be positive");
    }
    if (dimExtents.size() != tileSizes.size()) {
        throw std::runtime_error("dimExtents/tileSizes size mismatch");
    }
    validatePositive(dimExtents, "dimExtents");
    validatePositive(tileSizes, "tileSizes");

    auto physical = buildFromSpans(
        buildRegularSpans(dimExtents, tileSizes), TilePartitionSpace::Repeated);
    std::vector<TileDescriptor> expanded;
    expanded.reserve(physical.tiles.size() * static_cast<size_t>(repeat));
    for (const auto &tile : physical.tiles) {
        for (uint32_t r = 0; r < repeat; ++r) {
            expanded.push_back(tile);
        }
    }
    physical.tiles = std::move(expanded);
    return physical;
}

} // namespace mk
