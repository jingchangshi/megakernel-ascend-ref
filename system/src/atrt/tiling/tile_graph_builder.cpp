#include "tiling/tile_graph_builder_private.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mk {

namespace {

struct OpEdge {
    int src;
    int dst;
};

struct Interval {
    int64_t lo{0};
    int64_t hi{0};
};

static std::vector<OpEdge> buildOpEdges(const OpGraph &g) {
    std::unordered_map<int, int> producer;
    for (const auto &op : g.ops) {
        for (int tid : op.outputs) {
            producer[tid] = op.id;
        }
    }
    std::vector<OpEdge> edges;
    for (const auto &op : g.ops) {
        for (int tid : op.inputs) {
            auto it = producer.find(tid);
            if (it != producer.end() && it->second != op.id) {
                edges.push_back(OpEdge{it->second, op.id});
            }
        }
    }
    return edges;
}

static void connectFull(uint32_t srcStart, uint32_t srcCount,
    uint32_t dstStart, uint32_t dstCount,
    EdgeOrigin origin,
    TileGraph &tg,
    uint64_t maxEdges,
    const std::string &reason = {}) {
    const uint64_t total =
        static_cast<uint64_t>(srcCount) * static_cast<uint64_t>(dstCount);
    if (total > maxEdges && !reason.empty()) {
        std::clog << "[mk][info] " << reason
                  << "; current tile graph only emits data edges, expanding full conservative dependency\n";
    }
    for (uint32_t i = 0; i < srcCount; ++i) {
        for (uint32_t j = 0; j < dstCount; ++j) {
            TileEdge e;
            e.src = srcStart + i;
            e.dst = dstStart + j;
            e.origin = origin;
            tg.edges.push_back(e);
        }
    }
}

static bool intervalOverlap(const Interval &a, const Interval &b) {
    return !(a.hi < b.lo || b.hi < a.lo);
}

static int64_t floorDiv(int64_t a, int64_t b) {
    if (b == 0) {
        throw std::runtime_error("division by zero in affine expr");
    }
    int64_t q = a / b;
    int64_t r = a % b;
    if ((r != 0) && ((r > 0) != (b > 0))) {
        --q;
    }
    return q;
}

static Interval evalAffine(const AffineExpr &e,
    const std::vector<Interval> &dims,
    const std::vector<int64_t> &symbols) {
    switch (e.kind) {
    case AffineExprKind::Dim: {
        const int32_t d = e.dimOrSym;
        if (d < 0 || static_cast<size_t>(d) >= dims.size()) {
            throw std::runtime_error("affine dim out of range");
        }
        return dims[static_cast<size_t>(d)];
    }
    case AffineExprKind::Symbol: {
        const int32_t s = e.dimOrSym;
        if (s < 0 || static_cast<size_t>(s) >= symbols.size()) {
            throw std::runtime_error("affine symbol out of range");
        }
        const int64_t value = symbols[static_cast<size_t>(s)];
        return {value, value};
    }
    case AffineExprKind::Constant:
        return {e.value, e.value};
    case AffineExprKind::Add: {
        auto a = evalAffine(*e.a, dims, symbols);
        auto b = evalAffine(*e.b, dims, symbols);
        return {a.lo + b.lo, a.hi + b.hi};
    }
    case AffineExprKind::Mul: {
        auto a = evalAffine(*e.a, dims, symbols);
        auto b = evalAffine(*e.b, dims, symbols);
        const bool aConst = (a.lo == a.hi);
        const bool bConst = (b.lo == b.hi);
        if (!aConst && !bConst) {
            throw std::runtime_error("affine mul requires constant factor");
        }
        const int64_t c = aConst ? a.lo : b.lo;
        Interval v = aConst ? b : a;
        int64_t lo = v.lo * c;
        int64_t hi = v.hi * c;
        if (lo > hi) {
            std::swap(lo, hi);
        }
        return {lo, hi};
    }
    case AffineExprKind::FloorDiv: {
        auto a = evalAffine(*e.a, dims, symbols);
        auto b = evalAffine(*e.b, dims, symbols);
        if (b.lo != b.hi) {
            throw std::runtime_error("affine floordiv requires constant divisor");
        }
        const int64_t div = b.lo;
        return {floorDiv(a.lo, div), floorDiv(a.hi, div)};
    }
    case AffineExprKind::Mod: {
        auto b = evalAffine(*e.b, dims, symbols);
        if (b.lo != b.hi) {
            throw std::runtime_error("affine mod requires constant divisor");
        }
        const int64_t modv = b.lo;
        if (modv <= 0) {
            throw std::runtime_error("affine mod requires positive divisor");
        }
        return {0, modv - 1};
    }
    }
    return {0, 0};
}

static std::vector<Interval> buildViewIntervals(const TileOpMeta &meta,
    uint32_t tileId,
    const TileTensorBindingMeta &binding) {
    if (meta.partition.space != TilePartitionSpace::LoopSpace) {
        throw std::runtime_error("exact dependency requires loop-space partition");
    }
    if (static_cast<size_t>(tileId) >= meta.partition.tiles.size()) {
        throw std::runtime_error("tile id out of range");
    }
    const auto &tile = meta.partition.tiles[tileId];
    if (tile.spans.size() != meta.iteratorTypes.size()) {
        throw std::runtime_error("tile loop rank mismatch");
    }
    if (binding.axisBindings.size() != binding.viewShape.size()) {
        throw std::runtime_error("tile binding rank mismatch");
    }

    std::vector<Interval> intervals(binding.axisBindings.size());
    for (size_t axis = 0; axis < binding.axisBindings.size(); ++axis) {
        const auto &axisBinding = binding.axisBindings[axis];
        switch (axisBinding.kind) {
        case TileAxisBindingKind::LoopSpan: {
            const auto &span = tile.spans[axisBinding.loopIndex];
            intervals[axis] = {span.offset, span.offset + span.extent - 1};
            break;
        }
        case TileAxisBindingKind::OffsetSpan: {
            const auto &span = tile.spans[axisBinding.loopIndex];
            intervals[axis] = {
                span.offset + axisBinding.offset,
                span.offset + axisBinding.offset + span.extent - 1,
            };
            break;
        }
        case TileAxisBindingKind::Full:
            intervals[axis] = {0, binding.viewShape[axis] - 1};
            break;
        case TileAxisBindingKind::Point:
            intervals[axis] = {axisBinding.point, axisBinding.point};
            break;
        }
    }
    return intervals;
}

static std::vector<Interval> computeSourceIntervals(const TileOpMeta &meta,
    const TileTensorBindingMeta &binding,
    uint32_t tileId) {
    const auto viewIntervals = buildViewIntervals(meta, tileId, binding);
    std::vector<Interval> sourceIntervals(binding.sourceMap.results.size());
    for (size_t axis = 0; axis < binding.sourceMap.results.size(); ++axis) {
        sourceIntervals[axis] =
            evalAffine(binding.sourceMap.results[axis], viewIntervals, meta.symbolValues);
    }
    return sourceIntervals;
}

static bool buildEdgesByTensorBinding(const TileOpMeta &producer,
    const TileOpMeta &consumer,
    const TileTensorBindingMeta &producerBinding,
    const TileTensorBindingMeta &consumerBinding,
    std::vector<TileEdge> &outEdges,
    uint64_t maxEdges) {
    if (producer.tileCount == 0 || consumer.tileCount == 0) {
        return true;
    }

    std::vector<std::vector<Interval>> producerIntervals(producer.tileCount);
    std::vector<std::vector<Interval>> consumerIntervals(consumer.tileCount);
    for (uint32_t t = 0; t < producer.tileCount; ++t) {
        producerIntervals[t] = computeSourceIntervals(producer, producerBinding, t);
    }
    for (uint32_t t = 0; t < consumer.tileCount; ++t) {
        consumerIntervals[t] = computeSourceIntervals(consumer, consumerBinding, t);
    }

    uint64_t edgeCount = 0;
    for (uint32_t c = 0; c < consumer.tileCount; ++c) {
        for (uint32_t p = 0; p < producer.tileCount; ++p) {
            bool overlap = true;
            for (size_t axis = 0; axis < producerIntervals[p].size(); ++axis) {
                if (!intervalOverlap(producerIntervals[p][axis], consumerIntervals[c][axis])) {
                    overlap = false;
                    break;
                }
            }
            if (overlap) {
                TileEdge edge;
                edge.src = producer.tileStart + p;
                edge.dst = consumer.tileStart + c;
                edge.origin = EdgeOrigin::Exact;
                outEdges.push_back(edge);
                if (++edgeCount > maxEdges) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

void buildTileGraphEdges(const OpGraph &g,
    TilingResult &tiling,
    const TileGraphBuildOptions &opts) {
    auto opEdges = buildOpEdges(g);
    for (const auto &oe : opEdges) {
        if (oe.src < 0 || oe.dst < 0) {
            continue;
        }
        auto srcRange = tiling.opTileRanges.at(static_cast<size_t>(oe.src));
        auto dstRange = tiling.opTileRanges.at(static_cast<size_t>(oe.dst));
        uint32_t srcStart = srcRange.first;
        uint32_t srcCount = srcRange.second;
        uint32_t dstStart = dstRange.first;
        uint32_t dstCount = dstRange.second;
        if (srcCount == 0 || dstCount == 0) {
            continue;
        }

        const auto &prod_op = g.op(oe.src);
        const auto &cons_op = g.op(oe.dst);
        const auto &prod_meta = tiling.tileMetaByOp.at(static_cast<size_t>(oe.src));
        const auto &cons_meta = tiling.tileMetaByOp.at(static_cast<size_t>(oe.dst));

        bool anyShared = false;
        bool allPrecise = !prod_meta.coarse && !cons_meta.coarse;
        std::string fallbackReason;
        std::vector<TileEdge> preciseEdges;
        std::unordered_set<uint64_t> seenEdges;

        if (!allPrecise) {
            fallbackReason = "producer type=" + prod_op.type + " -> consumer type=" +
                              cons_op.type +
                              " uses coarse dependency, fallback to conservative tile dependency";
        }

        if (allPrecise) {
            for (const auto &producerBinding : prod_meta.outputs) {
                for (const auto &consumerBinding : cons_meta.inputs) {
                    if (producerBinding.tensorId != consumerBinding.tensorId) {
                        continue;
                    }
                    anyShared = true;
                    std::vector<TileEdge> binding_edges;
                    if (!buildEdgesByTensorBinding(
                            prod_meta,
                            cons_meta,
                            producerBinding,
                            consumerBinding,
                            binding_edges,
                            opts.max_full_edges)) {
                        fallbackReason = "producer type=" + prod_op.type + " -> consumer type=" +
                                          cons_op.type +
                                          " exact tile dependency exceeded edge cap, fallback to conservative tile dependency";
                        allPrecise = false;
                        break;
                    }
                    for (const auto &edge : binding_edges) {
                        const uint64_t key =
                            (static_cast<uint64_t>(edge.src) << 32) | edge.dst;
                        if (seenEdges.insert(key).second) {
                            preciseEdges.push_back(edge);
                        }
                    }
                }
                if (!allPrecise) {
                    break;
                }
            }
        }

        if (anyShared && allPrecise) {
            tiling.tileGraph.edges.insert(
                tiling.tileGraph.edges.end(), preciseEdges.begin(), preciseEdges.end());
            continue;
        }

        if (!fallbackReason.empty()) {
            std::clog << "[mk][info] " << fallbackReason << "\n";
        }

        connectFull(srcStart, srcCount, dstStart, dstCount,
            EdgeOrigin::Conservative,
            tiling.tileGraph,
            opts.max_full_edges,
            "conservative tile dependency for producer type=" + prod_op.type +
                " -> consumer type=" + cons_op.type);
    }
}

} // namespace mk
