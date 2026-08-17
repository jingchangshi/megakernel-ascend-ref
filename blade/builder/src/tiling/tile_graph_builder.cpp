#include "tile_graph_builder_private.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "logger.h"

namespace mk {

struct Interval {
    int64_t lo{0};
    int64_t hi{0};
};

struct LinearRun {
    int64_t begin{0};
    int64_t end{0}; // exclusive
};

using PhysicalRegion = std::vector<LinearRun>;

// Convert a logical row-major hyper-rectangle into exact linear storage runs.
// A tile that only covers part of an inner dimension can produce multiple
// disjoint runs even when the underlying tensor is contiguous.
static bool lowerRowMajorRegion(
    const std::vector<int64_t> &shape,
    const std::vector<Interval> &box,
    PhysicalRegion &runs) {
    runs.clear();
    if (shape.size() != box.size()) {
        return false;
    }
    if (shape.empty()) {
        runs.push_back(LinearRun{0, 1});
        return true;
    }

    std::vector<Interval> clipped(box.size());
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] < 0) {
            return false;
        }
        if (shape[axis] == 0) {
            return true;
        }
        clipped[axis].lo = std::max<int64_t>(0, box[axis].lo);
        clipped[axis].hi = std::min<int64_t>(shape[axis] - 1, box[axis].hi);
        if (clipped[axis].hi < clipped[axis].lo) {
            return true;
        }
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t axis = shape.size() - 1; axis > 0; --axis) {
        strides[axis - 1] = strides[axis] * shape[axis];
    }

    // The right-most partially covered dimension starts each contiguous run.
    // Fully covered trailing dimensions are folded into that run.
    size_t runAxis = shape.size() - 1;
    while (runAxis > 0 && clipped[runAxis].lo == 0 &&
           clipped[runAxis].hi == shape[runAxis] - 1) {
        --runAxis;
    }

    std::function<void(size_t, int64_t)> enumerateOuterAxes =
        [&](size_t axis, int64_t baseOffset) {
            if (axis == runAxis) {
                const int64_t begin = baseOffset +
                                      clipped[runAxis].lo * strides[runAxis];
                const int64_t end = baseOffset +
                                    (clipped[runAxis].hi + 1) * strides[runAxis];
                if (!runs.empty() && begin <= runs.back().end) {
                    runs.back().end = std::max(runs.back().end, end);
                } else {
                    runs.push_back(LinearRun{begin, end});
                }
                return;
            }
            for (int64_t index = clipped[axis].lo;; ++index) {
                enumerateOuterAxes(
                    axis + 1, baseOffset + index * strides[axis]);
                if (index == clipped[axis].hi) {
                    return;
                }
            }
        };
    enumerateOuterAxes(0, 0);
    return true;
}

static bool physicalRegionsOverlap(
    const PhysicalRegion &lhs, const PhysicalRegion &rhs) {
    size_t i = 0;
    size_t j = 0;
    while (i < lhs.size() && j < rhs.size()) {
        if (lhs[i].end <= rhs[j].begin) {
            ++i;
        } else if (rhs[j].end <= lhs[i].begin) {
            ++j;
        } else {
            return true;
        }
    }
    return false;
}

std::vector<OpEdge> buildOpEdges(OpGraph &g, std::map<int, std::set<int>> hideOps) {
    std::unordered_map<int, int> producer;
    for (const auto &op : g.ops) {
        for (int tid : op.outputs) {
            producer[tid] = op.id;
        }
    }
    std::vector<OpEdge> edges;
    std::unordered_set<uint64_t> seen;
    for (const auto &op : g.ops) {
        for (int tid : op.inputs) {
            auto it = producer.find(tid);
            if (it != producer.end() && it->second != op.id) {
                const uint64_t key =
                    (static_cast<uint64_t>(static_cast<uint32_t>(it->second)) << 32) |
                    static_cast<uint32_t>(op.id);
                if (seen.insert(key).second) {
                    edges.push_back(OpEdge{it->second, op.id});

                    if (!hideOps.empty()) {
                        auto isInOps = std::find(g.ops.at(op.id).dependOpsId.begin(), g.ops.at(op.id).dependOpsId.end(), it->second);
                        if (isInOps != g.ops[op.id].dependOpsId.end()) {
                            // continue;
                        } else {
                            auto opsSet = hideOps[op.id];
                            auto isInHideOps = opsSet.find(it->second);

                            if (isInHideOps != opsSet.end()) {
                                // continue;
                            } else {
                                g.ops.at(op.id).dependOpsId.push_back(it->second);
                            }
                        }
                        isInOps = std::find(g.ops.at(it->second).dependedOpsId.begin(), g.ops.at(it->second).dependedOpsId.end(), op.id);
                        if (isInOps != g.ops[it->second].dependedOpsId.end()) {
                            // continue;
                        } else {
                            g.ops.at(it->second).dependedOpsId.push_back(op.id);
                        }
                    }
                }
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
    if (a.hi < a.lo || b.hi < b.lo) {
        return false;
    }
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

// Compute the write region of a producer output tile on tensor T.
// The producer's tile spans directly give the write region per dim.
static std::vector<Interval> computeWriteRegion(
    const OutputTileMeta &outMeta,
    uint32_t localTileId) {
    const auto &tile = outMeta.partition.tiles.at(localTileId);
    std::vector<Interval> intervals(tile.spans.size());
    for (size_t axis = 0; axis < tile.spans.size(); ++axis) {
        const auto &span = tile.spans[axis];
        intervals[axis] = {span.offset, span.offset + span.extent - 1};
    }
    return intervals;
}

// Compute the read region of a consumer output tile on input tensor T.
// Uses the AxisMap declarations and the consumer's tile spans.
static std::vector<Interval> computeReadRegion(
    const OutputTileMeta &consumerOutMeta,
    uint32_t localTileId,
    const InputRegionMap &regionMap,
    const std::vector<int64_t> &inputTensorShape) {
    const auto &tile = consumerOutMeta.partition.tiles.at(localTileId);

    // Build a mapping from tileDimName -> index into the tile's spans
    std::unordered_map<std::string, size_t> dimNameToIndex;
    for (size_t i = 0; i < consumerOutMeta.tileDimNames.size(); ++i) {
        dimNameToIndex[consumerOutMeta.tileDimNames[i]] = i;
    }

    std::vector<Interval> intervals(regionMap.axes.size());
    for (size_t axis = 0; axis < regionMap.axes.size(); ++axis) {
        const auto &axisMap = regionMap.axes[axis];
        int64_t axisSize = (axis < inputTensorShape.size()) ? inputTensorShape[axis] : 0;

        switch (axisMap.kind) {
        case AxisMap::Kind::Dim: {
            auto it = dimNameToIndex.find(axisMap.dimRef);
            if (it == dimNameToIndex.end()) {
                throw std::runtime_error(
                    "AxisMap::Dim references unknown tileDim: " + axisMap.dimRef);
            }
            const auto &span = tile.spans[it->second];
            intervals[axis] = {span.offset, span.offset + span.extent - 1};
            break;
        }
        case AxisMap::Kind::All:
            intervals[axis] = {0, axisSize - 1};
            break;
        case AxisMap::Kind::Slice:
            intervals[axis] = {axisMap.lo, axisMap.hi - 1};
            break;
        case AxisMap::Kind::Offset: {
            auto it = dimNameToIndex.find(axisMap.dimRef);
            if (it == dimNameToIndex.end()) {
                throw std::runtime_error(
                    "AxisMap::Offset references unknown tileDim: " + axisMap.dimRef);
            }
            const auto &span = tile.spans[it->second];
            intervals[axis] = {
                span.offset + axisMap.offset,
                span.offset + span.extent - 1 + axisMap.offset,
            };
            break;
        }
        case AxisMap::Kind::Affine: {
            // Build name-to-index mapping, then construct dimIntervals indexed
            // by the position that each AffineExpr::Dim(i) refers to.
            // AffineExpr dim indices are positional within tileDimNames.
            std::vector<Interval> dimIntervals(consumerOutMeta.tileDimNames.size());
            for (size_t d = 0; d < consumerOutMeta.tileDimNames.size() && d < tile.spans.size(); ++d) {
                const auto &span = tile.spans[d];
                dimIntervals[d] = {span.offset, span.offset + span.extent - 1};
            }
            std::vector<int64_t> symbols; // no symbols in AxisMap affine
            if (axisMap.hasTwoExpr) {
                // Two-expr form: affine(lo_expr, hi_expr) where hi_expr is exclusive.
                // evalAffine computes inclusive intervals, so lo_expr evaluated at tile
                // start gives loInterval.lo, and hi_expr evaluated at tile end gives
                // hiInterval.hi. Since hi_expr represents exclusive bound, subtract 1.
                auto loInterval = evalAffine(axisMap.affineExpr, dimIntervals, symbols);
                auto hiInterval = evalAffine(axisMap.affineHiExpr, dimIntervals, symbols);
                intervals[axis] = {loInterval.lo, hiInterval.hi - 1};
            } else {
                intervals[axis] = evalAffine(axisMap.affineExpr, dimIntervals, symbols);
            }
            break;
        }
        case AxisMap::Kind::DataDependent:
            intervals[axis] = {0, axisSize - 1};
            break;
        }
    }
    return intervals;
}

// Build precise edges between a specific producer output and consumer output
// sharing tensor T.
static bool buildEdgesForSharedTensor(
    const OpTileMeta &prodMeta,
    const OutputTileMeta &prodOutMeta,
    const OpTileMeta &consMeta,
    const OutputTileMeta &consOutMeta,
    const InputRegionMap &consumerRegion,
    const std::vector<int64_t> &producerTensorShape,
    const std::vector<int64_t> &inputTensorShape,
    std::vector<TileEdge> &outEdges,
    uint64_t maxEdges) {
    if (prodOutMeta.tileCount == 0 || consOutMeta.tileCount == 0) {
        return true;
    }

    // Keep the existing logical-axis comparison for the common case where
    // both uses see the same shape. Only reshape edges need storage-coordinate
    // lowering because their logical axes are not directly comparable.
    const bool isReshaped = producerTensorShape != inputTensorShape;
    std::vector<std::vector<Interval>> producerLogicalRegions(
        prodOutMeta.tileCount);
    for (uint32_t t = 0; t < prodOutMeta.tileCount; ++t) {
        producerLogicalRegions[t] = computeWriteRegion(prodOutMeta, t);
        if (producerLogicalRegions[t].size() != producerTensorShape.size()) {
            return false;
        }
    }

    std::vector<std::vector<Interval>> consumerLogicalRegions(
        consOutMeta.tileCount);
    for (uint32_t t = 0; t < consOutMeta.tileCount; ++t) {
        consumerLogicalRegions[t] = computeReadRegion(
            consOutMeta, t, consumerRegion, inputTensorShape);
        if (consumerLogicalRegions[t].size() != inputTensorShape.size()) {
            return false;
        }
    }

    std::vector<PhysicalRegion> producerPhysicalRegions;
    std::vector<PhysicalRegion> consumerPhysicalRegions;
    if (isReshaped) {
        producerPhysicalRegions.resize(prodOutMeta.tileCount);
        for (uint32_t t = 0; t < prodOutMeta.tileCount; ++t) {
            if (!lowerRowMajorRegion(
                    producerTensorShape, producerLogicalRegions[t],
                    producerPhysicalRegions[t])) {
                return false;
            }
        }
        consumerPhysicalRegions.resize(consOutMeta.tileCount);
        for (uint32_t t = 0; t < consOutMeta.tileCount; ++t) {
            if (!lowerRowMajorRegion(
                    inputTensorShape, consumerLogicalRegions[t],
                    consumerPhysicalRegions[t])) {
                return false;
            }
        }
    }

    uint64_t edgeCount = 0;
    for (uint32_t c = 0; c < consOutMeta.tileCount; ++c) {
        for (uint32_t p = 0; p < prodOutMeta.tileCount; ++p) {
            bool overlaps = false;
            if (isReshaped) {
                overlaps = physicalRegionsOverlap(
                    producerPhysicalRegions[p], consumerPhysicalRegions[c]);
            } else {
                overlaps = !producerLogicalRegions[p].empty();
                for (size_t axis = 0;
                     axis < producerLogicalRegions[p].size(); ++axis) {
                    if (!intervalOverlap(producerLogicalRegions[p][axis],
                            consumerLogicalRegions[c][axis])) {
                        overlaps = false;
                        break;
                    }
                }
            }
            if (overlaps) {
                TileEdge edge;
                edge.src = prodMeta.tileStart + prodOutMeta.tileStart + p;
                edge.dst = consMeta.tileStart + consOutMeta.tileStart + c;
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

// } // namespace

void buildTileGraphEdges(OpGraph &g,
    TilingResult &tiling,
    std::vector<std::pair<int, int>> &coarseBinding,
    const TileGraphBuildOptions &opts) {
    std::map<int, std::set<int>> hideOps;
    auto opEdges = buildOpEdges(g, hideOps);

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
        const auto &prod_meta = tiling.opTileMetaByOp.at(static_cast<size_t>(oe.src));
        const auto &cons_meta = tiling.opTileMetaByOp.at(static_cast<size_t>(oe.dst));

        bool anyShared = false;
        bool allPrecise = !cons_meta.coarse && !prod_meta.coarse;
        std::string fallbackReason;
        std::vector<TileEdge> preciseEdges;
        std::unordered_set<uint64_t> seenEdges;

        if (prod_meta.coarse) {
            fallbackReason = "producer type=" + prod_op.type +
                              " is coarse, fallback to conservative tile dependency";
        } else if (cons_meta.coarse) {
            fallbackReason = "consumer type=" + cons_op.type +
                              " is coarse, fallback to conservative tile dependency";
        }

        if (allPrecise) {
            // For each producer output, find consumer inputs that read the same tensor
            for (const auto &prodOut : prod_meta.outputs) {
                int prodTensorId = prodOut.outputTensorId;

                for (const auto &consOut : cons_meta.outputs) {
                    for (const auto &consRegion : consOut.inputRegions) {
                        // inputIndex is a schema-level positional reference into the
                        // consumer op's inputs list — resolve directly to the graph tensor id.
                        const int idx = consRegion.inputIndex;
                        if (idx < 0 || static_cast<size_t>(idx) >= cons_op.inputs.size()) {
                            continue;
                        }
                        const int consTensorId = cons_op.inputs[static_cast<size_t>(idx)];
                        if (consTensorId != prodTensorId) {
                            continue;
                        }
                        anyShared = true;

                        const auto &producerShape = prodOut.dimExtents;
                        const auto &inputShape = resolveOpInputShape(
                            g, cons_op, static_cast<size_t>(idx));

                        std::vector<TileEdge> binding_edges;
                        if (!buildEdgesForSharedTensor(
                                prod_meta,
                                prodOut,
                                cons_meta,
                                consOut,
                                consRegion,
                                producerShape,
                                inputShape,
                                binding_edges,
                                opts.max_full_edges)) {
                            fallbackReason = "producer type=" + prod_op.type +
                                              " -> consumer type=" + cons_op.type +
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
                if (!allPrecise) {
                    break;
                }
            }
        }

        if (anyShared && allPrecise) {
            tiling.tileGraph.edges.insert(
                tiling.tileGraph.edges.end(), preciseEdges.begin(), preciseEdges.end());
            if (preciseEdges.size() == srcCount * dstCount) {
                coarseBinding.emplace_back(oe.src, oe.dst);
            }
            continue;
        }

        if (!fallbackReason.empty()) {
            mk_info("[fallback info]:%s", fallbackReason.c_str());
        }

        connectFull(srcStart, srcCount, dstStart, dstCount,
            EdgeOrigin::Conservative,
            tiling.tileGraph,
            opts.max_full_edges,
            "conservative tile dependency for producer type=" + prod_op.type +
                " -> consumer type=" + cons_op.type);
        coarseBinding.emplace_back(oe.src, oe.dst);
    }
}

} // namespace mk
