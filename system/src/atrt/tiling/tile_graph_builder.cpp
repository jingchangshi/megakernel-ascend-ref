#include "atrt/tiling/tile_graph_builder.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mk {

struct OpEdge {
    int src;
    int dst;
};

struct Interval {
    int64_t lo{0};
    int64_t hi{0};
};

static std::vector<OpEdge> build_op_edges(const OpGraph &g) {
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

static void connect_full(uint32_t src_start, uint32_t src_count,
    uint32_t dst_start, uint32_t dst_count,
    EdgeOrigin origin,
    TileGraph &tg, uint64_t max_edges,
    const std::string &reason = {}) {
    uint64_t total = static_cast<uint64_t>(src_count) * static_cast<uint64_t>(dst_count);
    if (total > max_edges) {
        if (!reason.empty()) {
            std::clog << "[mk][info] " << reason
                      << "; current tile graph only emits data edges, expanding full conservative dependency\n";
        }
    }
    for (uint32_t i = 0; i < src_count; ++i) {
        for (uint32_t j = 0; j < dst_count; ++j) {
            TileEdge e;
            e.src = src_start + i;
            e.dst = dst_start + j;
            e.origin = origin;
            tg.edges.push_back(e);
        }
    }
}

static const AffineMap *find_output_map(const OpNode &op,
    const TileMetaTable &meta,
    int tensor_id) {
    if (!meta.linalg)
        return nullptr;
    for (size_t i = 0; i < op.outputs.size(); ++i) {
        if (op.outputs[i] == tensor_id) {
            if (i < meta.linalg->output_maps.size())
                return &meta.linalg->output_maps[i];
        }
    }
    return nullptr;
}

static const AffineMap *find_input_map(const OpNode &op,
    const TileMetaTable &meta,
    int tensor_id) {
    if (!meta.linalg)
        return nullptr;
    for (size_t i = 0; i < op.inputs.size(); ++i) {
        if (op.inputs[i] == tensor_id) {
            if (i < meta.linalg->input_maps.size())
                return &meta.linalg->input_maps[i];
        }
    }
    return nullptr;
}

static bool interval_overlap(const Interval &a, const Interval &b) {
    return !(a.hi < b.lo || b.hi < a.lo);
}

static int64_t floor_div(int64_t a, int64_t b) {
    if (b == 0)
        throw std::runtime_error("division by zero in affine expr");
    int64_t q = a / b;
    int64_t r = a % b;
    if ((r != 0) && ((r > 0) != (b > 0)))
        --q;
    return q;
}

static Interval eval_affine(const AffineExpr &e,
    const std::vector<Interval> &loops,
    const std::vector<int64_t> &symbols) {
    switch (e.kind) {
    case AffineExprKind::Dim: {
        int32_t d = e.dim_or_sym;
        if (d < 0 || static_cast<size_t>(d) >= loops.size()) {
            throw std::runtime_error("affine dim out of range");
        }
        return loops[static_cast<size_t>(d)];
    }
    case AffineExprKind::Symbol: {
        int32_t s = e.dim_or_sym;
        if (s < 0 || static_cast<size_t>(s) >= symbols.size()) {
            throw std::runtime_error("affine symbol out of range");
        }
        int64_t v = symbols[static_cast<size_t>(s)];
        return {v, v};
    }
    case AffineExprKind::Constant:
        return {e.value, e.value};
    case AffineExprKind::Add: {
        auto a = eval_affine(*e.a, loops, symbols);
        auto b = eval_affine(*e.b, loops, symbols);
        return {a.lo + b.lo, a.hi + b.hi};
    }
    case AffineExprKind::Mul: {
        auto a = eval_affine(*e.a, loops, symbols);
        auto b = eval_affine(*e.b, loops, symbols);
        bool a_const = (a.lo == a.hi);
        bool b_const = (b.lo == b.hi);
        if (!a_const && !b_const) {
            throw std::runtime_error("affine mul requires constant factor");
        }
        int64_t c = a_const ? a.lo : b.lo;
        Interval v = a_const ? b : a;
        int64_t lo = v.lo * c;
        int64_t hi = v.hi * c;
        if (lo > hi)
            std::swap(lo, hi);
        return {lo, hi};
    }
    case AffineExprKind::FloorDiv: {
        auto a = eval_affine(*e.a, loops, symbols);
        auto b = eval_affine(*e.b, loops, symbols);
        if (b.lo != b.hi) {
            throw std::runtime_error("affine floordiv requires constant divisor");
        }
        int64_t div = b.lo;
        return {floor_div(a.lo, div), floor_div(a.hi, div)};
    }
    case AffineExprKind::Mod: {
        auto b = eval_affine(*e.b, loops, symbols);
        if (b.lo != b.hi) {
            throw std::runtime_error("affine mod requires constant divisor");
        }
        int64_t modv = b.lo;
        if (modv <= 0)
            throw std::runtime_error("affine mod requires positive divisor");
        return {0, modv - 1}; // conservative
    }
    default:
        break;
    }
    return {0, 0};
}

static void build_loop_ranges(const TilePartitionPlan &partition,
    const TileMetaTable &meta,
    uint32_t tile_id,
    std::vector<Interval> &out) {
    if (!meta.linalg) {
        throw std::runtime_error("exact dependency requires resolved linalg");
    }
    if (partition.space != TilePartitionSpace::LoopSpace) {
        throw std::runtime_error("exact dependency requires loop-space partition");
    }
    if (static_cast<size_t>(tile_id) >= partition.tiles.size()) {
        throw std::runtime_error("tile id out of range");
    }
    const auto &tile = partition.tiles[tile_id];
    size_t num_loops = meta.linalg->iterator_types.size();
    if (tile.spans.size() != num_loops) {
        throw std::runtime_error("loop-space tile rank mismatch");
    }
    out.resize(num_loops);
    for (size_t l = 0; l < num_loops; ++l) {
        const auto &span = tile.spans[l];
        out[l] = {span.offset, span.offset + span.extent - 1};
    }
}

static std::vector<std::vector<Interval>> compute_intervals(const TilePartitionPlan &partition,
    const TileMetaTable &meta,
    const AffineMap &map,
    const std::vector<int64_t> &shape) {
    uint32_t count = static_cast<uint32_t>(partition.tiles.size());
    std::vector<std::vector<Interval>> intervals(count);
    std::vector<Interval> loop_ranges;
    for (uint32_t t = 0; t < count; ++t) {
        build_loop_ranges(partition, meta, t, loop_ranges);
        intervals[t].resize(shape.size());
        for (size_t ax = 0; ax < shape.size(); ++ax) {
            intervals[t][ax] = eval_affine(map.results[ax], loop_ranges, meta.symbol_values);
        }
    }
    return intervals;
}

static bool build_edges_by_affine_maps(const TilePartitionPlan &prod_partition,
    const TileMetaTable &prod_meta,
    const TilePartitionPlan &cons_partition,
    const TileMetaTable &cons_meta,
    uint32_t prod_start, uint32_t prod_count,
    uint32_t cons_start, uint32_t cons_count,
    const AffineMap &p_map,
    const AffineMap &c_map,
    const std::vector<int64_t> &shape,
    std::vector<TileEdge> &out_edges,
    uint64_t max_edges) {
    if (p_map.results.size() != c_map.results.size())
        return false;
    if (prod_count == 0 || cons_count == 0)
        return true;

    auto prod_intervals = compute_intervals(prod_partition, prod_meta, p_map, shape);
    auto cons_intervals = compute_intervals(cons_partition, cons_meta, c_map, shape);

    uint64_t edge_count = 0;
    for (uint32_t c = 0; c < cons_count; ++c) {
        for (uint32_t p = 0; p < prod_count; ++p) {
            bool overlap = true;
            for (size_t ax = 0; ax < shape.size(); ++ax) {
                if (!interval_overlap(prod_intervals[p][ax], cons_intervals[c][ax])) {
                    overlap = false;
                    break;
                }
            }
            if (overlap) {
                TileEdge e;
                e.src = prod_start + p;
                e.dst = cons_start + c;
                e.origin = EdgeOrigin::Exact;
                out_edges.push_back(e);
                if (++edge_count > max_edges)
                    return false;
            }
        }
    }
    return true;
}

void build_tile_graph_edges(const OpGraph &g,
    TilingResult &tiling,
    const TileGraphBuildOptions &opts) {
    auto op_edges = build_op_edges(g);
    for (const auto &oe : op_edges) {
        if (oe.src < 0 || oe.dst < 0)
            continue;
        auto src_range = tiling.op_tile_ranges.at(static_cast<size_t>(oe.src));
        auto dst_range = tiling.op_tile_ranges.at(static_cast<size_t>(oe.dst));
        uint32_t src_start = src_range.first;
        uint32_t src_count = src_range.second;
        uint32_t dst_start = dst_range.first;
        uint32_t dst_count = dst_range.second;
        if (src_count == 0 || dst_count == 0)
            continue;

        const auto &prod_op = g.op(oe.src);
        const auto &cons_op = g.op(oe.dst);
        const auto &prod_partition = tiling.tile_partition_by_op.at(static_cast<size_t>(oe.src));
        const auto &prod_meta = tiling.tile_meta_by_op.at(static_cast<size_t>(oe.src));
        const auto &cons_partition = tiling.tile_partition_by_op.at(static_cast<size_t>(oe.dst));
        const auto &cons_meta = tiling.tile_meta_by_op.at(static_cast<size_t>(oe.dst));
        std::string fallback_reason;

        bool any_shared = false;
        bool all_precise = true;
        std::vector<TileEdge> precise_edges;

        if (!prod_meta.linalg || !cons_meta.linalg) {
            fallback_reason = "producer type=" + prod_op.type + " -> consumer type=" +
                              cons_op.type +
                              " missing linalg_spec, fallback to conservative tile dependency";
            all_precise = false;
        } else if (prod_partition.space != TilePartitionSpace::LoopSpace ||
                   cons_partition.space != TilePartitionSpace::LoopSpace) {
            fallback_reason = "producer type=" + prod_op.type + " -> consumer type=" +
                              cons_op.type +
                              " uses output-space partition, exact affine dependency disabled";
            all_precise = false;
        }

        if (all_precise) {
            for (int tid : cons_op.inputs) {
                for (int out_id : prod_op.outputs) {
                    if (out_id != tid)
                        continue;
                    any_shared = true;
                    const auto *pmap = find_output_map(prod_op, prod_meta, out_id);
                    const auto *cmap = find_input_map(cons_op, cons_meta, tid);
                    if (!pmap || !cmap) {
                        fallback_reason = "producer type=" + prod_op.type + " -> consumer type=" +
                                          cons_op.type +
                                          " missing affine map for shared tensor, fallback to conservative tile dependency";
                        all_precise = false;
                        continue;
                    }
                    const auto &t = g.tensor(tid);
                    if (!build_edges_by_affine_maps(prod_partition, prod_meta,
                            cons_partition, cons_meta,
                            src_start, src_count,
                            dst_start, dst_count, *pmap, *cmap,
                            t.desc.shape, precise_edges,
                            opts.max_full_edges)) {
                        fallback_reason = "producer type=" + prod_op.type + " -> consumer type=" +
                                          cons_op.type +
                                          " exact affine dependency exceeded edge cap, fallback to conservative tile dependency";
                        all_precise = false;
                    }
                }
            }
        }

        if (any_shared && all_precise) {
            tiling.tile_graph.edges.insert(tiling.tile_graph.edges.end(),
                precise_edges.begin(), precise_edges.end());
            continue;
        }
        if (!fallback_reason.empty()) {
            std::clog << "[mk][info] " << fallback_reason << "\n";
        }

        connect_full(src_start, src_count, dst_start, dst_count,
            EdgeOrigin::Conservative, tiling.tile_graph, opts.max_full_edges,
            "conservative tile dependency for producer type=" +
                g.op(oe.src).type + " -> consumer type=" + g.op(oe.dst).type);
    }
}

} // namespace mk
