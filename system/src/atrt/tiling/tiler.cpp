#include "atrt/tiling/tiler.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace mk {

static std::vector<int64_t> default_tile_sizes(size_t n) {
    std::vector<int64_t> def(n, 1);
    if (n == 0)
        return def;
    if (n == 1) {
        def[0] = 128;
        return def;
    }
    def[0] = 64;
    def[1] = 64;
    for (size_t i = 2; i < n; ++i)
        def[i] = 1;
    return def;
}

static void normalize_tile_sizes(std::vector<int64_t> &tile_sizes,
    const std::vector<int64_t> &extents) {
    for (size_t i = 0; i < tile_sizes.size(); ++i) {
        if (tile_sizes[i] <= 0)
            tile_sizes[i] = extents[i];
    }
}

static void validate_tile_sizes(const std::vector<int64_t> &tile_sizes,
    size_t expected,
    const std::string &category) {
    if (tile_sizes.size() != expected) {
        throw std::runtime_error("tile_sizes size mismatch for category: " + category +
                                 " got=" + std::to_string(tile_sizes.size()) +
                                 " expected=" + std::to_string(expected));
    }
    for (auto size : tile_sizes) {
        if (size == 0)
            continue;
        if (size < 0) {
            throw std::runtime_error("tile_sizes must be positive for category: " + category);
        }
    }
}

static std::vector<std::vector<TileSpan>> build_axis_spans(const std::vector<int64_t> &extents,
    std::vector<int64_t> tile_sizes) {
    normalize_tile_sizes(tile_sizes, extents);
    std::vector<std::vector<TileSpan>> spans_by_axis(extents.size());
    for (size_t axis = 0; axis < extents.size(); ++axis) {
        const int64_t extent = extents[axis];
        const int64_t tile = tile_sizes[axis];
        if (extent < 0) {
            throw std::runtime_error("partition extent must be non-negative");
        }
        if (extent == 0) {
            spans_by_axis[axis].push_back(TileSpan{0, 0});
            continue;
        }
        for (int64_t off = 0; off < extent; off += tile) {
            spans_by_axis[axis].push_back(TileSpan{off, std::min<int64_t>(tile, extent - off)});
        }
    }
    return spans_by_axis;
}

static void enumerate_tiles(size_t axis,
    const std::vector<std::vector<TileSpan>> &spans_by_axis,
    TileDescriptor &current,
    std::vector<TileDescriptor> &out) {
    if (axis == spans_by_axis.size()) {
        out.push_back(current);
        return;
    }
    for (const auto &span : spans_by_axis[axis]) {
        current.spans[axis] = span;
        enumerate_tiles(axis + 1, spans_by_axis, current, out);
    }
}

TilePartitionPlan make_regular_output_partition(const TensorDesc &output,
    const std::vector<int64_t> &tile_sizes) {
    TilePartitionPlan plan;
    plan.space = TilePartitionSpace::OutputSpace;
    validate_tile_sizes(tile_sizes, output.shape.size(), "regular_output_partition");
    if (output.shape.empty()) {
        plan.tiles.push_back(TileDescriptor{});
        return plan;
    }

    auto spans_by_axis = build_axis_spans(output.shape, tile_sizes);
    TileDescriptor current;
    current.spans.resize(output.shape.size());
    enumerate_tiles(0, spans_by_axis, current, plan.tiles);
    return plan;
}

TilePartitionPlan make_regular_loop_partition(const std::vector<int64_t> &loop_bounds,
    const std::vector<int64_t> &tile_sizes) {
    TilePartitionPlan plan;
    plan.space = TilePartitionSpace::LoopSpace;
    validate_tile_sizes(tile_sizes, loop_bounds.size(), "regular_loop_partition");
    if (loop_bounds.empty()) {
        plan.tiles.push_back(TileDescriptor{});
        return plan;
    }

    auto spans_by_axis = build_axis_spans(loop_bounds, tile_sizes);
    TileDescriptor current;
    current.spans.resize(loop_bounds.size());
    enumerate_tiles(0, spans_by_axis, current, plan.tiles);
    return plan;
}

static void collect_dims(const AffineExpr &e, std::vector<bool> &used) {
    switch (e.kind) {
    case AffineExprKind::Dim:
        if (e.dim_or_sym >= 0 && static_cast<size_t>(e.dim_or_sym) < used.size()) {
            used[static_cast<size_t>(e.dim_or_sym)] = true;
        }
        break;
    case AffineExprKind::Add:
    case AffineExprKind::Mul:
    case AffineExprKind::FloorDiv:
    case AffineExprKind::Mod:
        if (e.a)
            collect_dims(*e.a, used);
        if (e.b)
            collect_dims(*e.b, used);
        break;
    default:
        break;
    }
}

static bool is_simple_dim(const AffineExpr &e, int32_t *out_dim) {
    if (e.kind != AffineExprKind::Dim)
        return false;
    if (out_dim)
        *out_dim = e.dim_or_sym;
    return true;
}

static bool has_any_dim(const AffineExpr &e) {
    switch (e.kind) {
    case AffineExprKind::Dim:
        return true;
    case AffineExprKind::Add:
    case AffineExprKind::Mul:
    case AffineExprKind::FloorDiv:
    case AffineExprKind::Mod:
        return (e.a && has_any_dim(*e.a)) || (e.b && has_any_dim(*e.b));
    default:
        return false;
    }
}

static void validate_affine_map(const AffineMap &map,
    size_t rank,
    int32_t num_dims,
    int32_t num_symbols,
    const std::string &category) {
    if (map.num_dims != num_dims) {
        throw std::runtime_error("affine map num_dims mismatch for category: " + category);
    }
    if (map.num_symbols != num_symbols) {
        throw std::runtime_error("affine map num_symbols mismatch for category: " + category);
    }
    if (map.results.size() != rank) {
        throw std::runtime_error("affine map results rank mismatch for category: " + category);
    }
}

static void validate_linalg_info(const TilePartitionContext &ctx,
    const LinalgOpInfo &info) {
    if (info.iterator_types.empty()) {
        throw std::runtime_error("linalg_spec missing iterator_types for category: " + ctx.category);
    }
    int32_t num_dims = static_cast<int32_t>(info.iterator_types.size());
    if (info.input_maps.size() != ctx.inputs.size()) {
        throw std::runtime_error("linalg_spec input_maps size mismatch for category: " + ctx.category);
    }
    if (info.output_maps.size() != ctx.outputs.size()) {
        throw std::runtime_error("linalg_spec output_maps size mismatch for category: " + ctx.category);
    }
    int32_t num_symbols = 0;
    if (!info.input_maps.empty())
        num_symbols = info.input_maps[0].num_symbols;
    else if (!info.output_maps.empty())
        num_symbols = info.output_maps[0].num_symbols;
    for (size_t i = 0; i < ctx.inputs.size(); ++i) {
        validate_affine_map(info.input_maps[i], ctx.inputs[i].shape.size(), num_dims, num_symbols,
            ctx.category);
    }
    for (size_t i = 0; i < ctx.outputs.size(); ++i) {
        validate_affine_map(info.output_maps[i], ctx.outputs[i].shape.size(), num_dims, num_symbols,
            ctx.category);
    }

    for (size_t i = 0; i < ctx.inputs.size(); ++i) {
        const auto &t = ctx.inputs[i];
        const auto &map = info.input_maps[i];
        for (size_t ax = 0; ax < t.shape.size(); ++ax) {
            if (!has_any_dim(map.results[ax]) && t.shape[ax] != 1) {
                throw std::runtime_error("broadcast axis must be size-1 for category: " + ctx.category);
            }
        }
    }
    for (size_t i = 0; i < ctx.outputs.size(); ++i) {
        const auto &t = ctx.outputs[i];
        const auto &map = info.output_maps[i];
        for (size_t ax = 0; ax < t.shape.size(); ++ax) {
            if (!has_any_dim(map.results[ax]) && t.shape[ax] != 1) {
                throw std::runtime_error("broadcast axis must be size-1 for category: " + ctx.category);
            }
        }
    }
}

static std::vector<int64_t> get_loop_bounds(const TilePartitionContext &ctx,
    const LinalgOpInfo &info) {
    auto bounds = ctx.attrs.get<std::vector<int64_t>>("loop_bounds", {});
    int32_t num_loops = static_cast<int32_t>(info.iterator_types.size());
    if (!bounds.empty()) {
        if (static_cast<int32_t>(bounds.size()) != num_loops) {
            throw std::runtime_error("loop_bounds size mismatch for category: " + ctx.category);
        }
        return bounds;
    }

    std::vector<int64_t> inferred(num_loops, -1);
    auto infer_from_maps = [&](const std::vector<TensorDesc> &tensors,
                               const std::vector<AffineMap> &maps,
                               const char *what) {
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto &t = tensors[i];
            const auto &map = maps[i];
            for (size_t ax = 0; ax < t.shape.size(); ++ax) {
                int32_t dim_idx = -1;
                if (is_simple_dim(map.results[ax], &dim_idx)) {
                    if (dim_idx >= 0 && dim_idx < num_loops) {
                        int64_t extent = t.shape[ax];
                        if (inferred[dim_idx] == -1)
                            inferred[dim_idx] = extent;
                        else if (inferred[dim_idx] != extent) {
                            throw std::runtime_error("loop bound mismatch across " + std::string(what) +
                                                     " for category: " + ctx.category);
                        }
                    }
                }
            }
        }
    };

    infer_from_maps(ctx.outputs, info.output_maps, "outputs");
    infer_from_maps(ctx.inputs, info.input_maps, "inputs");

    for (int32_t i = 0; i < num_loops; ++i) {
        if (inferred[i] <= 0) {
            throw std::runtime_error(
                "loop_bounds required for non-projection map in category: " + ctx.category);
        }
    }
    return inferred;
}

static std::vector<int32_t> get_tile_loops(const LinalgOpInfo &info) {
    std::vector<bool> used(info.iterator_types.size(), false);
    for (const auto &omap : info.output_maps) {
        for (const auto &expr : omap.results) {
            collect_dims(expr, used);
        }
    }
    std::vector<int32_t> loops;
    for (size_t i = 0; i < used.size(); ++i) {
        if (used[i] && info.iterator_types[i] == IteratorType::Parallel) {
            loops.push_back(static_cast<int32_t>(i));
        }
    }
    return loops;
}

static TilePartitionPlan make_linalg_loop_partition(const std::vector<int64_t> &loop_bounds,
    const std::vector<int32_t> &tile_loops,
    std::vector<int64_t> tile_sizes) {
    TilePartitionPlan plan;
    plan.space = TilePartitionSpace::LoopSpace;

    if (loop_bounds.empty()) {
        plan.tiles.push_back(TileDescriptor{});
        return plan;
    }

    TileDescriptor full;
    full.spans.resize(loop_bounds.size());
    for (size_t i = 0; i < loop_bounds.size(); ++i) {
        full.spans[i] = TileSpan{0, loop_bounds[i]};
    }

    if (tile_loops.empty()) {
        plan.tiles.push_back(full);
        return plan;
    }

    std::vector<int64_t> tile_extents;
    tile_extents.reserve(tile_loops.size());
    for (int32_t loop : tile_loops) {
        tile_extents.push_back(loop_bounds.at(static_cast<size_t>(loop)));
    }
    normalize_tile_sizes(tile_sizes, tile_extents);

    std::vector<std::vector<TileSpan>> spans_by_loop(tile_loops.size());
    for (size_t i = 0; i < tile_loops.size(); ++i) {
        const int64_t extent = tile_extents[i];
        const int64_t tile = tile_sizes[i];
        for (int64_t off = 0; off < extent; off += tile) {
            spans_by_loop[i].push_back(TileSpan{off, std::min<int64_t>(tile, extent - off)});
        }
    }

    std::function<void(size_t, TileDescriptor &)> walk = [&](size_t axis, TileDescriptor &current) {
        if (axis == tile_loops.size()) {
            plan.tiles.push_back(current);
            return;
        }
        const int32_t loop = tile_loops[axis];
        for (const auto &span : spans_by_loop[axis]) {
            current.spans[static_cast<size_t>(loop)] = span;
            walk(axis + 1, current);
        }
    };

    TileDescriptor current = full;
    walk(0, current);
    return plan;
}

void TilingRegistry::register_tiler(const std::string &category, const TilerFn &fn) {
    map_key_[category] = fn;
}

bool TilingRegistry::has_tiler(const std::string &category) const {
    return map_key_.find(category) != map_key_.end();
}

const TilerFn *TilingRegistry::find(const std::string &category) const {
    auto it = map_key_.find(category);
    if (it == map_key_.end())
        return nullptr;
    return &it->second;
}

TilingRegistry &default_tiling_registry() {
    static TilingRegistry reg;
    static bool init = false;
    if (!init) {
        reg.register_tiler("elementwise", tiler_linalg);
        reg.register_tiler("reduce", tiler_linalg);
        reg.register_tiler("contract", tiler_linalg);
        init = true;
    }
    return reg;
}

TilePartitionPlan tiler_linalg(const TilePartitionContext &ctx) {
    if (!ctx.linalg) {
        throw std::runtime_error(
            "tiler_linalg requires explicit linalg_spec for category: " + ctx.category);
    }

    validate_linalg_info(ctx, *ctx.linalg);
    const auto loop_bounds = get_loop_bounds(ctx, *ctx.linalg);
    const auto tile_loops = get_tile_loops(*ctx.linalg);

    if (tile_loops.empty()) {
        return make_linalg_loop_partition(loop_bounds, tile_loops, {});
    }

    auto tile_sizes = ctx.tile_sizes;
    if (tile_sizes.empty()) {
        tile_sizes = default_tile_sizes(tile_loops.size());
    }
    validate_tile_sizes(tile_sizes, tile_loops.size(), ctx.category);
    return make_linalg_loop_partition(loop_bounds, tile_loops, tile_sizes);
}

TilePartitionPlan tiler_map(const TilePartitionContext &ctx) { return tiler_linalg(ctx); }
TilePartitionPlan tiler_reduce(const TilePartitionContext &ctx) { return tiler_linalg(ctx); }
TilePartitionPlan tiler_contract(const TilePartitionContext &ctx) { return tiler_linalg(ctx); }

TilePartitionPlan tiler_fallback(const TilePartitionContext &ctx) {
    if (ctx.outputs.empty()) {
        throw std::runtime_error(
            "tiler_fallback requires at least one output for category: " + ctx.category);
    }
    const auto &output = ctx.outputs.front();
    auto tile_sizes = ctx.tile_sizes;
    if (tile_sizes.empty()) {
        // Default: single tile covering the whole output
        tile_sizes = output.shape;
    }
    return make_regular_output_partition(output, tile_sizes);
}

} // namespace mk
