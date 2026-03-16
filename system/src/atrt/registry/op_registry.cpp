#include "atrt/registry/op_registry.h"

namespace mk {

namespace {

std::vector<int64_t> default_tile_sizes(size_t n) {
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

void collect_dims(const AffineExpr &e, std::vector<bool> &used) {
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

std::vector<int32_t> get_tile_loops(const LinalgOpInfo &info) {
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

} // namespace

std::vector<int64_t> default_linalg_tile_sizes(
    const TileOpPrepareContext &ctx, TileOpArgsBase &) {
    auto tile_sizes = ctx.attrs.get<std::vector<int64_t>>("tile_sizes", {});
    if (!tile_sizes.empty()) {
        return tile_sizes;
    }
    if (!ctx.linalg) {
        if (ctx.outputs.empty()) {
            return {};
        }
        return default_tile_sizes(ctx.outputs.front().shape.size());
    }
    return default_tile_sizes(get_tile_loops(*ctx.linalg).size());
}

std::vector<int64_t> default_rmsnorm_tile_sizes(
    const TileOpPrepareContext &ctx, TileOpArgsBase &) {
    auto tile_sizes = ctx.attrs.get<std::vector<int64_t>>("tile_sizes", {});
    if (!tile_sizes.empty()) {
        return tile_sizes;
    }

    size_t rank = ctx.outputs.empty() ? 0 : ctx.outputs.front().shape.size();
    std::vector<int64_t> resolved(rank, 0);
    if (!resolved.empty()) {
        resolved[0] = 16;
    }
    return resolved;
}

void OpRegistry::register_entry(std::string key, OpRegistryEntry entry) {
    map_key_[std::move(key)] = std::move(entry);
}

const OpRegistryEntry *OpRegistry::find(const std::string &key) const {
    auto it = map_key_.find(key);
    if (it == map_key_.end())
        return nullptr;
    return &it->second;
}

OpRegistry &global_op_registry() {
    static OpRegistry reg;
    return reg;
}

} // namespace mk
