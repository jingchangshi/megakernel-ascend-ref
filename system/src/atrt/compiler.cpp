#include "atrt/compiler.h"

#include <algorithm>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "atrt/optimizer/op_graph_optimizer.h"
#include "atrt/optimizer/tile_graph_optimizer.h"
#include "atrt/registry/op_registry.h"
#include "atrt/registry/op_schema.h"
#include "atrt/runtime/cb_ctx.h"
#include "atrt/tiling/tile_graph_builder.h"
#include "atrt/tiling/tiler.h"

namespace mk {

namespace {

struct BuiltCbCtxData {
    std::vector<uint32_t> row_ptr_buf;
    std::vector<uint32_t> col_idx_buf;
    std::vector<uint32_t> indegree_buf;
    std::vector<OpRange> op_ranges_buf;
    std::vector<int32_t> tile2op_buf;
    std::vector<int32_t> tile2local_buf;
    std::vector<int32_t> scoreboard_buf;
    std::vector<int32_t> ready_tiles_buf;
    std::vector<char> op_types_buf;
    uint32_t op_type_stride{0};
};

struct ResolvedOpInfo {
    std::string type;
    std::string category;
    std::string tile_op_library_path;
    std::string tile_op_function;
    std::optional<LinalgOpInfo> linalg;
    TilePartitionPlan partition;
    std::vector<int64_t> tile_sizes;
    OpHandle op_handle;
    OpAttributes resolved_attrs;
    bool use_conservative_deps{false};
};

static CbCtxBase make_cb_ctx_view(BuiltCbCtxData &storage) {
    CbCtxBase view;
    view.row_ptr = storage.row_ptr_buf.empty() ? nullptr : storage.row_ptr_buf.data();
    view.col_indices = storage.col_idx_buf.empty() ? nullptr : storage.col_idx_buf.data();
    view.scoreboard =
        storage.scoreboard_buf.empty() ? nullptr : storage.scoreboard_buf.data();
    view.indegree = storage.indegree_buf.empty() ? nullptr : storage.indegree_buf.data();
    view.op_ranges = storage.op_ranges_buf.empty() ? nullptr : storage.op_ranges_buf.data();
    view.tile2op = storage.tile2op_buf.empty() ? nullptr : storage.tile2op_buf.data();
    view.tile2local = storage.tile2local_buf.empty() ? nullptr : storage.tile2local_buf.data();
    view.ready_tiles = storage.ready_tiles_buf.empty() ? nullptr : storage.ready_tiles_buf.data();
    view.op_types_data = storage.op_types_buf.empty() ? nullptr : storage.op_types_buf.data();
    view.op_type_stride = storage.op_type_stride;
    view.op_num = static_cast<uint32_t>(storage.op_ranges_buf.size());
    view.tiles_all = static_cast<uint32_t>(storage.tile2op_buf.size());
    view.ready_tiles_size = static_cast<uint32_t>(storage.ready_tiles_buf.size());
    return view;
}

static BuiltCbCtxData build_cb_ctx_data(const OpGraph &g, const TileGraph &tg,
    const std::vector<std::pair<uint32_t, uint32_t>> &op_ranges) {
    BuiltCbCtxData storage;
    const uint32_t node_count = static_cast<uint32_t>(tg.nodes.size());
    storage.row_ptr_buf.assign(node_count + 1, 0);
    storage.col_idx_buf.resize(tg.edges.size());
    storage.indegree_buf.assign(node_count, 0);
    storage.tile2op_buf.resize(node_count, 0);
    storage.tile2local_buf.resize(node_count, 0);
    storage.scoreboard_buf.assign(node_count, 0);
    storage.ready_tiles_buf.clear();

    storage.op_ranges_buf.resize(op_ranges.size());
    for (size_t i = 0; i < op_ranges.size(); ++i) {
        storage.op_ranges_buf[i] = OpRange{op_ranges[i].first, op_ranges[i].second};
    }

    size_t max_op_type_len = 0;
    for (const auto &op : g.ops) {
        max_op_type_len = std::max(max_op_type_len, op.type.size());
    }
    storage.op_type_stride = static_cast<uint32_t>(max_op_type_len + 1);
    if (storage.op_type_stride > 0 && !g.ops.empty()) {
        storage.op_types_buf.assign(
            static_cast<size_t>(storage.op_type_stride) * g.ops.size(), '\0');
        for (const auto &op : g.ops) {
            if (op.id < 0 || static_cast<size_t>(op.id) >= g.ops.size())
                continue;
            char *dst = storage.op_types_buf.data() +
                        static_cast<size_t>(op.id) * storage.op_type_stride;
            std::copy(op.type.begin(), op.type.end(), dst);
            dst[op.type.size()] = '\0';
        }
    }

    for (const auto &n : tg.nodes) {
        if (n.id >= node_count)
            continue;
        storage.tile2op_buf[n.id] = static_cast<int32_t>(n.op_id);
        storage.tile2local_buf[n.id] = static_cast<int32_t>(n.tile_id);
    }

    for (const auto &e : tg.edges) {
        if (e.src < node_count) {
            storage.row_ptr_buf[e.src + 1] += 1;
        }
        if (e.dst < node_count) {
            storage.indegree_buf[e.dst] += 1;
        }
    }

    for (size_t i = 1; i < storage.row_ptr_buf.size(); ++i) {
        storage.row_ptr_buf[i] += storage.row_ptr_buf[i - 1];
    }

    std::vector<uint32_t> cursor = storage.row_ptr_buf;
    for (const auto &e : tg.edges) {
        if (e.src >= node_count)
            continue;
        uint32_t pos = cursor[e.src]++;
        if (pos < storage.col_idx_buf.size()) {
            storage.col_idx_buf[pos] = e.dst;
        }
    }

    storage.scoreboard_buf.assign(node_count, 0);
    for (uint32_t i = 0; i < node_count; ++i) {
        storage.scoreboard_buf[i] = static_cast<int32_t>(storage.indegree_buf[i]);
    }
    for (uint32_t i = 0; i < node_count; ++i) {
        if (storage.indegree_buf[i] == 0)
            storage.ready_tiles_buf.push_back(static_cast<int32_t>(i));
    }

    return storage;
}

static std::string encode_attr_value(const AttrValue &value) {
    return std::visit([](const auto &v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, int64_t>) {
            return "i:" + std::to_string(v);
        } else if constexpr (std::is_same_v<T, double>) {
            std::ostringstream oss;
            oss << "d:" << v;
            return oss.str();
        } else if constexpr (std::is_same_v<T, std::string>) {
            return "s:" + v;
        } else {
            std::ostringstream oss;
            oss << "v:";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0)
                    oss << ",";
                oss << v[i];
            }
            return oss.str();
        }
    },
        value);
}

static void append_attrs(std::ostringstream &oss, const OpAttributes &attrs) {
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(attrs.items.size());
    for (const auto &[key, value] : attrs.items) {
        entries.emplace_back(key, encode_attr_value(value));
    }
    std::sort(entries.begin(), entries.end());
    for (const auto &[key, value] : entries) {
        oss << ";attr:" << key << "=" << value;
    }
}

static std::string hash_graph(const OpGraph &g) {
    std::ostringstream oss;
    oss << "ops=" << g.ops.size() << "|tensors=" << g.tensors.size();
    for (const auto &t : g.tensors) {
        oss << ";t" << t.id << ":" << t.name << ":" << t.desc.shape.size();
        for (auto d : t.desc.shape)
            oss << "," << d;
        oss << ":" << dtype_name(t.desc.dtype);
    }
    for (const auto &op : g.ops) {
        oss << ";op" << op.id << ":" << op.type;
        if (const auto *entry = global_op_registry().find(op.type)) {
            oss << "|category:" << entry->category;
        }
        append_attrs(oss, op.attrs);
    }
    return oss.str();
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

static bool is_simple_dim(const AffineExpr &e, int32_t *out_dim) {
    if (e.kind != AffineExprKind::Dim)
        return false;
    if (out_dim)
        *out_dim = e.dim_or_sym;
    return true;
}

static void validate_affine_map(const AffineMap &map,
    size_t rank,
    int32_t num_dims,
    int32_t num_symbols,
    const std::string &op_type) {
    if (map.num_dims != num_dims) {
        throw std::runtime_error("affine map num_dims mismatch for op: " + op_type);
    }
    if (map.num_symbols != num_symbols) {
        throw std::runtime_error("affine map num_symbols mismatch for op: " + op_type);
    }
    if (map.results.size() != rank) {
        throw std::runtime_error("affine map results rank mismatch for op: " + op_type);
    }
}

static void validate_linalg_info(const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const LinalgOpInfo &info,
    const std::string &op_type) {
    if (info.iterator_types.empty()) {
        throw std::runtime_error("linalg_spec missing iterator_types for op: " + op_type);
    }
    int32_t num_dims = static_cast<int32_t>(info.iterator_types.size());
    if (info.input_maps.size() != inputs.size()) {
        throw std::runtime_error("linalg_spec input_maps size mismatch for op: " + op_type);
    }
    if (info.output_maps.size() != outputs.size()) {
        throw std::runtime_error("linalg_spec output_maps size mismatch for op: " + op_type);
    }
    int32_t num_symbols = 0;
    if (!info.input_maps.empty())
        num_symbols = info.input_maps[0].num_symbols;
    else if (!info.output_maps.empty())
        num_symbols = info.output_maps[0].num_symbols;
    for (size_t i = 0; i < inputs.size(); ++i) {
        validate_affine_map(info.input_maps[i], inputs[i].shape.size(), num_dims, num_symbols,
            op_type);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        validate_affine_map(info.output_maps[i], outputs[i].shape.size(), num_dims, num_symbols,
            op_type);
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &t = inputs[i];
        const auto &map = info.input_maps[i];
        for (size_t ax = 0; ax < t.shape.size(); ++ax) {
            if (!has_any_dim(map.results[ax]) && t.shape[ax] != 1) {
                throw std::runtime_error("broadcast axis must be size-1 for op: " + op_type);
            }
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto &t = outputs[i];
        const auto &map = info.output_maps[i];
        for (size_t ax = 0; ax < t.shape.size(); ++ax) {
            if (!has_any_dim(map.results[ax]) && t.shape[ax] != 1) {
                throw std::runtime_error("broadcast axis must be size-1 for op: " + op_type);
            }
        }
    }
}

static std::vector<int64_t> get_loop_bounds(const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const OpAttributes &attrs,
    const LinalgOpInfo &info,
    const std::string &op_type) {
    auto bounds = attrs.get<std::vector<int64_t>>("loop_bounds", {});
    int32_t num_loops = static_cast<int32_t>(info.iterator_types.size());
    if (!bounds.empty()) {
        if (static_cast<int32_t>(bounds.size()) != num_loops) {
            throw std::runtime_error("loop_bounds size mismatch for op: " + op_type);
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
                                                     " for op: " + op_type);
                        }
                    }
                }
            }
        }
    };

    infer_from_maps(outputs, info.output_maps, "outputs");
    infer_from_maps(inputs, info.input_maps, "inputs");

    for (int32_t i = 0; i < num_loops; ++i) {
        if (inferred[i] <= 0) {
            throw std::runtime_error("loop_bounds required for non-projection map in op: " + op_type);
        }
    }
    return inferred;
}

static void validate_partition_plan(const TilePartitionPlan &plan,
    const std::optional<LinalgOpInfo> &linalg,
    const std::vector<TensorDesc> &outputs,
    const std::vector<int64_t> &loop_bounds,
    const std::string &type) {
    if (plan.space == TilePartitionSpace::LoopSpace) {
        if (!linalg) {
            throw std::runtime_error("loop-space partition requires linalg_spec for op: " + type);
        }
        const size_t expected = linalg->iterator_types.size();
        for (const auto &tile : plan.tiles) {
            if (tile.spans.size() != expected) {
                throw std::runtime_error("loop-space tile rank mismatch for op: " + type);
            }
            for (size_t axis = 0; axis < tile.spans.size(); ++axis) {
                const auto &span = tile.spans[axis];
                if (span.extent <= 0) {
                    throw std::runtime_error("tile extent must be positive for op: " + type);
                }
                if (span.offset < 0 || span.offset + span.extent > loop_bounds[axis]) {
                    throw std::runtime_error("loop-space tile span out of bounds for op: " + type);
                }
            }
        }
        return;
    }

    if (outputs.empty()) {
        throw std::runtime_error("output-space partition requires at least one output for op: " +
                                 type);
    }
    const auto &output = outputs.front();
    const size_t expected = output.shape.size();
    for (const auto &tile : plan.tiles) {
        if (tile.spans.size() != expected) {
            throw std::runtime_error("output-space tile rank mismatch for op: " + type);
        }
        for (size_t axis = 0; axis < tile.spans.size(); ++axis) {
            const auto &span = tile.spans[axis];
            if (span.extent <= 0) {
                throw std::runtime_error("tile extent must be positive for op: " + type);
            }
            if (span.offset < 0 || span.offset + span.extent > output.shape[axis]) {
                throw std::runtime_error("output-space tile span out of bounds for op: " + type);
            }
        }
    }
}

static void alloc_meta_slots(const OpGraph &g, TilingResult &out) {
    if (out.tile_meta_by_op.size() < g.ops.size()) {
        out.tile_meta_by_op.resize(g.ops.size());
    }
    if (out.tile_partition_by_op.size() < g.ops.size()) {
        out.tile_partition_by_op.resize(g.ops.size());
    }
    if (out.op_tile_ranges.size() < g.ops.size()) {
        out.op_tile_ranges.resize(g.ops.size(), {0, 0});
    }
}

static void emit_nodes_for_op(const OpNode &op, const TilePartitionPlan &partition, TilingResult &out) {
    uint32_t start = static_cast<uint32_t>(out.tile_graph.nodes.size());
    uint32_t count = static_cast<uint32_t>(partition.tiles.size());
    for (uint32_t i = 0; i < count; ++i) {
        TileNode n;
        n.id = static_cast<uint32_t>(out.tile_graph.nodes.size());
        n.op_id = static_cast<uint16_t>(op.id);
        n.tile_id = i;
        out.tile_graph.nodes.push_back(n);
    }
    out.op_tile_ranges[static_cast<size_t>(op.id)] = {start, count};
}

static std::vector<TensorDesc> collect_descs(const OpGraph &g, const std::vector<int> &tensor_ids) {
    std::vector<TensorDesc> descs;
    descs.reserve(tensor_ids.size());
    for (int tid : tensor_ids) {
        descs.push_back(g.tensor(tid).desc);
    }
    return descs;
}

static ResolvedOpInfo resolve_op_info(const OpGraph &g, const OpNode &op) {
    const auto *entry = global_op_registry().find(op.type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + op.type);
    }
    const auto *schema = default_op_schema_registry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + op.type + ")");
    }

    std::vector<TensorDesc> inputs = collect_descs(g, op.inputs);
    std::vector<TensorDesc> outputs = collect_descs(g, op.outputs);

    ResolvedOpInfo resolved;
    resolved.type = op.type;
    resolved.category = entry->category;
    resolved.tile_op_library_path = entry->tile_op_library_path;
    resolved.tile_op_function = entry->tile_op_function;
    resolved.resolved_attrs = op.attrs;

    std::vector<int64_t> loop_bounds;
    if (schema->linalg_spec) {
        resolved.linalg = schema->linalg_spec(inputs, op.attrs);
        validate_linalg_info(inputs, outputs, *resolved.linalg, op.type);
        loop_bounds = get_loop_bounds(inputs, outputs, op.attrs, *resolved.linalg, op.type);
    }

    const TileOpPrepareContext args_ctx{
        op.type,
        entry->category,
        inputs,
        outputs,
        op.attrs,
        resolved.linalg ? &*resolved.linalg : nullptr,
    };
    TileOpPrepareResult prepared = entry->prepare_fn(args_ctx);
    resolved.tile_sizes = std::move(prepared.tile_sizes);
    resolved.op_handle = prepared.op_handle;
    resolved.op_handle.set_kernel_info(resolved.tile_op_function, resolved.tile_op_library_path, entry->op_type);

    auto &registry = default_tiling_registry();
    const TilerFn *fn = registry.find(entry->category);

    const TilePartitionContext ctx{
        entry->category,
        inputs,
        outputs,
        resolved.tile_sizes,
        resolved.resolved_attrs,
        resolved.linalg ? &*resolved.linalg : nullptr,
    };
    resolved.partition = fn ? (*fn)(ctx) : tiler_fallback(ctx);
    validate_partition_plan(resolved.partition, resolved.linalg, outputs, loop_bounds, op.type);
    resolved.use_conservative_deps =
        !resolved.linalg || resolved.partition.space != TilePartitionSpace::LoopSpace;
    return resolved;
}

static TileMetaTable build_tile_meta(const OpNode &op, const ResolvedOpInfo &resolved) {
    TileMetaTable meta;
    if (resolved.linalg) {
        meta.linalg = resolved.linalg;
        meta.symbol_values = resolved.resolved_attrs.get<std::vector<int64_t>>("symbol_values", {});
        int32_t num_symbols = 0;
        if (!resolved.linalg->input_maps.empty())
            num_symbols = resolved.linalg->input_maps[0].num_symbols;
        else if (!resolved.linalg->output_maps.empty())
            num_symbols = resolved.linalg->output_maps[0].num_symbols;
        if (num_symbols > 0 && static_cast<int32_t>(meta.symbol_values.size()) != num_symbols) {
            throw std::runtime_error("symbol_values size mismatch for op: " + op.type);
        }
    }
    return meta;
}

} // namespace

Compiler::Compiler(GraphCache *cache) : cache_(cache) {}

LaunchPlan<> Compiler::compile_base(OpGraph g, const CompileOptions &opts) {
    if (opts.enable_op_opt) {
        optimize_op_graph(g);
    }

    const std::string key = (opts.enable_cache && cache_) ? hash_graph(g) : std::string{};
    if (opts.enable_cache && cache_) {
        if (auto hit = cache_->get(key)) {
            return *reinterpret_cast<LaunchPlan<> *>(hit->payload);
        }
    }

    TilingResult tiling;
    alloc_meta_slots(g, tiling);
    std::vector<OpHandle> op_handles(g.ops.size());
    std::vector<TileOpIoPlan> tile_op_io_by_op(g.ops.size());

    std::vector<ResolvedOpInfo> resolved_by_op(g.ops.size());
    for (auto &op : g.ops) {
        ResolvedOpInfo resolved = resolve_op_info(g, op);
        op.attrs = resolved.resolved_attrs;
        tiling.tile_partition_by_op[static_cast<size_t>(op.id)] = resolved.partition;
        tiling.tile_meta_by_op[static_cast<size_t>(op.id)] = build_tile_meta(op, resolved);
        op_handles[static_cast<size_t>(op.id)] = resolved.op_handle;
        tile_op_io_by_op[static_cast<size_t>(op.id)] =
            TileOpIoPlan{op.inputs, op.outputs};
        emit_nodes_for_op(op, resolved.partition, tiling);
        resolved_by_op[static_cast<size_t>(op.id)] = std::move(resolved);
    }

    build_tile_graph_edges(g, tiling);

    if (opts.enable_tile_opt) {
        optimize_tile_graph(tiling.tile_graph);
    }

    MemoryPlan mem = plan_memory(g);

    LaunchPlan<> plan;
    plan.tile_graph = std::move(tiling.tile_graph);
    plan.op_handles = std::move(op_handles);
    plan.tile_op_io_by_op = std::move(tile_op_io_by_op);
    plan.memory_plan = std::move(mem);
    auto cb_ctx_data = build_cb_ctx_data(g, plan.tile_graph, tiling.op_tile_ranges);
    plan.ctx = make_cb_ctx_view(cb_ctx_data);
    plan.sync_serialized_cb_ctx();

    if (opts.enable_cache && cache_) {
        auto *stored = new LaunchPlan<>(plan);
        cache_->put(key, stored);
    }

    return plan;
}

} // namespace mk
