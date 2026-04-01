#include "atrt/launch_planner.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "atrt/optimizer/op_graph_optimizer.h"
#include "atrt/optimizer/tile_graph_optimizer.h"
#include "atrt/runtime/cb_ctx.h"
#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"
#include "tiling/affine_utils_private.h"
#include "tiling/partition_private.h"
#include "tiling/tile_graph_builder_private.h"

namespace mk {

namespace {

struct BuiltCbCtxData {
    std::vector<uint32_t> rowPtrBuf;
    std::vector<uint32_t> colIdxBuf;
    std::vector<uint32_t> indegreeBuf;
    std::vector<OpRange> opRangesBuf;
    std::vector<int32_t> tileToOpBuf;
    std::vector<int32_t> tileToLocalBuf;
    std::vector<int32_t> scoreboardBuf;
    std::vector<int32_t> readyTilesBuf;
    std::vector<char> opTypesBuf;
    uint32_t opTypeStride{0};
};

struct ResolvedOpInfo {
    std::vector<int64_t> tileSizes;
    TileOpMeta tileMeta;
    OpHandle opHandle;
    OpAttributes resolvedAttrs;
};

static CbCtxBase makeCbCtxView(BuiltCbCtxData &storage) {
    CbCtxBase view;
    view.rowPtr = storage.rowPtrBuf.empty() ? nullptr : storage.rowPtrBuf.data();
    view.colIndices = storage.colIdxBuf.empty() ? nullptr : storage.colIdxBuf.data();
    view.scoreboard =
        storage.scoreboardBuf.empty() ? nullptr : storage.scoreboardBuf.data();
    view.indegree = storage.indegreeBuf.empty() ? nullptr : storage.indegreeBuf.data();
    view.opRanges = storage.opRangesBuf.empty() ? nullptr : storage.opRangesBuf.data();
    view.tileToOp = storage.tileToOpBuf.empty() ? nullptr : storage.tileToOpBuf.data();
    view.tileToLocal = storage.tileToLocalBuf.empty() ? nullptr : storage.tileToLocalBuf.data();
    view.readyTiles = storage.readyTilesBuf.empty() ? nullptr : storage.readyTilesBuf.data();
    view.opTypesData = storage.opTypesBuf.empty() ? nullptr : storage.opTypesBuf.data();
    view.opTypeStride = storage.opTypeStride;
    view.opCount = static_cast<uint32_t>(storage.opRangesBuf.size());
    view.totalTileCount = static_cast<uint32_t>(storage.tileToOpBuf.size());
    view.readyTileCount = static_cast<uint32_t>(storage.readyTilesBuf.size());
    return view;
}

static BuiltCbCtxData buildCbCtxData(
    const OpGraph &g,
    const TileGraph &tg,
    const std::vector<std::pair<uint32_t, uint32_t>> &opRanges) {
    BuiltCbCtxData storage;
    const uint32_t nodeCount = static_cast<uint32_t>(tg.nodes.size());
    storage.rowPtrBuf.assign(nodeCount + 1, 0);
    storage.colIdxBuf.resize(tg.edges.size());
    storage.indegreeBuf.assign(nodeCount, 0);
    storage.tileToOpBuf.resize(nodeCount, 0);
    storage.tileToLocalBuf.resize(nodeCount, 0);
    storage.scoreboardBuf.assign(nodeCount, 0);
    storage.readyTilesBuf.clear();

    storage.opRangesBuf.resize(opRanges.size());
    for (size_t i = 0; i < opRanges.size(); ++i) {
        storage.opRangesBuf[i] = OpRange{opRanges[i].first, opRanges[i].second};
    }

    size_t maxOpTypeLen = 0;
    for (const auto &op : g.ops) {
        maxOpTypeLen = std::max(maxOpTypeLen, op.type.size());
    }
    storage.opTypeStride = static_cast<uint32_t>(maxOpTypeLen + 1);
    if (storage.opTypeStride > 0 && !g.ops.empty()) {
        storage.opTypesBuf.assign(
            static_cast<size_t>(storage.opTypeStride) * g.ops.size(), '\0');
        for (const auto &op : g.ops) {
            if (op.id < 0 || static_cast<size_t>(op.id) >= g.ops.size()) {
                continue;
            }
            char *dst = storage.opTypesBuf.data() +
                        static_cast<size_t>(op.id) * storage.opTypeStride;
            std::copy(op.type.begin(), op.type.end(), dst);
            dst[op.type.size()] = '\0';
        }
    }

    for (const auto &n : tg.nodes) {
        if (n.id >= nodeCount) {
            continue;
        }
        storage.tileToOpBuf[n.id] = static_cast<int32_t>(n.opId);
        storage.tileToLocalBuf[n.id] = static_cast<int32_t>(n.tileId);
    }

    for (const auto &e : tg.edges) {
        if (e.src < nodeCount) {
            storage.rowPtrBuf[e.src + 1] += 1;
        }
        if (e.dst < nodeCount) {
            storage.indegreeBuf[e.dst] += 1;
        }
    }

    for (size_t i = 1; i < storage.rowPtrBuf.size(); ++i) {
        storage.rowPtrBuf[i] += storage.rowPtrBuf[i - 1];
    }

    std::vector<uint32_t> cursor = storage.rowPtrBuf;
    for (const auto &e : tg.edges) {
        if (e.src >= nodeCount) {
            continue;
        }
        uint32_t pos = cursor[e.src]++;
        if (pos < storage.colIdxBuf.size()) {
            storage.colIdxBuf[pos] = e.dst;
        }
    }

    storage.scoreboardBuf.assign(nodeCount, 0);
    for (uint32_t i = 0; i < nodeCount; ++i) {
        storage.scoreboardBuf[i] = static_cast<int32_t>(storage.indegreeBuf[i]);
    }
    for (uint32_t i = 0; i < nodeCount; ++i) {
        if (storage.indegreeBuf[i] == 0) {
            storage.readyTilesBuf.push_back(static_cast<int32_t>(i));
        }
    }

    return storage;
}

static std::string encodeAttrValue(const AttrValue &value) {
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
                if (i > 0) {
                    oss << ",";
                }
                oss << v[i];
            }
            return oss.str();
        }
    }, value);
}

static void appendAttrs(std::ostringstream &oss, const OpAttributes &attrs) {
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(attrs.items.size());
    for (const auto &[key, value] : attrs.items) {
        entries.emplace_back(key, encodeAttrValue(value));
    }
    std::sort(entries.begin(), entries.end());
    for (const auto &[key, value] : entries) {
        oss << ";attr:" << key << "=" << value;
    }
}

static void appendTensorDesc(std::ostringstream &oss, const TensorDesc &desc) {
    oss << ":shape";
    for (auto d : desc.shape) {
        oss << "," << d;
    }
    oss << ":stride";
    for (auto s : desc.stride) {
        oss << "," << s;
    }
    oss << ":dtype=" << dtype_name(desc.dtype);
    oss << ":layout=" << static_cast<int>(desc.layout);
    oss << ":pool=" << static_cast<int>(desc.poolHint);
    oss << ":storage=" << static_cast<int>(desc.storageKind);
}

static std::string hashGraph(const OpGraph &g, const CompileOptions &opts) {
    std::ostringstream oss;
    oss << "ops=" << g.ops.size() << "|tensors=" << g.tensors.size();
    oss << "|enableOpOpt=" << static_cast<int>(opts.enableOpOpt);
    oss << "|enableTileOpt=" << static_cast<int>(opts.enableTileOpt);
    oss << "|opRegistryVersion=" << globalOpRegistry().version();
    oss << "|schemaRegistryVersion=" << defaultOpSchemaRegistry().version();
    for (const auto &t : g.tensors) {
        oss << ";t" << t.id << ":" << t.name;
        appendTensorDesc(oss, t.desc);
    }
    for (const auto &op : g.ops) {
        oss << ";op" << op.id << ":" << op.type;
        if (const auto *entry = globalOpRegistry().find(op.type)) {
            oss << "|category:" << entry->category;
            oss << "|kernel:" << entry->tileOpFunction;
            oss << "|library:" << entry->tileOpLibraryPath;
            oss << "|tileOpType:" << entry->tileOpType;
        }
        oss << "|inputs";
        for (int inputId : op.inputs) {
            oss << "," << inputId;
        }
        oss << "|outputs";
        for (int outputId : op.outputs) {
            oss << "," << outputId;
        }
        appendAttrs(oss, op.attrs);
    }
    return oss.str();
}

static std::unordered_map<std::string, int> buildTensorIdByName(const OpGraph &g) {
    std::unordered_map<std::string, int> byName;
    byName.reserve(g.tensors.size());
    for (const auto &tensor : g.tensors) {
        byName.emplace(tensor.name, tensor.id);
    }
    return byName;
}

static int32_t validateTileOpSpec(const std::vector<TensorDesc> &inputs,
    const std::vector<TensorDesc> &outputs,
    const TileOpSpec &spec,
    const std::string &opType) {
    int32_t numSymbols = -1;
    auto unifyNumSymbols = [&](int32_t candidate) -> int32_t {
        if (numSymbols < 0) {
            numSymbols = candidate;
        } else if (numSymbols != candidate) {
            throw std::runtime_error("tileOp symbol mismatch for op: " + opType);
        }
        return numSymbols;
    };

    for (const auto &view : spec.views) {
        const auto &tensorDescs =
            view.sourceKind == TileViewSourceKind::Input ? inputs : outputs;
        if (view.sourceIndex >= tensorDescs.size()) {
            throw std::runtime_error("tileOp view source out of range for op: " + opType);
        }
        const auto &src = tensorDescs[view.sourceIndex];
        validateAffineMap(view.sourceMap,
            src.shape.size(),
            static_cast<int32_t>(view.shape.size()),
            unifyNumSymbols(view.sourceMap.numSymbols),
            opType);
    }

    std::vector<uint8_t> coveredOutputs(outputs.size(), 0);
    auto validateBinding = [&](const TileTensorBinding &binding, bool expectOutput) {
        if (binding.viewIndex >= spec.views.size()) {
            throw std::runtime_error("tileOp binding view index out of range for op: " + opType);
        }
        const auto &view = spec.views[binding.viewIndex];
        const auto expectedKind = expectOutput ? TileViewSourceKind::Output
                                                 : TileViewSourceKind::Input;
        if (view.sourceKind != expectedKind) {
            throw std::runtime_error("tileOp binding uses wrong source kind for op: " + opType);
        }
        if (binding.axisBindings.size() != view.shape.size()) {
            throw std::runtime_error("tileOp binding rank mismatch for op: " + opType);
        }
        for (size_t axis = 0; axis < binding.axisBindings.size(); ++axis) {
            const auto &axisBinding = binding.axisBindings[axis];
            switch (axisBinding.kind) {
            case TileAxisBindingKind::LoopSpan:
            case TileAxisBindingKind::OffsetSpan:
                if (axisBinding.loopIndex >= spec.iteratorTypes.size()) {
                    throw std::runtime_error(
                        "tileOp loop binding out of range for op: " + opType);
                }
                if (axisBinding.kind == TileAxisBindingKind::OffsetSpan &&
                    axisBinding.offset < 0) {
                    throw std::runtime_error(
                        "tileOp offsetSpan must be non-negative for op: " + opType);
                }
                break;
            case TileAxisBindingKind::Full:
                if (view.shape[axis] <= 0) {
                    throw std::runtime_error("tileOp full() requires positive view extent for op: " +
                                             opType);
                }
                break;
            case TileAxisBindingKind::Point:
                if (axisBinding.point < 0 || axisBinding.point >= view.shape[axis]) {
                    throw std::runtime_error("tileOp point() is out of range for op: " + opType);
                }
                break;
            }
        }
        if (expectOutput) {
            coveredOutputs[view.sourceIndex] += 1;
        }
    };

    for (const auto &binding : spec.inputs) {
        validateBinding(binding, false);
    }
    if (spec.outputs.empty()) {
        throw std::runtime_error("tileOp must declare at least one output binding for op: " +
                                 opType);
    }
    for (const auto &binding : spec.outputs) {
        validateBinding(binding, true);
    }

    for (size_t i = 0; i < coveredOutputs.size(); ++i) {
        if (coveredOutputs[i] != 1) {
            throw std::runtime_error(
                "tileOp must cover each public output exactly once for op: " + opType);
        }
    }

    return std::max<int32_t>(numSymbols, 0);
}

static std::vector<int64_t> inferLoopBounds(const std::vector<TileTensorBindingMeta> &inputs,
    const std::vector<TileTensorBindingMeta> &outputs,
    const std::vector<IteratorType> &iteratorTypes,
    const OpAttributes &attrs,
    const std::string &opType) {
    auto bounds = attrs.get<std::vector<int64_t>>("loopBounds",
        attrs.get<std::vector<int64_t>>("loopBounds", {}));
    const size_t loopCount = iteratorTypes.size();
    if (!bounds.empty()) {
        if (bounds.size() != loopCount) {
            throw std::runtime_error("loopBounds size mismatch for op: " + opType);
        }
        for (auto bound : bounds) {
            if (bound <= 0) {
                throw std::runtime_error("loopBounds must be positive for op: " + opType);
            }
        }
        return bounds;
    }

    std::vector<int64_t> inferred(loopCount, -1);
    auto applyBindings = [&](const std::vector<TileTensorBindingMeta> &bindings) {
        for (const auto &binding : bindings) {
            for (size_t axis = 0; axis < binding.axisBindings.size(); ++axis) {
                const auto &axisBinding = binding.axisBindings[axis];
                int64_t extent = -1;
                switch (axisBinding.kind) {
                case TileAxisBindingKind::LoopSpan:
                    extent = binding.viewShape[axis];
                    break;
                case TileAxisBindingKind::OffsetSpan:
                    extent = binding.viewShape[axis] - axisBinding.offset;
                    break;
                case TileAxisBindingKind::Full:
                case TileAxisBindingKind::Point:
                    break;
                }
                if (extent <= 0) {
                    continue;
                }
                if (axisBinding.kind != TileAxisBindingKind::LoopSpan &&
                    axisBinding.kind != TileAxisBindingKind::OffsetSpan) {
                    continue;
                }
                const size_t loop = axisBinding.loopIndex;
                if (inferred[loop] == -1) {
                    inferred[loop] = extent;
                } else if (inferred[loop] != extent) {
                    throw std::runtime_error("loop bound mismatch across tile bindings for op: " +
                                             opType);
                }
            }
        }
    };

    applyBindings(outputs);
    applyBindings(inputs);

    for (size_t i = 0; i < inferred.size(); ++i) {
        if (inferred[i] <= 0) {
            throw std::runtime_error("loopBounds required for unconstrained tileOp loop in op: " +
                                     opType);
        }
    }
    return inferred;
}

static std::vector<int32_t> collectTileLoops(const TileOpSpec &spec) {
    std::vector<bool> used(spec.iteratorTypes.size(), false);
    for (const auto &binding : spec.outputs) {
        for (const auto &axisBinding : binding.axisBindings) {
            if ((axisBinding.kind == TileAxisBindingKind::LoopSpan ||
                    axisBinding.kind == TileAxisBindingKind::OffsetSpan) &&
                spec.iteratorTypes[axisBinding.loopIndex] == IteratorType::Parallel) {
                used[axisBinding.loopIndex] = true;
            }
        }
    }
    std::vector<int32_t> tileLoops;
    for (size_t i = 0; i < used.size(); ++i) {
        if (used[i]) {
            tileLoops.push_back(static_cast<int32_t>(i));
        }
    }
    return tileLoops;
}

static void validatePartitionPlan(const TilePartitionPlan &plan,
    const TileOpMeta &meta,
    const std::string &opType) {
    if (meta.coarse) {
        if (plan.space != TilePartitionSpace::Coarse || plan.tiles.size() != 1) {
            throw std::runtime_error("coarse partition must contain one coarse tile for op: " +
                                     opType);
        }
        return;
    }

    if (plan.space != TilePartitionSpace::LoopSpace) {
        throw std::runtime_error("exact tile op requires loop-space partition for op: " + opType);
    }
    const size_t expected = meta.iteratorTypes.size();
    for (const auto &tile : plan.tiles) {
        if (tile.spans.size() != expected) {
            throw std::runtime_error("loop-space tile rank mismatch for op: " + opType);
        }
        for (size_t axis = 0; axis < tile.spans.size(); ++axis) {
            const auto &span = tile.spans[axis];
            if (span.extent <= 0) {
                throw std::runtime_error("tile extent must be positive for op: " + opType);
            }
            if (span.offset < 0 || span.offset + span.extent > meta.loopBounds[axis]) {
                throw std::runtime_error("loop-space tile span out of bounds for op: " + opType);
            }
        }
    }
}

static void allocMetaSlots(const OpGraph &g, TilingResult &out) {
    if (out.tileMetaByOp.size() < g.ops.size()) {
        out.tileMetaByOp.resize(g.ops.size());
    }
    if (out.opTileRanges.size() < g.ops.size()) {
        out.opTileRanges.resize(g.ops.size(), {0, 0});
    }
}

static void emitNodesForOp(const OpNode &op, ResolvedOpInfo &resolved, TilingResult &out) {
    uint32_t start = static_cast<uint32_t>(out.tileGraph.nodes.size());
    uint32_t tileLocal = 0;
    resolved.tileMeta.tileStart = start;
    resolved.tileMeta.tileCount = static_cast<uint32_t>(resolved.tileMeta.partition.tiles.size());
    for (uint32_t i = 0; i < resolved.tileMeta.tileCount; ++i) {
        TileNode n;
        n.id = static_cast<uint32_t>(out.tileGraph.nodes.size());
        n.opId = static_cast<uint16_t>(op.id);
        n.tileId = tileLocal++;
        out.tileGraph.nodes.push_back(n);
    }
    out.opTileRanges[static_cast<size_t>(op.id)] = {start, tileLocal};
}

static std::vector<TensorDesc> collectDescs(
    const OpGraph &g, const std::vector<int> &tensorIds) {
    std::vector<TensorDesc> descs;
    descs.reserve(tensorIds.size());
    for (int tid : tensorIds) {
        descs.push_back(g.tensor(tid).desc);
    }
    return descs;
}

static std::vector<TileTensorBindingMeta> resolveBindings(const std::vector<int> &tensorIds,
    const std::vector<TileTensorView> &views,
    const std::vector<TileTensorBinding> &bindings,
    TileViewSourceKind expectedKind,
    const std::string &opType) {
    std::vector<TileTensorBindingMeta> resolved;
    resolved.reserve(bindings.size());
    for (const auto &binding : bindings) {
        const auto &view = views[binding.viewIndex];
        if (view.sourceKind != expectedKind) {
            throw std::runtime_error("tileOp binding source kind mismatch for op: " + opType);
        }
        if (view.sourceIndex >= tensorIds.size()) {
            throw std::runtime_error("tileOp binding tensor index out of range for op: " + opType);
        }
        resolved.push_back(TileTensorBindingMeta{
            tensorIds[view.sourceIndex],
            view.shape,
            view.sourceMap,
            binding.axisBindings,
        });
    }
    return resolved;
}

static ResolvedOpInfo resolveOpInfo(const OpGraph &g, const OpNode &op) {
    const auto *entry = globalOpRegistry().find(op.type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + op.type);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + op.type + ")");
    }

    std::vector<TensorDesc> inputs = collectDescs(g, op.inputs);
    std::vector<TensorDesc> outputs = collectDescs(g, op.outputs);

    ResolvedOpInfo resolved;
    resolved.resolvedAttrs = op.attrs;

    const OpTilingContext tilingCtx{
        op.type,
        inputs,
        outputs,
        op.attrs,
    };
    InternalOpTilingResult tilingResult = entry->tilingFunc(tilingCtx);
    resolved.tileSizes = std::move(tilingResult.tileSizes);
    resolved.opHandle = std::move(tilingResult.opHandle);
    resolved.opHandle.setKernelInfo(
        entry->tileOpFunction, entry->tileOpLibraryPath, entry->tileOpType);

    if (schema->coarse) {
        resolved.tileMeta.coarse = true;
        resolved.tileMeta.partition = makeCoarsePartition();
        validatePartitionPlan(resolved.tileMeta.partition, resolved.tileMeta, op.type);
        return resolved;
    }

    if (!schema->tileOpSpec) {
        throw std::runtime_error("exact op schema missing tileOpSpec for op: " + op.type);
    }

    TileOpSpec spec = schema->tileOpSpec(inputs, outputs, op.attrs);
    const int32_t numSymbols = validateTileOpSpec(inputs, outputs, spec, op.type);

    const auto symbolValues =
        resolved.resolvedAttrs.get<std::vector<int64_t>>("symbolValues",
            resolved.resolvedAttrs.get<std::vector<int64_t>>("symbolValues", {}));
    if (numSymbols > 0 && static_cast<int32_t>(symbolValues.size()) != numSymbols) {
        throw std::runtime_error("symbolValues size mismatch for op: " + op.type);
    }

    resolved.tileMeta.coarse = false;
    resolved.tileMeta.iteratorTypes = spec.iteratorTypes;
    resolved.tileMeta.symbolValues = symbolValues;
    resolved.tileMeta.inputs =
        resolveBindings(op.inputs, spec.views, spec.inputs, TileViewSourceKind::Input, op.type);
    resolved.tileMeta.outputs =
        resolveBindings(op.outputs, spec.views, spec.outputs, TileViewSourceKind::Output, op.type);
    resolved.tileMeta.loopBounds = inferLoopBounds(
        resolved.tileMeta.inputs,
        resolved.tileMeta.outputs,
        spec.iteratorTypes,
        op.attrs,
        op.type);

    const std::vector<int32_t> tileLoops = collectTileLoops(spec);
    TilePartitionContext partitionCtx{
        entry->category,
        resolved.tileMeta.loopBounds,
        tileLoops,
        resolved.tileSizes,
    };
    resolved.tileMeta.partition = partitionTileOp(partitionCtx);
    validatePartitionPlan(resolved.tileMeta.partition, resolved.tileMeta, op.type);
    return resolved;
}

} // namespace

LaunchPlanner::LaunchPlanner(GraphCache *cache) : cache_(cache) {}

LaunchPlan<> LaunchPlanner::buildLaunchPlanBase(OpGraph g, const CompileOptions &opts) {
    if (opts.enableOpOpt) {
        optimizeOpGraph(g);
    }

    const std::string key = (opts.enableCache && cache_) ? hashGraph(g, opts) : std::string{};
    if (opts.enableCache && cache_) {
        if (auto hit = cache_->get(key)) {
            return hit->payload;
        }
    }

    TilingResult tiling;
    allocMetaSlots(g, tiling);
    std::vector<OpHandle> opHandles(g.ops.size());
    std::vector<TileOpIoPlan> tileOpIoByOp(g.ops.size());
    for (auto &op : g.ops) {
        ResolvedOpInfo resolved = resolveOpInfo(g, op);
        op.attrs = resolved.resolvedAttrs;
        opHandles[static_cast<size_t>(op.id)] = resolved.opHandle;
        if (op.inputs.size() + op.outputs.size() > OpHandle::kIoCapacity) {
            throw std::runtime_error("op IO count exceeds OpHandle capacity for op: " + op.type);
        }
        tileOpIoByOp[static_cast<size_t>(op.id)] = TileOpIoPlan{op.inputs, op.outputs};
        emitNodesForOp(op, resolved, tiling);
        tiling.tileMetaByOp[static_cast<size_t>(op.id)] = std::move(resolved.tileMeta);
    }

    buildTileGraphEdges(g, tiling);

    if (opts.enableTileOpt) {
        optimizeTileGraph(tiling.tileGraph);
    }

    MemoryPlan mem = planMemory(g);

    LaunchPlan<> plan;
    plan.tileGraph = std::move(tiling.tileGraph);
    plan.opHandles = std::move(opHandles);
    plan.tileOpIoByOp = std::move(tileOpIoByOp);
    plan.memoryPlan = std::move(mem);
    plan.tensorIdByName = buildTensorIdByName(g);
    auto cbCtxData = buildCbCtxData(g, plan.tileGraph, tiling.opTileRanges);
    plan.ctx = makeCbCtxView(cbCtxData);
    plan.syncSerializedCbCtx();

    if (opts.enableCache && cache_) {
        cache_->put(key, plan);
    }

    return plan;
}

} // namespace mk
