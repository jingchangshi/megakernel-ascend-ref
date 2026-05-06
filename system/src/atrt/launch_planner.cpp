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
    std::vector<int32_t> tileToOutputBuf;
    std::vector<int32_t> scoreboardBuf;
    std::vector<int32_t> readyTilesBuf;
    std::vector<char> opTypesBuf;
    uint32_t opTypeStride{0};
};

struct ResolvedOpInfo {
    std::vector<TileSize> tileSizes;
    OpTileMeta tileMeta;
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
    view.tileToOutput = storage.tileToOutputBuf.empty() ? nullptr : storage.tileToOutputBuf.data();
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
    const std::vector<std::pair<uint32_t, uint32_t>> &opRanges,
    const std::vector<OpTileMeta> &opTileMetaByOp) {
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

    storage.tileToOutputBuf.resize(nodeCount, 0);
    for (const auto &n : tg.nodes) {
        if (n.id >= nodeCount) {
            continue;
        }
        storage.tileToOpBuf[n.id] = static_cast<int32_t>(n.opId);
        storage.tileToLocalBuf[n.id] = static_cast<int32_t>(n.tileId);
    }

    // Populate tileToOutput from OpTileMeta
    for (size_t opIdx = 0; opIdx < opTileMetaByOp.size(); ++opIdx) {
        const auto &meta = opTileMetaByOp[opIdx];
        uint32_t opBase = meta.tileStart;
        for (size_t outIdx = 0; outIdx < meta.outputs.size(); ++outIdx) {
            const auto &outMeta = meta.outputs[outIdx];
            for (uint32_t t = 0; t < outMeta.tileCount; ++t) {
                uint32_t globalId = opBase + outMeta.tileStart + t;
                if (globalId < nodeCount) {
                    storage.tileToOutputBuf[globalId] = static_cast<int32_t>(outIdx);
                }
            }
        }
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

static std::vector<TensorDesc> collectDescs(
    const OpGraph &g, const std::vector<int> &tensorIds) {
    std::vector<TensorDesc> descs;
    descs.reserve(tensorIds.size());
    for (int tid : tensorIds) {
        descs.push_back(g.tensor(tid).desc);
    }
    return descs;
}

static void allocMetaSlots(const OpGraph &g, TilingResult &out) {
    if (out.opTileMetaByOp.size() < g.ops.size()) {
        out.opTileMetaByOp.resize(g.ops.size());
    }
    if (out.opTileRanges.size() < g.ops.size()) {
        out.opTileRanges.resize(g.ops.size(), {0, 0});
    }
}

static void emitNodesForOp(const OpNode &op, ResolvedOpInfo &resolved, TilingResult &out) {
    // All outputs of an op are produced by a SINGLE tile set.
    // Validate that every output with a partition agrees on tile count,
    // then create ONE set of tile nodes shared by all outputs.
    if (resolved.tileMeta.outputs.empty()) {
        out.opTileRanges[static_cast<size_t>(op.id)] = {0, 0};
        return;
    }

    // Determine the canonical tile count from the first output with a partition.
    uint32_t canonicalTileCount = 0;
    for (const auto &outMeta : resolved.tileMeta.outputs) {
        if (!outMeta.partition.tiles.empty()) {
            canonicalTileCount = static_cast<uint32_t>(outMeta.partition.tiles.size());
            break;
        }
    }

    // Validate all outputs with partitions have the same tile count.
    for (const auto &outMeta : resolved.tileMeta.outputs) {
        if (outMeta.partition.tiles.empty()) continue;
        const uint32_t tc = static_cast<uint32_t>(outMeta.partition.tiles.size());
        if (tc != canonicalTileCount) {
            throw std::runtime_error(
                "op '" + op.type + "': outputTile '" + outMeta.outputName +
                "' has " + std::to_string(tc) + " tiles, but expected " +
                std::to_string(canonicalTileCount) +
                " (all outputs must produce the same number of tiles)");
        }
    }

    // All outputs share the same tile range.
    uint32_t start = static_cast<uint32_t>(out.tileGraph.nodes.size());
    resolved.tileMeta.tileStart = start;

    for (auto &outMeta : resolved.tileMeta.outputs) {
        outMeta.tileStart = 0;  // shared — all start at 0 within the op's range
        outMeta.tileCount = canonicalTileCount;
    }

    // Create ONE set of tile nodes (not per output).
    for (uint32_t i = 0; i < canonicalTileCount; ++i) {
        TileNode n;
        n.id = static_cast<uint32_t>(out.tileGraph.nodes.size());
        n.opId = static_cast<uint16_t>(op.id);
        n.tileId = i;
        n.outputIndex = 0;
        out.tileGraph.nodes.push_back(n);
    }

    resolved.tileMeta.totalTileCount = canonicalTileCount;
    out.opTileRanges[static_cast<size_t>(op.id)] = {start, canonicalTileCount};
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

    resolved.tileMeta.coarse = schema->coarse;

    // Build a map from output name to TileSize
    std::unordered_map<std::string, size_t> tileSizeByName;
    for (size_t i = 0; i < resolved.tileSizes.size(); ++i) {
        tileSizeByName[resolved.tileSizes[i].outputName] = i;
    }

    // Every registered schema provides a tileSpec (coarse schemas also emit
    // one — see registerOpSerialized).
    if (!schema->tileSpec) {
        throw std::runtime_error("op schema missing tileSpec for op: " + op.type);
    }
    OpTileSpec tileSpec = schema->tileSpec(inputs, outputs, op.attrs);

    for (size_t outSpecIdx = 0; outSpecIdx < tileSpec.outputs.size(); ++outSpecIdx) {
        const auto &outSpec = tileSpec.outputs[outSpecIdx];

        OutputTileMeta outMeta;
        outMeta.outputName = outSpec.outputName;
        outMeta.tileDimNames = outSpec.tileDimNames;
        if (!schema->coarse) {
            outMeta.inputRegions = outSpec.inputRegions;
        }

        // The schema's output order mirrors op.outputs exactly — match by
        // position rather than comparing schema-domain names against graph
        // tensor names.
        int outputTensorId = -1;
        if (outSpecIdx < op.outputs.size()) {
            outputTensorId = op.outputs[outSpecIdx];
        }
        outMeta.outputTensorId = outputTensorId;

        // Get dimension extents from the output tensor shape
        if (outputTensorId >= 0) {
            outMeta.dimExtents = g.tensor(outputTensorId).desc.shape;
        }

        // Validate tileDimNames count matches output tensor rank
        if (!outMeta.dimExtents.empty() &&
            outSpec.tileDimNames.size() != outMeta.dimExtents.size()) {
            throw std::runtime_error(
                "tileDimNames count (" + std::to_string(outSpec.tileDimNames.size()) +
                ") does not match output tensor rank (" +
                std::to_string(outMeta.dimExtents.size()) + ") for output '" +
                outSpec.outputName + "' in op: " + op.type);
        }

        // Build the partition.
        // - If the tilingFunc supplied a TileSize for this output, use it
        //   (works for both exact and coarse schemas).
        // - Exact ops without a matching TileSize are a user error.
        // - Coarse ops without a matching TileSize fall back to a single tile
        //   covering the whole output; dependency edges are Conservative
        //   either way, so the user opts into TileSize only when they want
        //   multiple tile nodes.
        auto tileSizeIt = tileSizeByName.find(outSpec.outputName);
        if (tileSizeIt != tileSizeByName.end()) {
            const auto &tileSize = resolved.tileSizes[tileSizeIt->second];
            if (auto *regular = std::get_if<std::vector<int64_t>>(&tileSize.sizes)) {
                if (outMeta.dimExtents.empty()) {
                    throw std::runtime_error(
                        "cannot build regular partition without dimExtents for output '" +
                        outSpec.outputName + "' in op: " + op.type);
                }
                outMeta.partition = makeRegularPartition(outMeta.dimExtents, *regular);
            } else if (auto *irregular =
                           std::get_if<std::vector<std::vector<int64_t>>>(&tileSize.sizes)) {
                if (outMeta.dimExtents.empty()) {
                    throw std::runtime_error(
                        "cannot build irregular partition without dimExtents for output '" +
                        outSpec.outputName + "' in op: " + op.type);
                }
                outMeta.partition = makeIrregularPartition(outMeta.dimExtents, *irregular);
            }
        } else if (schema->coarse) {
            outMeta.partition =
                makeRegularPartition(outMeta.dimExtents, outMeta.dimExtents);
        } else {
            throw std::runtime_error("no TileSize for output '" + outSpec.outputName +
                                     "' in op: " + op.type);
        }

        resolved.tileMeta.outputs.push_back(std::move(outMeta));
    }

    if (!resolved.tileMeta.outputs.empty()) {
        std::unordered_set<int> coveredTensorIds;
        for (const auto &om : resolved.tileMeta.outputs) {
            coveredTensorIds.insert(om.outputTensorId);
        }
        const auto &firstPartition = resolved.tileMeta.outputs[0].partition;
        for (size_t oi = 0; oi < op.outputs.size(); ++oi) {
            int tid = op.outputs[oi];
            if (coveredTensorIds.count(tid)) continue;
            // Co-produced output — inherits the primary partition.
            OutputTileMeta coMeta;
            coMeta.outputName = "co_out" + std::to_string(oi);
            coMeta.outputTensorId = tid;
            coMeta.dimExtents = g.tensor(tid).desc.shape;
            coMeta.partition = firstPartition;
            // No inputRegions — dependency edges come from the primary output's reads.
            resolved.tileMeta.outputs.push_back(std::move(coMeta));
        }
    }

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
        tiling.opTileMetaByOp[static_cast<size_t>(op.id)] = std::move(resolved.tileMeta);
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
    auto cbCtxData = buildCbCtxData(g, plan.tileGraph, tiling.opTileRanges, tiling.opTileMetaByOp);
    plan.ctx = makeCbCtxView(cbCtxData);
    plan.syncSerializedCbCtx();

    if (opts.enableCache && cache_) {
        cache_->put(key, plan);
    }

    return plan;
}

} // namespace mk
