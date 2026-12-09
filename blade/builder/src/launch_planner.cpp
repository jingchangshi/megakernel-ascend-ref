#include "launch_planner.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "logger.h"
#include "optimizer/op_graph_optimizer.h"
#include "optimizer/tile_graph_optimizer.h"
#include "launch_plan/cb_ctx.h"
#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"
#include "tiling/tile_graph_builder_private.h"


namespace mk {

namespace {

// Serialized tile metadata is read by the runtime through CounterSyncInfo.
static_assert(sizeof(HostCounterSyncInfo) == sizeof(::CounterSyncInfo));
static_assert(offsetof(HostCounterSyncInfo, myCount) ==
              offsetof(::CounterSyncInfo, myCount));
static_assert(offsetof(HostCounterSyncInfo, myCounter) ==
              offsetof(::CounterSyncInfo, myCounter));
static_assert(offsetof(HostCounterSyncInfo, depCount) ==
              offsetof(::CounterSyncInfo, depCount));
static_assert(offsetof(HostCounterSyncInfo, skipPreDispatch) ==
              offsetof(::CounterSyncInfo, skipPreDispatch));
static_assert(offsetof(HostCounterSyncInfo, inlineSync) ==
              offsetof(::CounterSyncInfo, inlineSync));
static_assert(offsetof(HostCounterSyncInfo, nextTileSkipPreDispatch) ==
              offsetof(::CounterSyncInfo, nextTileSkipPreDispatch));
static_assert(offsetof(HostCounterSyncInfo, depListOffset) ==
              offsetof(::CounterSyncInfo, depListOffset));

/// Resolve operator .o file path based on megaHome and objectName.
/// Convention: <megaHome>/examples/operators/<objectName>/<objectName>.o
std::string resolveObjectPath(const std::string &megaHome,
                              const std::string &objectName) {
    if (objectName.find('/') != std::string::npos) {
        return objectName;
    }
    std::string path = megaHome + "/examples/operators/" + objectName + "/" + objectName + ".o";
    if (access(path.c_str(), F_OK) != 0) {
        throw std::runtime_error(
            "kernel object not found: " + path +
            " (megaHome=" + megaHome + ", objectName=" + objectName + ")");
    }
    return path;
}

struct BuiltCbCtxData {
    std::vector<Op> opsBuf;
    std::vector<Tile> tilesBuf;
    std::vector<uint32_t> edgesBuf;
    std::vector<uint32_t> readyTilesBuf;
    std::vector<int32_t> scoreboardBuf;
    std::vector<char> opTypesBuf;
    uint32_t opTypeStride{0};
    std::vector<int32_t> countersBuf;
    std::vector<uint32_t> counterDepListBuf;
    std::vector<HostCounterSyncInfo> counterSyncInfoBuf;
};

struct ResolvedOpInfo {
    std::vector<TileSize> tileSizes;
    OpTileMeta tileMeta;
    OpHandle opHandle;
    OpAttributes resolvedAttrs;
};

constexpr const char *kStaticFusedExecTileCountAttr = "__mk_static_fused_exec_tile_count";
constexpr const char *kStaticFusedNumCoresAttr = "__mk_static_fused_num_cores";

static bool isStaticFusedOp(const OpNode &op) {
    return op.attrs.get<int64_t>(kStaticFusedExecTileCountAttr, int64_t{0}) > 0;
}

static uint32_t staticFusedExecTileCount(const OpNode &op) {
    const int64_t execTileCount =
        op.attrs.get<int64_t>(kStaticFusedExecTileCountAttr, int64_t{0});
    const int64_t numCores =
        op.attrs.get<int64_t>(kStaticFusedNumCoresAttr, execTileCount);
    if (execTileCount <= 0) {
        throw std::runtime_error(
            "static fused op '" + op.type + "' requires positive executable tile count");
    }
    if (numCores <= 0) {
        throw std::runtime_error(
            "static fused op '" + op.type + "' requires positive numCores");
    }
    if (execTileCount > numCores) {
        throw std::runtime_error(
            "static fused op '" + op.type + "' has " +
            std::to_string(execTileCount) + " executable tiles, exceeding numCores " +
            std::to_string(numCores));
    }
    return static_cast<uint32_t>(execTileCount);
}

static CbCtxBase makeCbCtxView(BuiltCbCtxData &storage) {
    CbCtxBase view;
    view.ops = storage.opsBuf.empty() ? nullptr : storage.opsBuf.data();
    view.tiles = storage.tilesBuf.empty() ? nullptr : storage.tilesBuf.data();
    view.edges = storage.edgesBuf.empty() ? nullptr : storage.edgesBuf.data();
    view.readyTiles = storage.readyTilesBuf.empty() ? nullptr : storage.readyTilesBuf.data();
    view.scoreboard = storage.scoreboardBuf.empty() ? nullptr : storage.scoreboardBuf.data();
    view.opTypesData = storage.opTypesBuf.empty() ? nullptr : storage.opTypesBuf.data();
    view.counters = storage.countersBuf.empty() ? nullptr : storage.countersBuf.data();
    view.countersCopy = storage.countersBuf.empty() ? nullptr : storage.countersBuf.data();
    view.counterDepList = storage.counterDepListBuf.empty() ? nullptr : storage.counterDepListBuf.data();
    view.counterSyncInfo = storage.counterSyncInfoBuf.empty() ? nullptr : storage.counterSyncInfoBuf.data();
    view.opTypeStride = storage.opTypeStride;
    view.opCount = static_cast<uint32_t>(storage.opsBuf.size());
    view.edgeCount = static_cast<uint32_t>(storage.edgesBuf.size());
    view.totalTileCount = static_cast<uint32_t>(storage.tilesBuf.size());
    view.readyTileCount = static_cast<uint32_t>(storage.readyTilesBuf.size());
    return view;
}

static BuiltCbCtxData buildCbCtxData(
    const OpGraph &g,
    const TileGraph &tg,
    const std::vector<std::pair<uint32_t, uint32_t>> &ops,
    const std::vector<OpTileMeta> &opTileMetaByOp,
    bool staticScheduling) {
    pid_t pid = getpid();
    BuiltCbCtxData storage;
    storage.opsBuf.resize(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        storage.opsBuf[i] = Op{ops[i].first, ops[i].second};
    }
    const uint32_t nodeCount = static_cast<uint32_t>(tg.nodes.size());
    storage.tilesBuf.resize(nodeCount);
    storage.edgesBuf.reserve(tg.edges.size());
    storage.scoreboardBuf.assign(nodeCount, 0);
    // tileGlobal->postTiles
    std::vector<std::vector<uint32_t>> tileToPostTiles(nodeCount);
    // Build per-tile incoming edge map (dst -> [src, ...])
    std::vector<std::vector<uint32_t>> tileToPrevTiles(nodeCount);
    for (const auto &e : tg.edges) {
        if(e.origin == EdgeOrigin::Hidden) {  // filter hidden edge
            continue;
        }
        tileToPostTiles[e.src].push_back(e.dst);
        tileToPrevTiles[e.dst].push_back(e.src);
        storage.scoreboardBuf[e.dst] += 1;
    }
    uint32_t offset = 0;
    for (const auto &n : tg.nodes) {
        uint32_t postTilesCount = static_cast<uint32_t>(tileToPostTiles[n.id].size());
        storage.tilesBuf[n.id] = Tile{n.opId, n.tileId, offset, postTilesCount};
        if (postTilesCount == 0) {
            storage.tilesBuf[n.id].offset = UINT32_MAX;
            continue;
        }
        const auto &postTiles = tileToPostTiles[n.id];
        storage.edgesBuf.insert(storage.edgesBuf.end(), postTiles.begin(), postTiles.end());
        offset += postTilesCount;
    }

    for (uint32_t i = 0; i < nodeCount; ++i) {
        if (storage.scoreboardBuf[i] == 0) {
            storage.readyTilesBuf.push_back(i);
        }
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

    // 构建 counters 数组: counters[tile] = tileGlobal 的入度
    // 预计算每个 opId 是否为 Mix 类型，避免边循环中重复哈希查找
    const uint32_t opCount = static_cast<uint32_t>(g.ops.size());
    std::vector<uint8_t> opIsMix(opCount, 0);
    for (uint32_t opIdx = 0; opIdx < opCount; ++opIdx) {
        const auto *entry = globalOpRegistry().find(g.ops[opIdx].type);
        if (entry && entry->tileOpType == TileOpTypeMix) {
            opIsMix[opIdx] = 1;
        }
    }
    storage.countersBuf.assign(nodeCount, 0);
    for (const auto &e : tg.edges) {
        if (e.origin == EdgeOrigin::Hidden) {
            continue;
        }
        uint32_t srcOpId = storage.tilesBuf[e.src].opId;
        if (srcOpId == UINT16_MAX) {
            continue;
        }
        if (opIsMix[srcOpId]) {
            storage.countersBuf[e.dst] += 3;
        } else {
            storage.countersBuf[e.dst]++;
        }
    }

    storage.counterDepListBuf.assign(storage.edgesBuf.size(), 0);
    storage.counterSyncInfoBuf.resize(nodeCount);
    uint32_t depListCursor = 0;
    const uint32_t depListBaseOffset = 2U * nodeCount * COUNTER_INTERVAL;
    for (uint32_t i = 0; i < nodeCount; ++i) {
        const auto &tile = storage.tilesBuf[i];
        if (tile.opId == UINT16_MAX) {
            continue;
        }
        auto &info = storage.counterSyncInfoBuf[i];
        info.depCount = 0;
        info.skipPreDispatch = staticScheduling ? 0 : g.ops[tile.opId].skipPreDispatch;
        info.inlineSync = g.ops[tile.opId].inlineSync;
        info.nextTileSkipPreDispatch = 0;
        info.myCount = 0;
        info.depListOffset = depListBaseOffset +
                    depListCursor * static_cast<uint32_t>(sizeof(uint32_t));

        bool hasMySelf = false;
        const auto &prevTiles = tileToPrevTiles[i];
        for (const uint32_t prevTileId : prevTiles) {
            uint32_t prevOpId = storage.tilesBuf[prevTileId].opId;
            if (prevOpId == UINT16_MAX) {
                if (info.myCount >= MY_COUNTER_MAX_NUM) {
                    throw std::runtime_error(
                        "pre-dispatch myCounter overflow at global tile " + std::to_string(i) +
                        " (opId=" + std::to_string(tile.opId) +
                        ", tileId=" + std::to_string(tile.tileId) +
                        ", predecessors=" + std::to_string(prevTiles.size()) +
                        ", capacity=" + std::to_string(MY_COUNTER_MAX_NUM) + ")");
                }
                info.myCounter[info.myCount++] = static_cast<uint32_t>(prevTileId * COUNTER_INTERVAL);
            } else {
                if (!hasMySelf) {
                    if (info.myCount >= MY_COUNTER_MAX_NUM) {
                        throw std::runtime_error(
                            "pre-dispatch myCounter overflow at global tile " + std::to_string(i) +
                            " (opId=" + std::to_string(tile.opId) +
                            ", tileId=" + std::to_string(tile.tileId) +
                            ", predecessors=" + std::to_string(prevTiles.size()) +
                            ", capacity=" + std::to_string(MY_COUNTER_MAX_NUM) + ")");
                    }
                    info.myCounter[info.myCount++] = static_cast<uint32_t>(i * COUNTER_INTERVAL);
                    hasMySelf = true;
                }
            }
        }
        const auto &postTiles = tileToPostTiles[i];
        for (const uint32_t postTileId : postTiles) {
            bool curTileSkip = false;
            uint32_t dstOpId = storage.tilesBuf[postTileId].opId;
            const bool isDstVirtualNode = dstOpId == UINT16_MAX;
            if (isDstVirtualNode) {
                // If a virtual node fans out to a mix of skipPreDispatch and
                // normal consumers, notify it whenever ANY non-skip consumer
                // awaits it; suppress notifications ONLY if ALL consumers skip.
                const auto &nextPostTiles = tileToPostTiles[postTileId];
                bool anySkip = false;
                bool anyNonSkip = false;
                for (const uint32_t nextPostTileId : nextPostTiles) {
                    uint32_t nextDstOpId = storage.tilesBuf[nextPostTileId].opId;
                    if (!staticScheduling && nextDstOpId < g.ops.size() && g.ops[nextDstOpId].skipPreDispatch) {
                        anySkip = true;
                    } else {
                        anyNonSkip = true;
                    }
                }
                if (anySkip) {
                    info.nextTileSkipPreDispatch = 1;
                }
                curTileSkip = (anySkip && !anyNonSkip);
            } else {
                if (!staticScheduling && dstOpId < g.ops.size() && g.ops[dstOpId].skipPreDispatch) {
                    info.nextTileSkipPreDispatch = 1;
                    curTileSkip = true;
                }
            }
            if (curTileSkip) {
                continue;
            }
            if (info.depCount >= COUNTER_DEP_MAX_NUM) {
                throw std::runtime_error(
                    "pre-dispatch depList overflow at global tile " + std::to_string(i) +
                    " (opId=" + std::to_string(tile.opId) +
                    ", tileId=" + std::to_string(tile.tileId) +
                    ", successors=" + std::to_string(postTiles.size()) +
                    ", capacity=" + std::to_string(COUNTER_DEP_MAX_NUM) + ")");
            }
            if (depListCursor >= storage.counterDepListBuf.size()) {
                throw std::runtime_error("pre-dispatch packed depList exceeds tile graph edge count");
            }
            storage.counterDepListBuf[depListCursor++] =
                static_cast<uint32_t>(postTileId * COUNTER_INTERVAL);
            ++info.depCount;
        }
    }

#ifndef NDEBUG
    int maxMyCount = 0;
    int maxDepCount = 0;
    for (uint32_t i = 0; i < nodeCount; ++i) {
        auto &info = storage.counterSyncInfoBuf[i];
        const auto &tile = storage.tilesBuf[i];
        std::string depStr = "[PID " + std::to_string(pid) + "] buildCbCtxData, opId: " + std::to_string(tile.opId)
            + ", tileId: " + std::to_string(tile.tileId) + ", globalTileId: " + std::to_string(i)
            + ", skipPreDispatch: " + std::to_string(info.skipPreDispatch) + ", nextTileSkipPreDispatch: " + std::to_string(info.nextTileSkipPreDispatch)
            + ", myCounter=[";
        for (uint32_t j = 0; j < info.myCount; ++j) {
            if (j > 0) depStr += ", ";
            depStr += std::to_string(info.myCounter[j] / COUNTER_INTERVAL);
        };
        depStr += "], depList=[";
        const uint32_t depListStart =
            (info.depListOffset - depListBaseOffset) / sizeof(uint32_t);
        for (uint32_t j = 0; j < info.depCount; ++j) {
            if (j > 0) depStr += ", ";
            depStr += std::to_string(
                storage.counterDepListBuf[depListStart + j] / COUNTER_INTERVAL);
        }
        depStr += "], myCounterValue=[";
        for (uint32_t j = 0; j < info.myCount; ++j) {
            if (j > 0) depStr += ", ";
            depStr += std::to_string(storage.countersBuf[info.myCounter[j] / COUNTER_INTERVAL]);
        };
        depStr += "], depListValue=[";
        for (uint32_t j = 0; j < info.depCount; ++j) {
            if (j > 0) depStr += ", ";
            depStr += std::to_string(storage.countersBuf[
                storage.counterDepListBuf[depListStart + j] / COUNTER_INTERVAL]);
        };
        depStr += "]";
        if (info.myCount > maxMyCount) maxMyCount = info.myCount;
        if (info.depCount > maxDepCount) maxDepCount = info.depCount;
        mk_debug("%s", depStr.c_str());
    }
    mk_debug("maxMyCount: %d, maxDepCount: %d", maxMyCount, maxDepCount);
#endif

    {
        // Unconditionally validate that every counter slot awaited by any
        // non-skip real tile (including virtual star nodes) depletes to 0.
        std::vector<int32_t> remainCounters = storage.countersBuf;
        for (uint32_t i = 0; i < nodeCount; ++i) {
            const auto &info = storage.counterSyncInfoBuf[i];
            if (info.depCount == 0) continue;
            uint32_t srcOpId = storage.tilesBuf[i].opId;
            uint32_t decrement = (srcOpId != UINT16_MAX && opIsMix[srcOpId]) ? 3 : 1;
            const uint32_t depListStart =
                (info.depListOffset - depListBaseOffset) / sizeof(uint32_t);
            for (uint32_t j = 0; j < info.depCount; ++j) {
                uint32_t dst = storage.counterDepListBuf[depListStart + j] / COUNTER_INTERVAL;
                remainCounters[dst] -= decrement;
            }
        }
        bool allZero = true;
        std::vector<bool> checked(nodeCount, false);
        for (uint32_t i = 0; i < nodeCount; ++i) {
            if (storage.tilesBuf[i].opId == UINT16_MAX ||
                storage.counterSyncInfoBuf[i].skipPreDispatch != 0) {
                continue;
            }
            for (int idx = 0; idx < storage.counterSyncInfoBuf[i].myCount; idx++) {
                uint32_t counterSlot = static_cast<uint32_t>(
                    storage.counterSyncInfoBuf[i].myCounter[idx] / COUNTER_INTERVAL);
                if (counterSlot >= nodeCount || checked[counterSlot]) continue;
                checked[counterSlot] = true;
                int32_t val = remainCounters[counterSlot];
                if (val != 0) {
                    const auto &tile = storage.tilesBuf[counterSlot];
                    mk_err("[PID %d] VALIDATION FAILED: myCounter/%d=%d (opId=%d, tileId=%d, awaitedBy=%u), remainCounters=%d (expected 0)",
                           pid, COUNTER_INTERVAL, counterSlot, tile.opId, tile.tileId, i, val);
                    allZero = false;
                }
            }
        }
        if (!allZero) {
            throw std::runtime_error("pre-dispatch counter depletion validation failed");
        }
        mk_info("[PID %d] VALIDATION PASSED: all counters depleted to 0, COUNTER_INTERVAL=%d", pid, COUNTER_INTERVAL);
    }

#ifndef ENABLE_PLATFORM_A5
	// 展开 countersBuf 为 nodeCount*16 格式，满足运行时 cacheline 对齐要求
    {
        std::vector<int32_t> expanded(nodeCount * 16, 0);
        for (uint32_t i = 0; i < nodeCount; ++i) {
            expanded[i * 16] = storage.countersBuf[i];
        }
        storage.countersBuf = std::move(expanded);
    }
#endif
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
}

static std::string hashGraph(const OpGraph &g, const CompileOptions &opts) {
    std::ostringstream oss;
    oss << "ops=" << g.ops.size() << "|tensors=" << g.tensors.size();
    oss << "|enableOpOpt=" << static_cast<int>(opts.enableOpOpt);
    oss << "|enableTileOpt=" << static_cast<int>(opts.enableTileOpt);
    oss << "|staticScheduling=" << static_cast<int>(opts.staticScheduling);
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
            oss << "|object:" << entry->tileOpObjectName;
            oss << "|tileOpType:" << entry->tileOpType;
        }
        oss << "|inputs";
        for (int inputId : op.inputs) {
            oss << "," << inputId;
        }
        oss << "|inputShapes";
        for (const auto &shape : op.inputShapes) {
            oss << ";";
            for (int64_t dim : shape) {
                oss << dim << ",";
            }
        }
        oss << "|outputs";
        for (int outputId : op.outputs) {
            oss << "," << outputId;
        }
        oss << "|workspaces";
        for (int workspaceId : op.workspaces) {
            oss << "," << workspaceId;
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

    if (isStaticFusedOp(op)) {
        const uint32_t execTileCount = staticFusedExecTileCount(op);
        const uint32_t start = static_cast<uint32_t>(out.tileGraph.nodes.size());
        resolved.tileMeta.tileStart = start;
        for (auto &outMeta : resolved.tileMeta.outputs) {
            outMeta.tileStart = 0;
            outMeta.tileCount = execTileCount;
        }
        for (uint32_t i = 0; i < execTileCount; ++i) {
            TileNode n;
            n.id = static_cast<uint32_t>(out.tileGraph.nodes.size());
            n.opId = static_cast<uint16_t>(op.id);
            n.tileId = i;
            n.outputIndex = 0;
            out.tileGraph.nodes.push_back(n);
        }
        resolved.tileMeta.totalTileCount = execTileCount;
        out.opTileRanges[static_cast<size_t>(op.id)] = {start, execTileCount};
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

static void resolveOutputTile(const OpGraph &g, const OpNode &op, ResolvedOpInfo& resolved,
    const OpSchema * schema, OpTileSpec tileSpec)
{
    // Build a map from output name to TileSize
    std::unordered_map<std::string, size_t> tileSizeByName;
    for (size_t i = 0; i < resolved.tileSizes.size(); ++i) {
        tileSizeByName[resolved.tileSizes[i].outputName] = i;
    }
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
        if (!outMeta.dimExtents.empty() && outSpec.tileDimNames.size() != outMeta.dimExtents.size()) {
            throw std::runtime_error(
                "tileDimNames count (" + std::to_string(outSpec.tileDimNames.size()) +
                ") does not match output tensor rank (" +
                std::to_string(outMeta.dimExtents.size()) + ") for output '" +
                outSpec.outputName + "' in op: " + op.type);
        }

        auto tileSizeIt = tileSizeByName.find(outSpec.outputName);
        if (outMeta.dimExtents.empty()) {
            throw std::runtime_error(
                "cannot build regular/irregular/repeated partition without dimExtents for output '" +
                outSpec.outputName + "' in op: " + op.type);
        }
        if (tileSizeIt != tileSizeByName.end()) {
            const auto &tileSize = resolved.tileSizes[tileSizeIt->second];
            if (auto *regular = std::get_if<std::vector<int64_t>>(&tileSize.sizes)) {
                outMeta.partition = makeRegularPartition(outMeta.dimExtents, *regular);
            } else if (auto *irregular = std::get_if<std::vector<std::vector<int64_t>>>(&tileSize.sizes)) {
                outMeta.partition = makeIrregularPartition(outMeta.dimExtents, *irregular);
            } else if (auto *repeated = std::get_if<RepeatedTile>(&tileSize.sizes)) {
                outMeta.partition = makeRepeatedPartition(outMeta.dimExtents, repeated->tileSizes, repeated->repeat);
            }
        } else if (schema->coarse) {
            outMeta.partition = makeRegularPartition(outMeta.dimExtents, outMeta.dimExtents);
        } else {
            throw std::runtime_error("no TileSize for output '" + outSpec.outputName + "' in op: " + op.type);
        }

        resolved.tileMeta.outputs.push_back(std::move(outMeta));
    }
}

static ResolvedOpInfo resolveOpInfo(const OpGraph &g, const OpNode &op, const std::string &megaHome)
{
    const auto *entry = globalOpRegistry().find(op.type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + op.type);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + op.type + ")");
    }

    std::vector<TensorDesc> inputs = resolveOpInputDescs(g, op);
    std::vector<TensorDesc> outputs = collectDescs(g, op.outputs);

    ResolvedOpInfo resolved;
    resolved.resolvedAttrs = op.attrs;

    const OpTilingContext tilingCtx{op.type, inputs, outputs, op.attrs};
    InternalOpTilingResult tilingResult = entry->tilingFunc(tilingCtx);
    std::string kernelObjectPath = entry->tileOpSourcePath;
    if (!is_triton_op_type(entry->tileOpType)) {
        kernelObjectPath = resolveObjectPath(megaHome, entry->tileOpObjectName);
    }
    // if (!globalOpRegistry().isTritonFlag()) {
    //     printf("Execute tiling func to obtain tile information.\n");
    //     tilingResult = entry->tilingFunc(tilingCtx);
    //     kernelObjectPath = resolveObjectPath(megaHome, entry->tileOpObjectName);
    // }
    resolved.tileSizes = std::move(tilingResult.tileSizes);
    resolved.opHandle = std::move(tilingResult.opHandle);
    resolved.opHandle.setKernelInfo(
        entry->tileOpFunction, kernelObjectPath, entry->tileOpType);

    resolved.tileMeta.coarse = schema->coarse;

    // Every registered schema provides a tileSpec (coarse schemas also emit
    // one — see registerOpSerialized).
    if (!schema->tileSpec) {
        throw std::runtime_error("op schema missing tileSpec for op: " + op.type);
    }
    OpTileSpec tileSpec = schema->tileSpec(inputs, outputs, op.attrs);

    resolveOutputTile(g, op, resolved, schema, tileSpec);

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
        ResolvedOpInfo resolved = resolveOpInfo(g, op, opts.mega_kernel_home);
        op.attrs = resolved.resolvedAttrs;
        opHandles[static_cast<size_t>(op.id)] = resolved.opHandle;
        if (op.inputs.size() + op.outputs.size() + op.workspaces.size() > OpHandle::kIoCapacity) {
            throw std::runtime_error("op IO count exceeds OpHandle capacity for op: " + op.type);
        }
        tileOpIoByOp[static_cast<size_t>(op.id)] = TileOpIoPlan{op.inputs, op.outputs, op.workspaces};
        emitNodesForOp(op, resolved, tiling);
        tiling.opTileMetaByOp[static_cast<size_t>(op.id)] = std::move(resolved.tileMeta);
    }

    std::vector<std::pair<int, int>> coarseBinding;
    buildTileGraphEdges(g, tiling, coarseBinding);

    if (opts.enableTileOpt) {
        optimizeTileGraph(g, tiling.tileGraph, coarseBinding);
    }

    MemoryPlan mem = planMemory(g, coarseBinding);

    LaunchPlan<> plan;
    plan.tileGraph = std::move(tiling.tileGraph);
    plan.opHandles = std::move(opHandles);
    plan.tileOpIoByOp = std::move(tileOpIoByOp);
    plan.memoryPlan = std::move(mem);
    plan.tensorIdByName = buildTensorIdByName(g);
    plan.tensorInitData = g.tensorInitData;
    // Collect External tensor device addresses from OpGraph
    plan.externalAddrs.resize(g.tensors.size(), nullptr);
    for (const auto &t : g.tensors) {
        if (t.desc.poolHint == MemoryPool::External) {
            plan.externalAddrs[static_cast<size_t>(t.id)] = t.desc.externalAddr;
        }
    }
    auto cbCtxData = buildCbCtxData(g, plan.tileGraph, tiling.opTileRanges, tiling.opTileMetaByOp,
        opts.staticScheduling);

    // Aggregate per-tile syncMeta up to per-op. If every tile of an op packs the
    // same syncMeta (myCount/depCount/skipPreDispatch/nextTileSkipPreDispatch all
    // equal), store that packed value in OpHandle.unifiedSyncMeta so host
    // packLaunchMeta can skip the per-tile dependInfo four-field read. Otherwise
    // leave SYNC_META_SENTINEL and host falls back to reading dependInfo per tile.
    // AICore reads syncMeta only from launchMeta high 32 bits either way. Virtual
    // nodes (opId == UINT16_MAX) and ops with no tiles are excluded.
    {
        const uint32_t opCount = static_cast<uint32_t>(plan.opHandles.size());
        const uint32_t tileCount = static_cast<uint32_t>(cbCtxData.tilesBuf.size());
        std::vector<uint32_t> firstMeta(opCount, 0);
        std::vector<bool> seen(opCount, false);
        std::vector<bool> uniform(opCount, true);
        for (uint32_t i = 0; i < tileCount; ++i) {
            const auto &tile = cbCtxData.tilesBuf[i];
            if (tile.opId == UINT16_MAX || tile.opId >= opCount) {
                continue;
            }
            const auto &info = cbCtxData.counterSyncInfoBuf[i];
            const uint32_t meta = packSyncMeta(static_cast<uint32_t>(info.myCount),
                                               static_cast<uint32_t>(info.depCount),
                                               static_cast<uint32_t>(info.skipPreDispatch),
                                               static_cast<uint32_t>(info.nextTileSkipPreDispatch),
                                               static_cast<uint32_t>(info.inlineSync));
            if (!seen[tile.opId]) {
                firstMeta[tile.opId] = meta;
                seen[tile.opId] = true;
            } else if (firstMeta[tile.opId] != meta) {
                uniform[tile.opId] = false;
            }
        }
        for (uint32_t opId = 0; opId < opCount; ++opId) {
            plan.opHandles[opId].unifiedSyncMeta =
                (seen[opId] && uniform[opId]) ? firstMeta[opId] : SYNC_META_SENTINEL;
        }
    }

    plan.ctx = makeCbCtxView(cbCtxData);
    plan.syncSerializedCbCtx();

    if (opts.enableCache && cache_) {
        cache_->put(key, plan);
    }

    return plan;
}

namespace detail {
bool validateMixedSkipVirtualCbCtxForTest(
    const OpGraph &g,
    const TileGraph &tg,
    const std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges,
    uint32_t virtualNodeIdx,
    uint32_t producerNodeIdx) {
    std::vector<OpTileMeta> meta(g.ops.size());
    auto data = buildCbCtxData(g, tg, opTileRanges, meta, false);
    if (producerNodeIdx >= data.counterSyncInfoBuf.size()) {
        return false;
    }
    const auto &info = data.counterSyncInfoBuf[producerNodeIdx];
    const uint32_t depListBaseOffset = 2U * static_cast<uint32_t>(tg.nodes.size()) * COUNTER_INTERVAL;
    const uint32_t depListStart = (info.depListOffset - depListBaseOffset) / sizeof(uint32_t);
    bool foundVirtual = false;
    for (uint32_t j = 0; j < info.depCount; ++j) {
        if (data.counterDepListBuf[depListStart + j] / COUNTER_INTERVAL == virtualNodeIdx) {
            foundVirtual = true;
        }
    }
    return foundVirtual && (info.nextTileSkipPreDispatch == 1);
}
} // namespace detail

} // namespace mk
