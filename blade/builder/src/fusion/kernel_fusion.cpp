#include "fusion/kernel_fusion.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../registry/op_registry_private.h"

#ifndef MK_PROJECT_SOURCE_DIR
#define MK_PROJECT_SOURCE_DIR "."
#endif

namespace mk {

namespace {

namespace fs = std::filesystem;

struct PhaseInfo {
    int opId;
    std::string opType;
    std::string sourcePath;
    std::string implName;        // kernelName + "_impl"
    MK_KernelType tileOpType;    // Cube / Vector / Mix
    uint32_t globalTileStart;    // in the original plan's tile id space
    uint32_t tileCount;
    uint32_t innerTileStart;     // offset in the fused inner tile id space
    uint32_t ioOffset;           // first io slot for this phase
    uint32_t ioCount;            // number of io slots for this phase
};

struct WavePlan {
    std::vector<uint32_t> phaseWave;
    std::vector<std::vector<size_t>> waves;
};

const char *typeLabel(MK_KernelType t) {
    switch (t) {
    case MK_KernelType::CUBE: return "Cube";
    case MK_KernelType::VEC: return "Vector";
    default: return "Mix";
    }
}

std::string stripLeadingDotSlash(std::string path)
{
    while (path.rfind("./", 0) == 0) {
        path.erase(0, 2);
    }
    return path;
}

std::string genericPath(const fs::path &path)
{
    return path.lexically_normal().generic_string();
}

bool sourcePathExists(const std::string &path)
{
    fs::path fsPath(path);
    if (fsPath.is_absolute()) {
        return fs::exists(fsPath);
    }
    return fs::exists(fs::path(MK_PROJECT_SOURCE_DIR) / fsPath) || fs::exists(fsPath);
}

void addCandidate(std::vector<std::string> &candidates, std::string candidate)
{
    candidate = genericPath(candidate);
    if (!candidate.empty()) {
        candidates.push_back(std::move(candidate));
    }
}

void addReplacedCandidate(
    std::vector<std::string> &candidates,
    const std::string &source,
    const std::string &from,
    const std::string &to)
{
    std::string candidate = source;
    const size_t pos = candidate.find(from);
    if (pos == std::string::npos) {
        return;
    }
    candidate.replace(pos, from.size(), to);
    addCandidate(candidates, "examples/" + candidate);
}

std::string resolveKernelSourcePath(const OpRegistryEntry &entry)
{
    const std::string original = genericPath(entry.tileOpSourcePath);
    if (sourcePathExists(original)) {
        return original;
    }

    const std::string relative = stripLeadingDotSlash(original);
    std::vector<std::string> candidates;
    addCandidate(candidates, "examples/" + relative);
    addReplacedCandidate(candidates, relative, "/kernel/", "/register/op_kernel/");
    addReplacedCandidate(candidates, relative, "/op_kernel/", "/register/op_kernel/");

    const std::string fileName = fs::path(relative).filename().generic_string();
    if (!entry.tileOpObjectName.empty() && !fileName.empty()) {
        addCandidate(candidates,
            "examples/operators/" + entry.tileOpObjectName + "/register/op_kernel/" + fileName);
    }

    for (const auto &candidate : candidates) {
        if (sourcePathExists(candidate)) {
            return candidate;
        }
    }

    return original;
}

template <class T>
void emitArray(std::ostringstream &os, const std::string &name,
    const std::string &type, const T *data, size_t count) {
    os << "static const " << type << " " << name << "[] = {";
    for (size_t i = 0; i < count; ++i) {
        if (i > 0) os << ",";
        if (i % 16 == 0) os << "\n    ";
        os << data[i];
    }
    os << "\n};\n\n";
}

void validateTopologicalOrder(const OpGraph &graph, const std::vector<int> &opIds)
{
    std::unordered_map<int, size_t> opPosition;
    opPosition.reserve(opIds.size());
    for (size_t i = 0; i < opIds.size(); ++i) {
        if (!opPosition.emplace(opIds[i], i).second) {
            throw std::runtime_error("generateFusedKernel: duplicate opId in fusion group");
        }
    }

    std::unordered_map<int, int> producerByTensor;
    for (const auto &op : graph.ops) {
        for (int tid : op.outputs) {
            producerByTensor[tid] = op.id;
        }
    }

    for (int consumerId : opIds) {
        const auto &consumer = graph.op(consumerId);
        const size_t consumerPos = opPosition.at(consumerId);
        for (int tid : consumer.inputs) {
            auto prodIt = producerByTensor.find(tid);
            if (prodIt == producerByTensor.end()) {
                continue;
            }
            auto posIt = opPosition.find(prodIt->second);
            if (posIt == opPosition.end() || prodIt->second == consumerId) {
                continue;
            }
            if (posIt->second > consumerPos) {
                throw std::runtime_error(
                    "generateFusedKernel: opIds must be topological; producer op " +
                    std::to_string(prodIt->second) + " appears after consumer op " +
                    std::to_string(consumerId));
            }
        }
    }
}

WavePlan buildWavePlan(
    const OpGraph &graph,
    const LaunchPlan<> &originalPlan,
    const std::vector<PhaseInfo> &phases)
{
    std::unordered_map<int, size_t> phaseIndexByOp;
    phaseIndexByOp.reserve(phases.size());
    for (size_t i = 0; i < phases.size(); ++i) {
        phaseIndexByOp[phases[i].opId] = i;
    }

    std::unordered_map<int, int> producerByTensor;
    for (const auto &op : graph.ops) {
        for (int tid : op.outputs) {
            producerByTensor[tid] = op.id;
        }
    }

    std::vector<std::unordered_set<size_t>> phasePreds(phases.size());
    auto addPhaseDep = [&](size_t pred, size_t succ) {
        if (pred != succ) {
            phasePreds[succ].insert(pred);
        }
    };

    WavePlan plan;
    plan.phaseWave.assign(phases.size(), 0);

    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &op = graph.op(phases[pi].opId);
        for (int tid : op.inputs) {
            auto prodIt = producerByTensor.find(tid);
            if (prodIt == producerByTensor.end()) {
                continue;
            }
            auto predIt = phaseIndexByOp.find(prodIt->second);
            if (predIt == phaseIndexByOp.end() || predIt->second == pi) {
                continue;
            }
            addPhaseDep(predIt->second, pi);
        }
    }

    std::unordered_map<uint32_t, size_t> phaseByTileNodeId;
    phaseByTileNodeId.reserve(originalPlan.tileGraph.nodes.size());
    for (const auto &node : originalPlan.tileGraph.nodes) {
        auto it = phaseIndexByOp.find(static_cast<int>(node.opId));
        if (it != phaseIndexByOp.end()) {
            phaseByTileNodeId[node.id] = it->second;
        }
    }
    for (const auto &edge : originalPlan.tileGraph.edges) {
        auto srcIt = phaseByTileNodeId.find(edge.src);
        auto dstIt = phaseByTileNodeId.find(edge.dst);
        if (srcIt != phaseByTileNodeId.end() && dstIt != phaseByTileNodeId.end()) {
            addPhaseDep(srcIt->second, dstIt->second);
        }
    }

    for (size_t pi = 0; pi < phases.size(); ++pi) {
        for (size_t pred : phasePreds[pi]) {
            if (pred > pi) {
                throw std::runtime_error(
                    "generateFusedKernel: opIds must be topological; producer op " +
                    std::to_string(phases[pred].opId) + " appears after consumer op " +
                    std::to_string(phases[pi].opId));
            }
            plan.phaseWave[pi] = std::max(plan.phaseWave[pi], plan.phaseWave[pred] + 1);
        }
    }

    uint32_t waveCount = 0;
    for (uint32_t wave : plan.phaseWave) {
        waveCount = std::max(waveCount, wave + 1);
    }
    plan.waves.assign(waveCount, {});
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        plan.waves[plan.phaseWave[pi]].push_back(pi);
    }
    return plan;
}

} // namespace

KernelFusionResult generateFusedKernel(
    const OpGraph &originalGraph,
    const LaunchPlan<> &originalPlan,
    const std::vector<int> &opIds,
    uint32_t externalOutputCount,
    const std::vector<size_t> &tilingDataSizes,
    const KernelFusionOptions &opts) {
    if (opIds.size() < 2) {
        throw std::runtime_error("generateFusedKernel: at least 2 opIds required");
    }
    if (opts.numCores == 0) {
        throw std::runtime_error("generateFusedKernel: numCores must be positive");
    }
    validateTopologicalOrder(originalGraph, opIds);

    // ── Collect per-phase info ──
    std::vector<PhaseInfo> phases;
    phases.reserve(opIds.size());

    uint32_t innerTileOffset = 0;
    uint32_t ioSlotOffset = 0;

    for (size_t pi = 0; pi < opIds.size(); ++pi) {
        const int opId = opIds[pi];
        const auto &op = originalGraph.op(opId);
        const auto *entry = globalOpRegistry().find(op.type);
        if (!entry || entry->tileOpSourcePath.empty()) {
            throw std::runtime_error(
                "generateFusedKernel: '" + op.type + "' has no sourcePath");
        }

        // Count tiles for this op in the original plan.
        uint32_t tileCount = 0;
        uint32_t globalStart = UINT32_MAX;
        for (const auto &node : originalPlan.tileGraph.nodes) {
            if (node.opId == static_cast<uint16_t>(opId)) {
                if (tileCount == 0) globalStart = node.id;
                ++tileCount;
            }
        }

        // IO slots: each phase gets its full original io (inputs + outputs +
        // workspaces), concatenated without sharing. Intermediate tensors may
        // appear twice. Keep this count exactly aligned with GraphBuilder's
        // fusedInputs layout; otherwise every phase following an op with a
        // workspace reads shifted pointers.
        const uint32_t ioCount =
            static_cast<uint32_t>(
                op.inputs.size() + op.outputs.size() + op.workspaces.size());

        phases.push_back(PhaseInfo{
            opId, op.type, entry->tileOpSourcePath,
            entry->tileOpFunction + "_impl",
            entry->tileOpType,
            globalStart, tileCount,
            innerTileOffset, ioSlotOffset, ioCount});
        phases.back().sourcePath = resolveKernelSourcePath(*entry);

        innerTileOffset += tileCount;
        ioSlotOffset += ioCount;
    }

    const uint32_t innerTotal = innerTileOffset;
    // IO = [phase0 io | phase1 io | ... | scoreboard | scoreboard target | externalOutputs].
    // HBM buffers after phase io: [scoreboard | scoreboard target | rowPtr | colIdx]
    const uint32_t scoreboardSlot = ioSlotOffset;
    const uint32_t scoreboardSlotTarget = scoreboardSlot + 1;
    const uint32_t rowPtrSlot = scoreboardSlotTarget + 1;
    const uint32_t colIdxSlot = rowPtrSlot + 1;
    const uint32_t totalIo = colIdxSlot + 1 + externalOutputCount;

    // ── Build inner scoreboard CSR ──
    // Include ALL edges between ops in the fusion group (not just adjacent pairs).
    std::vector<uint32_t> rowPtr(innerTotal + 1, 0);
    std::vector<uint32_t> colIdx;
    std::vector<int32_t> indegree(innerTotal, 0);

    // Map global tile id → inner tile id for all group ops.
    auto toInner = [&](uint32_t globalId) -> int64_t {
        for (const auto &p : phases) {
            if (globalId >= p.globalTileStart &&
                globalId < p.globalTileStart + p.tileCount) {
                return static_cast<int64_t>(p.innerTileStart +
                                            (globalId - p.globalTileStart));
            }
        }
        return -1;
    };

    // First pass: count outgoing edges per inner tile.
    for (const auto &e : originalPlan.tileGraph.edges) {
        int64_t src = toInner(e.src);
        int64_t dst = toInner(e.dst);
        if (src < 0 || dst < 0 || src == dst) continue;
        rowPtr[static_cast<uint32_t>(src) + 1] += 1;
        indegree[static_cast<uint32_t>(dst)] += 1;
    }
    for (uint32_t i = 1; i <= innerTotal; ++i) rowPtr[i] += rowPtr[i - 1];
    colIdx.resize(rowPtr[innerTotal], 0);

    // Second pass: fill column indices.
    std::vector<uint32_t> cursor = rowPtr;
    for (const auto &e : originalPlan.tileGraph.edges) {
        int64_t src = toInner(e.src);
        int64_t dst = toInner(e.dst);
        if (src < 0 || dst < 0 || src == dst) continue;
        colIdx[cursor[static_cast<uint32_t>(src)]++] = static_cast<uint32_t>(dst);
    }

    // Static fusion only supports pure Cube or pure Vector groups. A mixed
    // static kernel needs a different launch/sync contract than this generator.
    const MK_KernelType fusedOpType = phases.front().tileOpType;
    if (fusedOpType == TileOpTypeMix) {
        throw std::runtime_error(
            "generateFusedKernel: static fusion only supports pure Cube or pure Vector ops; op '" +
            phases.front().opType + "' is Mix");
    }
    for (const auto &p : phases) {
        if (p.tileOpType == TileOpTypeMix) {
            throw std::runtime_error(
                "generateFusedKernel: static fusion only supports pure Cube or pure Vector ops; op '" +
                p.opType + "' is Mix");
        }
        if (p.tileOpType != fusedOpType) {
            throw std::runtime_error(
                "generateFusedKernel: static fusion only supports ops with one AIC/AIV type; got " +
                std::string(typeLabel(fusedOpType)) + " and " + typeLabel(p.tileOpType));
        }
    }

    std::vector<uint8_t> phaseNeedsWait(phases.size(), 0);
    std::vector<uint8_t> phaseHasSuccessors(phases.size(), 0);
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &p = phases[pi];
        for (uint32_t inner = p.innerTileStart; inner < p.innerTileStart + p.tileCount; ++inner) {
            if (indegree[inner] > 0) {
                phaseNeedsWait[pi] = 1;
            }
            if (rowPtr[inner + 1] > rowPtr[inner]) {
                phaseHasSuccessors[pi] = 1;
            }
        }
    }
    const WavePlan wavePlan = buildWavePlan(originalGraph, originalPlan, phases);

    // A one-to-one phase chain does not need the HBM scoreboard.  Every worker
    // executes the same logical tile ids in each wave, so phase p tile i has
    // returned on that worker before phase p+1 tile i is called.  This covers
    // the GLM all_reduce -> add_rms_norm -> dynamic_mx_quant decode pipeline.
    // Keeping the test structural makes the fast path safe for other chains
    // with the same tile contract as well.
    bool laneLocalPipeline = phases.size() >= 2 &&
        phases.front().tileCount > 0 &&
        wavePlan.phaseWave.size() == phases.size() &&
        colIdx.size() == phases.front().tileCount * (phases.size() - 1);
    if (laneLocalPipeline) {
        for (size_t pi = 1; pi < phases.size(); ++pi) {
            if (phases[pi].tileCount != phases.front().tileCount ||
                wavePlan.phaseWave[pi] != wavePlan.phaseWave[pi - 1] + 1) {
                laneLocalPipeline = false;
                break;
            }
            for (uint32_t i = 0; i < phases.front().tileCount; ++i) {
                const uint32_t src = phases[pi - 1].innerTileStart + i;
                const uint32_t expectedDst = phases[pi].innerTileStart + i;
                if (rowPtr[src + 1] - rowPtr[src] != 1 ||
                    colIdx[rowPtr[src]] != expectedDst ||
                    indegree[expectedDst] != 1) {
                    laneLocalPipeline = false;
                    break;
                }
            }
            if (!laneLocalPipeline) {
                break;
            }
        }
    }
    if (laneLocalPipeline) {
        std::fill(phaseNeedsWait.begin(), phaseNeedsWait.end(), 0);
        std::fill(phaseHasSuccessors.begin(), phaseHasSuccessors.end(), 0);
    }
    const char *directArEnv = std::getenv("MK_FUSE_AR_ADD_RMS_DIRECT");
    const bool directAllReduceAddRms = laneLocalPipeline && phases.size() == 2 &&
        phases[0].opType == "all_reduce" && phases[1].opType == "add_rms_norm" &&
        directArEnv != nullptr &&
        (std::string(directArEnv) == "1" || std::string(directArEnv) == "ON" ||
         std::string(directArEnv) == "on" || std::string(directArEnv) == "true");
    uint32_t maxWaveTileCount = 0;
    for (const auto &wave : wavePlan.waves) {
        uint32_t waveTotal = 0;
        for (size_t pi : wave) {
            waveTotal += phases[pi].tileCount;
        }
        maxWaveTileCount = std::max(maxWaveTileCount, waveTotal);
    }
    const uint32_t workerTileCount =
        (maxWaveTileCount > 0) ? std::min(opts.numCores, maxWaveTileCount) : opts.numCores;

    // ── Generate source ──
    std::ostringstream os;

    // Header comment.
    os << "// ─── Auto-generated fused kernel (" << phases.size()
       << " phases, " << typeLabel(fusedOpType) << ") ───\n// Ops:";
    for (const auto &p : phases) {
        os << " " << p.opType << "(" << p.tileCount << " tiles, "
           << typeLabel(p.tileOpType) << ")";
    }
    os << "\n// Inner total: " << innerTotal
       << "  Worker tiles: " << workerTileCount
       << "  Edges: " << rowPtr[innerTotal]
       << "  Lane-local pipeline: " << (laneLocalPipeline ? "yes" : "no")
       << "  Direct AR+norm: " << (directAllReduceAddRms ? "yes" : "no")
       << "  Cores: " << opts.numCores << "\n// Waves:";
    for (size_t wi = 0; wi < wavePlan.waves.size(); ++wi) {
        os << " [" << wi << ":";
        for (size_t pi : wavePlan.waves[wi]) {
            os << " " << phases[pi].opType << "(" << phases[pi].tileCount << ")";
        }
        os << "]";
    }
    os << "\n// IO:";
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &p = phases[pi];
        uint32_t end = p.ioOffset + p.ioCount - 1;
        os << " [" << p.ioOffset << ".." << end << "] " << p.opType;
        if (pi + 1 < phases.size()) os << " |";
    }
    os << " | [" << scoreboardSlot << "] scoreboard"
       << " | [" << scoreboardSlotTarget << "] scoreboardTarget"
       << " | [" << rowPtrSlot << "] rowPtr"
       << " | [" << colIdxSlot << "] colIdx (all HBM)\n\n";

    // Includes (deduplicated — same op type fused multiple times must not
    // #include the same .cpp twice, as that would cause duplicate definitions).
    KernelFusionResult result;
    std::unordered_set<std::string> includedPaths;
    for (const auto &p : phases) {
        if (includedPaths.insert(p.sourcePath).second) {
            os << "#include \"" << p.sourcePath << "\"\n";
        }
        result.sourcePaths.push_back(p.sourcePath);
    }
    os << "\n";

    // Precompute tiling offsets.
    std::vector<size_t> tilingOffsets(phases.size(), 0);
    for (size_t pi = 1; pi < phases.size(); ++pi) {
        tilingOffsets[pi] = tilingOffsets[pi - 1];
        if (pi - 1 < tilingDataSizes.size()) {
            tilingOffsets[pi] += tilingDataSizes[pi - 1];
        }
    }

    // Fused kernel name.
    std::string fusedName = "fused";
    for (const auto &p : phases) fusedName += "_" + p.opType;

    // No external declarations — device functions cannot have file-scope data.
    // All sync logic is inlined as hardcoded atomic operations.
    os << "// tileId = coreId (0..numCores-1), tileCnt = fusedTileCount.\n"
       << "// All HBM buffers pre-initialized by BufferManager.\n"
       << "extern \"C\" __attribute__((noinline)) __aicore__ void " << fusedName
       << "_impl(__gm__ uint8_t *ios, __gm__ uint8_t *tiling, uint16_t tileId, uint16_t tileCnt) {\n"
       << "    __gm__ uint64_t *iosPtr = (__gm__ uint64_t*)ios;\n"
       << "    __gm__ int32_t *scoreboard = reinterpret_cast<__gm__ int32_t *>(iosPtr["
       << scoreboardSlot << "]);\n"
       << "    __gm__ int32_t *scoreboardTarget = reinterpret_cast<__gm__ int32_t *>(iosPtr["
       << scoreboardSlotTarget << "]);\n"
       << "    __gm__ uint32_t *rowPtr = reinterpret_cast<__gm__ uint32_t *>(iosPtr["
       << rowPtrSlot << "]);\n"
       << "    __gm__ uint32_t *colIdx = reinterpret_cast<__gm__ uint32_t *>(iosPtr["
       << colIdxSlot << "]);\n\n";

    os << "    uint32_t workerCount = (tileCnt == 0) ? " << opts.numCores << " : tileCnt;\n"
       << "    if (workerCount > " << opts.numCores << ") workerCount = " << opts.numCores << ";\n"
       << "    if (workerCount == 0) workerCount = 1;\n\n";

    if (directAllReduceAddRms) {
        const auto &ar = phases[0];
        const auto &norm = phases[1];
        os << "    // Direct all-reduce -> add-rms-norm: consume the remote reduced shard\n"
           << "    // in the norm kernel and skip the intermediate all-gather GM copy.\n"
           << "    __gm__ AllReduceTilingData *arTiling = "
           << "reinterpret_cast<__gm__ AllReduceTilingData *>(tiling + "
           << tilingOffsets[0] << ");\n"
           << "    if (tileId < arTiling->rankSize) {\n"
           << "        GM_ADDR reducedRow = all_reduce_shmem<bfloat16_t, false>(\n"
           << "            (GM_ADDR)iosPtr[" << ar.ioOffset << "], "
           << "(GM_ADDR)iosPtr[" << ar.ioOffset + 1 << "], "
           << "(GM_ADDR)iosPtr[" << ar.ioOffset + 2 << "],\n"
           << "            arTiling->len, arTiling->rank, arTiling->rankSize, tileId);\n"
           << "        uint64_t shardBytes = static_cast<uint64_t>(arTiling->len / "
           << "arTiling->rankSize) * sizeof(bfloat16_t);\n"
           << "        GM_ADDR reducedBase = (GM_ADDR)(reinterpret_cast<uint64_t>(reducedRow) - "
           << "static_cast<uint64_t>(tileId) * shardBytes);\n"
           << "        add_rms_norm_bf16_addr_impl(\n"
           << "            reducedBase, (GM_ADDR)iosPtr[" << norm.ioOffset + 1 << "], "
           << "(GM_ADDR)iosPtr[" << norm.ioOffset + 2 << "],\n"
           << "            (GM_ADDR)iosPtr[" << norm.ioOffset + 3 << "], "
           << "(GM_ADDR)iosPtr[" << norm.ioOffset + 4 << "], "
           << "(GM_ADDR)iosPtr[" << norm.ioOffset + 5 << "],\n"
           << "            tiling + " << tilingOffsets[1]
           << ", static_cast<uint16_t>(tileId), " << norm.tileCount << ");\n"
           << "    }\n\n";
    } else for (size_t wi = 0; wi < wavePlan.waves.size(); ++wi) {
        uint32_t waveTotal = 0;
        for (size_t pi : wavePlan.waves[wi]) {
            waveTotal += phases[pi].tileCount;
        }
        if (waveTotal == 0) {
            continue;
        }

        os << "    // Wave " << wi << ":";
        for (size_t pi : wavePlan.waves[wi]) {
            const auto &p = phases[pi];
            if (p.tileCount == 0) {
                continue;
            }
            os << " " << p.opType << "[" << p.tileCount << "]";
        }
        os << "\n"
           << "    for (uint32_t waveTileId = tileId; waveTileId < " << waveTotal
           << "; waveTileId += workerCount) {\n"
           << "        uint32_t localWaveTileId = waveTileId;\n";

        uint32_t cumulative = 0;
        bool firstBranch = true;
        for (size_t pi : wavePlan.waves[wi]) {
            const auto &p = phases[pi];
            if (p.tileCount == 0) {
                continue;
            }
            const uint32_t branchEnd = cumulative + p.tileCount;
            os << "        " << (firstBranch ? "if" : "else if")
               << " (localWaveTileId < " << branchEnd << ") {\n";
            if (cumulative == 0) {
                os << "            uint32_t t = localWaveTileId;\n";
            } else {
                os << "            uint32_t t = localWaveTileId - " << cumulative << ";\n";
            }
            if (p.innerTileStart == 0) {
                os << "            uint32_t innerTileId = t;\n";
            } else {
                os << "            uint32_t innerTileId = " << p.innerTileStart << " + t;\n";
            }
            if (phaseNeedsWait[pi]) {
                os << "            int32_t target = scoreboardTarget[innerTileId];\n"
                   << "            while (true) {\n"
                   << "                int32_t val = scoreboard[innerTileId];\n"
                   << "                if (val == target) {\n"
                   << "                    break;\n"
                   << "                }\n"
                   << "                dcci(&scoreboard[innerTileId], SINGLE_CACHE_LINE, CACHELINE_OUT);\n"
                   << "            }\n"
                   << "            set_atomic_add();\n"
                   << "            set_atomic_s32();\n"
                   << "            st_atomic(-target, scoreboard + innerTileId);\n"
                   << "            dcci(scoreboard + innerTileId, SINGLE_CACHE_LINE, CACHELINE_OUT);\n"
                   << "            set_atomic_none();\n";
            }

            os << "            " << p.implName
               << "((__gm__ uint8_t *)(iosPtr + " << p.ioOffset << ") , "
               << "tiling + " << tilingOffsets[pi] << ", "
               << "static_cast<uint16_t>(t), " << p.tileCount << ");\n";
            if (phaseHasSuccessors[pi]) {
                os << "            set_atomic_add();\n"
                   << "            set_atomic_s32();\n"
                   << "            for (uint32_t si = rowPtr[innerTileId]; si < rowPtr[innerTileId + 1]; ++si) {\n"
                   << "                st_atomic(1, scoreboard + colIdx[si]);\n"
                   << "                dcci(scoreboard + colIdx[si], SINGLE_CACHE_LINE, CACHELINE_OUT);\n"
                   << "            }\n"
                   << "            set_atomic_none();\n";
            }
            os << "        }\n";
            cumulative = branchEnd;
            firstBranch = false;
        }
        os << "    }\n\n";
    }

    os << "}\n\n"
       << "extern \"C\" __global__ __aicore__ void " << fusedName
       << "() {\n"
       << "    " << fusedName << "_impl(nullptr, nullptr, 0, 0);\n"
       << "}\n";

    result.source = os.str();
    result.ioLayout = FusedIoLayout{
        {}, scoreboardSlot, scoreboardSlotTarget, rowPtrSlot, colIdxSlot, totalIo, innerTotal, workerTileCount,
        std::vector<int32_t>(innerTotal, 0), indegree, rowPtr, colIdx, fusedOpType};
    result.ioLayout.ioOffsets.reserve(phases.size());
    for (const auto &p : phases) result.ioLayout.ioOffsets.push_back(p.ioOffset);
    return result;
}

} // namespace mk
