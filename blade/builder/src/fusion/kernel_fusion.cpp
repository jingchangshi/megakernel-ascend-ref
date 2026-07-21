#include "fusion/kernel_fusion.h"

#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "../registry/op_registry_private.h"

namespace mk {

namespace {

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

    // ── Collect per-phase info ──
    std::vector<PhaseInfo> phases;
    phases.reserve(opIds.size());

    // Collect all tensors produced by any op in the group.
    std::unordered_set<int> groupOpSet(opIds.begin(), opIds.end());
    std::unordered_set<int> allProduced;
    for (int opId : opIds) {
        const auto &op = originalGraph.op(opId);
        for (int tid : op.outputs) allProduced.insert(tid);
    }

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

        // IO slots: each phase gets its full original io (inputs + outputs),
        // concatenated without sharing. Intermediate tensors may appear twice.
        const uint32_t ioCount =
            static_cast<uint32_t>(op.inputs.size() + op.outputs.size());

        phases.push_back(PhaseInfo{
            opId, op.type, entry->tileOpSourcePath,
            entry->tileOpFunction + "_impl",
            entry->tileOpType,
            globalStart, tileCount,
            innerTileOffset, ioSlotOffset, ioCount});

        innerTileOffset += tileCount;
        ioSlotOffset += ioCount;
    }

    const uint32_t innerTotal = innerTileOffset;
    // IO = [phase0 io | phase1 io | ... | scoreboard | externalOutputs].
    // HBM buffers after phase io: [scoreboard | rowPtr | colIdx]
    const uint32_t scoreboardSlot = ioSlotOffset;
    const uint32_t rowPtrSlot = scoreboardSlot + 1;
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

    // ── Derive fused op type (Cube / Vector / Mix) ──
    bool hasCube = false, hasVector = false;
    for (const auto &p : phases) {
        if (is_aic_op_type(p.tileOpType)) hasCube = true;
        else if (is_aiv_op_type(p.tileOpType)) hasVector = true;
        else { hasCube = true; hasVector = true; } // Mix
    }
    const bool isMix = hasCube && hasVector;
    const MK_KernelType fusedOpType = isMix ? MK_KernelType::MIX
                          : hasCube ? MK_KernelType::CUBE
                          : MK_KernelType::VEC;

    auto typeLabel = [](MK_KernelType t) -> const char * {
        if (is_aic_op_type(t)) {
            return "Cube";
        }
        if (is_aiv_op_type(t)) {
            return "Vector";
        }
        return "Mix";
    };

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
       << "  Edges: " << rowPtr[innerTotal]
       << "  Cores: " << opts.numCores << "\n// IO:";
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &p = phases[pi];
        uint32_t end = p.ioOffset + p.ioCount - 1;
        os << " [" << p.ioOffset << ".." << end << "] " << p.opType;
        if (pi + 1 < phases.size()) os << " |";
    }
    os << " | [" << scoreboardSlot << "] scoreboard"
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
       << "    __gm__ uint32_t *rowPtr = reinterpret_cast<__gm__ uint32_t *>(iosPtr["
       << rowPtrSlot << "]);\n"
       << "    __gm__ uint32_t *colIdx = reinterpret_cast<__gm__ uint32_t *>(iosPtr["
       << colIdxSlot << "]);\n\n";

    os << "    set_atomic_add();\n"
       << "    set_atomic_s32();\n\n";

    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &p = phases[pi];

        const char *guardMacro = nullptr;
        if (isMix) {
            if (is_aic_op_type(p.tileOpType)) guardMacro = "__AIC__";
            else if (is_aiv_op_type(p.tileOpType)) guardMacro = "__AIV__";
        }

        os << "    // ── Phase " << pi << ": " << p.opType
           << " (" << typeLabel(p.tileOpType) << ") ──\n";
        if (guardMacro) os << "#ifdef " << guardMacro << "\n";
        os << "    {\n"
           << "        uint32_t perCore = (" << p.tileCount << " + " << opts.numCores
           << " - 1) / " << opts.numCores << ";\n"
           << "        uint32_t myStart = tileId * perCore;\n"
           << "        uint32_t myEnd = myStart + perCore;\n"
           << "        if (myEnd > " << p.tileCount << ") myEnd = " << p.tileCount << ";\n"
           << "        for (uint32_t t = myStart; t < myEnd; ++t) {\n"
           << "            uint32_t innerTileId = " << p.innerTileStart << " + t;\n";

        // Inline wait: just a spin on the scoreboard entry.
        if (pi > 0) {
            os << "            while (true) {\n"
               << "                int32_t val = scoreboard[innerTileId];\n"
               << "                if (val == 0) {\n"
               << "                    break;\n"
               << "                }\n"
               << "                dcci(&scoreboard[innerTileId], SINGLE_CACHE_LINE, CACHELINE_OUT);\n"
               << "            }\n";
        }

        // Call _impl with hardcoded io offset and tiling offset.
        os << "            " << p.implName
           << "((__gm__ uint8_t *)(iosPtr + " << p.ioOffset << ") , "
           << "tiling + " << tilingOffsets[pi] << ", "
           << "static_cast<uint16_t>(t), " << p.tileCount << ");\n";

        // Inline signal: loop over local CSR to atomic_sub each successor.
        // Last phase skips signal (no downstream consumer).
        if (pi + 1 < phases.size()) {
            os << "            for (uint32_t si = rowPtr[innerTileId]; si < rowPtr[innerTileId + 1]; ++si) {\n"
               << "                st_atomic(-1, scoreboard + colIdx[si]);\n"
               << "                dcci(scoreboard + colIdx[si], SINGLE_CACHE_LINE, CACHELINE_OUT);\n"
               << "            }\n";
        }

        os << "        }\n"
           << "    }\n";
        if (guardMacro) os << "#endif // " << guardMacro << "\n";
        os << "\n";
    }

    os << "}\n\n"
       << "extern \"C\" __global__ __aicore__ void " << fusedName
       << "() {\n"
       << "    " << fusedName << "_impl(nullptr, nullptr, 0, 0);\n"
       << "}\n";

    result.source = os.str();
    result.ioLayout = FusedIoLayout{
        {}, scoreboardSlot, rowPtrSlot, colIdxSlot, totalIo, innerTotal,
        indegree, rowPtr, colIdx, fusedOpType};
    result.ioLayout.ioOffsets.reserve(phases.size());
    for (const auto &p : phases) result.ioLayout.ioOffsets.push_back(p.ioOffset);
    return result;
}

} // namespace mk
