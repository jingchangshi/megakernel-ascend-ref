#include "atrt/fusion/kernel_fusion.h"

#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "registry/op_registry_private.h"

namespace mk {

namespace {

struct PhaseInfo {
    int opId;
    std::string opType;
    std::string sourcePath;
    std::string implName;        // kernelName + "_impl"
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

        // IO slots: for the first phase, count all inputs + outputs.
        // For subsequent phases, only count inputs NOT produced by a
        // predecessor in the group (those are intermediates already in io)
        // plus this phase's own outputs.
        uint32_t ioCount = 0;
        if (pi == 0) {
            ioCount = static_cast<uint32_t>(op.inputs.size() + op.outputs.size());
        } else {
            uint32_t extraInputs = 0;
            for (int tid : op.inputs) {
                if (allProduced.count(tid) == 0) ++extraInputs;
            }
            ioCount = extraInputs + static_cast<uint32_t>(op.outputs.size());
        }

        phases.push_back(PhaseInfo{
            opId, op.type, entry->tileOpSourcePath,
            entry->tileOpFunction + "_impl",
            globalStart, tileCount,
            innerTileOffset, ioSlotOffset, ioCount});

        innerTileOffset += tileCount;
        ioSlotOffset += ioCount;
    }

    const uint32_t innerTotal = innerTileOffset;
    const uint32_t scoreboardSlot = ioSlotOffset;
    const uint32_t totalIo = scoreboardSlot + 1;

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

    // ── Generate source ──
    std::ostringstream os;

    // Header comment.
    os << "// ─── Auto-generated fused kernel (" << phases.size() << " phases) ───\n// Ops:";
    for (const auto &p : phases) {
        os << " " << p.opType << "(" << p.tileCount << " tiles)";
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
    os << " | [" << scoreboardSlot << "] scoreboard\n\n";

    // Includes.
    KernelFusionResult result;
    for (const auto &p : phases) {
        os << "#include \"" << p.sourcePath << "\"\n";
        result.sourcePaths.push_back(p.sourcePath);
    }
    os << "\n";

    // Phase descriptor table.
    os << "struct FusedPhase {\n"
       << "    uint32_t innerTileStart;\n"
       << "    uint32_t tileCount;\n"
       << "    uint32_t ioOffset;\n"
       << "};\n\n"
       << "static constexpr uint32_t kInnerTotalTiles = " << innerTotal << ";\n"
       << "static constexpr uint32_t kNumCores = " << opts.numCores << ";\n"
       << "static constexpr uint32_t kScoreboardSlot = " << scoreboardSlot << ";\n"
       << "static constexpr uint32_t kNumPhases = " << phases.size() << ";\n\n";

    os << "static const FusedPhase kPhases[] = {\n";
    for (const auto &p : phases) {
        os << "    {" << p.innerTileStart << ", " << p.tileCount
           << ", " << p.ioOffset << "}, // " << p.opType << "\n";
    }
    os << "};\n\n";

    // Scoreboard tables.
    emitArray(os, "kInnerRowPtr", "uint32_t", rowPtr.data(), rowPtr.size());
    if (!colIdx.empty()) {
        emitArray(os, "kInnerColIdx", "uint32_t", colIdx.data(), colIdx.size());
    } else {
        os << "static const uint32_t kInnerColIdx[] = {0};\n\n";
    }
    emitArray(os, "kInnerIndegree", "int32_t", indegree.data(), indegree.size());

    // Signal / wait helpers.
    os << R"(inline void innerSignalDone(int32_t *sb, uint32_t id) {
    for (uint32_t i = kInnerRowPtr[id]; i < kInnerRowPtr[id + 1]; ++i) {
        __atomic_sub_fetch(&sb[kInnerColIdx[i]], 1, __ATOMIC_RELEASE);
    }
}

inline void innerWaitReady(const int32_t *sb, uint32_t id) {
    while (__atomic_load_n(&sb[id], __ATOMIC_ACQUIRE) != 0) {}
}

)";

    // Tiling offset table (cumulative sizeof each TilingData — caller fills in).
    os << "// Tiling data byte offsets per phase. Caller must fill these based on\n"
       << "// sizeof(Phase0TilingData), sizeof(Phase0TD)+sizeof(Phase1TD), etc.\n"
       << "static uint32_t kTilingOffsets[kNumPhases] = {";
    for (size_t pi = 0; pi < phases.size(); ++pi) {
        os << (pi > 0 ? ", " : "") << "0";
    }
    os << "}; // caller patches\n\n";

    // Fused kernel name.
    std::string fusedName = "fused";
    for (const auto &p : phases) fusedName += "_" + p.opType;

    // Fused kernel_impl — phases are unrolled at codegen time so each
    // _impl is called directly.  No function-pointer dispatch, which
    // avoids type-mismatch issues with decorated signatures like
    // extern "C" __attribute__((noinline)) __aicore__ void _impl(...).
    os << "// tileId = coreId (0..numCores-1).\n"
       << "// Scoreboard at io[" << scoreboardSlot
       << "] must be host-initialized to kInnerIndegree[] before launch.\n"
       << "void " << fusedName
       << "_impl(void *io, void *tiling, uint16_t tileId, uint16_t blockDim) {\n"
       << "    void **ioArr = reinterpret_cast<void **>(io);\n"
       << "    int32_t *scoreboard = reinterpret_cast<int32_t *>(ioArr[kScoreboardSlot]);\n\n";

    for (size_t pi = 0; pi < phases.size(); ++pi) {
        const auto &p = phases[pi];
        os << "    // ── Phase " << pi << ": " << p.opType << " ──\n"
           << "    {\n"
           << "        const auto &p = kPhases[" << pi << "];\n"
           << "        void *phaseTiling = reinterpret_cast<char *>(tiling)"
           << " + kTilingOffsets[" << pi << "];\n"
           << "        uint32_t perCore = (p.tileCount + kNumCores - 1) / kNumCores;\n"
           << "        uint32_t myStart = tileId * perCore;\n"
           << "        uint32_t myEnd = myStart + perCore;\n"
           << "        if (myEnd > p.tileCount) myEnd = p.tileCount;\n"
           << "        for (uint32_t t = myStart; t < myEnd; ++t) {\n"
           << "            uint32_t innerTileId = p.innerTileStart + t;\n";
        if (pi > 0) {
            os << "            innerWaitReady(scoreboard, innerTileId);\n";
        }
        os << "            " << p.implName
           << "(ioArr + p.ioOffset, phaseTiling,"
           << " static_cast<uint16_t>(t), blockDim);\n"
           << "            innerSignalDone(scoreboard, innerTileId);\n"
           << "        }\n"
           << "    }\n\n";
    }

    os << "}\n\n"
       << "void " << fusedName
       << "(void *io, void *tiling, uint16_t tileId, uint16_t blockDim) {\n"
       << "    " << fusedName << "_impl(io, tiling, tileId, blockDim);\n"
       << "}\n";

    result.source = os.str();
    result.ioLayout = FusedIoLayout{
        {}, scoreboardSlot, totalIo, innerTotal, indegree};
    result.ioLayout.ioOffsets.reserve(phases.size());
    for (const auto &p : phases) result.ioLayout.ioOffsets.push_back(p.ioOffset);
    return result;
}

} // namespace mk
