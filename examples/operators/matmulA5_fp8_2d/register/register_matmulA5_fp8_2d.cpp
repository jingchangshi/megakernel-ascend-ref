#include "register_matmulA5_fp8_2d.h"
#include "../../common/matmul_dispatch_tiling.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

static mk::SchemaBuilder defineMatmulFP8TransBSchema() {
    using namespace mk;
    auto op = schemaBuilder("Ascend950_fp8_mx_matmul").inputs("A", "B", "scaleA", "scaleB").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 0)}).dtype(DType::BF16);
    op.coarse();
    // todo, due to reshape
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::dim("n"), axismap::all()});
    op.inlineSync();
    return op;
}

namespace {
[[maybe_unused]] int64_t clampToSupportedTN(int64_t tn, const int64_t *supported, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        if (tn <= supported[i]) {
            return supported[i];
        }
    }
    return supported[count - 1];
}

// Exact-match TN branches in tiled_matmulA5_fp8_transB_matmul_impl
// (op_kernel/matmulA5_fp8_2d.cpp).
const int64_t kFp82dSupportedTN[] = {16, 24, 32, 48, 64, 96, 128, 192, 256, 384};
const int64_t kFp82dM32SupportedTN[] = {96, 128, 192, 256};

int64_t fp82dL0KScore(int64_t tn)
{
    if (tn <= 96) {
        return 256;
    }
    if (tn <= 256) {
        return 128;
    }
    return 64;
}

int64_t selectOptimalTN(
    uint64_t N,
    uint64_t mTiles,
    int64_t numCores,
    const int64_t *supported,
    size_t count)
{
    int64_t bestTN = supported[0];
    uint64_t bestCols = UINT64_MAX;
    uint64_t bestWaves = UINT64_MAX;
    int64_t bestL0K = -1;
    const uint64_t workers = static_cast<uint64_t>(std::max<int64_t>(1, numCores));
    for (size_t i = 0; i < count; ++i) {
        const int64_t tn = supported[i];
        if (static_cast<uint64_t>(tn) > N && N >= static_cast<uint64_t>(supported[0])) {
            continue;
        }
        const uint64_t uTn = static_cast<uint64_t>(tn);
        const uint64_t nBlocks = (N + uTn - 1) / uTn;
        const uint64_t totalBlocks = mTiles * nBlocks;
        const uint64_t waves = (totalBlocks + workers - 1) / workers;
        const uint64_t maxCols = waves * uTn;
        const int64_t l0k = fp82dL0KScore(tn);
        // Prefer fewer dispatch waves, then lowest critical-path columns, then wider L0K,
        // then larger TN to avoid tiny fragmented tiles when waves tie.
        if (waves < bestWaves ||
            (waves == bestWaves &&
             (maxCols < bestCols ||
              (maxCols == bestCols &&
               (l0k > bestL0K || (l0k == bestL0K && tn > bestTN)))))) {
            bestTN = tn;
            bestCols = maxCols;
            bestWaves = waves;
            bestL0K = l0k;
        }
    }
    return bestTN;
}
} // namespace

static std::vector<mk::TileSize> MatmulFP8TransBTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[0];
    tilingData.K = ctx.inputs[1].shape[1];

    int num_cores = ctx.attrs.get<int64_t>("tile_count", 32);
    if (num_cores <= 0) {
        num_cores = 1;
    }

    if (tilingData.M <= 16) {
        tilingData.TM = tilingData.M;
        tilingData.TN = selectOptimalTN(
            tilingData.N, 1, num_cores, kFp82dSupportedTN,
            sizeof(kFp82dSupportedTN) / sizeof(kFp82dSupportedTN[0]));
    } else if (tilingData.M > 16 && tilingData.N >= static_cast<uint64_t>(kFp82dM32SupportedTN[0])) {
        tilingData.TM = std::min<uint64_t>(tilingData.M, 32);
        uint64_t mTiles = (tilingData.M + tilingData.TM - 1) / tilingData.TM;
        tilingData.TN = selectOptimalTN(
            tilingData.N, mTiles, num_cores, kFp82dM32SupportedTN,
            sizeof(kFp82dM32SupportedTN) / sizeof(kFp82dM32SupportedTN[0]));
    } else {
        tilingData.TM = 16;
        uint64_t mTiles = (tilingData.M + tilingData.TM - 1) / tilingData.TM;
        tilingData.TN = selectOptimalTN(
            tilingData.N, mTiles, num_cores, kFp82dSupportedTN,
            sizeof(kFp82dSupportedTN) / sizeof(kFp82dSupportedTN[0]));
    }
    tilingData.TN = std::min(tilingData.TN, tilingData.N);
    tilingData.TM = std::min(tilingData.TM, tilingData.M);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    uint64_t hostTiles = ((tilingData.M + tilingData.TM - 1) / tilingData.TM) *
                         ((tilingData.N + tilingData.TN - 1) / tilingData.TN);

    // [FIX] Precision fix: declare tiles with the legacy RepeatedTile form
    // (whole-output physical tile + logical repeats), matching what the
    // pre-rework register produced.
    //
    // EXP-6 A/B showed the Regular {{TM, TN}} declaration loses precision on
    // the full network while RepeatedTile recovers, with identical TM/TN,
    // kernel dispatch and tile counts. Root cause (fixed separately in
    // partition.cpp): makeRegularPartition consulted a process-global
    // isTritonFlag() and silently substituted the spans of the last-registered
    // Triton op, so any Regular declaration got a corrupted partition once a
    // Triton tile registration had happened. Single-op unit tests never
    // register Triton tiles, which is why they always passed.
    //
    // RepeatedTile stays the default (it never consulted the global flag and
    // is the battle-tested declaration), but with the partition fix above the
    // Regular form should be equivalent again.
    //
    // Debug escape hatch: set FP8_2D_TILING_REGULAR=1 to re-enable the
    // Regular declaration for A/B experiments.
    bool useRegularTile = std::getenv("FP8_2D_TILING_REGULAR") != nullptr;
    std::clog << "[fp8_2d-tiling] M=" << tilingData.M << " N=" << tilingData.N
              << " K=" << tilingData.K << " tile_count=" << num_cores
              << " -> TM=" << tilingData.TM << " TN=" << tilingData.TN
              << " tiles=" << hostTiles
              << (useRegularTile ? " (regular)" : " (repeated)") << std::endl;
    if (!useRegularTile) {
        return {mk::repeatedTile(
            "C",
            std::vector<int64_t>{static_cast<int64_t>(tilingData.M), static_cast<int64_t>(tilingData.N)},
            static_cast<int64_t>(hostTiles))};
    }
    return {{"C", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(matmulA5_fp8_transB,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulFP8TransBSchema,
    mk::operators::MatmulFP8TransBTilingFunc,
    {
        "tiled_matmulA5_fp8_transB_matmul",
        "matmulA5_fp8_2d",
        "./operators/matmulA5_fp8_2d/kernel/matmulA5_fp8_2d.cpp",
        MK_KernelType::CUBE,
    }
);
