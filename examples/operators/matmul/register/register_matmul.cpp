#include "register_matmul.h"

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

namespace mk::operators {

mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("Matmul").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

void DefaultTilingStrategy(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, uint64_t& tm, uint64_t& tn) {
    tm = l1m_block;
    if ((n / l1n_block) > 24) {
        tn = (n / 24 + 128 - 1) / 128 * 128;
    } else {
        tn = l1n_block;
    }
    int tilesN = n / tn;
    if (tilesN <= 12) {
        int tilesM = 24 / tilesN;
        tm  = (m + tilesM - 1) / tilesM; // 低时延场景BS很小，优先切N再切M
    }
    return;
}

void TilingStrategyLmHead(int m, int n, int k, int l1m_block, int l1n_block, int l1k_block, uint64_t& tm, uint64_t& tn) {
    // lmhead的N较大，可以只切N
    tm = l1m_block;
    if ((n / l1n_block) > 22) {
        tn = (n / 22 + 128 - 1) / 128 * 128;
    } else {
        tn = l1n_block;
    }
    return;
}

std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

std::vector<mk::TileSize> MatmulQKVTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 32, 128, 512, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

std::vector<mk::TileSize> MatmulGateTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    DefaultTilingStrategy(tilingData.M,tilingData.N,tilingData.K, 16, 16, 1024, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};
    return {{"C", sizes}};
}

std::vector<mk::TileSize> MatmulLmHeadTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    TilingStrategyLmHead(tilingData.M,tilingData.N,tilingData.K, 64, 256, 256, tilingData.TM,tilingData.TN);
    std::vector<int64_t> sizes = {static_cast<int64_t>(tilingData.TM), static_cast<int64_t>(tilingData.TN)};

    return {{"C", sizes}};
}

mk::SchemaBuilder defineMatmulQkvSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_qkv").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

mk::SchemaBuilder defineMatmulGateSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_gate").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

mk::SchemaBuilder defineMatmulLmHeadSchema() {
    using namespace mk;
    auto op = schemaBuilder("matmul_lmhead").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.coarse();
    // op.outputTile("C")
    //     .tileDims("m", "n")
    //     .reads("A", {axismap::dim("m"), axismap::all()})
    //     .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}

} // namespace mk::operators

MK_DEFINE_OP(Matmul,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);

// matmul_qkv: same schema shape as Matmul, but uses the tiled_matmul_qkv_mk kernel
// (L1TileShape 32x128x512, optimized for small M like QKV projection)
MK_DEFINE_OP(matmul_qkv,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulQkvSchema,
    mk::operators::MatmulQKVTilingFunc,
    {
        "tiled_matmul_qkv_mk",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);

// matmul_gate: same schema shape as Matmul, but uses the tiled_matmul_gate_mk kernel
// (L1TileShape optimized for gate projection: M=num_tokens, N=num_experts, K=hidden_size)
MK_DEFINE_OP(matmul_gate,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulGateSchema,
    mk::operators::MatmulGateTilingFunc,
    {
        "tiled_matmul_gate_mk",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);

MK_DEFINE_OP(matmul_lmhead,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulLmHeadSchema,
    mk::operators::MatmulLmHeadTilingFunc,
    {
        "tiled_matmul_columnmajor",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);