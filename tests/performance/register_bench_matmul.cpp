#include "register_bench_matmul.h"

namespace mk::operators {

mk::SchemaBuilder defineBenchMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("BenchMatmul").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    op.inlineSync();
    return op;
}

std::vector<mk::TileSize> BenchMatmulTilingFunc(
    const OpTilingContext &ctx, MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = 64;
    tilingData.TN = 64;
    return {{"C", std::vector<int64_t>{64, 64}}};
}

} // namespace mk::operators

MK_DEFINE_OP(BenchMatmul,
    mk::operators::MatmulOpArgs,
    mk::operators::defineBenchMatmulSchema,
    mk::operators::BenchMatmulTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);

namespace mk::operators {

mk::SchemaBuilder defineBenchMatmulFullSchema() {
    using namespace mk;
    auto op = schemaBuilder("BenchMatmulFull").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    op.inlineSync();
    return op;
}

std::vector<mk::TileSize> BenchMatmulFullTilingFunc(
    const OpTilingContext &ctx, MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = tilingData.M;
    tilingData.TN = tilingData.N;
    return {{"C", std::vector<int64_t>{(int64_t)tilingData.M, (int64_t)tilingData.N}}};
}

} // namespace mk::operators

MK_DEFINE_OP(BenchMatmulFull,
    mk::operators::MatmulOpArgs,
    mk::operators::defineBenchMatmulFullSchema,
    mk::operators::BenchMatmulFullTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);
