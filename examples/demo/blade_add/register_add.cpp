#include "register_add.h"

namespace mk::operators {

mk::SchemaBuilder defineAddSchema() {
    using namespace mk;
    auto op = schemaBuilder("Add").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0)});
    op.coarse();
    return op;
}

std::vector<mk::TileSize> AddTilingFunc(
    const OpTilingContext &ctx,
    AddOpArgs &tilingData) {
    
    int64_t blockLength = ctx.attrs.get<int64_t>("blockLength", 1024);
    tilingData.blockLength = blockLength;
    std::vector<int64_t> sizes = {blockLength};

    return {{"C", sizes}};
}
} // namespace mk::operators

MK_DEFINE_OP(Add,
    mk::operators::AddOpArgs,
    mk::operators::defineAddSchema,
    mk::operators::AddTilingFunc,
    {
        "tiled_add",
        "add",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeVector,
    }
);