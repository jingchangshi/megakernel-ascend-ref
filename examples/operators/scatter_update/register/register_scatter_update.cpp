#include "register_scatter_update.h"
#include "op_host/scatter_update_tiling.h"
#include "blade.h"

namespace mk::operators {

mk::SchemaBuilder defineScatterUpdateSchema() {
    using namespace mk;
    auto op = schemaBuilder("scatter_update")
        .inputs("data", "indices", "updates")
        .outputs("y");

    op.output("y")
        .like(op.input("data"))
        .poolHint(MemoryPool::Recyclable)
        .shape({
            dim("data", 0),
            dim("data", 1)
        });

    op.outputTile("y")
        .tileDims("m", "n")
        .reads("data",    { axismap::all(), axismap::all() })
        .reads("indices", { axismap::all(), axismap::all() })
        .reads("updates", { axismap::all(), axismap::all() });

    return op;
}

std::vector<mk::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx, ScatterUpdateTilingData &t)
{
    t.totalRows  = static_cast<uint32_t>(ctx.inputs[0].shape[0]);
    t.rowSize    = static_cast<uint32_t>(ctx.inputs[0].shape[1]);
    t.updateRows = static_cast<uint32_t>(ctx.inputs[2].shape[0]);
    t.indicesDim = 1;

    int64_t fp8 = ctx.attrs.get<int64_t>("fp8", 0);
    if (fp8) {
        t.dtypeKey = 1;
        t.dtypeSize = 1;
    } else {
        auto dtype = ctx.inputs[0].dtype;
        t.dtypeKey = (dtype == DType::F32) ? 0 : 2;
        t.dtypeSize = (dtype == DType::F32) ? 4 : 2;
    }

    std::vector<int64_t> sizes = {static_cast<int64_t>(t.totalRows), static_cast<int64_t>(t.rowSize)};
    return {TileSize{"y", sizes}};
}

} // namespace mk::operators

MK_DEFINE_OP(scatter_update,
    mk::operators::ScatterUpdateTilingData,
    mk::operators::defineScatterUpdateSchema,
    mk::operators::ScatterUpdateTilingFunc,
    {
        "scatter_update",
        "scatter_update",
        "./operators/scatter_update/op_kernel/scatter_update.cpp",
        mk::TileOpTypeVector,
    });