#include "operators/matmul/register_matmul.h"

#include <mutex>

#include "atrt/atrt.h"

namespace mk::operators {

static std::vector<int64_t> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = 32;
    tilingData.TN = 32;

    return std::vector<int64_t>{32, 32};
}

void registerMatmulOp() {
    static std::once_flag once;
    std::call_once(once, [] {
        using namespace mk;
        auto op = schemaBuilder("matmul").inputs("A", "B").outputs("C");
        op.output("C")
          .like(op.input("A"))
          .shape({dim("A", 0), dim("B", 1)});
        op.tileOp()
          .loops(P("m"), P("n"), R("k"))
          .read(op.input("A"), {"m", "k"})
          .read(op.input("B"), {"k", "n"})
          .write(op.output("C"), {"m", "n"});

        registerOp<MatmulOpArgs>(
            OpDefinition<MatmulOpArgs>{
                std::move(op),
                "tiled_matmul",
                "./operators/matmul/matmul.o",
                TileOpTypeCube,
                MatmulTilingFunc
            }
        );
    });
}

} // namespace mk::operators
