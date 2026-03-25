#include "operators/matmul/register_matmul.h"

#include <mutex>

#include "atrt/atrt.h"

namespace mk::operators {

static std::vector<int64_t> prepare_matmul(
    const TileOpPrepareContext &ctx,
    MatmulOpArgs &args) {
    args.M = 128;
    args.N = 128;
    args.K = 256;
    args.TM = 32;
    args.TN = 32;

    return std::vector<int64_t>{32, 32};
}

void register_matmul_op() {
    static std::once_flag once;
    std::call_once(once, [] {
        using namespace mk;
        global_op_registry().register_type<MatmulOpArgs>(
            "matmul", "contract", 
            "/home/l00944123/megakernel_remote/build/operators/matmul/matmul.o", 
            "tiled_matmul", Cube, prepare_matmul);
    });
}

} // namespace mk::operators
