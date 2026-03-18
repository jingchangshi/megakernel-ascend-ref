#include "operators/matmul/register_matmul.h"

#include <mutex>

#include "atrt/atrt.h"

namespace mk::operators {

void register_matmul_op() {
    static std::once_flag once;
    std::call_once(once, [] {
        using namespace mk;
        global_op_registry().register_type<TileOpArgsBase>(
            "matmul", "contract", 
            "/home/l00944123/megakernel_remote/build/operators/matmul/matmul.o", 
            "tiled_matmul", default_linalg_tile_sizes);
    });
}

} // namespace mk::operators
