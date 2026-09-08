// CPU-only: validate policy and exact work coverage of the device strided loop.
#include "../../examples/operators/common/matmul_dispatch_tiling.h"
#include <cassert>
#include <vector>

int main() {
    using mk::operators::detail::matmulDispatchTiles;
    unsetenv("MK_MATMUL_MAX_TILES");
    assert(matmulDispatchTiles(16, "small", 1, 256, 2048) == 16);
    assert(matmulDispatchTiles(768, "large", 1024, 6144, 2048) == 32);
    for (const char *budget : {"0", "1", "24", "32", "64", "65535"}) {
        setenv("MK_MATMUL_MAX_TILES", budget, 1);
        for (uint64_t blocks : {1ULL, 17ULL, 31ULL, 32ULL, 33ULL, 64ULL, 65ULL, 767ULL}) {
            const uint64_t workers = matmulDispatchTiles(blocks, "coverage", 0, 0, 0);
            assert(workers > 0 && workers <= blocks);
            if (budget[0] == '0') assert(workers == blocks);
            std::vector<unsigned> visits(blocks, 0);
            uint64_t minWork = blocks, maxWork = 0;
            for (uint64_t tileId = 0; tileId < workers; ++tileId) {
                uint64_t work = 0;
                for (uint64_t block = tileId; block < blocks; block += workers) {
                    ++visits[block];
                    ++work;
                }
                minWork = std::min(minWork, work);
                maxWork = std::max(maxWork, work);
            }
            for (unsigned count : visits) assert(count == 1);
            assert(maxWork - minWork <= 1);
        }
    }
    for (const char *invalid : {"", "-1", "32x", " 32", "65536", "99999999999999999999"}) {
        setenv("MK_MATMUL_MAX_TILES", invalid, 1);
        bool rejected = false;
        try { matmulDispatchTiles(100, "invalid", 0, 0, 0); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    unsetenv("MK_MATMUL_MAX_TILES");
}
