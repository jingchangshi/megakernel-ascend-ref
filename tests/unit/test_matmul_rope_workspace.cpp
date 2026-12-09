#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "examples/operators/matmul_rope/register/op_host/matmul_rope_tile_grid.h"

namespace {

void checkWorkspacePartition(uint32_t bs, uint32_t numHead, uint32_t matmulK) {
    matmulRope::MatmulRopeTilingData td{};
    td.bs = bs;
    td.numHead = numHead;
    td.matmulK = matmulK;
    td.matmulN = 128;
    td.ropeK = 64;
    mk::operators::FillMatmulRopeTileGrid(td);
    assert(td.tBs > 0 && td.tBs <= mk::operators::kMatmulRopeMaxTileBs);
    assert(td.tNumHead > 0);

    const uint32_t numT = (bs + td.tBs - 1) / td.tBs;
    const uint32_t numN = (numHead + td.tNumHead - 1) / td.tNumHead;
    const uint64_t totalElems = static_cast<uint64_t>(bs) * numHead * matmulK;
    std::vector<uint8_t> covered(totalElems, 0);

    for (uint32_t tId = 0; tId < numT * numN; ++tId) {
        const uint32_t startT = (tId / numN) * td.tBs;
        const uint32_t startN = (tId % numN) * td.tNumHead;
        const uint32_t tileBs = (startT + td.tBs < bs) ? td.tBs : (bs - startT);
        const uint32_t tileM = (startN + td.tNumHead < numHead) ? td.tNumHead : (numHead - startN);
        const uint64_t offset = mk::operators::MatmulRopeTileWorkspaceOffsetElems(
            startT, numHead, startN, tileBs, matmulK);
        const uint64_t size = static_cast<uint64_t>(tileBs) * tileM * matmulK;
        assert(offset + size <= totalElems);
        for (uint64_t idx = offset; idx < offset + size; ++idx) {
            assert(covered[idx] == 0 && "Overlapping matmul_rope tile workspace interval");
            covered[idx] = 1;
        }
    }
    for (uint8_t v : covered) {
        assert(v == 1);
    }
}

}  // namespace

int main() {
    for (uint32_t bs : {1U, 16U, 128U, 131U, 260U}) {
        for (uint32_t heads : {1U, 3U, 5U, 8U, 16U}) {
            checkWorkspacePartition(bs, heads, 128U);
        }
    }
    std::printf("[PASS] test_matmul_rope_workspace: disjoint WorkSpace partitions verified across tail tiles\n");
    return 0;
}
