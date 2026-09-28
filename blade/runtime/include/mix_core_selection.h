/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace mk {
// Each scheduler owns a disjoint range of Cube/Vector groups. Excluded
// groups have already received a tile of this full-width operator this run.
template <class Count>
inline int selectMixCore(const Count *loads, int blockDim, int vdc,
                         int begin, int end, uint32_t last, uint64_t excluded = 0)
{
    const int range = end - begin;
    if (range <= 0) {
        return -1;
    }
    int offset = 0;
    if (last >= static_cast<uint32_t>(begin) && last < static_cast<uint32_t>(end)) {
        offset = last - begin + 1;
        if (offset == range) {
            offset = 0;
        }
    }
    int best = -1;
    uint32_t bestMax = std::numeric_limits<uint32_t>::max();
    uint32_t bestTotal = bestMax;
    for (int i = 0; i < range; ++i) {
        int local = offset + i;
        if (local >= range) {
            local -= range;
        }
        const int cid = begin + local;
        if (excluded && (excluded & (uint64_t{1} << cid))) {
            continue;
        }
        uint32_t maximum = loads[cid];
        uint32_t total = maximum;
        for (int j = 0; j < vdc; ++j) {
            const uint32_t load = loads[blockDim + cid * vdc + j];
            maximum = std::max(maximum, load);
            total += load;
        }
        if (maximum == 0) {
            return cid;
        }
        if (maximum < bestMax || (maximum == bestMax && total < bestTotal)) {
            best = cid;
            bestMax = maximum;
            bestTotal = total;
        }
    }
    return best;
}
} // namespace mk
