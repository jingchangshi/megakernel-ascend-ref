/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include "megakernel.h"
#include "profile_data.h"
#include "utils.h"

// Compact HBM costs, independent of the full event profiler. No file exports.
inline int collectStaticTileCosts(void *deviceMetrics, const mk::CbCtxBase &ctx,
    const mk::StaticSchedule &schedule, std::vector<double> &costs)
{
    std::vector<StaticTileCost> samples(schedule.tiles.size());
    const size_t bytes = samples.size() * sizeof(StaticTileCost);
    int ret = aclrtMemcpy(samples.data(), bytes, deviceMetrics, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret) {
        return ret;
    }
    // Costs are microseconds on both platforms; MIX uses its slowest lane.
    costs.assign(ctx.totalTileCount, 0);
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto id = schedule.tiles[i];
        if (id >= costs.size() || samples[i].ticks == 0) {
            return ACL_ERROR_INVALID_PARAM;
        }
        costs[id] = std::max(costs[id], samples[i].ticks / kProfileClockMHz);
    }
    return 0;
}
