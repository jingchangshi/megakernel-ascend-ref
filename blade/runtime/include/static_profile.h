#pragma once

#include "megakernel.h"
#include "utils.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unistd.h>

// Match the platform sys-counter frequency used by the dynamic trace converter.
#ifdef ENABLE_PLATFORM_A5
constexpr double kStaticClockMHz = 1000.0;
#else
constexpr double kStaticClockMHz = 50.0;
#endif

// Compact HBM costs, independent of the full event profiler. No file exports.
inline int collectStaticTileCosts(void *deviceMetrics, const mk::CbCtxBase &ctx,
    const mk::StaticSchedule &schedule, std::vector<double> &costs) {
    std::vector<StaticTileCost> samples(schedule.tiles.size());
    const size_t bytes = samples.size() * sizeof(StaticTileCost);
    int ret = aclrtMemcpy(samples.data(), bytes, deviceMetrics, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret)
        return ret;
    // Costs are microseconds on both platforms; MIX uses its slowest lane.
    costs.assign(ctx.totalTileCount, 0);
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto id = schedule.tiles[i];
        if (id >= costs.size() || samples[i].ticks == 0)
            return ACL_ERROR_INVALID_PARAM;
        costs[id] = std::max(costs[id], samples[i].ticks / kStaticClockMHz);
    }
    return 0;
}

// Same raw event format as the dynamic AICPU exporter, read directly by host.
inline int dumpStaticProfile(void *deviceMetrics, uint32_t coreCount, uint32_t blockDim,
    const std::vector<OpHandle> &ops, uint64_t graphId) {
    try {
        const std::filesystem::path root = "static_profile";
        std::filesystem::create_directories(root);
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto suffix = std::to_string(getpid()) + "_" + std::to_string(graphId) + "_" + std::to_string(stamp);
        std::vector<Metrics> metrics(coreCount);
        const size_t bytes = metrics.size() * sizeof(Metrics);
        int ret = aclrtMemcpy(metrics.data(), bytes, deviceMetrics, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret)
            return ret;
        auto rawPath = root / ("raw_profile_aicore_static_" + suffix + ".data");
        std::ofstream raw(rawPath);
        std::ofstream names(root / ("static_ops_" + suffix + ".txt"));
        std::ofstream clock(root / ("static_clock_" + suffix + ".txt"));
        clock << kStaticClockMHz << '\n';
        for (const auto &op : ops)
            names << op.kernelName << '\n';
        for (uint32_t cid = 0; cid < coreCount; ++cid) {
            const auto &metric = metrics[cid];
            if (metric.isMetricStop != 1 || metric.taskCount < 0 || metric.taskCount > AICORE_MAX_EVENT_NUMS)
                return ACL_ERROR_INVALID_PARAM;
            for (int64_t i = 0; i < metric.taskCount; ++i) {
                const auto &event = metric.tasks[i];
                raw << "X " << (cid < blockDim ? "aic_op" : "aiv_op") << ' '
                    << event.opId << '_' << event.tileId << " 5678 " << cid << ' '
                    << event.execStart << ' ' << event.execEnd - event.execStart << '\n';
            }
        }
        if (!raw || !names || !clock)
            return ACL_ERROR_INVALID_PARAM;
        mk_info("Static AICore profile: %s\n", rawPath.c_str());
        return 0;
    } catch (const std::exception &error) {
        mk_err("Static profile export: %s\n", error.what());
        return ACL_ERROR_INVALID_PARAM;
    }
}
