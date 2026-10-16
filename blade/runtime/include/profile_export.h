/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include "megakernel.h"
#include "profile_data.h"
#include "utils.h"
#include "launch_plan/static_counter_layout.h"
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

struct StaticSyncProfileStats {
    uint64_t waitChecks{0};
    uint64_t waitChecksRemoved{0};
    uint64_t notificationUpdates{0};
    uint64_t notificationUpdatesRemoved{0};
    uint64_t counterGroupsBefore{0};
    uint64_t counterGroupsAfter{0};
    uint64_t aliasUpdatesRemoved{0};
    uint64_t aliasWaitChecksRemoved{0};
    uint64_t queueWaitChecksRemoved{0};
    uint64_t completionWaitChecksRemoved{0};
    uint64_t unreadUpdatesRemoved{0};
    uint64_t unreadCounterGroups{0};
};

struct StaticSyncProfileGraph {
    const mk::CbCtxBase &before;
    const mk::CbCtxBase &after;
    const mk::StaticSchedule &schedule;
    const mk::StaticCounterLayout *physical{nullptr};
};

namespace mk::profile {

inline void requireSuccess(int result)
{
    if (result) {
        throw result;
    }
}

inline void finishFile(std::ofstream &out)
{
    out.close();
    requireSuccess(out ? 0 : ACL_ERROR_INVALID_PARAM);
}

template <typename T>
inline void writeArray(std::ostream &out, const T *data, size_t size, uint32_t divisor = 1)
{
    out << '[';
    for (size_t i = 0; i < size; ++i) {
        if (i) {
            out << ',';
        }
        out << int64_t(data[i]) / divisor;
    }
    out << ']';
}

inline void writeCounters(std::ostream &out, const mk::CbCtxBase &ctx)
{
    out << '[';
    for (uint32_t id = 0; id < ctx.totalTileCount; ++id) {
        if (id) {
            out << ',';
        }
        out << ctx.counters[id * (COUNTER_INTERVAL / sizeof(int32_t))];
    }
    out << ']';
}

inline void writePhysicalLayout(std::ostream &out, const mk::StaticCounterLayout &layout)
{
    out << ",\"physical_counter_layout\":{\"layout\":\"compact_cacheline\""
        << ",\"interval_bytes\":" << layout.interval
        << ",\"counter_count\":" << layout.counterCount
        << ",\"reset_bytes\":" << layout.counterBytes
        << ",\"dep_list_offset_bytes\":" << layout.counterBytes
        << ",\"bank_bytes\":" << layout.bank.size() * sizeof(uint32_t)
        << ",\"logical_to_physical_slot\":";
    writeArray(out, layout.logicalToSlot.data(), layout.logicalToSlot.size());
    out << '}';
}

inline void writeWaitsAndUpdates(std::ostream &out, const mk::CbCtxBase &ctx,
    uint32_t id, bool executable, const char *tag)
{
    const auto &info = ctx.counterSyncInfo[id];
    out << ",\"wait_" << tag << "\":";
    writeArray(out, info.myCounter, executable ? info.myCount : 0, COUNTER_INTERVAL);
    out << ",\"notify_" << tag << "\":";
    const uint32_t count = executable ? info.depCount : 0;
    const uint64_t base = uint64_t(ctx.totalTileCount) * 2 * COUNTER_INTERVAL;
    const auto *deps = count ? ctx.counterDepList + (info.depListOffset - base) / sizeof(uint32_t) : nullptr;
    writeArray(out, deps, count, COUNTER_INTERVAL);
}

inline void writeSyncNodes(std::ostream &out, const StaticSyncProfileGraph &graph)
{
    out << ",\"nodes\":[";
    for (uint32_t id = 0; id < graph.before.totalTileCount; ++id) {
        if (id) {
            out << ',';
        }
        const auto &tile = graph.before.tiles[id];
        out << "{\"id\":" << id << ",\"op_id\":" << tile.opId
            << ",\"tile_id\":" << tile.tileId << ",\"successors\":";
        writeArray(out, tile.count ? graph.before.edges + tile.offset : nullptr, tile.count);
        writeWaitsAndUpdates(out, graph.before, id, tile.opId != UINT16_MAX, "before");
        writeWaitsAndUpdates(out, graph.after, id, tile.opId != UINT16_MAX, "after");
        out << '}';
    }
    out << ']';
}

} // namespace mk::profile

// One graph per worker/session/policy. IDs and dependencies, never tensor payloads.
inline void writeStaticSyncGraph(const std::filesystem::path &path,
    const StaticSyncProfileGraph &graph, uint64_t graphId)
{
    if (std::filesystem::exists(path)) {
        return;
    }
    const auto temporary = path.string() + ".tmp";
    std::ofstream out(temporary);
    out << "{\"schema_version\":1,\"graph_id\":" << graphId
        << ",\"counter_interval\":" << COUNTER_INTERVAL << ",\"policy\":\""
        << mk::staticSchedulePolicyName(graph.schedule.policy) << "\",\"block_dim\":"
        << graph.schedule.blockDim << ",\"queue_offsets\":";
    mk::profile::writeArray(out, graph.schedule.offsets.data(), graph.schedule.offsets.size());
    out << ",\"queue_tiles\":";
    mk::profile::writeArray(out, graph.schedule.tiles.data(), graph.schedule.tiles.size());
    out << ",\"counters_before\":";
    mk::profile::writeCounters(out, graph.before);
    out << ",\"counters_after\":";
    mk::profile::writeCounters(out, graph.after);
    // Logical IDs remain stable; this optional map describes the actual upload.
    if (graph.physical) {
        mk::profile::writePhysicalLayout(out, *graph.physical);
    }
    mk::profile::writeSyncNodes(out, graph);
    out << "}\n";
    out.close();
    if (!out) {
        throw std::runtime_error("Unable to export static synchronization graph");
    }
    std::filesystem::rename(temporary, path);
}

namespace mk::profile {

struct Capture {
    uint32_t blockDim;
    const OpHandle *ops;
    size_t opCount;
    uint64_t graphId;
    uint32_t deviceId;
    const char *mode;
    const StaticSyncProfileStats *staticSync;
    const StaticSyncProfileGraph *syncGraph;
    std::filesystem::path metadataDir;
    std::filesystem::path coreDir;
    std::filesystem::path cpuDir;
    std::string suffix;
    std::string tag;
};

inline std::vector<Metrics> readCoreMetrics(void *deviceMetrics, uint32_t coreCount)
{
    std::vector<Metrics> metrics(deviceMetrics ? coreCount : 0);
    if (deviceMetrics) {
        const size_t bytes = metrics.size() * sizeof(Metrics);
        requireSuccess(aclrtMemcpy(metrics.data(), bytes, deviceMetrics, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        for (const auto &metric : metrics) {
            if (metric.isMetricStop != 1 || metric.taskCount < 0 || metric.taskCount > AICORE_MAX_EVENT_NUMS) {
                throw ACL_ERROR_INVALID_PARAM;
            }
        }
    }
    return metrics;
}

inline std::vector<uint64_t> readCpuCounts(void *cpuEvents, void *cpuCounts, uint32_t cpuDim)
{
    std::vector<uint64_t> counts(cpuDim);
    if (!cpuDim) {
        return counts;
    }
    if (!cpuEvents || !cpuCounts || cpuDim > MAX_CPU_DIM) {
        throw ACL_ERROR_INVALID_PARAM;
    }
    const size_t bytes = counts.size() * sizeof(uint64_t);
    requireSuccess(aclrtMemcpy(counts.data(), bytes, cpuCounts, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint64_t count : counts) {
        if (count > PROFILE_EVENTS_PER_CPU) {
            mk_err("AICPU profile counts were not published; rebuild/install the matching manager\n");
            throw ACL_ERROR_INVALID_PARAM;
        }
    }
    return counts;
}

inline void preparePaths(Capture &capture, bool hasCore, bool hasCpu)
{
    const char *configuredRoot = std::getenv("MEGA_PROFILE_OUTPUT_DIR");
    const std::filesystem::path root = configuredRoot && *configuredRoot ? configuredRoot : "mega_profile";
    const auto worker = root / ("device_" + std::to_string(capture.deviceId)) /
        ("worker_" + std::to_string(getpid()));
    capture.metadataDir = worker / "metadata";
    capture.coreDir = worker / "raw" / "aicore";
    capture.cpuDir = worker / "raw" / "aicpu";
    std::filesystem::create_directories(capture.metadataDir);
    if (hasCore) {
        std::filesystem::create_directories(capture.coreDir);
    }
    if (hasCpu) {
        std::filesystem::create_directories(capture.cpuDir);
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    capture.suffix = std::to_string(getpid()) + "_" + std::to_string(capture.deviceId) + "_" +
        std::to_string(capture.graphId) + "_" + std::to_string(stamp);
    capture.tag = std::string(capture.mode) + "_" + capture.suffix;
}

inline void writeIndex(const Capture &capture)
{
    std::ofstream names(capture.metadataDir / (std::string(capture.mode) + "_ops_" + capture.suffix + ".txt"));
    std::ofstream clock(capture.metadataDir / (std::string(capture.mode) + "_clock_" + capture.suffix + ".txt"));
    clock << kProfileClockMHz << '\n';
    for (size_t i = 0; i < capture.opCount; ++i) {
        names << capture.ops[i].kernelName << '\n';
    }
    finishFile(names);
    finishFile(clock);
}

inline void writeCoreEvents(const Capture &capture, const std::vector<Metrics> &metrics)
{
    std::ofstream raw(capture.coreDir / ("raw_profile_aicore_" + capture.tag + ".data"));
    for (uint32_t cid = 0; cid < metrics.size(); ++cid) {
        for (int64_t i = 0; i < metrics[cid].taskCount; ++i) {
            const auto &event = metrics[cid].tasks[i];
            raw << "X " << (cid < capture.blockDim ? "aic_op" : "aiv_op") << ' '
                << event.opId << '_' << event.tileId << " 5678 " << cid << ' '
                << event.execStart << ' ' << event.execEnd - event.execStart << ' ' << capture.graphId << '\n';
        }
    }
    finishFile(raw);
}

inline void writeCpuEvents(const Capture &capture, void *cpuEvents, const std::vector<uint64_t> &counts)
{
    std::ofstream raw(capture.cpuDir / ("raw_profile_aicpu_" + capture.tag + ".data"));
    for (uint32_t tid = 0; tid < counts.size(); ++tid) {
        std::vector<trace_event> events(counts[tid]);
        if (!events.empty()) {
            const size_t bytes = events.size() * sizeof(trace_event);
            requireSuccess(aclrtMemcpy(events.data(), bytes,
                static_cast<char *>(cpuEvents) + static_cast<size_t>(tid) * PROFILE_SPACE,
                bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        }
        for (const auto &event : events) {
            raw << event.phase << ' ' << std::string(event.cat, strnlen(event.cat, sizeof(event.cat))) << ' '
                << std::string(event.name, strnlen(event.name, sizeof(event.name))) << ' '
                << event.pid << ' ' << event.tid << ' ' << event.ts << ' ' << event.dur << ' '
                << event.graph_id << '\n';
        }
    }
    finishFile(raw);
}

inline void writeStaticMetadata(std::ostream &out, const StaticSyncProfileStats &stats,
    const StaticSyncProfileGraph *graph)
{
    out << ",\"static_task_layout\":\"lane_contiguous\"";
    if (graph && graph->physical) {
        const auto &layout = *graph->physical;
        out << ",\"static_counter_layout\":\"compact_cacheline\""
            << ",\"static_counter_interval_bytes\":" << layout.interval
            << ",\"static_counter_count\":" << layout.counterCount
            << ",\"static_counter_reset_bytes\":" << layout.counterBytes;
    }
#ifdef ENABLE_PLATFORM_A5
    out << ",\"static_task_cache\":\"entry_flush_prefetch\"";
#else
    out << ",\"static_task_cache\":\"per_task_flush\"";
#endif
    out << ",\"static_sync\":{\"wait_checks_before\":" << stats.waitChecks
        << ",\"wait_checks_removed\":" << stats.waitChecksRemoved
        << ",\"notification_updates_before\":" << stats.notificationUpdates
        << ",\"notification_updates_removed\":" << stats.notificationUpdatesRemoved
        << ",\"counter_groups_before\":" << stats.counterGroupsBefore
        << ",\"counter_groups_after\":" << stats.counterGroupsAfter
        << ",\"notification_updates_removed_by_alias\":" << stats.aliasUpdatesRemoved
        << ",\"wait_checks_removed_by_alias\":" << stats.aliasWaitChecksRemoved
        << ",\"wait_checks_removed_by_queue\":" << stats.queueWaitChecksRemoved
        << ",\"wait_checks_removed_by_completion\":" << stats.completionWaitChecksRemoved
        << ",\"notification_updates_removed_without_readers\":" << stats.unreadUpdatesRemoved
        << ",\"counter_groups_without_readers\":" << stats.unreadCounterGroups << '}';
}

inline std::string exportSyncGraph(const Capture &capture)
{
    if (!capture.syncGraph) {
        return {};
    }
    const std::string name = "static_sync_" + std::to_string(getpid()) + "_" +
        std::to_string(capture.deviceId) + "_" + std::to_string(capture.graphId) + "_" +
        mk::staticSchedulePolicyName(capture.syncGraph->schedule.policy) + ".json";
    writeStaticSyncGraph(capture.metadataDir / name, *capture.syncGraph, capture.graphId);
    return name;
}

inline void writeMetadata(const Capture &capture, size_t coreCount, uint32_t cpuDim, bool hasCore)
{
    const auto syncGraphName = exportSyncGraph(capture);
    std::ofstream out(capture.metadataDir / ("profile_" + capture.tag + ".json"));
    out << "{\"schema_version\":2,\"pid\":" << getpid()
        << ",\"mode\":\"" << capture.mode << "\",\"device_id\":" << capture.deviceId
        << ",\"graph_id\":" << capture.graphId << ",\"block_dim\":" << capture.blockDim
        << ",\"core_count\":" << coreCount << ",\"aicpu_dim\":" << cpuDim
        << ",\"clock_mhz\":" << kProfileClockMHz;
#ifdef ENABLE_PLATFORM_A5
    if (std::strcmp(capture.mode, "dynamic") == 0) {
        out << ",\"dynamic_input_handoff\":\"caller_event\"";
    }
#endif
    if (capture.staticSync) {
        writeStaticMetadata(out, *capture.staticSync, capture.syncGraph);
    }
    out << ",\"files\":{\"ops\":\"" << capture.mode << "_ops_" << capture.suffix << ".txt\""
        << ",\"clock\":\"" << capture.mode << "_clock_" << capture.suffix << ".txt\"";
    if (hasCore) {
        out << ",\"aicore\":\"../raw/aicore/raw_profile_aicore_" << capture.tag << ".data\"";
    }
    if (cpuDim) {
        out << ",\"aicpu\":\"../raw/aicpu/raw_profile_aicpu_" << capture.tag << ".data\"";
    }
    if (!syncGraphName.empty()) {
        out << ",\"sync_graph\":\"" << syncGraphName << '\"';
    }
    out << "}}\n";
    finishFile(out);
}

} // namespace mk::profile

// Dynamic/static captures use the same host exporter after the joined launch.
inline int dumpProfile(void *deviceMetrics, uint32_t coreCount, uint32_t blockDim,
    const OpHandle *ops, size_t opCount, uint64_t graphId, uint32_t deviceId,
    const char *mode, void *cpuEvents = nullptr, void *cpuCounts = nullptr,
    uint32_t cpuDim = 0, const StaticSyncProfileStats *staticSync = nullptr,
    const StaticSyncProfileGraph *syncGraph = nullptr)
{
    try {
        const auto metrics = mk::profile::readCoreMetrics(deviceMetrics, coreCount);
        const auto counts = mk::profile::readCpuCounts(cpuEvents, cpuCounts, cpuDim);
        mk::profile::Capture capture{blockDim, ops, opCount, graphId, deviceId, mode, staticSync, syncGraph,
            {}, {}, {}, {}, {}};
        mk::profile::preparePaths(capture, deviceMetrics != nullptr, cpuDim != 0);
        mk::profile::writeIndex(capture);
        if (deviceMetrics) {
            mk::profile::writeCoreEvents(capture, metrics);
        }
        if (cpuDim) {
            mk::profile::writeCpuEvents(capture, cpuEvents, counts);
        }
        mk::profile::writeMetadata(capture, metrics.size(), cpuDim, deviceMetrics != nullptr);
        mk_info("Host profile export: %s/%s\n", capture.metadataDir.c_str(), capture.tag.c_str());
        return 0;
    } catch (int result) {
        return result;
    } catch (const std::exception &error) {
        mk_err("Host profile export: %s\n", error.what());
        return ACL_ERROR_INVALID_PARAM;
    }
}
