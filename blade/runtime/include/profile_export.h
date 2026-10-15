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

// One graph per worker/session/policy, referenced by each capture's metadata.
// IDs and dependencies only: no tensor payloads or process addresses.
inline void writeStaticSyncGraph(const std::filesystem::path &path,
    const StaticSyncProfileGraph &graph, uint64_t graphId) {
    if (std::filesystem::exists(path)) return;
    const auto temporary = path.string() + ".tmp";
    std::ofstream out(temporary);
    auto array = [&](const auto *data, size_t size, uint32_t divisor = 1) {
        out << '[';
        for (size_t i = 0; i < size; ++i) {
            if (i) out << ',';
            out << int64_t(data[i]) / divisor;
        }
        out << ']';
    };
    out << "{\"schema_version\":1,\"graph_id\":" << graphId
        << ",\"counter_interval\":" << COUNTER_INTERVAL << ",\"policy\":\""
        << mk::staticSchedulePolicyName(graph.schedule.policy) << "\",\"block_dim\":"
        << graph.schedule.blockDim << ",\"queue_offsets\":";
    array(graph.schedule.offsets.data(), graph.schedule.offsets.size());
    out << ",\"queue_tiles\":";
    array(graph.schedule.tiles.data(), graph.schedule.tiles.size());
    out << ",\"counters_before\":";
    // Non-A5 platforms pad counters to a cache line.
    auto counters = [&](const mk::CbCtxBase &ctx) {
        out << '[';
        for (uint32_t id = 0; id < ctx.totalTileCount; ++id) {
            if (id) out << ',';
            out << ctx.counters[id * (COUNTER_INTERVAL / sizeof(int32_t))];
        }
        out << ']';
    };
    counters(graph.before);
    out << ",\"counters_after\":";
    counters(graph.after);
    // Existing before/after IDs and counter_interval remain logical, so
    // historical analysis tools can compare the same graph. This explicit
    // map describes the actual static upload, including zero-only readers.
    if (graph.physical) {
        const auto &layout = *graph.physical;
        out << ",\"physical_counter_layout\":{\"layout\":\"compact_cacheline\""
            << ",\"interval_bytes\":" << layout.interval
            << ",\"counter_count\":" << layout.counterCount
            << ",\"reset_bytes\":" << layout.counterBytes
            << ",\"dep_list_offset_bytes\":" << layout.counterBytes
            << ",\"bank_bytes\":" << layout.bank.size() * sizeof(uint32_t)
            << ",\"logical_to_physical_slot\":";
        array(layout.logicalToSlot.data(), layout.logicalToSlot.size());
        out << '}';
    }
    out << ",\"nodes\":[";
    for (uint32_t id = 0; id < graph.before.totalTileCount; ++id) {
        if (id) out << ',';
        const auto &tile = graph.before.tiles[id];
        out << "{\"id\":" << id << ",\"op_id\":" << tile.opId
            << ",\"tile_id\":" << tile.tileId << ",\"successors\":";
        array(tile.count ? graph.before.edges + tile.offset : nullptr, tile.count);
        auto waitsAndUpdates = [&](const mk::CbCtxBase &ctx, const char *tag) {
            const auto &info = ctx.counterSyncInfo[id];
            const bool executable = tile.opId != UINT16_MAX;
            out << ",\"wait_" << tag << "\":";
            array(info.myCounter, executable ? info.myCount : 0, COUNTER_INTERVAL);
            out << ",\"notify_" << tag << "\":";
            const uint32_t count = executable ? info.depCount : 0;
            const uint64_t base = uint64_t(ctx.totalTileCount) * 2 * COUNTER_INTERVAL;
            const auto *deps = count ? ctx.counterDepList + (info.depListOffset - base) / sizeof(uint32_t) : nullptr;
            array(deps, count, COUNTER_INTERVAL);
        };
        waitsAndUpdates(graph.before, "before");
        waitsAndUpdates(graph.after, "after");
        out << '}';
    }
    out << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("Unable to export static synchronization graph");
    std::filesystem::rename(temporary, path);
}

// Called only after the joined launch has completed. Dynamic and static
// captures share one host exporter and retain each launch in distinct files.
inline int dumpProfile(void *deviceMetrics, uint32_t coreCount, uint32_t blockDim,
    const OpHandle *ops, size_t opCount, uint64_t graphId, uint32_t deviceId,
    const char *mode, void *cpuEvents = nullptr, void *cpuCounts = nullptr,
    uint32_t cpuDim = 0, const StaticSyncProfileStats *staticSync = nullptr,
    const StaticSyncProfileGraph *syncGraph = nullptr) {
    try {
        std::vector<Metrics> metrics(deviceMetrics ? coreCount : 0);
        if (deviceMetrics) {
            const size_t bytes = metrics.size() * sizeof(Metrics);
            int ret = aclrtMemcpy(metrics.data(), bytes, deviceMetrics, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            if (ret) return ret;
            for (const auto &metric : metrics)
                if (metric.isMetricStop != 1 || metric.taskCount < 0 || metric.taskCount > AICORE_MAX_EVENT_NUMS)
                    return ACL_ERROR_INVALID_PARAM;
        }
        std::vector<uint64_t> counts(cpuDim);
        if (cpuDim) {
            if (!cpuEvents || !cpuCounts || cpuDim > MAX_CPU_DIM) return ACL_ERROR_INVALID_PARAM;
            const size_t bytes = counts.size() * sizeof(uint64_t);
            int ret = aclrtMemcpy(counts.data(), bytes, cpuCounts, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            if (ret) return ret;
            for (uint64_t count : counts)
                if (count > PROFILE_EVENTS_PER_CPU) {
                    mk_err("AICPU profile counts were not published; rebuild/install the matching manager\n");
                    return ACL_ERROR_INVALID_PARAM;
                }
        }
        const char *configuredRoot = std::getenv("MEGA_PROFILE_OUTPUT_DIR");
        const std::filesystem::path root = configuredRoot && *configuredRoot
            ? configuredRoot : "mega_profile";
        const auto worker = root / ("device_" + std::to_string(deviceId)) /
            ("worker_" + std::to_string(getpid()));
        const auto metadataDir = worker / "metadata";
        const auto coreDir = worker / "raw" / "aicore";
        const auto cpuDir = worker / "raw" / "aicpu";
        std::filesystem::create_directories(metadataDir);
        if (deviceMetrics) std::filesystem::create_directories(coreDir);
        if (cpuDim) std::filesystem::create_directories(cpuDir);
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string suffix = std::to_string(getpid()) + "_" +
            std::to_string(deviceId) + "_" + std::to_string(graphId) + "_" + std::to_string(stamp);
        const std::string tag = std::string(mode) + "_" + suffix;
        std::ofstream names(metadataDir / (std::string(mode) + "_ops_" + suffix + ".txt"));
        std::ofstream clock(metadataDir / (std::string(mode) + "_clock_" + suffix + ".txt"));
        clock << kProfileClockMHz << '\n';
        for (size_t i = 0; i < opCount; ++i) names << ops[i].kernelName << '\n';
        names.close();
        clock.close();
        if (!names || !clock) return ACL_ERROR_INVALID_PARAM;
        if (deviceMetrics) {
            std::ofstream raw(coreDir / ("raw_profile_aicore_" + tag + ".data"));
            for (uint32_t cid = 0; cid < coreCount; ++cid)
                for (int64_t i = 0; i < metrics[cid].taskCount; ++i) {
                    const auto &event = metrics[cid].tasks[i];
                    raw << "X " << (cid < blockDim ? "aic_op" : "aiv_op") << ' '
                        << event.opId << '_' << event.tileId << " 5678 " << cid << ' '
                        << event.execStart << ' ' << event.execEnd - event.execStart << ' ' << graphId << '\n';
                }
            raw.close();
            if (!raw) return ACL_ERROR_INVALID_PARAM;
        }
        if (cpuDim) {
            std::ofstream raw(cpuDir / ("raw_profile_aicpu_" + tag + ".data"));
            for (uint32_t tid = 0; tid < cpuDim; ++tid) {
                std::vector<trace_event> events(counts[tid]);
                if (!events.empty()) {
                    const size_t bytes = events.size() * sizeof(trace_event);
                    int ret = aclrtMemcpy(events.data(), bytes,
                        static_cast<char *>(cpuEvents) + static_cast<size_t>(tid) * PROFILE_SPACE,
                        bytes, ACL_MEMCPY_DEVICE_TO_HOST);
                    if (ret) return ret;
                }
                for (const auto &event : events)
                    raw << event.phase << ' ' << std::string(event.cat, strnlen(event.cat, sizeof(event.cat))) << ' '
                        << std::string(event.name, strnlen(event.name, sizeof(event.name))) << ' '
                        << event.pid << ' ' << event.tid << ' ' << event.ts << ' ' << event.dur << ' '
                        << event.graph_id << '\n';
            }
            raw.close();
            if (!raw) return ACL_ERROR_INVALID_PARAM;
        }
        std::string syncGraphName;
        if (syncGraph) {
            syncGraphName = "static_sync_" + std::to_string(getpid()) + "_" +
                std::to_string(deviceId) + "_" + std::to_string(graphId) + "_" +
                mk::staticSchedulePolicyName(syncGraph->schedule.policy) + ".json";
            writeStaticSyncGraph(metadataDir / syncGraphName, *syncGraph, graphId);
        }
        std::ofstream metadata(metadataDir / ("profile_" + tag + ".json"));
        metadata << "{\"schema_version\":2,\"pid\":" << getpid()
            << ",\"mode\":\"" << mode << "\",\"device_id\":" << deviceId
            << ",\"graph_id\":" << graphId << ",\"block_dim\":" << blockDim
            << ",\"core_count\":" << metrics.size() << ",\"aicpu_dim\":" << cpuDim
            << ",\"clock_mhz\":" << kProfileClockMHz;
#ifdef ENABLE_PLATFORM_A5
        if (std::strcmp(mode, "dynamic") == 0)
            metadata << ",\"dynamic_input_handoff\":\"caller_event\"";
#endif
        if (staticSync) {
            metadata << ",\"static_task_layout\":\"lane_contiguous\"";
            if (syncGraph && syncGraph->physical) {
                const auto &layout = *syncGraph->physical;
                metadata << ",\"static_counter_layout\":\"compact_cacheline\""
                    << ",\"static_counter_interval_bytes\":" << layout.interval
                    << ",\"static_counter_count\":" << layout.counterCount
                    << ",\"static_counter_reset_bytes\":" << layout.counterBytes;
            }
#ifdef ENABLE_PLATFORM_A5
            metadata << ",\"static_task_cache\":\"entry_flush_prefetch\"";
#else
            metadata << ",\"static_task_cache\":\"per_task_flush\"";
#endif
            metadata << ",\"static_sync\":{\"wait_checks_before\":" << staticSync->waitChecks
                << ",\"wait_checks_removed\":" << staticSync->waitChecksRemoved
                << ",\"notification_updates_before\":" << staticSync->notificationUpdates
                << ",\"notification_updates_removed\":" << staticSync->notificationUpdatesRemoved
                << ",\"counter_groups_before\":" << staticSync->counterGroupsBefore
                << ",\"counter_groups_after\":" << staticSync->counterGroupsAfter
                << ",\"notification_updates_removed_by_alias\":" << staticSync->aliasUpdatesRemoved
                << ",\"wait_checks_removed_by_alias\":" << staticSync->aliasWaitChecksRemoved
                << ",\"wait_checks_removed_by_queue\":" << staticSync->queueWaitChecksRemoved
                << ",\"wait_checks_removed_by_completion\":" << staticSync->completionWaitChecksRemoved
                << ",\"notification_updates_removed_without_readers\":" << staticSync->unreadUpdatesRemoved
                << ",\"counter_groups_without_readers\":" << staticSync->unreadCounterGroups << '}';
        }
        metadata << ",\"files\":{\"ops\":\"" << mode << "_ops_" << suffix << ".txt\""
            << ",\"clock\":\"" << mode << "_clock_" << suffix << ".txt\"";
        if (deviceMetrics)
            metadata << ",\"aicore\":\"../raw/aicore/raw_profile_aicore_" << tag << ".data\"";
        if (cpuDim)
            metadata << ",\"aicpu\":\"../raw/aicpu/raw_profile_aicpu_" << tag << ".data\"";
        if (!syncGraphName.empty())
            metadata << ",\"sync_graph\":\"" << syncGraphName << '\"';
        metadata << "}}\n";
        metadata.close();
        if (!metadata) return ACL_ERROR_INVALID_PARAM;
        mk_info("Host profile export: %s/%s\n", metadataDir.c_str(), tag.c_str());
        return 0;
    } catch (const std::exception &error) {
        mk_err("Host profile export: %s\n", error.what());
        return ACL_ERROR_INVALID_PARAM;
    }
}
