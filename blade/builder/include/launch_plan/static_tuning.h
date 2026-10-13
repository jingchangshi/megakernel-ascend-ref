#pragma once

#include <chrono>
#include <string>

#include "launch_plan/static_schedule.h"

namespace mk {

struct StaticTuningResult {
    bool selected{false};
    double baselineMs{0};
    double candidateMs{0};
    uint32_t samples{0};
};

// launch(plan, costs) completes the stream. A non-null costs pointer requests
// compact HBM sampling; null disables profiling. Explicit warmup replays valid
// inputs and may write graph outputs, so callers must opt in before execution.
template <class Launch>
StaticTuningResult tuneStaticSchedule(const CbCtxBase &ctx, const std::vector<OpHandle> &ops,
    StaticSchedule &schedule, Launch launch, uint32_t warmups = 2, uint32_t samples = 3, uint32_t trials = 6) {
    if (!samples || !trials || warmups > 100 || samples > 100 || trials > 100) {
        throw std::invalid_argument("Invalid static warmup counts");
    }
    auto check = [](int ret) {
        if (ret)
            throw std::runtime_error("Static warmup launch failed: " + std::to_string(ret));
    };
    auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2;
    };
    for (uint32_t i = 0; i < warmups; ++i) {
        check(launch(schedule, nullptr));
    }
    std::vector<std::vector<double>> measured(samples);
    for (uint32_t i = 0; i < samples; ++i) {
        check(launch(schedule, &measured[i]));
    }
    std::vector<double> costs(ctx.totalTileCount), values(samples);
    for (const auto &sample : measured) {
        if (sample.size() != costs.size()) {
            throw std::invalid_argument("Incomplete static warmup sample");
        }
    }
    for (uint32_t id = 0; id < costs.size(); ++id) {
        for (uint32_t i = 0; i < samples; ++i)
            values[i] = measured[i][id];
        costs[id] = median(values);
    }
    auto candidate = buildStaticSchedule(ctx, ops, schedule.blockDim, schedule.vectorsPerGroup, costs);
    std::vector<double> baselineTimes, candidateTimes;
    // Reverse order on the second round and exclude queue/resource switching.
    for (uint32_t round = 0; round < 2; ++round) {
        for (uint32_t index = 0; index < 2; ++index) {
            const bool tuned = (index ^ round) != 0;
            const auto &plan = tuned ? candidate : schedule;
            auto &times = tuned ? candidateTimes : baselineTimes;
            check(launch(plan, nullptr));
            for (uint32_t i = 0; i < trials; ++i) {
                const auto start = std::chrono::steady_clock::now();
                check(launch(plan, nullptr));
                times.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                        .count());
            }
        }
    }
    StaticTuningResult result;
    result.samples = samples;
    result.baselineMs = median(baselineTimes);
    result.candidateMs = median(candidateTimes);
    // Small differences are noise; retain the baseline unless gain exceeds 1%.
    result.selected = result.candidateMs < result.baselineMs * 0.99;
    if (result.selected)
        schedule = std::move(candidate);
    check(launch(schedule, nullptr));
    return result;
}

} // namespace mk
