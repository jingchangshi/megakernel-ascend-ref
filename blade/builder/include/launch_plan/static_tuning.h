#pragma once

#include <chrono>
#include <functional>
#include <string>

#include "launch_plan/static_schedule.h"

namespace mk {

struct StaticCandidateTiming {
    std::string policy;
    double milliseconds{0};
};

struct StaticTuningResult {
    bool selected{false};
    double baselineMs{0};
    double candidateMs{0};
    uint32_t samples{0};
    std::string policy{"baseline"};
    std::vector<StaticCandidateTiming> candidates;
};

// launch(plan, costs) completes the stream. A non-null costs pointer requests
// compact HBM sampling; null disables profiling. Explicit warmup replays valid
// inputs and may write graph outputs, so callers must opt in before execution.
template <class Launch>
StaticTuningResult tuneStaticSchedule(const CbCtxBase &ctx, const std::vector<OpHandle> &ops,
    StaticSchedule &schedule, Launch launch, uint32_t warmups = 2, uint32_t samples = 3, uint32_t trials = 6,
    const std::function<double(double)> &reduceTiming = {}) {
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
    std::vector<StaticSchedule> candidates{schedule};
    for (auto policy : {StaticSchedulePolicy::CriticalPath, StaticSchedulePolicy::EarliestReady,
                       StaticSchedulePolicy::GapFill, StaticSchedulePolicy::EarliestReadyGapFill})
        candidates.push_back(buildStaticSchedule(ctx, ops, schedule.blockDim,
            schedule.vectorsPerGroup, costs, policy));
    std::vector<std::vector<double>> times(candidates.size());
    // Keep the same candidate count/order on every TP rank, even if local
    // costs happen to produce duplicate queues. Reverse the second round.
    for (uint32_t round = 0; round < 2; ++round) {
        for (size_t index = 0; index < candidates.size(); ++index) {
            const size_t candidate = round ? candidates.size() - 1 - index : index;
            const auto &plan = candidates[candidate];
            check(launch(plan, nullptr));
            for (uint32_t i = 0; i < trials; ++i) {
                const auto start = std::chrono::steady_clock::now();
                check(launch(plan, nullptr));
                double elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                // Host coordination is outside the timed region. A TP caller
                // returns the slowest rank's time, yielding one common winner.
                if (reduceTiming)
                    elapsed = reduceTiming(elapsed);
                if (!std::isfinite(elapsed) || elapsed <= 0)
                    throw std::invalid_argument("Invalid static tuning timing");
                times[candidate].push_back(elapsed);
            }
        }
    }
    StaticTuningResult result;
    result.samples = samples;
    result.baselineMs = median(times[0]);
    size_t best = 1;
    for (size_t i = 1; i < candidates.size(); ++i) {
        result.candidates.push_back({staticSchedulePolicyName(candidates[i].policy), median(times[i])});
        if (result.candidates.back().milliseconds < result.candidates[best - 1].milliseconds)
            best = i;
    }
    result.candidateMs = result.candidates[best - 1].milliseconds;
    // Small differences are noise; retain the baseline unless gain exceeds 1%.
    result.selected = result.candidateMs < result.baselineMs * 0.99;
    if (result.selected) {
        result.policy = staticSchedulePolicyName(candidates[best].policy);
        schedule = std::move(candidates[best]);
    }
    check(launch(schedule, nullptr));
    return result;
}

} // namespace mk
