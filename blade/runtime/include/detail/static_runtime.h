/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include "megakernel.h"

// Private bridge for graph owners in builder/model libraries. These are not
// public launch APIs or user configuration; the owner manages revision/lifetime.
namespace mk::detail {

enum class StaticProfileMode {
    Environment,
    Disabled,
    TileCosts
};

struct StaticLaunchOptions {
    uint64_t revision{0};
    StaticProfileMode profileMode{StaticProfileMode::Environment};
    std::vector<double> *costs{nullptr};

    static StaticLaunchOptions sample(std::vector<double> *costs)
    {
        return {0, costs ? StaticProfileMode::TileCosts : StaticProfileMode::Disabled, costs};
    }
};

__attribute__((visibility("default"))) int launchStatic(
    OpHandle ops[], size_t count, const StaticSchedule &schedule, aclrtStream stream,
    const void *syncContextData, size_t syncContextBytes, uint64_t graphId, bool refresh,
    const StaticLaunchOptions &options = {});

// Graph owners release before replacing buffers or destroying the ACL context.
__attribute__((visibility("default"))) int releaseStatic(uint64_t graphId);

} // namespace mk::detail
