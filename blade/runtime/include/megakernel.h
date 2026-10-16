#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>


#include "launch_plan/launch_plan.h"
#include "launch_plan/static_schedule.h"
using OpHandle = mk::OpHandle;

typedef int (*TileCallback)(void *cbCtx, int opCode, const std::vector<int> &tileIds, int tileCnt);

#ifdef __cplusplus
extern "C" {
#endif

/*
 * oh[opLen]：tile op数组
 * blockDim：aicore使用数量
 * aicpuBlockDim：aicpu调度器使用cpu数量
 * aicpuStream：megakernel执行流
 * cb：动态链接库路径，包含cbFunc作为回调函数名
 * cbCtx：传给cbFunc的参数
 *
 * 优化：scoreboard清零从launch前的同步aclrtMemset改为
 * 上一次launch结束后的异步aclrtMemsetAsync，避免host阻塞。
 * 首次launch时使用aclrtMemsetAsync（不阻塞host），
 * 后续launch的scoreboard已由前一次launch尾部异步清零完毕。
 */
__attribute__((visibility("default"))) int aclrtLaunchMega(OpHandle oh[], size_t opLen,
    uint32_t blockDim, uint32_t aicpuBlockDim,
    aclrtStream aicpuStream, const std::string &cb, void *cbCtx, size_t cbCtxSize,
    uint32_t flags, bool refreshCtx = false);

// Identity-aware entry point used by graph Sessions. This is a separate symbol
// so the existing aclrtLaunchMega C ABI remains compatible with legacy callers.
__attribute__((visibility("default"))) int aclrtLaunchMegaWithGraphId(
    OpHandle oh[], size_t opLen,
    uint32_t blockDim, uint32_t aicpuBlockDim,
    aclrtStream aicpuStream, const std::string &cb, void *cbCtx,
    size_t cbCtxSize, uint32_t flags, bool refreshCtx,
    uint64_t graphId);

__attribute__((visibility("default"))) int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data);

// Fixed queues and complete sync metadata (CompileOptions::staticScheduling).
// graphId != 0 caches immutable topology; refreshCtx rebuilds it. IO/tiling are
// refreshed when changed. Calls sharing a graphId are serialized across streams.
// syncContextData is CbCtxBase::serialize() output: topology, counters and per-tile
// wait/notify metadata. syncContextBytes is its total byte size; payload varies by graph.
__attribute__((visibility("default"))) int aclrtLaunchMegaStatic(
    OpHandle oh[], size_t opLen, const mk::StaticSchedule &schedule,
    aclrtStream stream, const void *syncContextData, size_t syncContextBytes,
    uint64_t graphId = 0, bool refreshCtx = false);

#ifdef __cplusplus
};
#endif
