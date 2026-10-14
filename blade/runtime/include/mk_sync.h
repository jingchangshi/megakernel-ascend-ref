/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

// mk_sync.h — MegaKernel 算子内联依赖同步 (inline dependency sync)
//
// 设计背景:
//   共享 ExecuteTile 在调用算子前先阻塞调用 syncCounter 轮询
//   *myCounter==0, 算子头开销 (读 tiling / 构造对象 / Init) 无法与轮询重叠.
//   本头把同步点下沉到算子内部: aicore.cpp 构造 MkSyncCtx 传入算子 _impl,
//   算子在 init 之后、第一次读上游输出 GM 数据之前调用 MK_SYNC_WAIT(syncCtx),
//   让头开销掩盖 CounterSyncInfo 的自旋等待.
//
// 自包含设计:
//   MkSyncCtx.myCounters[] 存的是 runtime 已重定位好的绝对地址
//   (countersBase + CounterSyncInfo.myCounter[i]). 算子无需再访问 CounterSyncInfo
//   结构体, 既解耦了 utils.h 的 include, 又省掉算子一次 cacheline 访问.
//   set_cond 通知放在 MK_SYNC_WAIT 宏里 (而非 mkSyncWait 函数体), 在自旋完成后触发,
//   保持 sync → set_cond → kernel 原始顺序. lastCondPtr 由 aicore 填入 &lastCond;
//   no-op / fused 子算子传 nullptr 跳过. 放在宏里而非函数体的原因: fused kernel
//   无条件 include 本头, 若 set_cond 在函数体内则 fused kernel (可能不含 set_cond
//   声明上下文) 编译失败; 放在宏里只有展开处 (算子 / aicore) 才编译 set_cond.
//
// 依赖:
//   本头零外部 include. sync 实现仅 device 编译可见, 其函数体使用
//   AscendC::ReadGmByPassDCache / dcci / SINGLE_CACHE_LINE / CACHELINE_OUT,
//   这些符号由包含方 (算子经 catlass, aicore.cpp 经 kernel_operator.h) 已提供.
//   host 侧 (builder/aicpu) 不应使用本头的 sync 逻辑.

#include <cstdint>

#if !defined(__gm__)
#define __gm__
#endif

#ifndef MK_MY_COUNTER_MAX_NUM
#define MK_MY_COUNTER_MAX_NUM 8
#endif

struct MkSyncCtx {
    __gm__ int32_t *myCounters[MK_MY_COUNTER_MAX_NUM];
    uint16_t myCount;
    uint16_t nextTileSkipPreDispatch;  // 低位为 0 → 同步后通知 AICPU; 高位为 wrapper 私有提示
    uint64_t *lastCondPtr;             // 指向 aicore 运行时 lastCond; nullptr → 不触发 set_cond (no-op / fused 子算子)
    __gm__ int32_t *condAddr;          // 每核独占一个 int32 槽 (4 字节), 标量原子加不污染邻居
};

// Wrapper-only polling hint in the spare bits; the low bit keeps its original
// pre-dispatch meaning. Do not pass the hint to existing inline kernel binaries.
constexpr uint16_t MK_SYNC_BYPASS_FLAG = 1U << 8;

#if defined(__CCE_AICORE__)

// Keep it a macro so fused kernels compile the intrinsics only when used.
#ifdef ENABLE_PLATFORM_A5
#define MK_ATOMIC_ADD_S32(dst, value)                                                        \
    do {                                                                                    \
        __gm__ int32_t *mkAtomicDst = (dst);                                                  \
        AscendC::AtomicAdd(mkAtomicDst, static_cast<int32_t>(value));                          \
        dcci(mkAtomicDst, SINGLE_CACHE_LINE, CACHELINE_OUT);                                  \
    } while (0)
#else
#define MK_ATOMIC_ADD_S32(dst, value)                                                            \
    do {                                                                                         \
        __gm__ int32_t *mkAtomicDst = (dst);                                                     \
        set_atomic_none();                                                                       \
        set_atomic_add();                                                                        \
        set_atomic_s32();                                                                        \
        st_atomic(static_cast<int32_t>(value), mkAtomicDst);                                  \
        dcci(mkAtomicDst, SINGLE_CACHE_LINE, CACHELINE_OUT);                                     \
        set_atomic_none();                                                                       \
    } while (0)
#endif

inline __aicore__ void mkSyncWait(MkSyncCtx sc)
{
    const uint16_t myCount = sc.myCount;
    if (myCount == 0) {
        return;
    }
#ifdef ENABLE_PLATFORM_A5
    if (myCount == 1) {
        while (AscendC::ReadGmByPassDCache(sc.myCounters[0]) != 0) {}
        return;
    }
    uint32_t pendingBits = (1u << myCount) - 1u;
    while (pendingBits != 0) {
        for (uint16_t i = 0; i < myCount; i++) {
            if (pendingBits & (1u << i)) {
                int32_t ret = AscendC::ReadGmByPassDCache(sc.myCounters[i]);
                if (ret == 0) {
                    pendingBits &= ~(1u << i);
                }
            }
        }
    }
#else
    if (sc.nextTileSkipPreDispatch & MK_SYNC_BYPASS_FLAG) {
        for (uint16_t i = 0; i < myCount; ++i)
            while (AscendC::ReadGmByPassDCache(sc.myCounters[i]) != 0) {
            }
        return;
    }
    uint16_t curIdx = 0;
    while (curIdx < myCount) {
        __gm__ int32_t *counterPtr = sc.myCounters[curIdx];
        dcci(counterPtr, SINGLE_CACHE_LINE, CACHELINE_OUT);
        __asm__ __volatile__("");
        if ((*counterPtr) == 0) {
            curIdx++;
        }
    }
#endif
}

// MK_SYNC_WAIT: 自旋 + set_cond 通知. set_cond 放在宏里而非 mkSyncWait 函数体内,
// 避免 fused kernel (无条件 include 本头但可能不展开 MK_SYNC_WAIT) 编译 set_cond 失败.
// 原 aicore.cpp 语义: sync → set_cond → kernel. sync 下沉到算子内部后, set_cond 须在
// 自旋返回后、kernel 继续前触发. lastCondPtr == nullptr (no-op / fused 子算子) 时跳过.
// A5: cond 每核独占一个 int32 槽, MK_ATOMIC_ADD_S32(condAddr, 1) 直接加,
// 整字都是本核的, 进位进到自己高位字节, int32 范围实际不溢出. 无需 lastCond 镜像绕回.
// A3 uses its original COND register transport; AICPU polls the matching MMIO register.
// 平台分支在宏定义层 (预处理指令不能出现在宏体), 两份宏体各自仅在展开 MK_SYNC_WAIT 处编译,
// 保留 "set_cond 不下沉到函数体" 的 fused-kernel 兼容设计.
#ifdef ENABLE_PLATFORM_A5
#define MK_SYNC_WAIT(sc)                                                               \
    do {                                                                               \
        mkSyncWait(sc);                                                                \
        if ((sc).lastCondPtr != nullptr && ((sc).nextTileSkipPreDispatch & 1U) == 0) { \
            MK_ATOMIC_ADD_S32((sc).condAddr, 1);                                       \
        }                                                                              \
    } while (0)
#else
#define MK_SYNC_WAIT(sc)                                                               \
    do {                                                                               \
        mkSyncWait(sc);                                                                \
        if ((sc).lastCondPtr != nullptr && ((sc).nextTileSkipPreDispatch & 1U) == 0) { \
            set_cond(++(*(sc).lastCondPtr));                                           \
        }                                                                              \
    } while (0)
#endif

#else  // host 侧: 无 sync 语义, 编译占位 (host 不应调用)
#define MK_SYNC_WAIT(sc) ((void)sizeof(sc))
#endif
