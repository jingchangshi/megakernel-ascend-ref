#pragma once
#include <cstdint>

#if defined(__x86_64__)
// x86 架构的原子操作
static inline int atomic_sub(int32_t* ptr, int32_t cnt) {
    int old_val = cnt;
    __asm__ __volatile__(
        "lock xadd %0, %1\n"               // 原子加法（x86 的 lock xadd 会修改 %0 和 %1）
        : "+r" (old_val), "+m" (*ptr)      // 输入输出: old_val 和 *ptr
        : : "memory"
    );
    return old_val - cnt;  // 返回旧值 - cnt（实际是原子减法后的值）
}

static inline int atomic_add(int32_t* ptr, int32_t cnt) {
    int old_val = cnt;
    __asm__ __volatile__(
        "lock xadd %0, %1\n"               // 原子加法
        : "+r" (old_val), "+m" (*ptr)
        : : "memory"
    );
    return old_val + cnt;  // 返回旧值 + cnt（实际是原子加法后的值）
}

#else
// ARM64 架构的原子操作
static inline int atomic_sub(int32_t* ptr, int32_t cnt) {
    int ret;
    int tmp_result;
    int tmp_status;

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   sub %w[res], %w[ret], %w[cnt]\n"    // 减 cnt，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败，重试
        : [ret] "=&r" (ret),               // 输出: ret
          [res] "=&r" (tmp_result),        // 输出: 中间结果
          [stat] "=&r" (tmp_status)        // 输出: 状态位
        : [ptr] "r" (ptr),                  // 输入: 指针
          [cnt] "r" (cnt)
        : "memory"
    );
    return ret - cnt;
}

static inline int atomic_add(int32_t* ptr, int32_t cnt) {
    int ret;
    int tmp_result;
    int tmp_status;

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   add %w[res], %w[ret], %w[cnt]\n"    // 加 cnt，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败，重试
        : [ret] "=&r" (ret),               // 输出: ret
          [res] "=&r" (tmp_result),        // 输出: 中间结果
          [stat] "=&r" (tmp_status)        // 输出: 状态位
        : [ptr] "r" (ptr),                  // 输入: 指针
          [cnt] "r" (cnt)
        : "memory"
    );
    return ret + cnt;
}
#endif