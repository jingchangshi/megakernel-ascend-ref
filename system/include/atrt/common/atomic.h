#pragma once

static inline int atomic_sub(int32_t* ptr, int32_t cnt) {
    int ret;
    int tmp_result; // 替代 w0
    int tmp_status; // 替代 w1

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   sub %w[res], %w[ret], %w[cnt]\n"    // 减1，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败(status!=0)，重试
        : [ret] "=&r" (ret),               // 输出: ret
        [res] "=&r" (tmp_result),        // 输出: 中间结果 (对应 w0)
        [stat] "=&r" (tmp_status)        // 输出: 状态位 (对应 w1)
        : [ptr] "r" (ptr),                  // 输入: 指针
        [cnt] "r" (cnt)
        : "memory"
    );
    return ret - cnt;
}

static inline int atomic_add(int32_t* ptr, int32_t cnt) {
    int ret;
    int tmp_result; // 替代 w0
    int tmp_status; // 替代 w1

    __asm__ __volatile__(
        "1: ldxr %w[ret], [%[ptr]]\n"      // 读取值到 ret
        "   add %w[res], %w[ret], %w[cnt]\n"    // 加1，存入 tmp_result
        "   stxr %w[stat], %w[res], [%[ptr]]\n" // 尝试存回
        "   cbnz %w[stat], 1b\n"           // 如果失败(status!=0)，重试
        : [ret] "=&r" (ret),               // 输出: ret
        [res] "=&r" (tmp_result),        // 输出: 中间结果 (对应 w0)
        [stat] "=&r" (tmp_status)        // 输出: 状态位 (对应 w1)
        : [ptr] "r" (ptr),                  // 输入: 指针
        [cnt] "r" (cnt)
        : "memory"
    );
    return ret + cnt;
}
