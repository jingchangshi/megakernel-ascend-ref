#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>

extern "C" {

__attribute__((weak)) int tileLaunch(int opCode, int tileId, int tileCnt, void *data) {
    return 0;
}

__attribute__((weak))  int kernelLaunch(int opCode, int tileCnt, void *data) {
    return 0;
}

__attribute__((weak)) void *pullTask(int opCode, int tileId, int tileCnt) {
    return 0;
}

__attribute__((weak)) void notifyTaskDone() {}

__attribute__((weak)) FILE *g_logfp = NULL;
#define TM_STR_LEN 30
static inline void get_now_time_str(char ts[TM_STR_LEN]) {
    time_t now_time;
    time(&now_time);
    ctime_r(&now_time, ts);
    for (int i = 0; i < TM_STR_LEN; i++)
        if (ts[i] == '\n')
            ts[i] = '\0';
}

#define p_info(fmt, ...)                                \
    {                                                   \
        if (g_logfp) {                                  \
            char ts[TM_STR_LEN];                        \
            get_now_time_str(ts);                       \
            fprintf(g_logfp,                            \
                "PK info %s  "                          \
                "%s:%d     " fmt "\n",                  \
                ts, __FILE__, __LINE__, ##__VA_ARGS__); \
            fflush(g_logfp);                            \
        }                                               \
    }

// 第一次调用是-1,启动计算流程
// 后续的调用是上一轮的任务结束后callback
int cbFunc(void *ctx, int opCode, int tileId, int tileCnt) {
    p_info("cbFunc with opCode: %d tileId: %d tileCnt: %d", opCode, tileId, tileCnt);
    switch (opCode) {
        case -2: {            // TILE_OP_TASK
            void *data = ctx; // 来自于aclrtLaunchMegaTask函数的第二个参数
            p_info("=========cbFunc with -2==============");
            // tileLaunch(0, 1, 2, data); // op[0]
            kernelLaunch(0, 2, data);
            return 0;
        }
        // case -1: {
        //     for (int i = 0; i < 20; i++) {
        //         tileLaunch(0, i, 100, nullptr);
        //     }
        //     return 0;
        // }
        case 0: { // B
            // 仅测试h2d算子, 结束所有op,通知aicpu agent 结束任务

            // void *data;
            // // 创建op1的参数数组
            // tileLaunch(0, 1, 2, data); // A op[1]
            p_info("===========cbFunc: call notifyTaskDone====================");
            notifyTaskDone();
            return 0;
        }
        default: return -1;
    }
}
}
