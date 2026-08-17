#pragma once

#include <mutex>
#include <pthread.h>
#include <condition_variable>
#include <queue>
#include <stdio.h>
#include <pthread.h>
#include <unistd.h>

inline std::mutex mtx1;
inline std::mutex mtx2;
inline std::condition_variable cv1;
inline std::condition_variable cv2;

inline bool cv1_ready = false;
inline bool cv2_ready = false;

#define TILE_OP_TASK -2

#define MEGA_KERNEL_NORMAL_MODE 0
#define MEGA_KERNEL_LONG_RUN_MODE 1

inline std::mutex queue_mtx;
inline std::queue<void *> mq_data_queue;
inline std::once_flag aicpu_agent_flag;

#define MEGA_KERNEL_TASK_SIZE 4096  // must be power of two

#define MEGA_KERNEL_TASK_MODE 1


class MegaKernelBarrier {
public:
    void wait() {
         pthread_barrier_wait(&barrier_);
    }

    void init(size_t new_threshold) {
        pthread_barrier_destroy(&barrier_);
        pthread_barrier_init(&barrier_, nullptr, new_threshold);
    }

private:
     pthread_barrier_t barrier_;
};
 
inline MegaKernelBarrier kernel_launch_barrier_;
