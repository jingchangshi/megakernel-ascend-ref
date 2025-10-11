#pragma once

#include <mutex>
#include <condition_variable>
#include <cstddef>  
#include <cassert>

class MegaKernelBarrier {
public:
    explicit MegaKernelBarrier(size_t count = 0) 
        : threshold_(count), count_(count), generation_(0) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (threshold_ == 0) {
            return;
        }
        size_t gen = generation_;
        if (--count_ == 0) {
            generation_++; 
            count_ = threshold_; 
            cv_.notify_all();
        } else {
           
            cv_.wait(lock, [this, gen] { return gen != generation_; });
        }
    }

    void reset(size_t new_threshold) {
        std::unique_lock<std::mutex> lock(mutex_);
        assert(count_ == threshold_ && "Barrier cannot be reset while in use.");
        threshold_ = new_threshold;
        count_ = new_threshold;
      
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t threshold_;
    size_t count_;
    size_t generation_;
};
 
inline MegaKernelBarrier kernel_launch_barrier_(0);
