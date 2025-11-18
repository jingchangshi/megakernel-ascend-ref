#ifndef SYNC_UTIL_HPP
#define SYNC_UTIL_HPP


#include "kernel_operator.h"
#ifdef HCCL_COMM
#include "moe_distribute_base.h"
#else
#include "shmem_api.h"
#endif
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;
constexpr static int32_t SYNC_FLAG_INTERVAL = 16;
constexpr static int32_t SYNC_BASE_OFFSET = 2048;
#define FORCE_INLINE_AICORE inline __attribute__((always_inline)) __aicore__

template<typename T>
FORCE_INLINE_AICORE void gm_store(__gm__ T *addr, T val) {
    *((__gm__ T *)addr) = val;
}

template<typename T>
FORCE_INLINE_AICORE T gm_load(__gm__ T *cache) {
    return *((__gm__ T *)cache);
}

FORCE_INLINE_AICORE void gm_dcci(__gm__ uint8_t * addr) {
    using namespace AscendC;
    GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(addr);

    // Important: add hint to avoid dcci being optimized by compiler
    __asm__ __volatile__("");
    DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(global);
    __asm__ __volatile__("");
}

FORCE_INLINE_AICORE int32_t gm_signal_wait_until_eq_for_barrier(__gm__ int32_t *sig_addr, int32_t cmp_val) {
    do {
        gm_dcci((__gm__ uint8_t *)sig_addr);

        if (*sig_addr == cmp_val) {
            return *sig_addr;
        }

        // in case when peer pe enters next barrier
        if (*sig_addr == cmp_val + 1) {
            return *sig_addr;
        }
    } while (true);

    // never reach
    return -1;
}


constexpr int32_t MAX_RANK_SIZE = 32;
class HcclShmem {
public:
    #ifdef HCCL_COMM    // hccl需要初始化hccl context
    __gm__ HcclOpResParam *WinContext_{nullptr};
    Hccl<HCCL_SERVER_TYPE_AICPU> hccl_;
    GM_ADDR m_ptrArray[MAX_RANK_SIZE];
    size_t m_segmentSize;
    int32_t m_rank;
    int32_t m_rankSize;
    
    FORCE_INLINE_AICORE
    HcclShmem(){
        auto contextGM0 = AscendC::GetHcclContext<HCCL_GROUP_ID_0>();
        WinContext_ = (__gm__ HcclOpResParam *)contextGM0;

        m_rank = WinContext_->localUsrRankId;
        m_rankSize = WinContext_->rankSize;
        m_segmentSize = WinContext_->winSize;

        for (int i = 0; i < m_rankSize; i++) {
            m_ptrArray[i] = (GM_ADDR)((i == m_rank) ? WinContext_->localWindowsIn :
                                ((HcclRankRelationResV2 *)(WinContext_->remoteRes[i].nextDevicePtr))->windowsIn);
        }

    }
    #endif
    FORCE_INLINE_AICORE
    size_t SegmentSize() const {
    #ifdef HCCL_COMM
        return m_segmentSize;
    #else
        return shmemi_get_state()->heap_size;
    #endif
    }
    
    FORCE_INLINE_AICORE
    int32_t RankSize() const {
    #ifdef HCCL_COMM
        return m_rankSize;
    #else
        return shmem_n_pes();
    #endif
    }

    FORCE_INLINE_AICORE
    int32_t Rank() const {
    #ifdef HCCL_COMM
        return m_rank;
    #else
        return shmem_my_pe();
    #endif
    }

    FORCE_INLINE_AICORE
    GM_ADDR SyncBase() const {
    #ifdef HCCL_COMM
        return m_ptrArray[Rank()];
    #else
        return reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(shmemi_get_state()->p2p_heap_base[Rank()]));
    #endif
    }
    

    FORCE_INLINE_AICORE
    GM_ADDR operator() () const {   // 无参数，返回本地peermem
        #ifdef HCCL_COMM
            return m_ptrArray[m_rank];
        #else
            return reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(shmemi_get_state()->p2p_heap_base[Rank()]));
            //return reinterpret_cast<GM_ADDR>(0);
        #endif
    }


    FORCE_INLINE_AICORE
    GM_ADDR operator () (int64_t offset, int32_t rankId) const  {  
        #ifdef HCCL_COMM
            if (offset < 0 || offset >= m_segmentSize) {
                return nullptr;
            }
            if (rankId < 0 || rankId >= m_rankSize) {
                return nullptr;
            }
            return m_ptrArray[rankId] + offset;
        #else

            return reinterpret_cast<GM_ADDR>(shmem_ptr((*this)() + offset, rankId));
        #endif
    }

    template<typename T>
    FORCE_INLINE_AICORE
    __gm__ T* GetTensor (int64_t offset, int32_t rankId) {
        #ifdef HCCL_COMM
            if (offset < 0 || offset >= m_segmentSize) {
                return nullptr;
            }
            if (rankId < 0 || rankId >= m_rankSize) {
                return nullptr;
            }
            return (__gm__ T*)(m_ptrArray[rankId]) + offset;
        #else
            return (__gm__ T*)(shmem_ptr(SyncBase(), rankId)) + offset;
        #endif
    }

        // FORCE_INLINE_AICORE
    // GM_ADDR operator () (GM_ADDR ptr, int32_t index) const  {   // shmem_ptr相同用法
    //     #ifdef HCCL_COMM
    //         size_t offset = ptr - m_ptrArray[m_rank];
    //         if (offset < 0 || offset >= m_segmentSize) {
    //             return nullptr;
    //         }
    //         if (index < 0 || index >= m_rankSize) {
    //             return nullptr;
    //         }
    //         return m_ptrArray[index] + offset;
    //     #else
    //         return shmem_ptr(ptr, index);
    //     #endif
    // }


    FORCE_INLINE_AICORE
    ~HcclShmem() {
    }

    FORCE_INLINE_AICORE
    void CrossRankSync() {
        uint64_t flag_offset = (SegmentSize() - MB_SIZE) / sizeof(int32_t);
        __gm__ int32_t* sync_counter = (__gm__ int32_t*)(*this)() + flag_offset;
        __gm__ int32_t* sync_base = (__gm__ int32_t*)(*this)() + flag_offset + SYNC_BASE_OFFSET;
        int count = gm_load(sync_base) + 1;
        int vec_id = AscendC::GetBlockIdx();
        int vec_size = AscendC::GetBlockNum() * AscendC::GetTaskRation();
        for(int i = vec_id; i < RankSize(); i += vec_size) {
            __gm__ int32_t* sync_remote = (__gm__ int32_t*)((*this)(0, i)) + flag_offset + Rank() * SYNC_FLAG_INTERVAL;
            gm_store(sync_remote, count);
            gm_dcci((__gm__ uint8_t*)sync_remote);
            auto sync_check = sync_counter + i * SYNC_FLAG_INTERVAL;
            gm_signal_wait_until_eq_for_barrier(sync_check, count);
        }

        AscendC::SyncAll<true>();
        gm_store(sync_base, count);
    }

    FORCE_INLINE_AICORE
    __gm__ int32_t* SyncBaseAddr() {
        uint64_t flag_offset = (SegmentSize() - MB_SIZE) / sizeof(int32_t);
        return (__gm__ int32_t*)(*this)() + flag_offset + SYNC_BASE_OFFSET;
    }
};


#endif
