#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <vector>

namespace mk::sched {

enum class LaunchMode : uint8_t {
    PureCube = 0,
    PureAiv = 1,
    Mix = 2,
};

struct LaunchLayout {
    LaunchMode mode{LaunchMode::Mix};
    uint32_t blockDim{0};
    uint32_t aicCnt{0};
    uint32_t aivCnt{0};
    uint32_t vdc{0};
    uint32_t hsStart{0};
    uint32_t hsEnd{0};
    uint32_t expectedParticipants{0};
    bool valid{false};
};

inline LaunchLayout computeLaunchLayout(uint32_t kernelType, uint32_t blockDim,
                                        uint32_t aicCnt, uint32_t aivCnt) {
    LaunchLayout layout{};
    layout.blockDim = blockDim;
    layout.aicCnt = aicCnt;
    layout.aivCnt = aivCnt;
    if (kernelType == 0U) {
        layout.mode = LaunchMode::PureCube;
        layout.vdc = 0;
        layout.hsStart = 0;
        layout.hsEnd = blockDim;
        layout.expectedParticipants = blockDim;
        layout.valid = (blockDim >= 1U && blockDim <= aicCnt);
    } else if (kernelType == 1U) {
        layout.mode = LaunchMode::PureAiv;
        layout.vdc = 1U;
        layout.hsStart = blockDim;
        layout.hsEnd = blockDim * 2U;
        layout.expectedParticipants = blockDim;
        layout.valid = (blockDim >= 1U && blockDim <= aivCnt);
    } else {
        layout.mode = LaunchMode::Mix;
        layout.vdc = (aicCnt > 0U) ? (aivCnt / aicCnt) : 0U;
        layout.hsStart = 0;
        layout.hsEnd = blockDim + blockDim * layout.vdc;
        layout.expectedParticipants = layout.hsEnd;
        layout.valid = (blockDim >= 1U && blockDim <= aicCnt && layout.vdc >= 1U);
    }
    return layout;
}

inline uint16_t threadIdForGlobalBlock(uint16_t blockId, uint32_t totalDim,
                                       uint32_t vdc, uint32_t totalThread,
                                       LaunchMode mode) {
    if (totalDim == 0 || totalThread == 0) {
        return 0;
    }
    const uint32_t coreNum = (totalDim + totalThread - 1U) / totalThread;
    if (mode == LaunchMode::PureAiv) {
        if (blockId < totalDim) {
            return 0;
        }
        return static_cast<uint16_t>((blockId - totalDim) / coreNum);
    }
    if (mode == LaunchMode::PureCube || vdc == 0 || blockId < totalDim) {
        return static_cast<uint16_t>(blockId / coreNum);
    }
    return static_cast<uint16_t>((blockId - totalDim) / (coreNum * vdc));
}

constexpr uint16_t kInvalidMixSlot = 0xFFFFU;
constexpr uint8_t kInvalidMixRole = 0xFFU;
constexpr uint32_t kTaskRingSize = 16U;
constexpr uint32_t kTaskRingUsable = 15U; // reserve 1 slot for QUIT_OPCODE

enum class MixCompletionStatus : uint8_t {
    Waiting = 0,
    Completed = 1,
    DuplicateRole = 2,
    InvalidSlot = 3,
    IdentityMismatch = 4,
};

struct MixSlot {
    uint16_t opId{0};
    uint16_t tileId{0};
    uint16_t tileCnt{0};
    uint16_t groupId{0};
    uint8_t expectedMask{0};
    uint8_t preMask{0};
    uint8_t doneMask{0};
    bool active{false};
};

// Per-AICPU-thread MIX completion tracker keyed by a dense allocated slot ID
// carried privately in hostRing[], eliminating (opId << 8) + tileId hashing,
// tileId >= 256 aliasing, opId >= 8192 OOB, and cross-replay counter leakage.
class MixTracker {
public:
    void reset(size_t initialCapacity = 64) {
        slots_.assign(std::max<size_t>(16, initialCapacity), MixSlot{});
        freeList_.clear();
        freeList_.reserve(slots_.size());
        for (size_t i = slots_.size(); i > 0; --i) {
            freeList_.push_back(static_cast<uint16_t>(i - 1));
        }
        activeCount_ = 0;
        errorCount_ = 0;
        completedCount_ = 0;
    }

    uint16_t allocate(uint16_t opId, uint16_t tileId, uint16_t tileCnt,
                      uint16_t groupId, uint32_t vdc) {
        if (slots_.empty()) {
            reset(64);
        }
        if (freeList_.empty()) {
            const size_t oldSize = slots_.size();
            const size_t newSize = oldSize * 2;
            if (newSize >= kInvalidMixSlot) {
                ++errorCount_;
                return kInvalidMixSlot;
            }
            slots_.resize(newSize);
            for (size_t i = newSize; i > oldSize; --i) {
                freeList_.push_back(static_cast<uint16_t>(i - 1));
            }
        }
        const uint16_t slotId = freeList_.back();
        freeList_.pop_back();

        MixSlot &s = slots_[slotId];
        s.opId = opId;
        s.tileId = tileId;
        s.tileCnt = tileCnt;
        s.groupId = groupId;
        const uint32_t numParticipants = 1U + std::min<uint32_t>(vdc, 6U);
        s.expectedMask = static_cast<uint8_t>((1U << numParticipants) - 1U);
        s.preMask = 0;
        s.doneMask = 0;
        s.active = true;
        ++activeCount_;
        return slotId;
    }

    // Track pre-notify arrivals for ENABLE_PRE_DISPATCH callback release without
    // freeing the slot or releasing the physical core-group reservation.
    MixCompletionStatus recordPreNotify(uint16_t slotId, uint8_t role,
                                        uint16_t opId, uint16_t tileId) {
        if (slotId >= slots_.size() || !slots_[slotId].active || role >= 8) {
            ++errorCount_;
            return MixCompletionStatus::InvalidSlot;
        }
        MixSlot &s = slots_[slotId];
        if (s.opId != opId || s.tileId != tileId) {
            ++errorCount_;
            return MixCompletionStatus::IdentityMismatch;
        }
        const uint8_t bit = static_cast<uint8_t>(1U << role);
        if ((s.preMask & bit) != 0) {
            ++errorCount_;
            return MixCompletionStatus::DuplicateRole;
        }
        s.preMask |= bit;
        return (s.preMask == s.expectedMask) ? MixCompletionStatus::Completed
                                             : MixCompletionStatus::Waiting;
    }

    MixCompletionStatus recordCompletion(uint16_t slotId, uint8_t role,
                                         uint16_t opId, uint16_t tileId,
                                         uint16_t *outGroupId = nullptr) {
        if (slotId >= slots_.size() || !slots_[slotId].active || role >= 8) {
            ++errorCount_;
            return MixCompletionStatus::InvalidSlot;
        }
        MixSlot &s = slots_[slotId];
        if (s.opId != opId || s.tileId != tileId) {
            ++errorCount_;
            return MixCompletionStatus::IdentityMismatch;
        }
        const uint8_t bit = static_cast<uint8_t>(1U << role);
        if ((s.doneMask & bit) != 0) {
            ++errorCount_;
            return MixCompletionStatus::DuplicateRole;
        }
        s.doneMask |= bit;
        if (outGroupId) {
            *outGroupId = s.groupId;
        }
        if (s.doneMask == s.expectedMask) {
            s.active = false;
            s.preMask = 0;
            s.doneMask = 0;
            freeList_.push_back(slotId);
            if (activeCount_ > 0) {
                --activeCount_;
            }
            ++completedCount_;
            return MixCompletionStatus::Completed;
        }
        return MixCompletionStatus::Waiting;
    }

    size_t activeCount() const { return activeCount_; }
    uint64_t errorCount() const { return errorCount_; }
    uint64_t completedCount() const { return completedCount_; }

private:
    std::vector<MixSlot> slots_;
    std::vector<uint16_t> freeList_;
    size_t activeCount_{0};
    uint64_t errorCount_{0};
    uint64_t completedCount_{0};
};

// Tracks per-core-group reservation and occupancy for one AICPU scheduler thread:
//   - MIX tasks require an entire core group (AIC + all paired AIVs) to be
//     completely idle (!mixReserved && aicInFlight == 0 && all aivInFlight == 0),
//     plus ring headroom on every participant.
//   - While a group is mixReserved or mixDraining, NO pure-CUBE or pure-VEC task
//     can enter any sub-core of that group.
//   - A mixReserved group is released ONLY when all 1 + vdc participants finish.
struct CoreGroupState {
    uint16_t aicInFlight{0};
    uint16_t aivInFlight[2]{0, 0};
    bool mixReserved{false};
    bool mixDraining{false};

    bool isCompletelyIdle(uint32_t vdc) const {
        if (mixReserved || aicInFlight != 0) {
            return false;
        }
        const uint32_t n = std::min<uint32_t>(vdc, 2U);
        for (uint32_t j = 0; j < n; ++j) {
            if (aivInFlight[j] != 0) {
                return false;
            }
        }
        return true;
    }

    uint32_t totalInFlight(uint32_t vdc) const {
        uint32_t sum = aicInFlight;
        const uint32_t n = std::min<uint32_t>(vdc, 2U);
        for (uint32_t j = 0; j < n; ++j) {
            sum += aivInFlight[j];
        }
        return sum;
    }
};

class CoreGroupScheduler {
public:
    void init(uint32_t startBid, uint32_t endBid, uint32_t blockDim, uint32_t vdc,
              LaunchMode mode = LaunchMode::Mix,
              uint32_t perCoreRingLimit = kTaskRingUsable) {
        startBid_ = startBid;
        endBid_ = endBid;
        blockDim_ = blockDim;
        vdc_ = vdc;
        mode_ = mode;
        perCoreRingLimit_ = std::max<uint32_t>(1U, std::min<uint32_t>(perCoreRingLimit, kTaskRingSize));
        const uint32_t numGroups = (endBid_ > startBid_) ? (endBid_ - startBid_) : 0U;
        groups_.assign(numGroups, CoreGroupState{});
    }

    uint32_t numGroups() const { return static_cast<uint32_t>(groups_.size()); }
    LaunchMode mode() const { return mode_; }
    const std::vector<CoreGroupState> &groups() const { return groups_; }

    // Try to select and reserve an idle core group for MIX.
    // Returns global AIC core ID on success, or -1 if no idle group with ring
    // capacity exists (if markDrainVictim is true, marks one busy non-MIX group
    // as draining to guarantee forward progress / anti-starvation).
    int32_t tryAcquireMixGroup(bool markDrainVictim = true, uint64_t excluded = 0) {
        if (mode_ != LaunchMode::Mix) {
            return -1;
        }
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            const uint32_t globalCid = startBid_ + g;
            if (excluded && (excluded & (uint64_t{1} << globalCid))) {
                continue;
            }
            auto &st = groups_[g];
            if (st.isCompletelyIdle(vdc_) && perCoreRingLimit_ >= 1U) {
                st.mixReserved = true;
                st.mixDraining = false;
                st.aicInFlight = 1;
                for (uint32_t j = 0; j < std::min<uint32_t>(vdc_, 2U); ++j) {
                    st.aivInFlight[j] = 1;
                }
                return static_cast<int32_t>(globalCid);
            }
        }
        if (markDrainVictim) {
            markLeastLoadedDrainVictim(excluded);
        }
        return -1;
    }

    bool tryAcquireSpecificMixGroup(uint32_t aicCid) {
        if (mode_ != LaunchMode::Mix || aicCid < startBid_ || aicCid >= endBid_) {
            return false;
        }
        auto &st = groups_[aicCid - startBid_];
        if (!st.isCompletelyIdle(vdc_)) {
            return false;
        }
        st.mixReserved = true;
        st.mixDraining = false;
        st.aicInFlight = 1;
        for (uint32_t j = 0; j < std::min<uint32_t>(vdc_, 2U); ++j) {
            st.aivInFlight[j] = 1;
        }
        return true;
    }

    // Try to select and reserve a pure-CUBE core (respecting mixReserved and
    // ring capacity). Prefers non-draining groups; if every non-reserved group
    // is currently draining, falls back to the least-loaded non-reserved group so
    // upstream pure work can never starve and deadlock a pre-dispatch dependency.
    int32_t tryAcquirePureCube(uint32_t aicQueueLimit) {
        if (mode_ == LaunchMode::PureAiv) {
            return -1;
        }
        int32_t bestIdx = -1;
        uint32_t bestLoad = std::numeric_limits<uint32_t>::max();
        const uint32_t cap = std::min<uint32_t>(aicQueueLimit, perCoreRingLimit_);
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            const auto &st = groups_[g];
            if (st.mixReserved || st.mixDraining || st.aicInFlight >= cap) {
                continue;
            }
            if (st.aicInFlight == 0) {
                bestIdx = static_cast<int32_t>(g);
                break;
            }
            if (st.aicInFlight < bestLoad) {
                bestLoad = st.aicInFlight;
                bestIdx = static_cast<int32_t>(g);
            }
        }
        if (bestIdx < 0) {
            for (uint32_t g = 0; g < groups_.size(); ++g) {
                const auto &st = groups_[g];
                if (st.mixReserved || !st.mixDraining || st.aicInFlight >= cap) {
                    continue;
                }
                if (st.aicInFlight < bestLoad) {
                    bestLoad = st.aicInFlight;
                    bestIdx = static_cast<int32_t>(g);
                }
            }
            if (bestIdx >= 0) {
                groups_[static_cast<size_t>(bestIdx)].mixDraining = false;
            }
        }
        if (bestIdx < 0) {
            return -1;
        }
        groups_[static_cast<size_t>(bestIdx)].aicInFlight++;
        return static_cast<int32_t>(startBid_ + static_cast<uint32_t>(bestIdx));
    }

    // Try to select and reserve a pure-VEC AIV core (respecting mixReserved and
    // ring capacity, with draining fallback when all non-reserved groups drain).
    int32_t tryAcquirePureVec(uint32_t aivQueueLimit) {
        if (mode_ == LaunchMode::PureCube) {
            return -1;
        }
        int32_t bestGroup = -1;
        uint32_t bestSub = 0;
        uint32_t bestLoad = std::numeric_limits<uint32_t>::max();
        const uint32_t cap = std::min<uint32_t>(aivQueueLimit, perCoreRingLimit_);
        const uint32_t nSub = (mode_ == LaunchMode::PureAiv) ? 1U : std::min<uint32_t>(vdc_, 2U);
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            const auto &st = groups_[g];
            if (st.mixReserved || st.mixDraining) {
                continue;
            }
            for (uint32_t j = 0; j < nSub; ++j) {
                const uint32_t load = st.aivInFlight[j];
                if (load >= cap) {
                    continue;
                }
                if (load == 0) {
                    bestGroup = static_cast<int32_t>(g);
                    bestSub = j;
                    bestLoad = 0;
                    break;
                }
                if (load < bestLoad) {
                    bestLoad = load;
                    bestGroup = static_cast<int32_t>(g);
                    bestSub = j;
                }
            }
            if (bestGroup >= 0 && bestLoad == 0) {
                break;
            }
        }
        if (bestGroup < 0) {
            for (uint32_t g = 0; g < groups_.size(); ++g) {
                const auto &st = groups_[g];
                if (st.mixReserved || !st.mixDraining) {
                    continue;
                }
                for (uint32_t j = 0; j < nSub; ++j) {
                    const uint32_t load = st.aivInFlight[j];
                    if (load < cap && load < bestLoad) {
                        bestLoad = load;
                        bestGroup = static_cast<int32_t>(g);
                        bestSub = j;
                    }
                }
            }
            if (bestGroup >= 0) {
                groups_[static_cast<size_t>(bestGroup)].mixDraining = false;
            }
        }
        if (bestGroup < 0) {
            return -1;
        }
        groups_[static_cast<size_t>(bestGroup)].aivInFlight[bestSub]++;
        const uint32_t aicCid = startBid_ + static_cast<uint32_t>(bestGroup);
        if (mode_ == LaunchMode::PureAiv) {
            return static_cast<int32_t>(blockDim_ + aicCid);
        }
        return static_cast<int32_t>(blockDim_ + aicCid * vdc_ + bestSub);
    }

    bool hasPureCubeCapacity(uint32_t aicQueueLimit) const {
        if (mode_ == LaunchMode::PureAiv) {
            return false;
        }
        const uint32_t cap = std::min<uint32_t>(aicQueueLimit, perCoreRingLimit_);
        for (const auto &st : groups_) {
            if (!st.mixReserved && st.aicInFlight < cap) {
                return true;
            }
        }
        return false;
    }

    bool hasPureVecCapacity(uint32_t aivQueueLimit) const {
        if (mode_ == LaunchMode::PureCube) {
            return false;
        }
        const uint32_t cap = std::min<uint32_t>(aivQueueLimit, perCoreRingLimit_);
        const uint32_t nSub = (mode_ == LaunchMode::PureAiv) ? 1U : std::min<uint32_t>(vdc_, 2U);
        for (const auto &st : groups_) {
            if (st.mixReserved) {
                continue;
            }
            for (uint32_t j = 0; j < nSub; ++j) {
                if (st.aivInFlight[j] < cap) {
                    return true;
                }
            }
        }
        return false;
    }

    // Reserve a specific pure-CUBE core (e.g. MEGA_KERNEL_TASK_MODE broadcast).
    bool reserveSpecificPureCube(uint32_t aicCid) {
        if (mode_ == LaunchMode::PureAiv || aicCid < startBid_ || aicCid >= endBid_) {
            return false;
        }
        auto &st = groups_[aicCid - startBid_];
        if (st.mixReserved || st.aicInFlight >= perCoreRingLimit_) {
            return false;
        }
        st.aicInFlight++;
        return true;
    }

    // Record completion on one sub-core (`cid`).
    // If `wasMix` is true, `mixFullyCompleted` MUST be true only when ALL 1+vdc
    // participants of that MIX task have completed (`MixTracker` == Completed);
    // `mixReserved` is cleared ONLY when `mixFullyCompleted` is true!
    void completeSubCore(uint32_t cid, bool wasMix, bool mixFullyCompleted) {
        if (mode_ == LaunchMode::PureAiv) {
            if (cid < blockDim_ + startBid_ || cid >= blockDim_ + endBid_) {
                return;
            }
            const uint32_t groupIdx = cid - blockDim_ - startBid_;
            auto &st = groups_[groupIdx];
            if (st.aivInFlight[0] > 0) {
                --st.aivInFlight[0];
            }
            return;
        }
        uint32_t groupIdx = 0;
        bool isAic = (cid >= startBid_ && cid < endBid_);
        uint32_t sub = 0;
        if (isAic) {
            groupIdx = cid - startBid_;
        } else {
            if (vdc_ == 0 || cid < blockDim_ + startBid_ * vdc_) {
                return;
            }
            const uint32_t rel = cid - blockDim_;
            const uint32_t aicCid = rel / vdc_;
            if (aicCid < startBid_ || aicCid >= endBid_) {
                return;
            }
            groupIdx = aicCid - startBid_;
            sub = rel % vdc_;
        }
        auto &st = groups_[groupIdx];
        if (isAic) {
            if (st.aicInFlight > 0) {
                --st.aicInFlight;
            }
        } else if (sub < 2U) {
            if (st.aivInFlight[sub] > 0) {
                --st.aivInFlight[sub];
            }
        }
        if (wasMix && mixFullyCompleted) {
            st.mixReserved = false;
            st.mixDraining = false;
        }
    }

    uint32_t launchableIdleAicCount() const {
        if (mode_ == LaunchMode::PureAiv) {
            return 0U;
        }
        uint32_t cnt = 0;
        for (const auto &st : groups_) {
            if (!st.mixReserved && !st.mixDraining && st.aicInFlight == 0) {
                ++cnt;
            }
        }
        return cnt;
    }

    uint32_t launchableIdleAivCount() const {
        if (mode_ == LaunchMode::PureCube) {
            return 0U;
        }
        uint32_t cnt = 0;
        const uint32_t nSub = (mode_ == LaunchMode::PureAiv) ? 1U : std::min<uint32_t>(vdc_, 2U);
        for (const auto &st : groups_) {
            if (st.mixReserved || st.mixDraining) {
                continue;
            }
            for (uint32_t j = 0; j < nSub; ++j) {
                if (st.aivInFlight[j] == 0) {
                    ++cnt;
                }
            }
        }
        return cnt;
    }

    uint32_t launchableIdleMixCount() const {
        if (mode_ != LaunchMode::Mix) {
            return 0U;
        }
        uint32_t cnt = 0;
        for (const auto &st : groups_) {
            if (st.isCompletelyIdle(vdc_)) {
                ++cnt;
            }
        }
        return cnt;
    }

    bool hasDrainingGroup() const {
        for (const auto &st : groups_) {
            if (st.mixDraining) {
                return true;
            }
        }
        return false;
    }

    void clearDraining() {
        for (auto &st : groups_) {
            st.mixDraining = false;
        }
    }

private:
    void markLeastLoadedDrainVictim(uint64_t excluded = 0) {
        for (const auto &st : groups_) {
            if (st.mixDraining) {
                return; // one drain victim already active to avoid starvation without stalling whole chip
            }
        }
        int32_t bestIdx = -1;
        uint32_t bestLoad = std::numeric_limits<uint32_t>::max();
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            const uint32_t globalCid = startBid_ + g;
            if (excluded && (excluded & (uint64_t{1} << globalCid))) {
                continue;
            }
            const auto &st = groups_[g];
            if (st.mixReserved) {
                continue;
            }
            const uint32_t load = st.totalInFlight(vdc_);
            if (load < bestLoad) {
                bestLoad = load;
                bestIdx = static_cast<int32_t>(g);
            }
        }
        if (bestIdx >= 0) {
            groups_[static_cast<size_t>(bestIdx)].mixDraining = true;
        }
    }

    uint32_t startBid_{0};
    uint32_t endBid_{0};
    uint32_t blockDim_{0};
    uint32_t vdc_{2};
    LaunchMode mode_{LaunchMode::Mix};
    uint32_t perCoreRingLimit_{kTaskRingUsable};
    std::vector<CoreGroupState> groups_;
};

// Pointer-stable task storage (replacing fixed wrap-around g_tasks[4096 * cpuDim]):
// std::deque never relocates existing elements on push_back/emplace_back, so queued
// TaskEle* pointers stored in rte_ring or overflow deques remain valid past 4096 tasks.
// Completed dequeued entries are returned via release() for lock-safe slot recycling.
template <typename T>
class PointerStableTaskPool {
public:
    template <typename... Args>
    T *allocate(Args &&...args) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!freeList_.empty()) {
            T *slot = freeList_.back();
            freeList_.pop_back();
            *slot = T(std::forward<Args>(args)...);
            return slot;
        }
        items_.emplace_back(std::forward<Args>(args)...);
        return &items_.back();
    }

    void release(T *slot) {
        if (slot == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        freeList_.push_back(slot);
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        freeList_.clear();
        items_.clear();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return items_.size();
    }

    size_t freeCount() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return freeList_.size();
    }

    size_t liveCount() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return items_.size() - freeList_.size();
    }

private:
    mutable std::mutex mtx_;
    std::deque<T> items_;
    std::vector<T *> freeList_;
};

// Coordinates timed STAGE_QUIT handshaking across all AICPU threads without
// returning early before pthread_barrier_wait or releasing/acking hung cores.
class QuitCoordinator {
public:
    void reset(uint32_t coreSlotCount) {
        quitError_.store(0, std::memory_order_release);
        coreQuitOk_.assign(coreSlotCount, 0);
    }

    void recordCoreQuitOk(uint32_t cid) {
        if (cid < coreQuitOk_.size()) {
            __atomic_store_n(&coreQuitOk_[cid], static_cast<uint8_t>(1), __ATOMIC_RELEASE);
        }
    }

    void recordError(int err) {
        if (err == 0) {
            return;
        }
        int expected = 0;
        quitError_.compare_exchange_strong(expected, err, std::memory_order_acq_rel);
    }

    bool shouldAckCore(uint32_t cid) const {
        return cid < coreQuitOk_.size() &&
               __atomic_load_n(&coreQuitOk_[cid], __ATOMIC_ACQUIRE) != 0;
    }

    int error() const { return quitError_.load(std::memory_order_acquire); }
    size_t size() const { return coreQuitOk_.size(); }

private:
    std::atomic<int> quitError_{0};
    std::vector<uint8_t> coreQuitOk_;
};

} // namespace mk::sched
