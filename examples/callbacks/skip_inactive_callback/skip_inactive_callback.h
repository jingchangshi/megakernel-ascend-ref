#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "launch_plan/callback.h"

namespace mk {

// Forward declaration — full definition in launch_plan/launch_plan.h.
// Used only for the prepare() hook declaration below.
struct CbCtxPrepareContext;

namespace callbacks {

// SkipInactiveCtx: callback context for skipping tiles of inactive MoE experts.
//
// groupListAddrs is a per-op array of device addresses (one uint64_t per op,
// size = opCount).  For each MoE expert op (tiled_grouped_matmul_up_gate) the
// entry holds the device address of that op's groupList input (io[2]), which
// is the cumsum output of moe_compute_expert_tokens.  Non-MoE ops have 0.
//
// The array is auto-populated by prepare() — called by LaunchPlan during
// syncSerializedCbCtx() — which extracts addresses from opHandles.  The model
// code does not need to set groupListAddrs manually.
struct SkipInactiveCtx : CbCtxBase {
    const uint64_t *groupListAddrs{nullptr};  // device addr per op, size = opCount
    const uint64_t *activeExpertAddrs{nullptr}; // compact [count, ids...] per GMM op
    const uint32_t *gmmByProducer{nullptr};     // init/cumsum/compact op -> GMM op
    const uint8_t *producerParticipates{nullptr}; // 1 for each joined producer
    int32_t *gmmReadyCount{nullptr};             // completed joined producers per GMM
    uint32_t *producerTileReadyCount{nullptr};   // completed tiles per joined producer
    uint32_t numExperts{0};                   // experts per layer (for tilesPerExpert)
    uint32_t skipSteps{0};                    // ops between up_gate and down

    static size_t alignUp(size_t v, size_t a) {
        return (v + a - 1) & ~(a - 1);
    }

    // MoE ops that tile by expert and use groupList to determine activity.
    // GMM up_gate/down and SwiGLU all share tileId == expertIndex mapping.
    bool isMoeExpertOp(uint32_t opId) const {
        if (opTypeIs(opId, "tiled_grouped_matmul_up_gate")) {
            return true;
        } else if (opTypeIs(opId, "tiled_grouped_matmul_gateup_w4a8")) {
            return true;
        }
        return false;
    }

    static constexpr uint8_t kDispatchProducerCount = 3;

    bool hasActiveExpertDispatch(uint32_t gmmOpId) const {
        if (!gmmByProducer || !producerParticipates) {
            return false;
        }
        uint32_t producerCount = 0;
        for (uint32_t producer = 0; producer < opCount; ++producer) {
            if (gmmByProducer[producer] == gmmOpId &&
                producerParticipates[producer] != 0) {
                ++producerCount;
            }
        }
        return producerCount == kDispatchProducerCount;
    }

    // Prepare hook: extract per-op groupList device addresses from the
    // LaunchPlan's opHandles before serialization.  Implementation in .cpp
    // where OpHandle / CbCtxPrepareContext are fully defined.
    void prepare(CbCtxPrepareContext &pctx);

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // numExperts
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // skipSteps
        // Per-op groupList address array (one uint64_t per op)
        if (opCount > 0) {
            cursor = alignUp(cursor, alignof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
            cursor += static_cast<size_t>(opCount) * sizeof(int32_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
        }
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        mk_debug("[skip_inactive.serialize] BEGIN opCount=%u totalTileCount=%u numExperts=%u skipSteps=%u groupListAddrs=%p",
               opCount, totalTileCount, numExperts, skipSteps, static_cast<const void *>(groupListAddrs));

        // Mark MoE expert tiles for dispatch to tileReadyOfMoE.
        uint32_t moeTileCount = 0;
        for (uint32_t tileId = 0; tileId < totalTileCount; ++tileId) {
            auto opId = tiles[tileId].opId;
            if (isMoeExpertOp(opId) && !hasActiveExpertDispatch(opId)) {
                const_cast<Tile &>(tiles[tileId]).tileReadyImplIndex = 0;
                ++moeTileCount;
            }
        }
        mk_debug("[skip_inactive.serialize] marked %u MoE expert tiles with tileReadyImplIndex=0", moeTileCount);

        // Dump per-op groupList addresses being persisted.
        if (opCount > 0 && groupListAddrs) {
            for (uint32_t i = 0; i < opCount; ++i) {
                if (groupListAddrs[i] != 0) {
                    mk_debug("[skip_inactive.serialize] groupListAddrs[opId=%u]=0x%016llx (isMoeExpertOp=%d)",
                           i, static_cast<unsigned long long>(groupListAddrs[i]),
                           isMoeExpertOp(i) ? 1 : 0);
                }
            }
        } else {
            mk_err("[skip_inactive.serialize] groupListAddrs null or opCount=0 — no per-op addrs to persist");
        }

        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &numExperts, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &skipSteps, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        // Persist per-op groupList device addresses into the blob.
        if (opCount > 0 && groupListAddrs) {
            cursor = alignUp(cursor, alignof(uint64_t));
            std::memcpy(blob.data() + cursor, groupListAddrs,
                        static_cast<size_t>(opCount) * sizeof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint64_t));
            std::memcpy(blob.data() + cursor, activeExpertAddrs,
                        static_cast<size_t>(opCount) * sizeof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            std::memcpy(blob.data() + cursor, gmmByProducer,
                        static_cast<size_t>(opCount) * sizeof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            std::memcpy(blob.data() + cursor, producerParticipates,
                        static_cast<size_t>(opCount) * sizeof(uint8_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
            // gmmReadyCount is runtime state and must start clear on every plan.
            cursor = alignUp(cursor, alignof(int32_t));
            std::memset(blob.data() + cursor, 0,
                        static_cast<size_t>(opCount) * sizeof(int32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            // A joined producer contributes to gmmReadyCount only after all
            // of its tiles have completed.
            std::memset(blob.data() + cursor, 0,
                        static_cast<size_t>(opCount) * sizeof(uint32_t));
        }
        mk_debug("[skip_inactive.serialize] END blobSize=%zu", blob.size());
        return blob;
    }

    bool deserialize(const void *raw_ctx) {
        if (!CbCtxBase::deserialize(raw_ctx)) {
            mk_debug("[skip_inactive.deserialize] CbCtxBase::deserialize FAILED");
            return false;
        }
        const auto *bytes = static_cast<const uint8_t *>(raw_ctx);
        size_t cursor = CbCtxBase::serializedSize();
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&numExperts, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&skipSteps, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        // Restore groupListAddrs pointer into the deserialized blob.
        if (opCount > 0) {
            cursor = alignUp(cursor, alignof(uint64_t));
            groupListAddrs = reinterpret_cast<const uint64_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint64_t));
            activeExpertAddrs = reinterpret_cast<const uint64_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            gmmByProducer = reinterpret_cast<const uint32_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            producerParticipates = reinterpret_cast<const uint8_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
            gmmReadyCount = const_cast<int32_t *>(
                reinterpret_cast<const int32_t *>(bytes + cursor));
            cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            producerTileReadyCount = reinterpret_cast<uint32_t *>(
                const_cast<uint8_t *>(bytes + cursor));
        } else {
            groupListAddrs = nullptr;
            activeExpertAddrs = nullptr;
            gmmByProducer = nullptr;
            producerParticipates = nullptr;
            gmmReadyCount = nullptr;
            producerTileReadyCount = nullptr;
        }

        mk_debug("[skip_inactive.deserialize] OK opCount=%u totalTileCount=%u numExperts=%u skipSteps=%u groupListAddrs=%p",
               opCount, totalTileCount, numExperts, skipSteps, static_cast<const void *>(groupListAddrs));
        if (opCount > 0 && groupListAddrs) {
            for (uint32_t i = 0; i < opCount; ++i) {
                if (groupListAddrs[i] != 0) {
                    mk_debug("[skip_inactive.deserialize] groupListAddrs[opId=%u]=0x%016llx (isMoeExpertOp=%d opType=%s)",
                           i, static_cast<unsigned long long>(groupListAddrs[i]),
                           isMoeExpertOp(i) ? 1 : 0, opTypeAt(i));
                }
            }
        } else {
            mk_err("[skip_inactive.deserialize] groupListAddrs null or opCount=0");
        }
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<SkipInactiveCtx>,
    "SkipInactiveCtx must be trivially copyable");

} // namespace mk::callbacks
} // namespace mk
