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

// SkipInactiveCtx: callback context for launching compact active-expert tiles.
struct SkipInactiveCtx : CbCtxBase {
    const uint64_t *activeExpertAddrs{nullptr}; // compact [count, ids...] per GMM op
    const uint32_t *gmmByProducer{nullptr};     // init/cumsum op -> GMM op
    uint32_t *producerTileReadyCount{nullptr};   // completed tiles per producer
    uint32_t numExperts{0};                   // experts per layer (for tilesPerExpert)
    uint32_t skipSteps{0};                    // ops between up_gate and down
    // Legacy serialized field name. GLM-5.2 stores the number of AICore
    // expert lanes here; experts are striped dynamically across those lanes.
    uint32_t expertsPerTile{1};

    static size_t alignUp(size_t v, size_t a) {
        return (v + a - 1) & ~(a - 1);
    }

    // Prepare hook: build producer-to-GMM mappings and capture compact active
    // list addresses before serialization.
    void prepare(CbCtxPrepareContext &pctx);

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // numExperts
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // skipSteps
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // expertsPerTile
        if (opCount > 0) {
            cursor = alignUp(cursor, alignof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
        }
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        mk_debug("[skip_inactive.serialize] BEGIN opCount=%u totalTileCount=%u numExperts=%u skipSteps=%u",
               opCount, totalTileCount, numExperts, skipSteps);

        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &numExperts, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &skipSteps, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &expertsPerTile, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        if (opCount > 0 && activeExpertAddrs && gmmByProducer) {
            cursor = alignUp(cursor, alignof(uint64_t));
            std::memcpy(blob.data() + cursor, activeExpertAddrs,
                        static_cast<size_t>(opCount) * sizeof(uint64_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            std::memcpy(blob.data() + cursor, gmmByProducer,
                        static_cast<size_t>(opCount) * sizeof(uint32_t));
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            cursor = alignUp(cursor, alignof(uint32_t));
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
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&expertsPerTile, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        if (opCount > 0) {
            cursor = alignUp(cursor, alignof(uint64_t));
            activeExpertAddrs = reinterpret_cast<const uint64_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint64_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            gmmByProducer = reinterpret_cast<const uint32_t *>(bytes + cursor);
            cursor += static_cast<size_t>(opCount) * sizeof(uint32_t);
            cursor = alignUp(cursor, alignof(uint32_t));
            producerTileReadyCount = reinterpret_cast<uint32_t *>(
                const_cast<uint8_t *>(bytes + cursor));
            if (producerTileReadyCount != nullptr) {
                std::memset(producerTileReadyCount, 0, static_cast<size_t>(opCount) * sizeof(uint32_t));
            }
        } else {
            activeExpertAddrs = nullptr;
            gmmByProducer = nullptr;
            producerTileReadyCount = nullptr;
        }

        mk_debug("[skip_inactive.deserialize] OK opCount=%u totalTileCount=%u numExperts=%u skipSteps=%u",
               opCount, totalTileCount, numExperts, skipSteps);
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<SkipInactiveCtx>,
    "SkipInactiveCtx must be trivially copyable");

} // namespace mk::callbacks
} // namespace mk
