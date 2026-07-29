#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "launch_plan/callback.h"

namespace mk::callbacks {

struct SkipInactiveCtx : CbCtxBase {
    uint8_t *groupList{nullptr};           // device pointer — persisted via groupListAddr
    uint32_t numExperts{0};                // groupList length = expert count
    uint32_t skipSteps{0};
    uint32_t preLayerOpNum{0};
    uint32_t layerOpNum{0};
    uint32_t postLayerOpNum{0};
    uint64_t groupListAddr{0};             // serialized device address of groupList

    static size_t alignUp(size_t v, size_t a) {
        return (v + a - 1) & ~(a - 1);
    }

    // MoE ops that tile by expert and use groupList to determine activity.
    // GMM up_gate/down and SwiGLU all share tileId == expertIndex mapping.
    bool isMoeExpertOp(uint32_t opId) const {
        return opTypeIs(opId, "tiled_grouped_matmul_up_gate");
    }

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // numExperts
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // skipSteps
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // preLayerOpNum
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // layerOpNum
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // postLayerOpNum
        cursor = alignUp(cursor, alignof(uint64_t));
        cursor += sizeof(uint64_t);       // groupListAddr
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        for (uint32_t tileId = 0; tileId < totalTileCount; ++tileId) {
            auto opId = tiles[tileId].opId;
            if (isMoeExpertOp(opId)) {
                const_cast<Tile &>(tiles[tileId]).tileReadyImplIndex = 0;
            }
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
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &preLayerOpNum, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &layerOpNum, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &postLayerOpNum, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        // Persist the device address of groupList so it survives serialization round-trip.
        uint64_t addr = groupList ? reinterpret_cast<uint64_t>(groupList) : 0;
        cursor = alignUp(cursor, alignof(uint64_t));
        std::memcpy(blob.data() + cursor, &addr, sizeof(uint64_t));
        return blob;
    }

    bool deserialize(const void *raw_ctx) {
        if (!CbCtxBase::deserialize(raw_ctx)) {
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
        std::memcpy(&preLayerOpNum, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&layerOpNum, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&postLayerOpNum, bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        // Restore the device pointer from the persisted address.
        cursor = alignUp(cursor, alignof(uint64_t));
        std::memcpy(&groupListAddr, bytes + cursor, sizeof(uint64_t));
        groupList = groupListAddr ? reinterpret_cast<uint8_t *>(groupListAddr) : nullptr;
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<SkipInactiveCtx>,
    "SkipInactiveCtx must be trivially copyable");

} // namespace mk::callbacks