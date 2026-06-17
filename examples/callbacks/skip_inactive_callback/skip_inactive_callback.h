#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "launch_plan/callback.h"

namespace mk::callbacks {

struct SkipInactiveCtx : CbCtxBase {
    const uint8_t *inactiveTiles{nullptr}; // [totalTileCount]
    uint8_t *groupList{nullptr};           // device pointer — persisted via groupListAddr
    uint8_t *skipEntireOp{nullptr};        // [opCount], optional op-level cache
    uint32_t numExperts{0};                // groupList length = expert count
    uint64_t groupListAddr{0};             // serialized device address of groupList

    static size_t alignUp(size_t v, size_t a) {
        return (v + a - 1) & ~(a - 1);
    }

    // MoE ops that tile by expert and use groupList to determine activity.
    // GMM up_gate/down and SwiGLU all share tileId == expertIndex mapping.
    bool isMoeExpertOp(uint32_t opId) const {
        return opTypeIs(opId, "tiled_grouped_matmul_up_gate") ||
               opTypeIs(opId, "tiled_grouped_matmul_down") ||
               opTypeIs(opId, "swiglu_forward");
    }

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor += static_cast<size_t>(totalTileCount) * sizeof(uint8_t);
        cursor += static_cast<size_t>(opCount) * sizeof(uint8_t);
        cursor = alignUp(cursor, alignof(uint32_t));
        cursor += sizeof(uint32_t);       // numExperts
        cursor = alignUp(cursor, alignof(uint64_t));
        cursor += sizeof(uint64_t);       // groupListAddr
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        for (uint32_t opId = 0; opId < opCount; ++opId) {
            if (isMoeExpertOp(opId)) {
                const_cast<Op &>(ops[opId]).opPrepareImplIndex = 0;
            } else if (opTypeIs(opId, "custom.op")) {
                const_cast<Op &>(ops[opId]).opPrepareImplIndex = 1;
            }
        }
        for (uint32_t tileId = 0; tileId < totalTileCount; ++tileId) {
            auto opId = tiles[tileId].opId;
            if (isMoeExpertOp(opId) || opTypeIs(opId, "custom.op")) {
                const_cast<Tile &>(tiles[tileId]).tileReadyImplIndex = 0;
            }
        }
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        if (inactiveTiles && totalTileCount > 0) {
            std::memcpy(blob.data() + cursor, inactiveTiles, static_cast<size_t>(totalTileCount));
        }
        cursor += static_cast<size_t>(totalTileCount);
        if (skipEntireOp && opCount > 0) {
            std::memcpy(blob.data() + cursor, skipEntireOp, static_cast<size_t>(opCount));
        }
        cursor += static_cast<size_t>(opCount);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(blob.data() + cursor, &numExperts, sizeof(uint32_t));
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
        inactiveTiles = totalTileCount > 0 ? bytes + cursor : nullptr;
        cursor += static_cast<size_t>(totalTileCount);
        skipEntireOp =
            opCount > 0 ? const_cast<uint8_t *>(bytes + cursor) : nullptr;
        cursor += static_cast<size_t>(opCount);
        cursor = alignUp(cursor, alignof(uint32_t));
        std::memcpy(&numExperts, bytes + cursor, sizeof(uint32_t));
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