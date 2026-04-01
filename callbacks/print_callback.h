#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "atrt/runtime/callback.h"

namespace mk::callbacks {

struct PrintCtx: CbCtxBase {
    uint32_t totalTiles{0};

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor += sizeof(uint32_t);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        std::memcpy(blob.data() + cursor, &totalTiles, sizeof(uint32_t));
        return blob;
    }

    bool deserialize(const void *rawCtx) {
        if (!CbCtxBase::deserialize(rawCtx)) {
            return false;
        }
        const auto *bytes = static_cast<const uint8_t*>(rawCtx);
        size_t cursor = CbCtxBase::serializedSize();
        totalTiles = *reinterpret_cast<const uint32_t*>(bytes + cursor);
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<PrintCtx>,
    "PrintCtx must be trivially copyable");

} // namespace mk::callbacks
