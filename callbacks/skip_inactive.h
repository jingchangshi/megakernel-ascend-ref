#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "atrt/runtime/callback.h"

namespace mk::callbacks {

struct SkipInactiveCtx : CbCtxBase {
    const uint8_t *inactive_tiles{nullptr}; // [tiles_all]
    uint8_t *skip_entire_op{nullptr};       // [op_num], optional op-level cache

    size_t serialized_size() const {
        size_t cursor = CbCtxBase::serialized_size();
        cursor += static_cast<size_t>(tiles_all) * sizeof(uint8_t);
        cursor += static_cast<size_t>(op_num) * sizeof(uint8_t);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serialized_size();
        blob.resize(serialized_size(), 0);
        if (inactive_tiles && tiles_all > 0) {
            std::memcpy(blob.data() + cursor, inactive_tiles, static_cast<size_t>(tiles_all));
        }
        cursor += static_cast<size_t>(tiles_all);
        if (skip_entire_op && op_num > 0) {
            std::memcpy(blob.data() + cursor, skip_entire_op, static_cast<size_t>(op_num));
        }
        return blob;
    }

    bool deserialize(const void *raw_ctx) {
        if (!CbCtxBase::deserialize(raw_ctx)) {
            return false;
        }
        const auto *bytes = static_cast<const uint8_t *>(raw_ctx);
        size_t cursor = CbCtxBase::serialized_size();
        inactive_tiles = tiles_all > 0 ? bytes + cursor : nullptr;
        cursor += static_cast<size_t>(tiles_all);
        skip_entire_op =
            op_num > 0 ? const_cast<uint8_t *>(bytes + cursor) : nullptr;
        return true;
    }
};

inline bool deserialize_callback_ctx(SkipInactiveCtx &dst, const void *raw_ctx) {
    return dst.deserialize(raw_ctx);
}

inline std::vector<uint8_t> serialize_skip_inactive_ctx(
    const mk::CbCtxStorage &storage, const uint8_t *inactive_tiles, uint8_t *skip_entire_op) {
    SkipInactiveCtx ctx{};
    bind_cb_ctx_host(ctx, storage);
    ctx.inactive_tiles = inactive_tiles;
    ctx.skip_entire_op = skip_entire_op;
    return ctx.serialize();
}

static_assert(std::is_trivially_copyable_v<SkipInactiveCtx>,
    "SkipInactiveCtx must be trivially copyable");

} // namespace mk::callbacks
