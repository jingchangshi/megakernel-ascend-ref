#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "atrt/runtime/callback.h"

namespace mk::callbacks {

struct SwizzleBarrierCtx : CbCtxBase {
    uint8_t *ready_bitmap{nullptr};          // [tiles_all]
    uint32_t *ready_count_by_op{nullptr};    // [op_num]
    uint8_t *emitted_by_op{nullptr};         // [op_num]
    const uint32_t *swizzle_order{nullptr};  // [tiles_all], local ids by op range

    size_t serialized_size() const {
        size_t cursor = CbCtxBase::serialized_size();
        cursor += static_cast<size_t>(tiles_all) * sizeof(uint8_t);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        cursor += static_cast<size_t>(op_num) * sizeof(uint32_t);
        cursor += static_cast<size_t>(op_num) * sizeof(uint8_t);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        cursor += static_cast<size_t>(tiles_all) * sizeof(uint32_t);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serialized_size();
        blob.resize(serialized_size(), 0);
        if (ready_bitmap && tiles_all > 0) {
            std::memcpy(blob.data() + cursor, ready_bitmap, static_cast<size_t>(tiles_all));
        }
        cursor += static_cast<size_t>(tiles_all);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        if (ready_count_by_op && op_num > 0) {
            std::memcpy(blob.data() + cursor, ready_count_by_op,
                static_cast<size_t>(op_num) * sizeof(uint32_t));
        }
        cursor += static_cast<size_t>(op_num) * sizeof(uint32_t);
        if (emitted_by_op && op_num > 0) {
            std::memcpy(blob.data() + cursor, emitted_by_op, static_cast<size_t>(op_num));
        }
        cursor += static_cast<size_t>(op_num);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        if (swizzle_order && tiles_all > 0) {
            std::memcpy(blob.data() + cursor, swizzle_order,
                static_cast<size_t>(tiles_all) * sizeof(uint32_t));
        }
        return blob;
    }

    bool deserialize(const void *raw_ctx) {
        if (!CbCtxBase::deserialize(raw_ctx)) {
            return false;
        }
        const auto *bytes = static_cast<const uint8_t *>(raw_ctx);
        size_t cursor = CbCtxBase::serialized_size();
        ready_bitmap =
            tiles_all > 0 ? const_cast<uint8_t *>(bytes + cursor) : nullptr;
        cursor += static_cast<size_t>(tiles_all);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        ready_count_by_op = op_num > 0
            ? const_cast<uint32_t *>(reinterpret_cast<const uint32_t *>(bytes + cursor))
            : nullptr;
        cursor += static_cast<size_t>(op_num) * sizeof(uint32_t);
        emitted_by_op =
            op_num > 0 ? const_cast<uint8_t *>(bytes + cursor) : nullptr;
        cursor += static_cast<size_t>(op_num);
        cursor = serialized_cb_ctx_align_up(cursor, alignof(uint32_t));
        swizzle_order = tiles_all > 0
            ? reinterpret_cast<const uint32_t *>(bytes + cursor)
            : nullptr;
        return true;
    }
};

inline bool deserialize_callback_ctx(SwizzleBarrierCtx &dst, const void *raw_ctx) {
    return dst.deserialize(raw_ctx);
}

inline std::vector<uint8_t> serialize_swizzle_barrier_ctx(const mk::CbCtxStorage &storage,
    uint8_t *ready_bitmap, uint32_t *ready_count_by_op, uint8_t *emitted_by_op,
    const uint32_t *swizzle_order) {
    SwizzleBarrierCtx ctx{};
    bind_cb_ctx_host(ctx, storage);
    ctx.ready_bitmap = ready_bitmap;
    ctx.ready_count_by_op = ready_count_by_op;
    ctx.emitted_by_op = emitted_by_op;
    ctx.swizzle_order = swizzle_order;
    return ctx.serialize();
}

static_assert(std::is_trivially_copyable_v<SwizzleBarrierCtx>,
    "SwizzleBarrierCtx must be trivially copyable");

} // namespace mk::callbacks
