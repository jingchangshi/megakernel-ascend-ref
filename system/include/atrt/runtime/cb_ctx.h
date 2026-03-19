#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mk {

struct OpRange {
    uint32_t base_index{0};
    uint32_t total_tiles{0};
};

// Stable callback ABI. This struct is intentionally POD-like so it can be copied
// across host/device boundaries after its pointer fields are rebound.
struct CbCtxBase {
    const uint32_t *row_ptr{nullptr};     // size: tiles_all + 1
    const uint32_t *col_indices{nullptr}; // size: edges
    int32_t *scoreboard{nullptr};         // size: tiles_all (mutable scratch)
    const uint32_t *indegree{nullptr};    // size: tiles_all

    const OpRange *op_ranges{nullptr};    // size: op_num
    const int32_t *tile2op{nullptr};      // size: tiles_all
    const int32_t *tile2local{nullptr};   // size: tiles_all
    const int32_t *ready_tiles{nullptr};  // size: ready_tiles_size
    const char *op_types_data{nullptr};   // contiguous [op_num * op_type_stride]
    uint32_t op_type_stride{0};

    uint32_t op_num{0};
    uint32_t tiles_all{0};
    uint32_t ready_tiles_size{0};

    inline int opIdOfTile(int tile_g) const {
        return tile2op ? tile2op[tile_g] : -1;
    }

    inline int tileLocal(int op_id, int tile_g) const {
        if (tile2local) {
            return tile2local[tile_g];
        }
        if (!op_ranges || op_id < 0 || static_cast<uint32_t>(op_id) >= op_num) {
            return -1;
        }
        return tile_g - static_cast<int>(op_ranges[op_id].base_index);
    }

    inline uint32_t tileCountOfOp(uint32_t op_id) const {
        return (op_ranges && op_id < op_num) ? op_ranges[op_id].total_tiles : 0;
    }

    inline const char *opTypeAt(uint32_t op_id) const {
        if (!op_types_data || op_type_stride == 0 || op_id >= op_num) {
            return "";
        }
        return op_types_data + static_cast<size_t>(op_id) * op_type_stride;
    }

    inline bool opTypeIs(uint32_t op_id, const char *expected) const {
        if (!expected) {
            return false;
        }
        return std::strcmp(opTypeAt(op_id), expected) == 0;
    }

    size_t serialized_size() const;
    std::vector<uint8_t> serialize() const;
    bool deserialize(const void *blob);
};

struct SerializedCbCtx {
    std::vector<uint8_t> blob;

    const uint8_t *data() const { return blob.empty() ? nullptr : blob.data(); }
    uint8_t *data() { return blob.empty() ? nullptr : blob.data(); }
    size_t size() const { return blob.size(); }
};

static_assert(std::is_standard_layout_v<OpRange>, "OpRange must be standard layout");
static_assert(std::is_trivially_copyable_v<OpRange>, "OpRange must be trivially copyable");
static_assert(std::is_standard_layout_v<CbCtxBase>, "CbCtxBase must be standard layout");
static_assert(std::is_trivially_copyable_v<CbCtxBase>, "CbCtxBase must be trivially copyable");

inline size_t serialized_cb_ctx_align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

} // namespace mk
