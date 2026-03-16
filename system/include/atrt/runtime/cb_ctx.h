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
};

// Host-side storage for the default callback ABI buffers. This is not itself part
// of the device-copy ABI; callers should bind a CbCtxBase view from it.
struct CbCtxStorage {
    std::vector<uint32_t> row_ptr_buf;
    std::vector<uint32_t> col_idx_buf;
    std::vector<uint32_t> indegree_buf;
    std::vector<OpRange> op_ranges_buf;
    std::vector<int32_t> tile2op_buf;
    std::vector<int32_t> tile2local_buf;
    std::vector<int32_t> scoreboard_buf;
    std::vector<int32_t> ready_tiles_buf;
    std::vector<char> op_types_buf;
    uint32_t op_type_stride{0};
};

struct SerializedCbCtxHeader {
    uint32_t row_ptr_count{0};
    uint32_t col_indices_count{0};
    uint32_t scoreboard_count{0};
    uint32_t indegree_count{0};
    uint32_t op_ranges_count{0};
    uint32_t tile2op_count{0};
    uint32_t tile2local_count{0};
    uint32_t ready_tiles_count{0};
    uint32_t op_types_bytes{0};
    uint32_t op_type_stride{0};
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
static_assert(std::is_standard_layout_v<SerializedCbCtxHeader>,
    "SerializedCbCtxHeader must be standard layout");
static_assert(std::is_trivially_copyable_v<SerializedCbCtxHeader>,
    "SerializedCbCtxHeader must be trivially copyable");

inline CbCtxBase make_cb_ctx_host_view(const CbCtxStorage &storage) {
    CbCtxBase view;
    view.row_ptr = storage.row_ptr_buf.empty() ? nullptr : storage.row_ptr_buf.data();
    view.col_indices = storage.col_idx_buf.empty() ? nullptr : storage.col_idx_buf.data();
    view.scoreboard =
        storage.scoreboard_buf.empty() ? nullptr : const_cast<int32_t *>(storage.scoreboard_buf.data());
    view.indegree = storage.indegree_buf.empty() ? nullptr : storage.indegree_buf.data();
    view.op_ranges = storage.op_ranges_buf.empty() ? nullptr : storage.op_ranges_buf.data();
    view.tile2op = storage.tile2op_buf.empty() ? nullptr : storage.tile2op_buf.data();
    view.tile2local = storage.tile2local_buf.empty() ? nullptr : storage.tile2local_buf.data();
    view.ready_tiles = storage.ready_tiles_buf.empty() ? nullptr : storage.ready_tiles_buf.data();
    view.op_types_data = storage.op_types_buf.empty() ? nullptr : storage.op_types_buf.data();
    view.op_type_stride = storage.op_type_stride;
    view.op_num = static_cast<uint32_t>(storage.op_ranges_buf.size());
    view.tiles_all = static_cast<uint32_t>(storage.tile2op_buf.size());
    view.ready_tiles_size = static_cast<uint32_t>(storage.ready_tiles_buf.size());
    return view;
}

inline void bind_cb_ctx(CbCtxBase &dst, const CbCtxBase &src) {
    dst = src;
}

template <class Ctx>
inline void bind_cb_ctx(Ctx &dst, const CbCtxBase &src) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_cast<CbCtxBase &>(dst) = src;
}

inline void bind_cb_ctx_host(CbCtxBase &dst, const CbCtxStorage &storage) {
    bind_cb_ctx(dst, make_cb_ctx_host_view(storage));
}

template <class Ctx>
inline void bind_cb_ctx_host(Ctx &dst, const CbCtxStorage &storage) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    bind_cb_ctx(dst, make_cb_ctx_host_view(storage));
}

inline void bind_cb_ctx_device(CbCtxBase &dst, const CbCtxBase &device_view) {
    bind_cb_ctx(dst, device_view);
}

template <class Ctx>
inline void bind_cb_ctx_device(Ctx &dst, const CbCtxBase &device_view) {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    bind_cb_ctx(dst, device_view);
}

const SerializedCbCtxHeader *serialized_cb_ctx_header(const void *blob);
size_t serialized_cb_ctx_bytes(const void *blob);
bool bind_cb_ctx_from_serialized_blob(CbCtxBase &dst, const void *blob);
SerializedCbCtx serialize_cb_ctx(const CbCtxStorage &storage);

} // namespace mk
