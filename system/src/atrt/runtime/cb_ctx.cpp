#include "atrt/runtime/cb_ctx.h"

#include <cstring>

namespace mk {

namespace {

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

template <class T>
void reserve_scalar(size_t &cursor) {
    cursor = align_up(cursor, alignof(T));
    cursor += sizeof(T);
}

template <class T>
void reserve_segment(size_t &cursor, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = align_up(cursor, alignof(T));
    cursor += count * sizeof(T);
}

template <class T>
void write_scalar(uint8_t *dst, size_t &cursor, const T &value) {
    cursor = align_up(cursor, alignof(T));
    std::memcpy(dst + cursor, &value, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
void write_segment(uint8_t *dst, size_t &cursor, const T *src, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = align_up(cursor, alignof(T));
    std::memcpy(dst + cursor, src, count * sizeof(T));
    cursor += count * sizeof(T);
}

template <class T>
void read_scalar(const uint8_t *src, size_t &cursor, T &value) {
    cursor = align_up(cursor, alignof(T));
    std::memcpy(&value, src + cursor, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
const T *read_segment(const uint8_t *src, size_t &cursor, size_t count) {
    if (count == 0) {
        return nullptr;
    }
    cursor = align_up(cursor, alignof(T));
    const T *out = reinterpret_cast<const T *>(src + cursor);
    cursor += count * sizeof(T);
    return out;
}

size_t row_ptr_count(const CbCtxBase &ctx) {
    return ctx.row_ptr ? static_cast<size_t>(ctx.tiles_all) + 1 : 0;
}

size_t edge_count(const CbCtxBase &ctx) {
    if (!ctx.row_ptr) {
        return 0;
    }
    return static_cast<size_t>(ctx.row_ptr[ctx.tiles_all]);
}

size_t op_types_bytes(const CbCtxBase &ctx) {
    if (!ctx.op_types_data || ctx.op_type_stride == 0 || ctx.op_num == 0) {
        return 0;
    }
    return static_cast<size_t>(ctx.op_num) * ctx.op_type_stride;
}

} // namespace

size_t CbCtxBase::serialized_size() const {
    size_t cursor = 0;
    reserve_scalar<uint32_t>(cursor); // op_type_stride
    reserve_scalar<uint32_t>(cursor); // op_num
    reserve_scalar<uint32_t>(cursor); // tiles_all
    reserve_scalar<uint32_t>(cursor); // ready_tiles_size
    reserve_segment<uint32_t>(cursor, row_ptr_count(*this));
    reserve_segment<uint32_t>(cursor, edge_count(*this));
    reserve_segment<int32_t>(cursor, tiles_all);
    reserve_segment<uint32_t>(cursor, tiles_all);
    reserve_segment<OpRange>(cursor, op_num);
    reserve_segment<int32_t>(cursor, tiles_all);
    reserve_segment<int32_t>(cursor, tiles_all);
    reserve_segment<int32_t>(cursor, ready_tiles_size);
    reserve_segment<char>(cursor, op_types_bytes(*this));
    return cursor;
}

std::vector<uint8_t> CbCtxBase::serialize() const {
    std::vector<uint8_t> blob(serialized_size(), 0);
    size_t cursor = 0;
    write_scalar<uint32_t>(blob.data(), cursor, op_type_stride);
    write_scalar<uint32_t>(blob.data(), cursor, op_num);
    write_scalar<uint32_t>(blob.data(), cursor, tiles_all);
    write_scalar<uint32_t>(blob.data(), cursor, ready_tiles_size);
    write_segment<uint32_t>(blob.data(), cursor, row_ptr, row_ptr_count(*this));
    write_segment<uint32_t>(blob.data(), cursor, col_indices, edge_count(*this));
    write_segment<int32_t>(blob.data(), cursor, scoreboard, tiles_all);
    write_segment<uint32_t>(blob.data(), cursor, indegree, tiles_all);
    write_segment<OpRange>(blob.data(), cursor, op_ranges, op_num);
    write_segment<int32_t>(blob.data(), cursor, tile2op, tiles_all);
    write_segment<int32_t>(blob.data(), cursor, tile2local, tiles_all);
    write_segment<int32_t>(blob.data(), cursor, ready_tiles, ready_tiles_size);
    write_segment<char>(blob.data(), cursor, op_types_data, op_types_bytes(*this));
    return blob;
}

bool CbCtxBase::deserialize(const void *blob) {
    if (!blob) {
        return false;
    }

    const auto *src = static_cast<const uint8_t *>(blob);
    size_t cursor = 0;
    read_scalar<uint32_t>(src, cursor, op_type_stride);
    read_scalar<uint32_t>(src, cursor, op_num);
    read_scalar<uint32_t>(src, cursor, tiles_all);
    read_scalar<uint32_t>(src, cursor, ready_tiles_size);

    const size_t row_ptr_items = static_cast<size_t>(tiles_all) + 1;
    row_ptr = read_segment<uint32_t>(src, cursor, row_ptr_items);
    const size_t edges = row_ptr ? static_cast<size_t>(row_ptr[tiles_all]) : 0;
    col_indices = read_segment<uint32_t>(src, cursor, edges);
    scoreboard =
        const_cast<int32_t *>(read_segment<int32_t>(src, cursor, static_cast<size_t>(tiles_all)));
    indegree = read_segment<uint32_t>(src, cursor, static_cast<size_t>(tiles_all));
    op_ranges = read_segment<OpRange>(src, cursor, static_cast<size_t>(op_num));
    tile2op = read_segment<int32_t>(src, cursor, static_cast<size_t>(tiles_all));
    tile2local = read_segment<int32_t>(src, cursor, static_cast<size_t>(tiles_all));
    ready_tiles = read_segment<int32_t>(src, cursor, static_cast<size_t>(ready_tiles_size));
    op_types_data = read_segment<char>(
        src, cursor, static_cast<size_t>(op_num) * op_type_stride);
    return true;
}

size_t serialized_cb_ctx_bytes(const void *blob) {
    CbCtxBase view{};
    if (!view.deserialize(blob)) {
        return 0;
    }
    return view.serialized_size();
}

bool bind_cb_ctx_from_serialized_blob(CbCtxBase &dst, const void *blob) {
    return dst.deserialize(blob);
}

SerializedCbCtx serialize_cb_ctx(const CbCtxStorage &storage) {
    SerializedCbCtx out;
    const CbCtxBase view = make_cb_ctx_host_view(storage);
    out.blob = view.serialize();
    return out;
}

} // namespace mk
