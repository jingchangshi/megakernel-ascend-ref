#include "atrt/runtime/cb_ctx.h"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace mk {

namespace {

constexpr size_t kBlobAlign = alignof(std::max_align_t);

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

uint32_t narrow_u32(size_t value, const char *what) {
    if (value > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error(what);
    }
    return static_cast<uint32_t>(value);
}

template <class T>
void reserve_vector_segment(size_t &cursor, const std::vector<T> &buffer) {
    if (buffer.empty()) {
        return;
    }
    cursor = align_up(cursor, alignof(T));
    cursor += buffer.size() * sizeof(T);
}

void reserve_bytes_segment(size_t &cursor, const std::vector<char> &buffer) {
    if (buffer.empty()) {
        return;
    }
    cursor += buffer.size();
}

bool validate_span(size_t total_bytes, size_t offset, size_t span_bytes) {
    if (span_bytes == 0) {
        return true;
    }
    if (offset > total_bytes || span_bytes > total_bytes - offset) {
        return false;
    }
    return true;
}

template <class T>
const T *read_segment(const uint8_t *base, size_t total_bytes, size_t &cursor, uint32_t count) {
    if (count == 0) {
        return nullptr;
    }
    cursor = align_up(cursor, alignof(T));
    const size_t span_bytes = static_cast<size_t>(count) * sizeof(T);
    if (!validate_span(total_bytes, cursor, span_bytes)) {
        return nullptr;
    }
    const T *ptr = reinterpret_cast<const T *>(base + cursor);
    cursor += span_bytes;
    return ptr;
}

template <class T>
void copy_vector_segment(uint8_t *dst, size_t &cursor, const std::vector<T> &buffer) {
    if (buffer.empty()) {
        return;
    }
    cursor = align_up(cursor, alignof(T));
    std::memcpy(dst + cursor, buffer.data(), buffer.size() * sizeof(T));
    cursor += buffer.size() * sizeof(T);
}

} // namespace

const SerializedCbCtxHeader *serialized_cb_ctx_header(const void *blob) {
    if (!blob) {
        return nullptr;
    }
    const auto *header = static_cast<const SerializedCbCtxHeader *>(blob);
    return header;
}

size_t serialized_cb_ctx_bytes(const void *blob) {
    const auto *header = serialized_cb_ctx_header(blob);
    if (!header) {
        return 0;
    }

    size_t bytes = align_up(sizeof(SerializedCbCtxHeader), kBlobAlign);
    bytes = align_up(bytes, alignof(CbCtxBase));
    bytes += sizeof(CbCtxBase);
    bytes = align_up(bytes, alignof(uint32_t)) +
        static_cast<size_t>(header->row_ptr_count) * sizeof(uint32_t);
    bytes = align_up(bytes, alignof(uint32_t)) +
        static_cast<size_t>(header->col_indices_count) * sizeof(uint32_t);
    bytes = align_up(bytes, alignof(int32_t)) +
        static_cast<size_t>(header->scoreboard_count) * sizeof(int32_t);
    bytes = align_up(bytes, alignof(uint32_t)) +
        static_cast<size_t>(header->indegree_count) * sizeof(uint32_t);
    bytes = align_up(bytes, alignof(OpRange)) +
        static_cast<size_t>(header->op_ranges_count) * sizeof(OpRange);
    bytes = align_up(bytes, alignof(int32_t)) +
        static_cast<size_t>(header->tile2op_count) * sizeof(int32_t);
    bytes = align_up(bytes, alignof(int32_t)) +
        static_cast<size_t>(header->tile2local_count) * sizeof(int32_t);
    bytes = align_up(bytes, alignof(int32_t)) +
        static_cast<size_t>(header->ready_tiles_count) * sizeof(int32_t);
    bytes += header->op_types_bytes;
    return bytes;
}

bool bind_cb_ctx_from_serialized_blob(CbCtxBase &dst, const void *blob) {
    const auto *header = serialized_cb_ctx_header(blob);
    if (!header) {
        return false;
    }

    const auto *base = static_cast<const uint8_t *>(blob);
    const size_t bytes = serialized_cb_ctx_bytes(blob);
    if (bytes == 0) {
        return false;
    }

    size_t cursor = align_up(sizeof(SerializedCbCtxHeader), kBlobAlign);
    cursor = align_up(cursor, alignof(CbCtxBase));
    if (!validate_span(bytes, cursor, sizeof(CbCtxBase))) {
        return false;
    }
    std::memcpy(&dst, base + cursor, sizeof(CbCtxBase));
    cursor += sizeof(CbCtxBase);

    dst.row_ptr = read_segment<uint32_t>(base, bytes, cursor, header->row_ptr_count);
    dst.col_indices = read_segment<uint32_t>(base, bytes, cursor, header->col_indices_count);
    dst.scoreboard = const_cast<int32_t *>(
        read_segment<int32_t>(base, bytes, cursor, header->scoreboard_count));
    dst.indegree = read_segment<uint32_t>(base, bytes, cursor, header->indegree_count);
    dst.op_ranges = read_segment<OpRange>(base, bytes, cursor, header->op_ranges_count);
    dst.tile2op = read_segment<int32_t>(base, bytes, cursor, header->tile2op_count);
    dst.tile2local = read_segment<int32_t>(base, bytes, cursor, header->tile2local_count);
    dst.ready_tiles = read_segment<int32_t>(base, bytes, cursor, header->ready_tiles_count);
    if (header->op_types_bytes > 0) {
        if (!validate_span(bytes, cursor, header->op_types_bytes)) {
            return false;
        }
        dst.op_types_data = reinterpret_cast<const char *>(base + cursor);
        cursor += header->op_types_bytes;
    } else {
        dst.op_types_data = nullptr;
    }
    if ((header->row_ptr_count > 0 && !dst.row_ptr) ||
        (header->col_indices_count > 0 && !dst.col_indices) ||
        (header->scoreboard_count > 0 && !dst.scoreboard) ||
        (header->indegree_count > 0 && !dst.indegree) ||
        (header->op_ranges_count > 0 && !dst.op_ranges) ||
        (header->tile2op_count > 0 && !dst.tile2op) ||
        (header->tile2local_count > 0 && !dst.tile2local) ||
        (header->ready_tiles_count > 0 && !dst.ready_tiles)) {
        return false;
    }
    dst.op_type_stride = header->op_type_stride;
    dst.op_num = header->op_ranges_count;
    dst.tiles_all = header->tile2op_count;
    dst.ready_tiles_size = header->ready_tiles_count;
    return true;
}

SerializedCbCtx serialize_cb_ctx(const CbCtxStorage &storage) {
    SerializedCbCtx out;
    SerializedCbCtxHeader header;
    header.row_ptr_count = narrow_u32(storage.row_ptr_buf.size(), "serialized cbctx count overflow");
    header.col_indices_count =
        narrow_u32(storage.col_idx_buf.size(), "serialized cbctx count overflow");
    header.scoreboard_count =
        narrow_u32(storage.scoreboard_buf.size(), "serialized cbctx count overflow");
    header.indegree_count =
        narrow_u32(storage.indegree_buf.size(), "serialized cbctx count overflow");
    header.op_ranges_count =
        narrow_u32(storage.op_ranges_buf.size(), "serialized cbctx count overflow");
    header.tile2op_count = narrow_u32(storage.tile2op_buf.size(), "serialized cbctx count overflow");
    header.tile2local_count =
        narrow_u32(storage.tile2local_buf.size(), "serialized cbctx count overflow");
    header.ready_tiles_count =
        narrow_u32(storage.ready_tiles_buf.size(), "serialized cbctx count overflow");
    header.op_types_bytes =
        narrow_u32(storage.op_types_buf.size(), "serialized cbctx byte-size overflow");
    header.op_type_stride = storage.op_type_stride;

    size_t cursor = align_up(sizeof(SerializedCbCtxHeader), kBlobAlign);
    cursor = align_up(cursor, alignof(CbCtxBase));
    cursor += sizeof(CbCtxBase);
    reserve_vector_segment(cursor, storage.row_ptr_buf);
    reserve_vector_segment(cursor, storage.col_idx_buf);
    reserve_vector_segment(cursor, storage.scoreboard_buf);
    reserve_vector_segment(cursor, storage.indegree_buf);
    reserve_vector_segment(cursor, storage.op_ranges_buf);
    reserve_vector_segment(cursor, storage.tile2op_buf);
    reserve_vector_segment(cursor, storage.tile2local_buf);
    reserve_vector_segment(cursor, storage.ready_tiles_buf);
    reserve_bytes_segment(cursor, storage.op_types_buf);

    out.blob.assign(cursor, 0);
    uint8_t *blob = out.blob.data();
    std::memcpy(blob, &header, sizeof(header));
    size_t write_cursor = align_up(sizeof(SerializedCbCtxHeader), kBlobAlign);
    write_cursor = align_up(write_cursor, alignof(CbCtxBase));
    const CbCtxBase base_view = make_cb_ctx_host_view(storage);
    std::memcpy(blob + write_cursor, &base_view, sizeof(base_view));

    auto *serialized_ctx = reinterpret_cast<CbCtxBase *>(blob + write_cursor);
    serialized_ctx->row_ptr = nullptr;
    serialized_ctx->col_indices = nullptr;
    serialized_ctx->scoreboard = nullptr;
    serialized_ctx->indegree = nullptr;
    serialized_ctx->op_ranges = nullptr;
    serialized_ctx->tile2op = nullptr;
    serialized_ctx->tile2local = nullptr;
    serialized_ctx->ready_tiles = nullptr;
    serialized_ctx->op_types_data = nullptr;
    serialized_ctx->op_type_stride = storage.op_type_stride;
    serialized_ctx->op_num = static_cast<uint32_t>(storage.op_ranges_buf.size());
    serialized_ctx->tiles_all = static_cast<uint32_t>(storage.tile2op_buf.size());
    serialized_ctx->ready_tiles_size = static_cast<uint32_t>(storage.ready_tiles_buf.size());
    write_cursor += sizeof(CbCtxBase);

    copy_vector_segment(blob, write_cursor, storage.row_ptr_buf);
    copy_vector_segment(blob, write_cursor, storage.col_idx_buf);
    copy_vector_segment(blob, write_cursor, storage.scoreboard_buf);
    copy_vector_segment(blob, write_cursor, storage.indegree_buf);
    copy_vector_segment(blob, write_cursor, storage.op_ranges_buf);
    copy_vector_segment(blob, write_cursor, storage.tile2op_buf);
    copy_vector_segment(blob, write_cursor, storage.tile2local_buf);
    copy_vector_segment(blob, write_cursor, storage.ready_tiles_buf);
    if (!storage.op_types_buf.empty()) {
        std::memcpy(blob + write_cursor, storage.op_types_buf.data(), storage.op_types_buf.size());
    }

    return out;
}

} // namespace mk
