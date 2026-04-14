#include "atrt/runtime/cb_ctx.h"

#include <cstring>

namespace mk {

namespace {

size_t alignUp(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

template <class T>
void reserveScalar(size_t &cursor) {
    cursor = alignUp(cursor, alignof(T));
    cursor += sizeof(T);
}

template <class T>
void reserveSegment(size_t &cursor, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    cursor += count * sizeof(T);
}

template <class T>
void writeScalar(uint8_t *dst, size_t &cursor, const T &value) {
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(dst + cursor, &value, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
void writeSegment(uint8_t *dst, size_t &cursor, const T *src, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(dst + cursor, src, count * sizeof(T));
    cursor += count * sizeof(T);
}

template <class T>
void readScalar(const uint8_t *src, size_t &cursor, T &value) {
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(&value, src + cursor, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
const T *readSegment(const uint8_t *src, size_t &cursor, size_t count) {
    if (count == 0) {
        return nullptr;
    }
    cursor = alignUp(cursor, alignof(T));
    const T *out = reinterpret_cast<const T *>(src + cursor);
    cursor += count * sizeof(T);
    return out;
}

size_t rowPtrCount(const CbCtxBase &ctx) {
    return ctx.rowPtr ? static_cast<size_t>(ctx.totalTileCount) + 1 : 0;
}

size_t edgeCount(const CbCtxBase &ctx) {
    if (!ctx.rowPtr) {
        return 0;
    }
    return static_cast<size_t>(ctx.rowPtr[ctx.totalTileCount]);
}

size_t opTypesBytes(const CbCtxBase &ctx) {
    if (!ctx.opTypesData || ctx.opTypeStride == 0 || ctx.opCount == 0) {
        return 0;
    }
    return static_cast<size_t>(ctx.opCount) * ctx.opTypeStride;
}

} // namespace

size_t CbCtxBase::serializedSize() const {
    size_t cursor = 0;
    reserveScalar<uint32_t>(cursor); // opTypeStride
    reserveScalar<uint32_t>(cursor); // opCount
    reserveScalar<uint32_t>(cursor); // totalTileCount
    reserveScalar<uint32_t>(cursor); // readyTileCount
    reserveSegment<uint32_t>(cursor, rowPtrCount(*this));
    reserveSegment<uint32_t>(cursor, edgeCount(*this));
    reserveSegment<int32_t>(cursor, totalTileCount);
    reserveSegment<uint32_t>(cursor, totalTileCount);
    reserveSegment<OpRange>(cursor, opCount);
    reserveSegment<int32_t>(cursor, totalTileCount);
    reserveSegment<int32_t>(cursor, totalTileCount);
    reserveSegment<int32_t>(cursor, totalTileCount);
    reserveSegment<int32_t>(cursor, readyTileCount);
    reserveSegment<char>(cursor, opTypesBytes(*this));
    return cursor;
}

std::vector<uint8_t> CbCtxBase::serialize() const {
    std::vector<uint8_t> blob(serializedSize(), 0);
    size_t cursor = 0;
    writeScalar<uint32_t>(blob.data(), cursor, opTypeStride);
    writeScalar<uint32_t>(blob.data(), cursor, opCount);
    writeScalar<uint32_t>(blob.data(), cursor, totalTileCount);
    writeScalar<uint32_t>(blob.data(), cursor, readyTileCount);
    writeSegment<uint32_t>(blob.data(), cursor, rowPtr, rowPtrCount(*this));
    writeSegment<uint32_t>(blob.data(), cursor, colIndices, edgeCount(*this));
    writeSegment<int32_t>(blob.data(), cursor, scoreboard, totalTileCount);
    writeSegment<uint32_t>(blob.data(), cursor, indegree, totalTileCount);
    writeSegment<OpRange>(blob.data(), cursor, opRanges, opCount);
    writeSegment<int32_t>(blob.data(), cursor, tileToOp, totalTileCount);
    writeSegment<int32_t>(blob.data(), cursor, tileToLocal, totalTileCount);
    writeSegment<int32_t>(blob.data(), cursor, tileToOutput, totalTileCount);
    writeSegment<int32_t>(blob.data(), cursor, readyTiles, readyTileCount);
    writeSegment<char>(blob.data(), cursor, opTypesData, opTypesBytes(*this));
    return blob;
}

bool CbCtxBase::deserialize(const void *blob) {
    if (!blob) {
        return false;
    }

    const auto *src = static_cast<const uint8_t *>(blob);
    size_t cursor = 0;
    readScalar<uint32_t>(src, cursor, opTypeStride);
    readScalar<uint32_t>(src, cursor, opCount);
    readScalar<uint32_t>(src, cursor, totalTileCount);
    readScalar<uint32_t>(src, cursor, readyTileCount);

    const size_t row_ptr_items = static_cast<size_t>(totalTileCount) + 1;
    rowPtr = readSegment<uint32_t>(src, cursor, row_ptr_items);
    const size_t edges = rowPtr ? static_cast<size_t>(rowPtr[totalTileCount]) : 0;
    colIndices = readSegment<uint32_t>(src, cursor, edges);
    scoreboard =
        const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount)));
    indegree = readSegment<uint32_t>(src, cursor, static_cast<size_t>(totalTileCount));
    opRanges = readSegment<OpRange>(src, cursor, static_cast<size_t>(opCount));
    tileToOp = readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount));
    tileToLocal = readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount));
    tileToOutput = readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount));
    readyTiles = readSegment<int32_t>(src, cursor, static_cast<size_t>(readyTileCount));
    opTypesData = readSegment<char>(
        src, cursor, static_cast<size_t>(opCount) * opTypeStride);
    return true;
}

} // namespace mk
