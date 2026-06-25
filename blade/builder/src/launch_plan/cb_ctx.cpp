#include "launch_plan/cb_ctx.h"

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
void writeZeroSegment(uint8_t *dst, size_t &cursor, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    std::memset(dst + cursor, 0, count * sizeof(T));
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
    reserveScalar<uint32_t>(cursor); // edgeCount
    reserveScalar<uint32_t>(cursor); // totalTileCount
    reserveScalar<uint32_t>(cursor); // readyTileCount
    reserveSegment<Op>(cursor, opCount); // ops
    reserveSegment<Tile>(cursor, totalTileCount); // tileInofs
    reserveSegment<uint32_t>(cursor, edgeCount); // edges
    reserveSegment<uint32_t>(cursor, readyTileCount); // readyTiles
    reserveSegment<int32_t>(cursor, totalTileCount); // scoreboard
    reserveSegment<int32_t>(cursor, totalTileCount); // scoreboardProgress
    reserveSegment<char>(cursor, opTypesBytes(*this)); // opTypesData
    return cursor;
}

std::vector<uint8_t> CbCtxBase::serialize() const {
    std::vector<uint8_t> blob(serializedSize(), 0);
    size_t cursor = 0;
    writeScalar<uint32_t>(blob.data(), cursor, opTypeStride);
    writeScalar<uint32_t>(blob.data(), cursor, opCount);
    writeScalar<uint32_t>(blob.data(), cursor, edgeCount);
    writeScalar<uint32_t>(blob.data(), cursor, totalTileCount);
    writeScalar<uint32_t>(blob.data(), cursor, readyTileCount);
    writeSegment<Op>(blob.data(), cursor, ops, opCount);
    writeSegment<Tile>(blob.data(), cursor, tiles, totalTileCount);
    writeSegment<uint32_t>(blob.data(), cursor, edges, edgeCount);
    writeSegment<uint32_t>(blob.data(), cursor, readyTiles, readyTileCount);
    writeSegment<int32_t>(blob.data(), cursor, scoreboard, totalTileCount);
    writeZeroSegment<int32_t>(blob.data(), cursor, totalTileCount);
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
    readScalar<uint32_t>(src, cursor, edgeCount);
    readScalar<uint32_t>(src, cursor, totalTileCount);
    readScalar<uint32_t>(src, cursor, readyTileCount);

    ops = readSegment<Op>(src, cursor, static_cast<size_t>(opCount));
    tiles = readSegment<Tile>(src, cursor, static_cast<size_t>(totalTileCount));
    edges = readSegment<uint32_t>(src, cursor, static_cast<size_t>(edgeCount));
    readyTiles = readSegment<uint32_t>(src, cursor, static_cast<size_t>(readyTileCount));
    scoreboard = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount)));
    scoreboardProgress = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount)));
    opTypesData = readSegment<char>(src, cursor, static_cast<size_t>(opCount) * opTypeStride);
    return true;
}

} // namespace mk
