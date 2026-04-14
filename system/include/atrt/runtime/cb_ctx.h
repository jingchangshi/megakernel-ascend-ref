#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mk {

struct OpRange {
    uint32_t baseIndex{0};
    uint32_t totalTiles{0};
};

// Stable callback ABI. This struct is intentionally POD-like so it can be copied
// across host/device boundaries after its pointer fields are rebound.
struct CbCtxBase {
    const uint32_t *rowPtr{nullptr};     // size: totalTileCount + 1
    const uint32_t *colIndices{nullptr}; // size: edges
    int32_t *scoreboard{nullptr};         // size: totalTileCount (mutable scratch)
    const uint32_t *indegree{nullptr};    // size: totalTileCount

    const OpRange *opRanges{nullptr};    // size: opCount
    const int32_t *tileToOp{nullptr};      // size: totalTileCount
    const int32_t *tileToLocal{nullptr};   // size: totalTileCount
    const int32_t *tileToOutput{nullptr};  // size: totalTileCount
    const int32_t *readyTiles{nullptr};  // size: readyTileCount
    const char *opTypesData{nullptr};   // contiguous [opCount * opTypeStride]
    uint32_t opTypeStride{0};

    uint32_t opCount{0};
    uint32_t totalTileCount{0};
    uint32_t readyTileCount{0};

    inline int opIdOfTile(int tileGlobal) const {
        return tileToOp ? tileToOp[tileGlobal] : -1;
    }

    inline int tileLocal(int opId, int tileGlobal) const {
        if (tileToLocal) {
            return tileToLocal[tileGlobal];
        }
        if (!opRanges || opId < 0 || static_cast<uint32_t>(opId) >= opCount) {
            return -1;
        }
        return tileGlobal - static_cast<int>(opRanges[opId].baseIndex);
    }

    inline uint32_t tileCountOfOp(uint32_t opId) const {
        return (opRanges && opId < opCount) ? opRanges[opId].totalTiles : 0;
    }

    inline const char *opTypeAt(uint32_t opId) const {
        if (!opTypesData || opTypeStride == 0 || opId >= opCount) {
            return "";
        }
        return opTypesData + static_cast<size_t>(opId) * opTypeStride;
    }

    inline bool opTypeIs(uint32_t opId, const char *expected) const {
        if (!expected) {
            return false;
        }
        return std::strcmp(opTypeAt(opId), expected) == 0;
    }

    size_t serializedSize() const;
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

inline size_t serializedCbCtxAlignUp(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

} // namespace mk
