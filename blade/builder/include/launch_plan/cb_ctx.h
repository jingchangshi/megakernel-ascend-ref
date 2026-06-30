#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mk {

struct Op {
    uint32_t baseIndex{0};
    uint32_t totalTiles{0};
    int32_t opPrepareImplIndex{-1};    // -1 represents opPrepareFunc is nullptr
};

struct Tile {
    uint32_t opId{0};
    uint32_t tileId{0};    // local
    uint32_t offset{0};
    uint32_t count{0};
    int32_t tileReadyImplIndex{-1};    // -1 represents tileReadyFunc is nullptr
};

// 该结构体不可以随便修改，需要和utils.h中的保持一致
#define DEP_MAX_OP_NUM 5
struct __attribute__((aligned(64))) HostDependInfo {
    uint8_t opIsNotFineGrainedOp; // 当前算子是粗粒度依赖算子 true是细粒度
    uint8_t nextOpIsNotFineGrainedOp; // 依赖算子是否是粗粒度依赖算子(可能是多个算子, 只要有一个是粗粒度就提前下发setcond合理吗？,目前看依赖的算子都是相同类型，都是粗粒度或者都是细粒度)
    uint8_t scoreboardSynCount; // 当前算子依赖的op数量
    uint32_t scoreboardDepTileCount[DEP_MAX_OP_NUM]; // 每个依赖op的tile数量
    uint64_t scoreboardDepSynList[DEP_MAX_OP_NUM]; // 当前算子需要进行同步检查的scoreboard链表
    uint64_t scoreboardUpdate; // 保存 完整updateTotalScoreboard中当前op对应的位置，updateScoreboard + offset
};

// Stable callback ABI. This struct is intentionally POD-like so it can be copied
// across host/device boundaries after its pointer fields are rebound.
struct CbCtxBase {
    const Op *ops{nullptr};                           // size: opCount
    const Tile *tiles{nullptr};                       // size: totalTileCount
    const uint32_t *edges{nullptr};                   // size: edgeCount
    const uint32_t *readyTiles{nullptr};
    int32_t *scoreboard{nullptr};                     // const indegree size: totalTileCount
    int32_t *scoreboardProgress{nullptr};             // runtime stisfied count size: totalTileCount 
    const char *opTypesData{nullptr};                 // size: opCount * opTypeStride
    uint8_t *dependInfosScoreboard{nullptr};
    const HostDependInfo *dependInfos{nullptr};              // size: 先设置为opCount，后续考虑是否需要优化
    uint32_t opTypeStride{0};
    uint32_t opCount{0};
    uint32_t edgeCount{0};
    uint32_t totalTileCount{0};
    uint32_t readyTileCount{0};

    inline uint32_t tileGlobal(uint32_t opId, uint32_t tileId) {
        return ops[opId].baseIndex + tileId;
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
    void SetDependsInfoScoreboard();
};

struct SerializedCbCtx {
    std::vector<uint8_t> blob;

    const uint8_t *data() const { return blob.empty() ? nullptr : blob.data(); }
    uint8_t *data() { return blob.empty() ? nullptr : blob.data(); }
    size_t size() const { return blob.size(); }
};

static_assert(std::is_standard_layout_v<Op>, "OpRange must be standard layout");
static_assert(std::is_trivially_copyable_v<Op>, "OpRange must be trivially copyable");
static_assert(std::is_standard_layout_v<Tile>, "OpRange must be standard layout");
static_assert(std::is_trivially_copyable_v<Tile>, "OpRange must be trivially copyable");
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
