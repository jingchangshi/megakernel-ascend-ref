#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <iostream>

#include "utils.h"
#include "memory_planner.h"
#include "launch_plan/cb_ctx.h"
#include "tiling/tile_graph.h"

namespace mk {

struct TileOpIoPlan {
    std::vector<int> inputTensorIds;
    std::vector<int> outputTensorIds;
    std::vector<int> workspaceTensorIds;
};

// SFINAE detector: whether Ctx implements a `prepare(CbCtxPrepareContext&)`
// hook. Derived callback ctx types can implement prepare() to extract data
// from the LaunchPlan's opHandles before serialization — e.g. pulling per-op
// groupList device addresses so the callback is graph-driven rather than
// requiring manual model code. CbCtxBase does NOT implement prepare(), so
// the default path (LaunchPlan<CbCtxBase>) skips this entirely.
//
// CbCtxPrepareContext and has_prepare are defined after OpHandle below.

struct OpHandle {
    static constexpr size_t kNameCapacity = 256;
    static constexpr size_t kIoCapacity = 32;

    char kernelName[kNameCapacity]{};
    char objectPath[kNameCapacity]{};
    void *io[kIoCapacity]{};
    void *tilingData{nullptr};
    size_t tilingDataSize{0};
    MK_KernelType kernel_type{MK_KernelType::CUBE};
    // Per-op unified pre-dispatch syncMeta (packed myCount/depCount/skip/nextSkip),
    // or SYNC_META_SENTINEL when this op's tiles do not share one. Filled by
    // launch_planner after building per-tile CounterSyncInfo; flows through
    // fill_op_ctx_table into OpCtx.syncMeta so host packLaunchMeta can skip the
    // per-tile dependInfo four-field read when unified.
    uint32_t unifiedSyncMeta{SYNC_META_SENTINEL};

    OpHandle() = default;

    OpHandle(const OpHandle &other)
        : tilingDataSize(other.tilingDataSize),
          kernel_type(other.kernel_type),
          unifiedSyncMeta(other.unifiedSyncMeta),
          tilingDataAlign_(other.tilingDataAlign_)
    {
        std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
        std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
        std::memcpy(io, other.io, sizeof(io));
        cloneTilingDataFrom(other);
    }

    OpHandle &operator=(const OpHandle &other)
    {
        if (this != &other) {
            resetTilingData();
            std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
            std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
            std::memcpy(io, other.io, sizeof(io));
            tilingData = nullptr;
            tilingDataSize = other.tilingDataSize;
            kernel_type = other.kernel_type;
            unifiedSyncMeta = other.unifiedSyncMeta;
            tilingDataAlign_ = other.tilingDataAlign_;
            cloneTilingDataFrom(other);
        }
        return *this;
    }

    OpHandle(OpHandle &&other) noexcept
        : tilingData(other.tilingData),
          tilingDataSize(other.tilingDataSize),
          kernel_type(other.kernel_type),
          unifiedSyncMeta(other.unifiedSyncMeta),
          tilingDataAlign_(other.tilingDataAlign_)
    {
        std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
        std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
        std::memcpy(io, other.io, sizeof(io));
        other.tilingData = nullptr;
        other.tilingDataSize = 0;
        other.tilingDataAlign_ = alignof(std::max_align_t);
        std::memset(other.io, 0, sizeof(other.io));
    }

    OpHandle &operator=(OpHandle &&other) noexcept
    {
        if (this != &other) {
            resetTilingData();
            std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
            std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
            std::memcpy(io, other.io, sizeof(io));
            tilingData = other.tilingData;
            tilingDataSize = other.tilingDataSize;
            kernel_type = other.kernel_type;
            unifiedSyncMeta = other.unifiedSyncMeta;
            tilingDataAlign_ = other.tilingDataAlign_;
            other.tilingData = nullptr;
            other.tilingDataSize = 0;
            other.tilingDataAlign_ = alignof(std::max_align_t);
            std::memset(other.io, 0, sizeof(other.io));
        }
        return *this;
    }

    ~OpHandle()
    {
        resetTilingData();
    }

    template <class TilingData>
    TilingData *tilingDataAs()
    {
        static_assert(std::is_trivially_copyable_v<TilingData>,
            "TilingData must be trivially copyable");
        return reinterpret_cast<TilingData *>(tilingData);
    }

    template <class TilingData>
    const TilingData *tilingDataAs() const
    {
        static_assert(std::is_trivially_copyable_v<TilingData>,
            "TilingData must be trivially copyable");
        return reinterpret_cast<const TilingData *>(tilingData);
    }

    template <class TilingData>
    void assignTilingData(const TilingData &value)
    {
        static_assert(std::is_trivially_copyable_v<TilingData>,
            "TilingData must be trivially copyable");
        resetTilingData();
        tilingDataAlign_ = alignof(TilingData);
        allocateTilingData(sizeof(TilingData));
        std::memcpy(tilingData, &value, sizeof(TilingData));
        tilingDataSize = sizeof(TilingData);
    }

    void assignTilingDataBytes(const void *data, size_t size, size_t align)
    {
        resetTilingData();
        tilingDataAlign_ = align;
        allocateTilingData(size);
        std::memcpy(tilingData, data, size);
        tilingDataSize = size;
    }

    void setKernelInfo(const std::string &kernel, const std::string &object, MK_KernelType typeIn)
    {
        assignName(kernelName, kernel, "kernelName");
        assignName(objectPath, object, "objectName");
        kernel_type = typeIn;
    }

    void clearIo() {
        std::memset(io, 0, sizeof(io));
    }

private:
    static void assignName(
        char (&dst)[kNameCapacity], const std::string &src, const char *fieldName)
    {
        if (src.size() >= kNameCapacity) {
            throw std::runtime_error(std::string(fieldName) + " exceeds OpHandle capacity");
        }
        std::memset(dst, 0, sizeof(dst));
        std::memcpy(dst, src.c_str(), src.size() + 1);
    }

    void allocateTilingData(size_t size)
    {
        tilingData = ::operator new(size, std::align_val_t(tilingDataAlign_));
    }

    void resetTilingData()
    {
        if (tilingData) {
            ::operator delete(tilingData, std::align_val_t(tilingDataAlign_));
        }
        tilingData = nullptr;
        tilingDataSize = 0;
        tilingDataAlign_ = alignof(std::max_align_t);
    }

    void cloneTilingDataFrom(const OpHandle &other)
    {
        if (other.tilingData) {
            allocateTilingData(other.tilingDataSize);
            std::memcpy(tilingData, other.tilingData, other.tilingDataSize);
        }
    }

    size_t tilingDataAlign_{alignof(std::max_align_t)};
};

// Context passed to Ctx::prepare() during syncSerializedCbCtx().  Gives the
// callback read access to opHandles (for extracting device addresses) and a
// writable scratch buffer for data that doesn't fit in the trivially-copyable
// ctx struct (e.g. per-op address arrays).
struct CbCtxPrepareContext {
    const std::vector<OpHandle> &opHandles;
    std::vector<uint8_t> &storage;  // opaque scratch buffer, callback-managed
};

template <typename T, typename = void>
struct has_prepare : std::false_type {};

template <typename T>
struct has_prepare<T, std::void_t<decltype(std::declval<T &>().prepare(
                          std::declval<CbCtxPrepareContext &>()))>>
    : std::true_type {};

template <class Ctx = CbCtxBase>
struct LaunchPlan {
    static_assert(std::is_base_of_v<CbCtxBase, Ctx>, "Ctx must derive from CbCtxBase");
    static_assert(std::is_trivially_copyable_v<Ctx>, "Ctx must be trivially copyable");

    TileGraph tileGraph;
    MemoryPlan memoryPlan;
    std::vector<OpHandle> opHandles;
    std::vector<TileOpIoPlan> tileOpIoByOp;
    std::unordered_map<std::string, int> tensorIdByName;
    std::unordered_map<int, std::vector<uint8_t>> tensorInitData;
    std::vector<void*> externalAddrs; // External device addresses indexed by tensor id
    // Runtime callback context blob consumed by callback plugins.
    SerializedCbCtx serializedCbCtx;
    Ctx ctx{};
    bool serializedCtxIsTyped{std::is_same_v<Ctx, CbCtxBase>};

    // Opaque scratch buffer for callback prepare hooks. When Ctx implements
    // prepare(CbCtxPrepareContext&), it can use this storage to hold data
    // that doesn't fit in the trivially-copyable ctx (e.g. per-op address
    // arrays). Unused for Ctx types without prepare().
    std::vector<uint8_t> cbCtxPrepareStorage_;

    int findTensorIdByName(std::string_view name) const
    {
        auto it = tensorIdByName.find(std::string(name));
        if (it == tensorIdByName.end()) {
            return -1;
        }
        return it->second;
    }

    void DumpTensors(void) const
    {
        for (auto &tensorIdByNameI:tensorIdByName) {
            std::cout<<tensorIdByNameI.first<<":"<<tensorIdByNameI.second<<std::endl;
        }
    }

    void DumpOpHandles(int rankId = 0) const {
        printf("[DumpOpHandles]=====BEGIN=====\n");
        for (size_t opId = 0; opId < this->opHandles.size(); ++opId) {
            std::cout << "rank:" << rankId;
            std::cout << " opId:" << opId;
            auto &handle = this->opHandles[opId];
            printf(" opName:%s\n", handle.kernelName);
            const auto &io = this->tileOpIoByOp[opId];
            size_t slot = 0;
            for (int tensorId : io.inputTensorIds) {
                std::cout <<"io["<<slot<<"]input:"<< handle.io[slot++] << std::endl;
            }
            for (int tensorId : io.outputTensorIds) {
                std::cout <<"io["<<slot<<"]output:"<< handle.io[slot++] << std::endl;
            }
        }
        printf("[DumpOpHandles]===== END =====\n");
    }


    void bindBaseCtxFromSerializedCbCtx()
    {
        ctx = Ctx{};
        if (serializedCbCtx.blob.empty()) {
            return;
        }
        CbCtxBase base{};
        if (!base.deserialize(serializedCbCtx.data())) {
            ctx = Ctx{};
            return;
        }
        static_cast<CbCtxBase &>(ctx) = base;
    }

    void bindCtxFromSerializedCbCtx()
    {
        if constexpr (std::is_same_v<Ctx, CbCtxBase>) {
            if (serializedCbCtx.blob.empty()) {
                ctx = Ctx{};
                return;
            }
            ctx.deserialize(serializedCbCtx.data());
            return;
        }
        if (!serializedCtxIsTyped) {
            bindBaseCtxFromSerializedCbCtx();
            return;
        }
        if (serializedCbCtx.blob.empty()) {
            ctx = Ctx{};
            return;
        }
        ctx.deserialize(serializedCbCtx.data());
    }

    void syncSerializedCbCtx()
    {
        // Give the callback ctx a chance to extract data from the plan's
        // opHandles before serialization. This is the hook that makes
        // callback setup graph-driven: e.g. SkipInactiveCtx pulls per-op
        // groupList addresses here, so no manual model code is needed.
        // CbCtxBase does not implement prepare(), so the default path skips.
        if constexpr (has_prepare<Ctx>::value) {
            CbCtxPrepareContext pctx{opHandles, cbCtxPrepareStorage_};
            ctx.prepare(pctx);
        }
        serializedCbCtx.blob = ctx.serialize();
        serializedCtxIsTyped = true;
        bindCtxFromSerializedCbCtx();
    }

    LaunchPlan() = default;

    template <class OtherCtx,
        std::enable_if_t<!std::is_same_v<Ctx, OtherCtx> &&
                (std::is_same_v<Ctx, CbCtxBase> || std::is_same_v<OtherCtx, CbCtxBase>),
            int> = 0>
    LaunchPlan(const LaunchPlan<OtherCtx> &other)
        : tileGraph(other.tileGraph),
          memoryPlan(other.memoryPlan),
          opHandles(other.opHandles),
          tileOpIoByOp(other.tileOpIoByOp),
          tensorIdByName(other.tensorIdByName),
          externalAddrs(other.externalAddrs),
          serializedCbCtx(other.serializedCbCtx),
          serializedCtxIsTyped(std::is_same_v<Ctx, CbCtxBase> ? true : other.serializedCtxIsTyped)
    {
        bindCtxFromSerializedCbCtx();
    }

    template <class OtherCtx,
        std::enable_if_t<!std::is_same_v<Ctx, OtherCtx> &&
                (std::is_same_v<Ctx, CbCtxBase> || std::is_same_v<OtherCtx, CbCtxBase>),
            int> = 0>
    LaunchPlan(LaunchPlan<OtherCtx> &&other) noexcept
        : tileGraph(std::move(other.tileGraph)),
          memoryPlan(std::move(other.memoryPlan)),
          opHandles(std::move(other.opHandles)),
          tileOpIoByOp(std::move(other.tileOpIoByOp)),
          tensorIdByName(std::move(other.tensorIdByName)),
          externalAddrs(std::move(other.externalAddrs)),
          serializedCbCtx(std::move(other.serializedCbCtx)),
          serializedCtxIsTyped(std::is_same_v<Ctx, CbCtxBase> ? true : other.serializedCtxIsTyped)
    {
        bindCtxFromSerializedCbCtx();
    }

    LaunchPlan(const LaunchPlan &other)
        : tileGraph(other.tileGraph),
          memoryPlan(other.memoryPlan),
          opHandles(other.opHandles),
          tileOpIoByOp(other.tileOpIoByOp),
          tensorIdByName(other.tensorIdByName),
          externalAddrs(other.externalAddrs),
          serializedCbCtx(other.serializedCbCtx),
          serializedCtxIsTyped(other.serializedCtxIsTyped)
    {
        bindCtxFromSerializedCbCtx();
    }

    LaunchPlan &operator=(const LaunchPlan &other)
    {
        if (this != &other) {
            tileGraph = other.tileGraph;
            memoryPlan = other.memoryPlan;
            opHandles = other.opHandles;
            tileOpIoByOp = other.tileOpIoByOp;
            tensorIdByName = other.tensorIdByName;
            externalAddrs = other.externalAddrs;
            serializedCbCtx = other.serializedCbCtx;
            serializedCtxIsTyped = other.serializedCtxIsTyped;
            bindCtxFromSerializedCbCtx();
        }
        return *this;
    }

    LaunchPlan(LaunchPlan &&other) noexcept
        : tileGraph(std::move(other.tileGraph)),
          memoryPlan(std::move(other.memoryPlan)),
          opHandles(std::move(other.opHandles)),
          tileOpIoByOp(std::move(other.tileOpIoByOp)),
          tensorIdByName(std::move(other.tensorIdByName)),
          externalAddrs(std::move(other.externalAddrs)),
          serializedCbCtx(std::move(other.serializedCbCtx)),
          serializedCtxIsTyped(other.serializedCtxIsTyped)
    {
        bindCtxFromSerializedCbCtx();
    }

    LaunchPlan &operator=(LaunchPlan &&other) noexcept
    {
        if (this != &other) {
            tileGraph = std::move(other.tileGraph);
            memoryPlan = std::move(other.memoryPlan);
            opHandles = std::move(other.opHandles);
            tileOpIoByOp = std::move(other.tileOpIoByOp);
            tensorIdByName = std::move(other.tensorIdByName);
            externalAddrs = std::move(other.externalAddrs);
            serializedCbCtx = std::move(other.serializedCbCtx);
            serializedCtxIsTyped = other.serializedCtxIsTyped;
            bindCtxFromSerializedCbCtx();
        }
        return *this;
    }
};

} // namespace mk
