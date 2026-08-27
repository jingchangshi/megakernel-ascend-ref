#include "launch_plan/session.h"

#include <acl/acl.h>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <stdexcept>
#include <iostream>
#include <fstream>

#include "skip_inactive_callback.h"  // SkipInactiveCtx (for numExperts!=0 path)
#include "tiling/tile_graph_debug.h"
#include "registry/op_builder.h"

namespace mk {

namespace {

// Zero is reserved for callers that do not provide graph identity.
std::atomic<uint64_t> gNextGraphId{1};

} // namespace

Session::Session(SessionDesc desc)
    : desc_(std::move(desc)),
      useSkipInactive_(desc_.numExperts != 0),
      graphId_(gNextGraphId.fetch_add(1, std::memory_order_relaxed)) {}

Session::~Session() = default;

void Session::buildOpGraph() {
    gb_ = std::make_unique<GraphBuilder>();
    descIdxToGraphId_.resize(desc_.tensors.size(), -1);

    std::unordered_set<int> outputDescIdxs;
    std::unordered_set<int> consumedDescIdxs;
    for (const auto& od : desc_.ops) {
        for (int idx : od.outputIndices) {
            outputDescIdxs.insert(idx);
        }
        for (int idx : od.inputIndices) {
            consumedDescIdxs.insert(idx);
        }
    }

    for (size_t i = 0; i < desc_.tensors.size(); ++i) {
        if (outputDescIdxs.count(static_cast<int>(i))) continue;
        const auto& td = desc_.tensors[i];
        DType dt = static_cast<DType>(td.dtype);
        TensorDesc desc = TensorDesc::make(td.shape, dt);
        if (i < desc_.tensorAddrs.size() && desc_.tensorAddrs[i] != 0) {
            desc.pool(MemoryPool::External).addr(reinterpret_cast<void*>(desc_.tensorAddrs[i]));
        }
        descIdxToGraphId_[i] = gb_->addTensor(
            i < desc_.tensorNames.size() ? desc_.tensorNames[i] : "", desc);
    }

    std::vector<int> graphOpIds;
    std::vector<std::vector<int>> graphInputTensorIds;
    std::vector<std::vector<int>> graphOutputTensorIds;
    graphOpIds.reserve(desc_.ops.size());
    graphInputTensorIds.reserve(desc_.ops.size());
    graphOutputTensorIds.reserve(desc_.ops.size());
    for (size_t opIdx = 0; opIdx < desc_.ops.size(); ++opIdx) {
        const auto& od = desc_.ops[opIdx];

        std::vector<int> inputGraphIds;
        inputGraphIds.reserve(od.inputIndices.size());
        for (int descIdx : od.inputIndices) {
            inputGraphIds.push_back(descIdxToGraphId_.at(descIdx));
        }
        mk_info("od.op_type=%s,  op_name=%s", od.op_type.c_str(), od.op_name.c_str());
        OpResult result = gb_->addOpWithShapeInfer(od.op_type, od.op_name, inputGraphIds, od.attrs, od.inputShapes);
        graphOpIds.push_back(result.opId);
        graphInputTensorIds.push_back(inputGraphIds);
        graphOutputTensorIds.push_back(result.outputs);

        for (size_t j = 0; j < od.outputIndices.size() && j < result.outputs.size(); ++j) {
            const int descIdx = od.outputIndices[j];
            const int graphTensorId = result.outputs[j];
            descIdxToGraphId_[descIdx] = graphTensorId;
            // Python capture tensors are eager allocations, but only graph
            // boundary outputs must keep those addresses. Binding every
            // intermediate output as External overrides the operator's
            // Recyclable pool and disables memory planning for Python graphs.
            // Tensor-dump builds intentionally retain all eager addresses so
            // every captured intermediate remains observable from Python.
            bool bindCapturedOutput = consumedDescIdxs.count(descIdx) == 0;
#ifdef ENABLE_TENSOR_DUMP
            bindCapturedOutput = true;
#endif
            const bool hasCapturedAddr =
                descIdx >= 0 &&
                static_cast<size_t>(descIdx) < desc_.tensorAddrs.size() &&
                desc_.tensorAddrs[descIdx] != 0;
            auto graphOutput = gb_->tensor(graphTensorId);
            if (bindCapturedOutput && hasCapturedAddr) {
                graphOutput.pool(MemoryPool::External).addr(
                    reinterpret_cast<void*>(desc_.tensorAddrs[descIdx]));
            } else if (!hasCapturedAddr && consumedDescIdxs.count(descIdx) != 0) {
                // Python releases eager storage for captured intermediates.
                // Some standalone operator schemas use External for their
                // output (for example all_gather), but that address is no
                // longer valid once the storage was released.  A consumed,
                // address-less output is graph-owned and must be allocated by
                // the recyclable pool.  Aliased/in-place outputs retain a
                // non-zero captured address and therefore keep their schema
                // pool semantics.
                graphOutput.pool(MemoryPool::Recyclable);
            }
        }
    }

    // Form static-fusion groups from graph connectivity and operator-owned
    // capability metadata. Session does not encode knowledge of particular
    // operator pairs: any connected component of opted-in operators with the
    // same AICore type is eligible.
    if (desc_.enableStaticFusion) {
        const size_t opCount = desc_.ops.size();
        std::vector<OpStaticFusionInfo> fusionInfo(opCount);
        for (size_t opIdx = 0; opIdx < opCount; ++opIdx) {
            fusionInfo[opIdx] = getOpStaticFusionInfo(desc_.ops[opIdx].op_type);
        }

        // Build disjoint local groups in topological order. Taking a connected
        // component here would transitively absorb long residual chains even
        // though each individual producer/consumer edge is valid.
        std::vector<uint8_t> fused(opCount, 0);
        std::unordered_map<int, size_t> producerByTensor;
        for (size_t consumerIdx = 0; consumerIdx < opCount; ++consumerIdx) {
            const auto &consumerInfo = fusionInfo[consumerIdx];
            if (consumerInfo.enabled && !fused[consumerIdx]) {
                size_t selectedProducer = opCount;
                for (int tensorIdx : graphInputTensorIds[consumerIdx]) {
                    auto producerIt = producerByTensor.find(tensorIdx);
                    if (producerIt == producerByTensor.end()) {
                        continue;
                    }
                    const size_t producerIdx = producerIt->second;
                    const auto &producerInfo = fusionInfo[producerIdx];
                    if (fused[producerIdx] || !producerInfo.enabled ||
                        producerInfo.tileOpType != consumerInfo.tileOpType) {
                        continue;
                    }
                    if (selectedProducer == opCount || producerIdx > selectedProducer) {
                        selectedProducer = producerIdx;
                    }
                }
                if (selectedProducer != opCount) {
                    gb_->fuseOps(
                        {graphOpIds[selectedProducer], graphOpIds[consumerIdx]},
                        FusionOptions{desc_.aicoreBlockDim});
                    fused[selectedProducer] = 1;
                    fused[consumerIdx] = 1;
                }
            }
            // Graph tensor IDs are SSA-like even when the runtime descriptor
            // indices backing them are reused for in-place updates.
            for (int tensorIdx : graphOutputTensorIds[consumerIdx]) {
                producerByTensor[tensorIdx] = consumerIdx;
            }
        }
    }
}

void Session::buildReverseIndex() {
    tensorIdToOpIndices_.clear();
    // tileOpIoByOp is identical across ctx types (same tile graph), so use
    // whichever plan is active.
    const auto &tileOpIoByOp = useSkipInactive_
        ? std::static_pointer_cast<LaunchPlan<callbacks::SkipInactiveCtx>>(skipPlan_)->tileOpIoByOp
        : plan_->tileOpIoByOp;
    for (size_t opId = 0; opId < tileOpIoByOp.size(); ++opId) {
        const auto& io = tileOpIoByOp[opId];
        for (int tid : io.inputTensorIds)
            tensorIdToOpIndices_[tid].push_back(opId);
        for (int tid : io.outputTensorIds)
            tensorIdToOpIndices_[tid].push_back(opId);
        for (int tid : io.workspaceTensorIds)
            tensorIdToOpIndices_[tid].push_back(opId);
    }
}

void Session::build() {
    buildOpGraph();
    OpGraph graph = gb_->buildOpGraph();

    allReduceSyncTensorIds_.clear();
    for (const auto &op : graph.ops) {
        if (op.type == "all_reduce") {
            static const std::string syncSuffix = ".sync_shmem";
            bool foundSyncWorkspace = false;
            for (int tensorId : op.workspaces) {
                const std::string &workspaceName = graph.tensor(tensorId).name;
                if (workspaceName.size() >= syncSuffix.size() &&
                    workspaceName.compare(
                        workspaceName.size() - syncSuffix.size(),
                        syncSuffix.size(), syncSuffix) == 0) {
                    allReduceSyncTensorIds_.push_back(tensorId);
                    foundSyncWorkspace = true;
                    break;
                }
            }
            if (!foundSyncWorkspace) {
                throw std::runtime_error(
                    "all_reduce is missing required sync_shmem workspace");
            }
        }
    }

    LaunchPlanner compiler;
    CompileOptions opts;
    opts.mega_kernel_home = desc_.megaKernelHome;

    std::ofstream dotFile("optimized_tile_graph.dot");

    if (useSkipInactive_) {
        // SkipInactiveCtx path: build LaunchPlan<SkipInactiveCtx>, set
        // numExperts/skipSteps, then prepare() auto-extracts groupListAddrs.
        auto skipPlan = std::make_shared<LaunchPlan<callbacks::SkipInactiveCtx>>(
            compiler.buildLaunchPlan<callbacks::SkipInactiveCtx>(graph, opts));
        skipPlan->ctx.numExperts = desc_.numExperts;
        skipPlan->ctx.skipSteps = desc_.skipSteps;
        skipPlan_ = skipPlan;

        buildReverseIndex();

        auto skipBuf = std::make_shared<BufferManager<callbacks::SkipInactiveCtx>>(*skipPlan);
        if (shmemBasePtr_ != nullptr) {
            skipBuf->setShmemMemory(shmemBasePtr_, shmemSize_);
        }
        skipBuf->allocate();
        skipBuf->bindOpHandles();
        skipPlan->DumpOpHandles();
        skipPlan->syncSerializedCbCtx();  // calls prepare() → populates groupListAddrs
        skipBufferMgr_ = skipBuf;

        dumpTileGraphDot(graph, skipPlan->tileGraph, dotFile);
    } else {
        // Default CbCtxBase path.
        plan_ = std::make_shared<LaunchPlan<>>(compiler.buildLaunchPlan(graph, opts));

        buildReverseIndex();

        bufferMgr_ = std::make_shared<BufferManager<>>(*plan_);
        if (shmemBasePtr_ != nullptr) {
            bufferMgr_->setShmemMemory(shmemBasePtr_, shmemSize_);
        }
        bufferMgr_->allocate();
        bufferMgr_->bindOpHandles();
        plan_->DumpOpHandles();
        plan_->syncSerializedCbCtx();

        dumpTileGraphDot(graph, plan_->tileGraph, dotFile);
    }
}

void Session::run(uint64_t streamAddr) {

    aclrtStream stream = reinterpret_cast<aclrtStream>(streamAddr);
    if (useSkipInactive_) {
        auto skipPlan = std::static_pointer_cast<LaunchPlan<callbacks::SkipInactiveCtx>>(skipPlan_);
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMegaWithGraphId(
            skipPlan->opHandles.data(),
            skipPlan->opHandles.size(),
            desc_.aicoreBlockDim,
            desc_.aicpuBlockDim,
            stream,
            desc_.callbackLibPath,
            skipPlan->serializedCbCtx.data(),
            skipPlan->serializedCbCtx.size(),
            0,
            false,
            graphId_));
        return;
    }
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMegaWithGraphId(
        plan_->opHandles.data(),
        plan_->opHandles.size(),
        desc_.aicoreBlockDim,
        desc_.aicpuBlockDim,
        stream,
        desc_.callbackLibPath,
        plan_->serializedCbCtx.data(),
        plan_->serializedCbCtx.size(),
        0,
        false,
        graphId_));
}

void Session::clearAllReduceSync(uint64_t streamAddr) {
    aclrtStream stream = reinterpret_cast<aclrtStream>(streamAddr);
    if (useSkipInactive_) {
        auto skipPlan = std::static_pointer_cast<LaunchPlan<callbacks::SkipInactiveCtx>>(skipPlan_);
        auto skipBufferMgr = std::static_pointer_cast<BufferManager<callbacks::SkipInactiveCtx>>(skipBufferMgr_);
        for (int tensorId : allReduceSyncTensorIds_) {
            const size_t bytes = skipPlan->memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId)).bytes;
            void *ptr = skipBufferMgr->devicePtr(tensorId);
            MK_ASSERT(ACL_ERROR_NONE == aclrtMemsetAsync(ptr, bytes, 0, bytes, stream));
        }
        return;
    }

    for (int tensorId : allReduceSyncTensorIds_) {
        const size_t bytes = plan_->memoryPlan.addrByTensor.at(static_cast<size_t>(tensorId)).bytes;
        void *ptr = bufferMgr_->devicePtr(tensorId);
        MK_ASSERT(ACL_ERROR_NONE == aclrtMemsetAsync(ptr, bytes, 0, bytes, stream));
    }
}

void* Session::getDevicePtr(const std::string& tensorName) {
    if (useSkipInactive_) {
        auto skipBuf = std::static_pointer_cast<BufferManager<callbacks::SkipInactiveCtx>>(skipBufferMgr_);
        return skipBuf->devicePtr(tensorName);
    }
    return bufferMgr_->devicePtr(tensorName);
}

void Session::setShmemMemory(void* shmemBase, size_t shmemSize) {
    shmemBasePtr_ = shmemBase;
    shmemSize_ = shmemSize;
}

} // namespace mk
