#include "launch_plan/session.h"

#include <acl/acl.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <iostream>
#include <fstream>

#include "skip_inactive_callback.h"  // SkipInactiveCtx (for numExperts!=0 path)
#include "tiling/tile_graph_debug.h"

namespace mk {

Session::Session(SessionDesc desc)
    : desc_(std::move(desc)),
      useSkipInactive_(desc_.numExperts != 0) {}

Session::~Session() = default;

void Session::buildOpGraph() {
    gb_ = std::make_unique<GraphBuilder>();
    descIdxToGraphId_.resize(desc_.tensors.size(), -1);

    std::unordered_set<int> outputDescIdxs;
    for (const auto& od : desc_.ops)
        for (int idx : od.outputIndices)
            outputDescIdxs.insert(idx);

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
    graphOpIds.reserve(desc_.ops.size());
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

        for (size_t j = 0; j < od.outputIndices.size() && j < result.outputs.size(); ++j) {
            const int descIdx = od.outputIndices[j];
            const int graphTensorId = result.outputs[j];
            descIdxToGraphId_[descIdx] = graphTensorId;
            if (descIdx >= 0 && static_cast<size_t>(descIdx) < desc_.tensorAddrs.size() && desc_.tensorAddrs[descIdx] != 0) {
                auto graphOutput = gb_->tensor(graphTensorId);
                graphOutput.pool(MemoryPool::External).addr(reinterpret_cast<void*>(desc_.tensorAddrs[descIdx]));
            }
        }
    }

    // Experimental whole-graph optimization used by GLM decode: combine an
    // all-reduce with the directly data-dependent add-rms-norm and, when
    // present, its row-wise dynamic MX quantizer.  Besides fewer scheduled
    // ops, this keeps each row in the same vector-core worker pipeline.  The
    // environment gate keeps A/B runs deterministic while the optimization is
    // being qualified.
    const char *fusionEnv = std::getenv("MK_FUSE_ALLREDUCE_ADD_RMS");
    const bool enableAllReduceAddRmsFusion = fusionEnv != nullptr &&
        (std::string(fusionEnv) == "1" || std::string(fusionEnv) == "ON" ||
         std::string(fusionEnv) == "on" || std::string(fusionEnv) == "true");
    if (enableAllReduceAddRmsFusion) {
        std::unordered_set<size_t> fusedConsumers;
        for (size_t producerIdx = 0; producerIdx < desc_.ops.size(); ++producerIdx) {
            const auto &producer = desc_.ops[producerIdx];
            if (producer.op_type != "all_reduce" || producer.outputIndices.empty()) {
                continue;
            }
            const int reducedTensor = producer.outputIndices.front();
            for (size_t consumerIdx = producerIdx + 1;
                 consumerIdx < desc_.ops.size(); ++consumerIdx) {
                const auto &consumer = desc_.ops[consumerIdx];
                if (consumer.op_type != "add_rms_norm" ||
                    fusedConsumers.count(consumerIdx) != 0) {
                    continue;
                }
                if (std::find(consumer.inputIndices.begin(), consumer.inputIndices.end(),
                              reducedTensor) == consumer.inputIndices.end()) {
                    continue;
                }
                std::vector<int> fusionGroup;
                fusionGroup.push_back(graphOpIds[producerIdx]);
                fusionGroup.push_back(graphOpIds[consumerIdx]);
                gb_->fuseOps(fusionGroup, FusionOptions{desc_.aicoreBlockDim});
                fusedConsumers.insert(consumerIdx);
                break;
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
        MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
            skipPlan->opHandles.data(),
            skipPlan->opHandles.size(),
            desc_.aicoreBlockDim,
            desc_.aicpuBlockDim,
            stream,
            desc_.callbackLibPath,
            skipPlan->serializedCbCtx.data(),
            skipPlan->serializedCbCtx.size(),
            0));
        return;
    }
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan_->opHandles.data(),
        plan_->opHandles.size(),
        desc_.aicoreBlockDim,
        desc_.aicpuBlockDim,
        stream,
        desc_.callbackLibPath,
        plan_->serializedCbCtx.data(),
        plan_->serializedCbCtx.size(),
        0));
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
