#include "launch_plan/session.h"
#include "detail/static_runtime.h"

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

Session::~Session() {
    if (desc_.staticScheduling)
        detail::releaseStatic(graphId_);
}

void Session::buildOpGraph() {
    gb_ = std::make_unique<GraphBuilder>();
    descIdxToGraphId_.resize(desc_.tensors.size(), -1);

    std::unordered_set<int> outputDescIdxs;
    const std::unordered_set<int> retainedOutputIdxs(
        desc_.retainedOutputIndices.begin(), desc_.retainedOutputIndices.end());
    for (int idx : retainedOutputIdxs) {
        if (idx < 0 || static_cast<size_t>(idx) >= desc_.tensors.size() ||
            static_cast<size_t>(idx) >= desc_.tensorAddrs.size() ||
            desc_.tensorAddrs[idx] == 0) {
            throw std::runtime_error("Retained output requires a valid captured address");
        }
    }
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
            bool bindCapturedOutput = consumedDescIdxs.count(descIdx) == 0 ||
                retainedOutputIdxs.count(descIdx) != 0;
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
    if (desc_.enableStaticFusion && !desc_.staticScheduling) {
        const size_t opCount = desc_.ops.size();
        std::vector<OpStaticFusionInfo> fusionInfo(opCount);
        for (size_t opIdx = 0; opIdx < opCount; ++opIdx) {
            fusionInfo[opIdx] = getOpStaticFusionInfo(desc_.ops[opIdx].op_type);
        }

        // Build local linear groups in topological order.  A group may be
        // extended through its current tail (for example all_reduce ->
        // add_rms_norm -> dynamic_mx_quant), but it must not absorb a branch
        // through an earlier member of the group.  This preserves the old
        // protection against transitively fusing residual chains while
        // allowing the static kernel's lane-local multi-phase fast path to be
        // used for genuine one-to-one pipelines.
        std::vector<int64_t> groupOf(opCount, -1);
        std::vector<std::vector<int>> fusionGroups;
        std::unordered_map<int, size_t> producerByTensor;
        for (size_t consumerIdx = 0; consumerIdx < opCount; ++consumerIdx) {
            const auto &consumerInfo = fusionInfo[consumerIdx];
            if (consumerInfo.enabled && groupOf[consumerIdx] < 0) {
                size_t selectedProducer = opCount;
                for (int tensorIdx : graphInputTensorIds[consumerIdx]) {
                    auto producerIt = producerByTensor.find(tensorIdx);
                    if (producerIt == producerByTensor.end()) {
                        continue;
                    }
                    const size_t producerIdx = producerIt->second;
                    const auto &producerInfo = fusionInfo[producerIdx];
                    if (!producerInfo.enabled ||
                        producerInfo.tileOpType != consumerInfo.tileOpType) {
                        continue;
                    }
                    const int64_t producerGroup = groupOf[producerIdx];
                    if (producerGroup >= 0 &&
                        fusionGroups[static_cast<size_t>(producerGroup)].back() !=
                            graphOpIds[producerIdx]) {
                        continue;
                    }
                    if (selectedProducer == opCount || producerIdx > selectedProducer) {
                        selectedProducer = producerIdx;
                    }
                }
                if (selectedProducer != opCount) {
                    const int64_t producerGroup = groupOf[selectedProducer];
                    if (producerGroup < 0) {
                        const int64_t newGroup =
                            static_cast<int64_t>(fusionGroups.size());
                        fusionGroups.push_back(
                            {graphOpIds[selectedProducer], graphOpIds[consumerIdx]});
                        groupOf[selectedProducer] = newGroup;
                        groupOf[consumerIdx] = newGroup;
                    } else {
                        fusionGroups[static_cast<size_t>(producerGroup)].push_back(
                            graphOpIds[consumerIdx]);
                        groupOf[consumerIdx] = producerGroup;
                    }
                }
            }
            // Graph tensor IDs are SSA-like even when the runtime descriptor
            // indices backing them are reused for in-place updates.
            for (int tensorIdx : graphOutputTensorIds[consumerIdx]) {
                producerByTensor[tensorIdx] = consumerIdx;
            }
        }
        for (const auto &group : fusionGroups) {
            gb_->fuseOps(group, FusionOptions{desc_.aicoreBlockDim});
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
    staticTuned_ = false;
    staticTuning_ = {};
    if (desc_.staticScheduling && useSkipInactive_)
        throw std::invalid_argument("Static scheduling does not support SkipInactive callbacks");
    if (desc_.staticScheduling && !desc_.callbackLibPath.empty()) {
        const auto name = desc_.callbackLibPath.substr(desc_.callbackLibPath.find_last_of('/') + 1);
        if (name != "libdefault_callback.so" && name != "libprint_callback.so")
            throw std::invalid_argument("Static scheduling does not execute custom callbacks");
    }
    // A rebuild must finish cached launches before replacing graph buffers.
    if (desc_.staticScheduling)
        MK_ASSERT(ACL_ERROR_NONE == detail::releaseStatic(graphId_));
    buildOpGraph();
    OpGraph graph = gb_->buildOpGraph();

    // Cache post-fusion op names in final opId order.  Static fusion (if
    // enabled in buildOpGraph) has already merged op groups and remapped IDs
    // at this point, so graph.ops[i].name matches the opId the C++ runtime
    // uses in profile events.  Python profiling reads this via getOpNames().
    fusedOpNames_.clear();
    fusedOpNames_.reserve(graph.ops.size());
    for (const auto &op : graph.ops) {
        fusedOpNames_.push_back(op.name.empty() ? op.type : op.name);
    }

    LaunchPlanner compiler;
    CompileOptions opts;
    opts.mega_kernel_home = desc_.megaKernelHome;
    opts.staticScheduling = desc_.staticScheduling;

    std::ofstream dotFile("optimized_tile_graph.dot");

    if (useSkipInactive_) {
        // SkipInactiveCtx path: build LaunchPlan<SkipInactiveCtx>, set
        // numExperts/skipSteps, then prepare compact active-expert dispatch.
        auto skipPlan = std::make_shared<LaunchPlan<callbacks::SkipInactiveCtx>>(
            compiler.buildLaunchPlan<callbacks::SkipInactiveCtx>(graph, opts));
        skipPlan->ctx.numExperts = desc_.numExperts;
        skipPlan->ctx.skipSteps = desc_.skipSteps;
        skipPlan->ctx.expertsPerTile = desc_.moeExpertsPerTile;
        skipPlan_ = skipPlan;

        buildReverseIndex();

        auto skipBuf = std::make_shared<BufferManager<callbacks::SkipInactiveCtx>>(*skipPlan);
        if (shmemBasePtr_ != nullptr) {
            skipBuf->setShmemMemory(shmemBasePtr_, shmemSize_);
        }
        skipBuf->allocate();
        skipBuf->bindOpHandles();
        // skipPlan->DumpOpHandles();
        skipPlan->syncSerializedCbCtx();  // calls prepare() for active-expert mappings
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
        // plan_->DumpOpHandles();
        plan_->syncSerializedCbCtx();
        if (desc_.staticScheduling)
            staticSchedule_ = buildStaticSchedule(plan_->ctx, plan_->opHandles, desc_.aicoreBlockDim);

        dumpTileGraphDot(graph, plan_->tileGraph, dotFile);
    }
}

StaticTuningResult Session::warmupStatic(uint64_t streamAddr,
    const std::function<double(double)> &reduceTiming) {
    if (!desc_.staticScheduling || !plan_)
        throw std::invalid_argument("Static warmup requires a built static Session");
    if (staticTuned_)
        return staticTuning_;
    auto stream = reinterpret_cast<aclrtStream>(streamAddr);
#ifdef DEBUG_ENABLE
    uint32_t warmupLaunch = 0;
#endif
    auto launch = [&](const StaticSchedule &schedule, std::vector<double> *costs) {
#ifdef DEBUG_ENABLE
        std::cerr << "[static_warmup] graph=" << graphId_ << " launch=" << ++warmupLaunch
                  << " sample=" << (costs != nullptr) << " begin" << std::endl;
#endif
        int ret = detail::launchStatic(plan_->opHandles.data(), plan_->opHandles.size(), schedule,
            stream, plan_->serializedCbCtx.data(), plan_->serializedCbCtx.size(), graphId_, false, detail::StaticLaunchOptions::sample(costs));
        if (!ret)
            ret = aclrtSynchronizeStream(stream);
#ifdef DEBUG_ENABLE
        std::cerr << "[static_warmup] launch=" << warmupLaunch << " end ret=" << ret << std::endl;
#endif
        return ret;
    };
    staticTuning_ = tuneStaticSchedule(plan_->ctx, plan_->opHandles, staticSchedule_, launch,
        2, 3, 6, reduceTiming);
    staticTuned_ = true;
    return staticTuning_;
}

void Session::run(uint64_t streamAddr) {

    aclrtStream stream = reinterpret_cast<aclrtStream>(streamAddr);
    if (desc_.staticScheduling) {
        if (!plan_)
            throw std::runtime_error("Session has not been built");
        // A built Session owns immutable topology, bindings and queues. build()
        // releases this graph's runtime state before replacing them; warmup
        // compares each trial schedule with revision zero. Normal replays can
        // therefore reuse the private revision cache without scanning the full
        // op table and serialized dependency blob on every forward.
        const detail::StaticLaunchOptions cachedReplay{1};
        MK_ASSERT(ACL_ERROR_NONE == detail::launchStatic(
                                        plan_->opHandles.data(), plan_->opHandles.size(), staticSchedule_, stream,
                                        plan_->serializedCbCtx.data(), plan_->serializedCbCtx.size(), graphId_, false,
                                        cachedReplay));
        return;
    }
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

void* Session::getDevicePtrByDescIndex(int descIndex) {
    if (descIndex < 0 || static_cast<size_t>(descIndex) >= descIdxToGraphId_.size()) {
        throw std::runtime_error("Invalid SessionDesc tensor index: " + std::to_string(descIndex));
    }
    const int graphTensorId = descIdxToGraphId_[descIndex];
    if (graphTensorId < 0) {
        throw std::runtime_error("SessionDesc tensor has no graph mapping: " + std::to_string(descIndex));
    }
    if (useSkipInactive_) {
        auto skipBuf = std::static_pointer_cast<BufferManager<callbacks::SkipInactiveCtx>>(skipBufferMgr_);
        if (!skipBuf) throw std::runtime_error("Session has not been built");
        return skipBuf->devicePtr(graphTensorId);
    }
    if (!bufferMgr_) throw std::runtime_error("Session has not been built");
    return bufferMgr_->devicePtr(graphTensorId);
}

} // namespace mk
