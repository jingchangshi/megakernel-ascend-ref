#include "launch_plan/session.h"

#include <acl/acl.h>
#include <stdexcept>
#include <iostream>

namespace mk {

Session::Session(SessionDesc desc)
    : desc_(std::move(desc)) {}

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

    for (size_t opIdx = 0; opIdx < desc_.ops.size(); ++opIdx) {
        const auto& od = desc_.ops[opIdx];

        std::vector<int> inputGraphIds;
        inputGraphIds.reserve(od.inputIndices.size());
        for (int descIdx : od.inputIndices) {
            inputGraphIds.push_back(descIdxToGraphId_.at(descIdx));
        }
        mk_info("od.op_type=%s,  op_name=%s", od.op_type.c_str(), od.op_name.c_str());
        OpResult result = gb_->addOpWithShapeInfer(od.op_type, od.op_name, inputGraphIds, od.attrs, od.inputShapes);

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
}

void Session::buildReverseIndex() {
    tensorIdToOpIndices_.clear();
    for (size_t opId = 0; opId < plan_->tileOpIoByOp.size(); ++opId) {
        const auto& io = plan_->tileOpIoByOp[opId];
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
    plan_ = std::make_shared<LaunchPlan<>>(compiler.buildLaunchPlan(graph, opts));

    buildReverseIndex();

    bufferMgr_ = std::make_shared<BufferManager<>>(*plan_);
    if (shmemBasePtr_ != nullptr) {
        bufferMgr_->setShmemMemory(shmemBasePtr_, shmemSize_);
    }
    bufferMgr_->allocate();
    bufferMgr_->bindOpHandles();
    plan_->DumpOpHandles();
}

void Session::run(uint64_t streamAddr) {

    aclrtStream stream = reinterpret_cast<aclrtStream>(streamAddr);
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
    return bufferMgr_->devicePtr(tensorName);
}

void Session::setShmemMemory(void* shmemBase, size_t shmemSize) {
    shmemBasePtr_ = shmemBase;
    shmemSize_ = shmemSize;
}

} // namespace mk
