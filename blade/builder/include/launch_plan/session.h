#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "buffer/buffer_manager.h"
#include "graph/graph.h"
#include "launch_plan/static_tuning.h"
#include "launch_planner.h"
#include "megakernel.h"

namespace mk {


struct SessionOpDesc {
    std::string op_type;
    std::string op_name;
    std::vector<int> inputIndices;
    std::vector<Shape> inputShapes;
    std::vector<int> outputIndices;
    OpAttributes attrs;
};

struct SessionDesc {
    std::vector<TensorDesc> tensors;
    std::vector<std::string> tensorNames;
    std::vector<uint64_t> tensorAddrs;
    // Public outputs may also have consumers inside the graph.
    std::vector<int> retainedOutputIndices;
    std::vector<SessionOpDesc> ops;
    std::string megaKernelHome;
    std::string callbackLibPath;
    uint32_t aicpuBlockDim{4};
    uint32_t aicoreBlockDim{24};
    // SkipInactive callback params.  When numExperts != 0, Session::build()
    // constructs a LaunchPlan<SkipInactiveCtx> and populates these fields so
    // the callback can skip tiles of inactive experts.  When 0 (default),
    // Session uses the plain CbCtxBase path.
    uint32_t numExperts{0};
    uint32_t skipSteps{0};
    uint32_t moeExpertsPerTile{1};
    // Enables graph-driven static fusion for operators that opt in through
    // their registration metadata. Disabled by default for compatibility.
    bool enableStaticFusion{false};
    bool staticScheduling{false};
};

class Session {
public:
    explicit Session(SessionDesc desc);
    ~Session();

    void build();
    void run(uint64_t streamAddr);
    StaticTuningResult warmupStatic(uint64_t streamAddr,
        const std::function<double(double)> &reduceTiming = {});
    void* getDevicePtr(const std::string& tensorName);
    void* getDevicePtrByDescIndex(int descIndex);
    void setShmemMemory(void* shmemBase, size_t shmemSize);

    /** Read-only accessor for the graph identity assigned at construction.
     * Python profiling code uses this to map model tags (target/draft) to the
     * graphId stamped in every C++ profile event. */
    uint64_t graphId() const { return graphId_; }

    /** Post-fusion op names in final opId order.
     * Populated by build() after static fusion has merged ops.
     * Python profiling uses this to dump the exact op list the C++ runtime
     * profiles, so opIds in the trace match names in the DAG dump.
     * Empty before build() has been called. */
    std::vector<std::string> getOpNames() const { return fusedOpNames_; }

private:
    void buildOpGraph();
    void buildReverseIndex();

    SessionDesc desc_;
    void* shmemBasePtr_{nullptr};
    size_t shmemSize_{0};
    std::unique_ptr<GraphBuilder> gb_;

    // LaunchPlan / BufferManager are templated on the callback ctx type.
    // When desc_.numExperts != 0 we use SkipInactiveCtx; otherwise CbCtxBase.
    // Type-erased here (shared_ptr<void>); concrete type known only in
    // session.cpp where the SkipInactiveCtx header is included.
    // For the CbCtxBase path, plan_/bufferMgr_ hold the concrete objects.
    std::shared_ptr<LaunchPlan<>> plan_;
    std::shared_ptr<BufferManager<>> bufferMgr_;
    // SkipInactiveCtx variant — opaque; cast in session.cpp.
    std::shared_ptr<void> skipPlan_;
    std::shared_ptr<void> skipBufferMgr_;
    bool useSkipInactive_{false};
    // Stable process-local identity passed to the runtime. The runtime owns one
    // active AIC/CB context per device, so it must refresh that context whenever
    // execution switches between target, draft, or shape-specialized sessions.
    uint64_t graphId_{0};
    StaticSchedule staticSchedule_;
    bool staticTuned_{false};
    StaticTuningResult staticTuning_;

    // Post-fusion op names in final opId order.  Populated by build() from the
    // OpGraph returned by gb_->buildOpGraph() (after fuseOps has merged groups).
    // Used by Python profiling to dump ops that match the C++ profile's opIds.
    std::vector<std::string> fusedOpNames_;

    std::vector<int> descIdxToGraphId_;
    std::unordered_map<int, std::vector<size_t>> tensorIdToOpIndices_;
};

} // namespace mk
