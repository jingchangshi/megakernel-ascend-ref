#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "graph/graph.h"
#include "buffer/buffer_manager.h"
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
    std::vector<SessionOpDesc> ops;
    std::string megaKernelHome;
    std::string callbackLibPath;
    uint32_t aicpuBlockDim{4};
    uint32_t aicoreBlockDim{24};
};

class Session {
public:
    explicit Session(SessionDesc desc);
    ~Session();

    void build();
    void run(uint64_t streamAddr);
    void* getDevicePtr(const std::string& tensorName);
    void setShmemMemory(void* shmemBase, size_t shmemSize);

private:
    void buildOpGraph();
    void buildReverseIndex();

    SessionDesc desc_;
    void* shmemBasePtr_{nullptr};
    size_t shmemSize_{0};
    std::unique_ptr<GraphBuilder> gb_;
    std::shared_ptr<LaunchPlan<>> plan_;
    std::shared_ptr<BufferManager<>> bufferMgr_;

    std::vector<int> descIdxToGraphId_;
    std::unordered_map<int, std::vector<size_t>> tensorIdToOpIndices_;
};

} // namespace mk
