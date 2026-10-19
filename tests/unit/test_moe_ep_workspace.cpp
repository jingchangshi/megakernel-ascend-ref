// CPU-only contract test. The Python runner links production EP registration,
// schema inference, tiling and the unmodified mainline memory planner.
#include "memory_planner.h"
#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"
#include "moe_dispatch/register/op_host/moe_dispatch_tiling.h"
#include <algorithm>
#include <cassert>
#include <iostream>

// The host schema registry owns an unused GraphBuilder. Avoid linking graph
// fusion/device loading; its production constructor is also defaulted.
namespace mk { GraphBuilder::GraphBuilder() = default; }

using namespace mk;

static TensorDesc workspace(const char *name, const std::vector<TensorDesc> &inputs,
                            const OpAttributes &attrs) {
    const auto *schema = defaultOpSchemaRegistry().find(name);
    assert(schema && schema->coarse && schema->skipPreDispatch);
    assert(schema->workspaceNames == std::vector<std::string>{"comm_shmem"});
    const auto outputs = schema->inferOutputs(inputs, attrs);
    const auto workspaces = schema->inferWorkspaces(inputs, outputs, attrs);
    assert(workspaces.size() == 1);
    assert(workspaces[0].dtype == DType::U8);
    assert(workspaces[0].poolHint == MemoryPool::ShmemRecyclable);
    return workspaces[0];
}

static void check(int64_t peers, int64_t experts, int64_t rows, int64_t hidden) {
    OpAttributes attrs;
    attrs.items["rank_size"] = peers;
    attrs.items["rank"] = int64_t(0);
    attrs.items["global_expert_num"] = experts;
    const auto x = TensorDesc::make({rows, hidden}, DType::FP8_E4M3);
    const auto scale = TensorDesc::make({rows, hidden / 64, 2}, DType::FP8_E8M0);
    const auto matrix = TensorDesc::make({experts, peers}, DType::I64);
    const std::vector<TensorDesc> inputs{x, scale, matrix};
    const auto dispatch = workspace("moe_dispatch", inputs, attrs);
    const uint64_t xEnd = operators::moe_ep::kSyncBytes + x.bytes();
    const auto *schema = defaultOpSchemaRegistry().find("moe_dispatch");
    const auto outputs = schema->inferOutputs(inputs, attrs);
    const std::string name = "moe_dispatch";
    const OpTilingContext context{name, inputs, outputs, attrs};
    const auto tiling = globalOpRegistry().find(name)->tilingFunc(context);
    const auto &data = *static_cast<const operators::MoeDispatchTilingData *>(tiling.opHandle.tilingData);
    assert(data.stageScaleOffset >= xEnd);
    assert(data.stageScaleOffset % 64 == 0);
    assert(dispatch.bytes() == data.stageScaleOffset + scale.bytes());
    assert(outputs[0].shape == Shape({rows * peers, hidden}));
    assert(outputs[2].shape == Shape({experts / peers}));

    const auto metadata = workspace("moe_metadata_exchange",
        {TensorDesc::make({experts}, DType::I64)}, attrs);
    assert(metadata.bytes() == operators::moe_ep::kSyncBytes + experts * sizeof(int64_t));
    const auto combine = workspace("moe_combine",
        {TensorDesc::make({rows * peers, hidden}, DType::BF16), matrix}, attrs);
    assert(combine.bytes() == operators::moe_ep::kSyncBytes + rows * hidden * sizeof(uint16_t));

    // All four protocol banks fit before any payload; this must hold at EP8.
    assert(4 * peers * operators::moe_ep::kFlagStride * sizeof(int32_t) <=
           operators::moe_ep::kSyncBytes);
    auto arSync = TensorDesc::make({256}, DType::I32);
    arSync.poolHint = MemoryPool::ShmemPersistent;
    OpGraph graph;
    graph.tensors.push_back({0, "ar.sync_shmem", arSync});
    // A full 78-layer graph has 75 routed layers. EP flags must not consume
    // one persistent slot per op, nor allocate payload once per layer.
    for (int layer = 0; layer < 75; ++layer) {
        for (const auto &desc : {metadata, dispatch, combine}) {
            graph.tensors.push_back({static_cast<int>(graph.tensors.size()), "ep.comm_shmem", desc});
        }
    }
    const auto plan = planMemory(graph, {});
    assert(plan.poolBytesShmemPersistent == 256 * 1024);
    const auto maxBytes = std::max({metadata.bytes(), dispatch.bytes(), combine.bytes()});
    assert(plan.poolBytesShmemRecyclable == (maxBytes + 127) / 128 * 128);
    assert(plan.addrByTensor[0].offset == 0);
    for (size_t id = 1; id < graph.tensors.size(); ++id) {
        assert(plan.addrByTensor[id].offset == 0);
    }
    // Cached EP graphs with no AR still get the same absolute shared base.
    OpGraph epOnly;
    epOnly.tensors.push_back({0, "ep.comm_shmem", dispatch});
    assert(planMemory(epOnly, {}).poolBytesShmemPersistent == plan.poolBytesShmemPersistent);
}

int main() {
    for (int64_t peers : {2, 4, 8})
        for (int64_t experts : {256, 4096})
            for (int64_t rows : {1, 64, 256})
                for (int64_t hidden : {64, 6144}) check(peers, experts, rows, hidden);
    std::cout << "PASS: EP2/4/8 workspace bounds, tiling ABI, 75-layer reuse and stable graph base\n";
}
