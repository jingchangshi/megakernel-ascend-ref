#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "graph/op_public.h"
#include "graph/tensor.h"

namespace mk {

class GraphBuilder;

class GraphTensor {
public:
    GraphTensor() = default;

    int id() const;
    int producerOpId() const;
    GraphBuilder &graph() const;
    const std::string &name() const;
    const TensorDesc &desc() const;

    GraphTensor &pool(MemoryPool pool);
    GraphTensor &addr(void *addr);
    GraphTensor &withLayout(LayoutTag layout);

    bool valid() const { return graph_ != nullptr && tensorId_ >= 0; }

private:
    GraphTensor(GraphBuilder *graph, int tensorId, int producerOpId = -1)
        : graph_(graph), tensorId_(tensorId), producerOpId_(producerOpId) {}

    GraphBuilder *graph_{nullptr};
    int tensorId_{-1};
    int producerOpId_{-1};

    friend class GraphBuilder;
};

struct OpResult {
    int opId;
    std::vector<int> outputs;
    int output(size_t idx = 0) const { return outputs.at(idx); }
    operator int() const { return outputs.at(0); }
};

template <size_t N>
struct StaticOpResult {
    int opId{-1};
    std::array<GraphTensor, N> outputs{};

    GraphTensor output(size_t idx = 0) const { return outputs.at(idx); }
    GraphTensor operator[](size_t idx) const { return output(idx); }
};

template <size_t I, size_t N>
GraphTensor get(const StaticOpResult<N> &result) {
    static_assert(I < N, "StaticOpResult output index out of range");
    return result.outputs[I];
}

struct OpEdge {
    int src;
    int dst;
};

struct OpGraph {
    std::vector<Tensor> tensors;
    std::vector<OpNode> ops;
    std::unordered_map<int, std::vector<uint8_t>> tensorInitData;

    const Tensor &tensor(int id) const { return tensors.at(static_cast<size_t>(id)); }
    const OpNode &op(int id) const { return ops.at(static_cast<size_t>(id)); }
};

std::vector<TensorDesc> resolveOpInputDescs(
    const OpGraph &graph, const OpNode &op);

const Shape &resolveOpInputShape(
    const OpGraph &graph, const OpNode &op, size_t inputIndex);

struct FusionOptions {
    uint32_t numCores{24};
};

class GraphBuilder {
public:
    GraphBuilder();

    int addTensor(const std::string &name, const TensorDesc &desc);
    GraphTensor tensor(int tensorId, int producerOpId = -1);
    GraphTensor tensor(const std::string &name, const TensorDesc &desc);
    GraphTensor tensor(const std::string &name, Shape shape, DType dtype);

    OpResult addOp(const std::string &type, const std::string &name,
        const std::vector<int> &inputs,
        const std::vector<int> &outputs,
        const OpAttributes &attrs = {});

    OpResult addOpWithShapeInfer(const std::string &opType, const std::string &name,
        const std::vector<int> &inputs,
        const OpAttributes &attrs = {},
        MemoryPool outputMemoryPool = MemoryPool::Recyclable,
        const std::vector<Shape> &inputShapes = {});
    
    OpResult addOpWithShapeInfer(const std::string &opType, const std::string &name,
        const std::vector<int> &inputs,
        const OpAttributes &attrs,
        const std::vector<Shape> &inputShapes);

    void fuseOps(const std::vector<int> &opIds, const FusionOptions &opts = {});

    int getOutputFromOpId(int opId, size_t idx = 0) const;
    int getInputFromOpId(int opId, size_t idx = 0) const;

    OpGraph buildOpGraph();

private:
    struct FusionGroup {
        std::vector<int> opIds;
        FusionOptions opts;
    };

    OpGraph g_;
    std::unordered_map<std::string, int> tensorIdByName_;
    std::vector<FusionGroup> fusionGroups_;

    friend class GraphTensor;
};

} // namespace mk

namespace std {

template <size_t N>
struct tuple_size<mk::StaticOpResult<N>> : integral_constant<size_t, N> {};

template <size_t I, size_t N>
struct tuple_element<I, mk::StaticOpResult<N>> {
    using type = mk::GraphTensor;
};

} // namespace std
