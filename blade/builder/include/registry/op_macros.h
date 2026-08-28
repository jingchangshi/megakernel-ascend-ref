#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "graph/graph.h"
#include "graph/op_public.h"
#include "registry/op_builder.h"

namespace mk::detail {

struct KernelMeta {
    const char *kernelName = "";
    const char *objectName = "";
    const char *sourcePath = "";
    // int tileOpType = TileOpTypeCube;
    MK_KernelType tileOpType = MK_KernelType::CUBE;
    bool staticFusion = false;
};

inline void appendGraphTensorInput(
    GraphBuilder *&graph, std::vector<int> &inputIds, const GraphTensor &tensor) {
    if (!tensor.valid()) {
        throw std::runtime_error("invalid GraphTensor input");
    }
    GraphBuilder *tensorGraph = &tensor.graph();
    if (!graph) {
        graph = tensorGraph;
    } else if (graph != tensorGraph) {
        throw std::runtime_error("all GraphTensor inputs must belong to the same GraphBuilder");
    }
    inputIds.push_back(tensor.id());
}

inline void appendGraphTensorOutput(
    GraphBuilder *&graph, std::vector<int> &outputIds, const GraphTensor &tensor)
{
    if (!tensor.valid()) {
        throw std::runtime_error("invalid GraphTensor output");
    }
    GraphBuilder *tensorGraph = &tensor.graph();
    if (!graph) {
        graph = tensorGraph;
    } else if (graph != tensorGraph) {
        throw std::runtime_error("all GraphTensor inputs and outputs must belong to the same GraphBuilder");
    }
    outputIds.push_back(tensor.id());
}

template <class T>
struct IsGraphOpNameArg
    : std::disjunction<std::is_convertible<std::decay_t<T>, const char *>,
          std::is_same<std::decay_t<T>, std::string>,
          std::is_same<std::decay_t<T>, std::string_view>> {};

template <class T>
struct IsGraphTensorVector : std::is_same<std::decay_t<T>, std::vector<GraphTensor>> {};

template <class T>
struct IsOpAttributes : std::is_same<std::decay_t<T>, OpAttributes> {};

inline std::string_view toOpNameView(std::string_view name) {
    return name;
}

inline std::string_view toOpNameView(const std::string &name) {
    return name;
}

inline std::string_view toOpNameView(const char *name) {
    return name;
}

template <size_t OutputCount>
auto makeGraphOpReturn(GraphBuilder &graph, const OpResult &result) {
    if (result.outputs.size() != OutputCount) {
        throw std::runtime_error("registered op output count does not match wrapper arity");
    }

    if constexpr (OutputCount == 1) {
        return graph.tensor(result.outputs[0], result.opId);
    } else {
        StaticOpResult<OutputCount> typed;
        typed.opId = result.opId;
        for (size_t i = 0; i < OutputCount; ++i) {
            typed.outputs[i] = graph.tensor(result.outputs[i], result.opId);
        }
        return typed;
    }
}

template <size_t OutputCount, class... Inputs>
auto callGraphTensorOp(std::string_view opType,
    std::string_view name,
    const OpAttributes &attrs,
    const Inputs &...inputs) {
    static_assert(sizeof...(Inputs) > 0, "GraphTensor op wrapper requires at least one input");
    GraphBuilder *graph = nullptr;
    std::vector<int> inputIds;
    inputIds.reserve(sizeof...(Inputs));
    (appendGraphTensorInput(graph, inputIds, inputs), ...);
    if (!graph) {
        throw std::runtime_error("GraphTensor op wrapper has no graph");
    }
    std::string typeString(opType);
    std::string nameString(name);
    return makeGraphOpReturn<OutputCount>(
        *graph, graph->addOpWithShapeInfer(typeString, nameString, inputIds, attrs));
}

template <size_t OutputCount, class... Inputs>
void callGraphTensorOp(std::string_view opType,
    std::string_view name,
    const OpAttributes &attrs,
    const std::vector<GraphTensor> &outputs,
    const Inputs &...inputs)
    {
    static_assert(sizeof...(Inputs) > 0, "GraphTensor op wrapper requires at least one input");
    if (outputs.size() != OutputCount) {
        throw std::runtime_error("explicit output count does not match wrapper arity");
    }

    GraphBuilder *graph = nullptr;
    std::vector<int> outputIds;
    outputIds.reserve(outputs.size());
    for (const GraphTensor &output : outputs) {
        appendGraphTensorOutput(graph, outputIds, output);
    }

    std::vector<int> inputIds;
    inputIds.reserve(sizeof...(Inputs));
    (appendGraphTensorInput(graph, inputIds, inputs), ...);
    if (!graph) {
        throw std::runtime_error("GraphTensor op wrapper has no graph");
    }
    std::string typeString(opType);
    std::string nameString(name);
    graph->addOp(typeString, nameString, inputIds, outputIds, attrs);
}
} // namespace mk::detail


/// MK_DECLARE_OP(Name, OutputCount) — Place in a header to declare ops::Name() and ops::NameOut().
/// Both accept an optional `name` parameter for explicit instance naming.
/// If omitted, the op type name is used as the instance name.
#define MK_DECLARE_OP(Name, OutputCount)                                                \
    namespace mk::op_defs {                                                             \
    struct Name {                                                                       \
        inline static constexpr std::string_view type = #Name;                          \
        static constexpr size_t outputCount = OutputCount;                               \
        static_assert(outputCount > 0, #Name ": output count must be positive");         \
    };                                                                                  \
    }                                                                                   \
    namespace mk::ops {                                                                 \
    template <class First, class... Rest,                                                \
        std::enable_if_t<!mk::detail::IsGraphOpNameArg<First>::value &&                 \
                             !mk::detail::IsOpAttributes<First>::value &&               \
                             !mk::detail::IsGraphTensorVector<First>::value,            \
            int> = 0>                                                                   \
    inline auto Name(const First &first, const Rest &...rest) {                         \
        return mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(            \
            mk::op_defs::Name::type, mk::op_defs::Name::type, mk::OpAttributes{},       \
            first, rest...);                                                           \
    }                                                                                   \
    template <class... Inputs>                                                          \
    inline void Name(const std::vector<mk::GraphTensor> &outputs,                        \
        const Inputs &...inputs) {                                                       \
        mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(                   \
            mk::op_defs::Name::type, mk::op_defs::Name::type, mk::OpAttributes{},       \
            outputs, inputs...);                                                       \
    }                                                                                   \
    template <class... Inputs>                                                          \
    inline auto Name(const mk::OpAttributes &attrs, const Inputs &...inputs) {           \
        return mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(            \
            mk::op_defs::Name::type, mk::op_defs::Name::type, attrs, inputs...);        \
    }                                                                                   \
    template <class... Inputs>                                                          \
    inline void Name(const mk::OpAttributes &attrs,                                      \
        const std::vector<mk::GraphTensor> &outputs,                                     \
        const Inputs &...inputs) {                                                       \
        mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(                   \
            mk::op_defs::Name::type, mk::op_defs::Name::type, attrs, outputs,           \
            inputs...);                                                                 \
    }                                                                                   \
    template <class NameArg, class First, class... Rest,                                 \
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value &&                 \
                             !mk::detail::IsOpAttributes<First>::value &&               \
                             !mk::detail::IsGraphTensorVector<First>::value,            \
            int> = 0>                                                                   \
    inline auto Name(NameArg &&name, const First &first, const Rest &...rest) {          \
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));       \
        return mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(            \
            mk::op_defs::Name::type, instanceName, mk::OpAttributes{}, first, rest...); \
    }                                                                                   \
    template <class NameArg, class... Inputs,                                            \
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>         \
    inline void Name(NameArg &&name,                                                     \
        const std::vector<mk::GraphTensor> &outputs,                                     \
        const Inputs &...inputs) {                                                       \
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));       \
        mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(                   \
            mk::op_defs::Name::type, instanceName, mk::OpAttributes{}, outputs,         \
            inputs...);                                                                 \
    }                                                                                   \
    template <class NameArg, class... Inputs,                                            \
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>         \
    inline auto Name(NameArg &&name, const mk::OpAttributes &attrs,                      \
        const Inputs &...inputs) {                                                       \
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));       \
        return mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(            \
            mk::op_defs::Name::type, instanceName, attrs, inputs...);                   \
    }                                                                                   \
    template <class NameArg, class... Inputs,                                            \
        std::enable_if_t<mk::detail::IsGraphOpNameArg<NameArg>::value, int> = 0>         \
    inline void Name(NameArg &&name, const mk::OpAttributes &attrs,                      \
        const std::vector<mk::GraphTensor> &outputs,                                     \
        const Inputs &...inputs) {                                                       \
        auto instanceName = mk::detail::toOpNameView(std::forward<NameArg>(name));       \
        mk::detail::callGraphTensorOp<mk::op_defs::Name::outputCount>(                   \
            mk::op_defs::Name::type, instanceName, attrs, outputs, inputs...);          \
    }                                                                                   \
    } /* namespace mk::ops */

/// MK_DEFINE_OP(Name, TilingData, schemaFunc, tilingFunc, { .kernelName=..., ... })
///
/// Place at file scope in a .cpp. Generates:
///   - Compile-time validation of TilingData, schemaFunc, tilingFunc
///   - Static auto-registration via Meyer's singleton
///
/// Use MK_DECLARE_OP(Name, OutputCount) in a header to declare the ops::Name() / ops::NameOut()
/// wrapper functions. If no separate header is needed, place MK_DECLARE_OP in the
/// same .cpp or in the consumer .cpp before use.
///
/// The last argument is a brace-init for mk::detail::KernelMeta.
/// Must be placed OUTSIDE any anonymous namespace.
#ifndef ENABLE_MK_DEFINE_OP

#define MK_DEFINE_OP(Name, TilingDataType, schemaFunc, tilingFunc, ...)                 \
    static_assert(std::is_trivially_copyable_v<TilingDataType>,                         \
        #Name ": TilingData must be trivially copyable");                               \
    static_assert(                                                                      \
        std::is_invocable_r_v<std::vector<mk::TileSize>, decltype(tilingFunc),          \
            const mk::OpTilingContext &, TilingDataType &>,                             \
        #Name ": tilingFunc signature must be "                                         \
               "vector<TileSize>(const OpTilingContext&, TilingData&)");                 \
    static_assert(                                                                      \
        std::is_invocable_r_v<mk::SchemaBuilder, decltype(schemaFunc)>,                 \
        #Name ": schemaFunc must return mk::SchemaBuilder");                            \
                                                                                        \
    static const int mk_registrar_##Name##_ = [] {                                     \
        mk::detail::KernelMeta meta __VA_ARGS__;                                       \
        mk::OpDefinition<TilingDataType> def{                                           \
            schemaFunc(),                                                              \
            #Name,                                                                      \
            meta.kernelName,                                                            \
            meta.objectName,                                                            \
            meta.sourcePath,                                                            \
            meta.tileOpType,                                                            \
            meta.staticFusion,                                                         \
            tilingFunc,                                                                 \
            mk::op_defs::Name::outputCount,                                             \
        };                                                                              \
        mk::registerOp<TilingDataType>(std::move(def));                                 \
        return 0;                                                                       \
    }()

#else

#define MK_DEFINE_OP(Name, TilingDataType, schemaFunc, tilingFunc, ...)

#endif
