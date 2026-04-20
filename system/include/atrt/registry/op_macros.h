#pragma once

#include <type_traits>
#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/graph/op_public.h"
#include "atrt/registry/op_builder.h"

namespace mk::detail {

struct KernelMeta {
    const char *kernelName = "";
    const char *libraryPath = "";
    const char *sourcePath = "";
    int tileOpType = TileOpTypeCube;
};

} // namespace mk::detail

/// MK_DECLARE_OP(Name) — Place in a header to declare ops::Name() and ops::NameOut().
/// Both accept an optional `name` parameter for explicit instance naming.
/// If omitted, the op type name is used as the instance name.
#define MK_DECLARE_OP(Name)                                                             \
    namespace mk::ops {                                                                 \
    inline mk::OpResult Name(mk::GraphBuilder &gb,                                      \
        const std::vector<int> &inputs,                                                 \
        const std::string &name = #Name,                                                \
        const mk::OpAttributes &attrs = {},                                             \
        mk::MemoryPool outputMemoryPool = mk::MemoryPool::Recyclable) {                 \
        return gb.addOpWithShapeInfer(#Name, name, inputs, attrs, outputMemoryPool);    \
    }                                                                                   \
    inline mk::OpResult Name(mk::GraphBuilder &gb,                                      \
        const std::vector<int> &inputs,                                                 \
        const std::vector<int> &outputs,                                                \
        const std::string &name = #Name,                                                \
        const mk::OpAttributes &attrs = {}) {                                           \
        return gb.addOp(#Name, name, inputs, outputs, attrs);                           \
    }                                                                                   \
    } /* namespace mk::ops */

/// MK_DEFINE_OP(Name, TilingData, schemaFunc, tilingFunc, { .kernelName=..., ... })
///
/// Place at file scope in a .cpp. Generates:
///   - Compile-time validation of TilingData, schemaFunc, tilingFunc
///   - Static auto-registration via Meyer's singleton
///
/// Use MK_DECLARE_OP(Name) in a header to declare the ops::Name() / ops::NameOut()
/// wrapper functions. If no separate header is needed, place MK_DECLARE_OP in the
/// same .cpp or in the consumer .cpp before use.
///
/// The last argument is a brace-init for mk::detail::KernelMeta.
/// Must be placed OUTSIDE any anonymous namespace.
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
            schemaFunc(),                                                               \
            meta.kernelName,                                                            \
            meta.libraryPath,                                                           \
            meta.sourcePath,                                                            \
            meta.tileOpType,                                                            \
            tilingFunc,                                                                 \
        };                                                                              \
        mk::registerOp<TilingDataType>(std::move(def));                                 \
        return 0;                                                                       \
    }()
