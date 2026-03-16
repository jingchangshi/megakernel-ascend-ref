#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atrt/graph/op.h"
#include "atrt/graph/tensor.h"
#include "atrt/registry/tile_op.h"

namespace mk {

struct TileOpPrepareContext {
    const std::string &type;
    const std::string &category;
    const std::vector<TensorDesc> &inputs;
    const std::vector<TensorDesc> &outputs;
    const OpAttributes &attrs;
    const LinalgOpInfo *linalg{nullptr};
};

struct TileOpPrepareResult {
    std::vector<int64_t> tile_sizes;
    std::vector<uint8_t> args_blob;
};

using TileOpPrepareFn = std::function<TileOpPrepareResult(const TileOpPrepareContext &)>;

inline void initialize_tile_op_args_base(
    const TileOpPrepareContext &ctx, TileOpArgsBase &args) {
    if (ctx.inputs.size() > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error("input tensor count exceeds TileOpArgsBase limit for op type: " +
                                 ctx.type);
    }
    if (ctx.outputs.size() > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error(
            "output tensor count exceeds TileOpArgsBase limit for op type: " + ctx.type);
    }
    args.input_ptrs = nullptr;
    args.output_ptrs = nullptr;
    args.input_count = static_cast<uint16_t>(ctx.inputs.size());
    args.output_count = static_cast<uint16_t>(ctx.outputs.size());
}

inline std::vector<int64_t> tile_sizes_from_attrs(
    const TileOpPrepareContext &ctx, TileOpArgsBase &) {
    return ctx.attrs.get<std::vector<int64_t>>("tile_sizes", {});
}

std::vector<int64_t> default_linalg_tile_sizes(
    const TileOpPrepareContext &ctx, TileOpArgsBase &args);
std::vector<int64_t> default_rmsnorm_tile_sizes(
    const TileOpPrepareContext &ctx, TileOpArgsBase &args);

struct OpRegistryEntry {
    std::string category;
    std::string tile_op_library_path;
    std::string tile_op_function;
    size_t args_size;
    TileOpPrepareFn prepare_fn;
};

class OpRegistry {
public:
    template <class Args>
    void register_type(const std::string &type,
        std::string category,
        std::string library_path,
        std::string function_name,
        std::function<std::vector<int64_t>(const TileOpPrepareContext &, Args &)> prepare_fn) {
        static_assert(std::is_base_of_v<TileOpArgsBase, Args>,
            "Args must derive from TileOpArgsBase");
        static_assert(std::is_trivially_copyable_v<Args>,
            "Args must be trivially copyable");
        if (!prepare_fn) {
            throw std::invalid_argument("prepare_fn must be set for type: " + type);
        }
        TileOpPrepareFn erased_fn = [prepare_fn = std::move(prepare_fn)](
                                        const TileOpPrepareContext &ctx) -> TileOpPrepareResult {
            Args args{};
            initialize_tile_op_args_base(ctx, args);
            std::vector<int64_t> tile_sizes = prepare_fn(ctx, args);
            initialize_tile_op_args_base(ctx, args);

            std::vector<uint8_t> blob(sizeof(Args));
            std::memcpy(blob.data(), &args, sizeof(Args));
            return TileOpPrepareResult{std::move(tile_sizes), std::move(blob)};
        };
        register_entry(std::string(type),
            OpRegistryEntry{std::move(category), std::move(library_path),
                std::move(function_name),
                sizeof(Args), std::move(erased_fn)});
    }

    const OpRegistryEntry *find(const std::string &type) const;

private:
    void register_entry(std::string key, OpRegistryEntry entry);

    std::unordered_map<std::string, OpRegistryEntry> map_key_;
};

OpRegistry &global_op_registry();

} // namespace mk
