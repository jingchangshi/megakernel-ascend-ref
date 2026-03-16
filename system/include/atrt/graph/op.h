#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "atrt/common/types.h"
#include "atrt/graph/affine.h"

namespace mk {

using AttrValue = std::variant<int64_t, double, std::string, std::vector<int64_t>>;

struct OpAttributes {
    std::unordered_map<std::string, AttrValue> items;

    template <typename T>
    T get(const std::string &key, const T &def) const {
        auto it = items.find(key);
        if (it == items.end())
            return def;
        if (auto v = std::get_if<T>(&it->second))
            return *v;
        return def;
    }
};

enum class IteratorType : uint8_t { Parallel,
    Reduction };

struct LinalgOpInfo {
    std::vector<IteratorType> iterator_types; // size = num loops
    std::vector<AffineMap> input_maps;        // per input tensor
    std::vector<AffineMap> output_maps;       // per output tensor
};

struct OpNode {
    int id{-1};
    std::string type; // registered op type, e.g. "matmul", "reduce_sum", "custom.foo"
    std::string name;
    std::vector<int> inputs;  // tensor ids
    std::vector<int> outputs; // tensor ids
    OpAttributes attrs;
};

} // namespace mk
