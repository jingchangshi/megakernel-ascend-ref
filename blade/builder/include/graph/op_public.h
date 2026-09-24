#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "common/types.h"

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

struct OpNode {
    int id{-1};
    std::string type; // registered op type, e.g. "matmul", "reduce_sum", "custom.foo"
    std::string name;
    std::vector<int> inputs;  // tensor ids
    std::vector<Shape> inputShapes; // logical shape seen by each input use
    std::vector<int> outputs; // tensor ids
    std::vector<int> workspaces; // hidden tensor ids, bound after outputs
    OpAttributes attrs;
    bool coarse; // 粗粒度
    bool skipPreDispatch; // 是否跳过细粒度预下发
    bool inlineSync;      // syncCounter 是否下沉到算子 _impl 内部 (MK_SYNC_WAIT)
    std::vector<int> dependOpsId; // 当前op依赖的op
    std::vector<int> dependedOpsId; // 依赖当前op的op
};

} // namespace mk
