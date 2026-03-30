#pragma once

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>

#include "atrt/runtime/launch_plan.h"

namespace mk {

struct CacheEntry {
    std::string key;
    LaunchPlan<> payload;
};

class GraphCache {
public:
    explicit GraphCache(size_t capacity = 64) : capacity_(capacity) {}

    CacheEntry *get(const std::string &key);
    void put(const std::string &key, LaunchPlan<> payload);

private:
    size_t capacity_;
    std::list<CacheEntry> items_;
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> map_;
};

} // namespace mk
