#pragma once

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>

namespace mk {

struct CacheEntry {
    std::string key;
    void *payload{nullptr}; // opaque
};

class GraphCache {
public:
    explicit GraphCache(size_t capacity = 64) : capacity_(capacity) {}

    CacheEntry *get(const std::string &key);
    void put(const std::string &key, void *payload);

private:
    size_t capacity_;
    std::list<CacheEntry> items_;
    std::unordered_map<std::string, std::list<CacheEntry>::iterator> map_;
};

} // namespace mk
