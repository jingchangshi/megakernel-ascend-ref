#include "atrt/graph_cache.h"

namespace mk {

CacheEntry *GraphCache::get(const std::string &key) {
    auto it = map_.find(key);
    if (it == map_.end())
        return nullptr;
    items_.splice(items_.begin(), items_, it->second);
    return &(*items_.begin());
}

void GraphCache::put(const std::string &key, void *payload) {
    auto it = map_.find(key);
    if (it != map_.end()) {
        it->second->payload = payload;
        items_.splice(items_.begin(), items_, it->second);
        return;
    }
    if (items_.size() >= capacity_) {
        auto last = items_.back();
        map_.erase(last.key);
        items_.pop_back();
    }
    items_.push_front(CacheEntry{key, payload});
    map_[key] = items_.begin();
}

} // namespace mk
