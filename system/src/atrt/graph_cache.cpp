#include "atrt/graph_cache.h"

namespace mk {

CacheEntry *GraphCache::get(const std::string &key) {
    auto it = map_.find(key);
    if (it == map_.end())
        return nullptr;
    items_.splice(items_.begin(), items_, it->second);
    return &(*items_.begin());
}

void GraphCache::put(const std::string &key, LaunchPlan<> payload) {
    if (capacity_ == 0) {
        return;
    }
    auto it = map_.find(key);
    if (it != map_.end()) {
        it->second->payload = std::move(payload);
        items_.splice(items_.begin(), items_, it->second);
        return;
    }
    if (items_.size() >= capacity_) {
        map_.erase(items_.back().key);
        items_.pop_back();
    }
    items_.push_front(CacheEntry{key, std::move(payload)});
    map_[key] = items_.begin();
}

} // namespace mk
