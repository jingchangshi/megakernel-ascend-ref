#define MK_UNIT_TEST_CACHE_HOOK 1
#include "common/cache_ops.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace mk::cache {
static std::vector<const char *> g_events;
static size_t g_civacCount = 0;
static size_t g_dsbCount = 0;
static size_t g_dmbCount = 0;

void record_cache_civac(const void *addr, size_t len) {
    (void)addr;
    (void)len;
    g_civacCount++;
    g_events.push_back("civac");
}
void record_dsb_sy() {
    g_dsbCount++;
    g_events.push_back("dsb_sy");
}
void record_dmb_sy() {
    g_dmbCount++;
    g_events.push_back("dmb_sy");
}
} // namespace mk::cache

int main() {
    alignas(64) uint8_t buf[128] = {0};
    mk::cache::g_events.clear();
    mk::cache::civac_range(buf, 64);
    assert(mk::cache::g_civacCount == 1);
    assert(mk::cache::g_dsbCount == 1);
    assert(mk::cache::g_events.size() == 2);
    assert(std::string(mk::cache::g_events[0]) == "civac");
    assert(std::string(mk::cache::g_events[1]) == "dsb_sy");

    mk::cache::g_events.clear();
    mk::cache::civac_range(buf + 60, 16); // spans 2 cache lines (offset 0 and 64)
    assert(mk::cache::g_civacCount == 2);
    assert(mk::cache::g_dsbCount == 2);
    assert(mk::cache::g_events.size() == 2);

    mk::cache::dmb_sy();
    assert(mk::cache::g_dmbCount == 1);
    std::printf("[PASS] test_aicpu_ordering_contract: civac+dsb_sy and dmb_sy ordering verified\n");
    return 0;
}
