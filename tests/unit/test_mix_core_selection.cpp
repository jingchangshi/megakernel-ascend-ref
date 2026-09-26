#include "mix_core_selection.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>

int main() {
    std::mt19937 rng(924);
    // Two schedulers with disjoint ownership. Perturb both Cube and Vector
    // loads between launches, including instant completion on fast groups.
    for (int replay = 0; replay < 1000; ++replay) {
        std::array<uint32_t, 96> loads{};
        std::array<uint64_t, 2> used{};
        std::array<uint32_t, 2> last{31, 31};
        uint64_t all = 0;
        for (int issued = 0; issued < 32; ++issued) {
            for (auto &load : loads) load = rng() % 5;
            int tid = rng() % 2;
            auto select = [&](int owner) {
                return mk::selectMixCore(loads.data(), 32, 2, owner * 16,
                    (owner + 1) * 16, last[owner], used[owner]);
            };
            int cid = select(tid);
            if (cid < 0) { tid = 1 - tid; cid = select(tid); }
            assert(cid >= 0 && cid < 32);
            const uint64_t bit = uint64_t{1} << cid;
            assert(!(all & bit));
            all |= bit;
            used[tid] |= bit;
            last[tid] = cid;
        }
        assert(all == 0xffffffffULL);
        for (int tid = 0; tid < 2; ++tid)
            assert(mk::selectMixCore(loads.data(), 32, 2, tid * 16,
                (tid + 1) * 16, last[tid], used[tid]) == -1);
    }
    // A paired Vector backlog matters even when its Cube is idle.
    std::array<uint32_t, 96> loads{};
    loads[32] = 5;
    assert(mk::selectMixCore(loads.data(), 32, 2, 0, 16, 31) == 1);
    assert(mk::selectMixCore(loads.data(), 32, 2, 0, 16, 31, 0xfffe) == 0);
    assert(mk::selectMixCore(loads.data(), 32, 2, 0, 0, 0) == -1);
    // A64 boundary: avoid a 32-bit mask truncating the upper core groups.
    std::array<uint32_t, 192> wide{};
    assert(mk::selectMixCore(wide.data(), 64, 2, 32, 64, 63,
                            ~(uint64_t{1} << 63)) == 63);
    std::cout << "PASS: full-width MIX uses each core once across 1000 replay simulations\n";
}
