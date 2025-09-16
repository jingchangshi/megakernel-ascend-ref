#pragma once

#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <fstream>

#include "fp16_t.h"
using fp16_t = op::fp16_t;

template<class ElementResult, class ElementCompare>
bool CompareData(const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect,
                                  uint32_t M, uint32_t N, uint32_t K, const std::vector<ElementResult> &X)
{
    bool success = true;
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = K < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    for (uint64_t i = 0; i < result.size(); ++i) {
        float actualValue = static_cast<float>(result[i]);
        float expectValue = static_cast<float>(expect[i]);
        float diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            success = false;
            std::cout << "  Mismatch at (" << i / N
                      << "," << i % N << ") idx=" << i
                      << "  got=" << static_cast<float>(actualValue)
                      << "  ref=" << static_cast<float>(expectValue)
                      << "  |diff|=" << static_cast<float>(diff)
                      << "  X=" << static_cast<float>(X[i])
                      << "  rtol=" << rtol << "\n";
        }
    }
    return success;
}