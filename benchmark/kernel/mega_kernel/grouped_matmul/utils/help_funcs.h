#pragma once

#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <ctime>
#include <cstdlib>
#include <cmath>

template <typename T = int32_t>
std::vector<T> GenerateGroupList(uint32_t m, uint32_t problemCnt) {
    std::vector<T> groupList(problemCnt);
    std::srand(std::time(nullptr));
    for (int i = 0; i < problemCnt - 1; ++i){
        groupList[i] = rand() % (m + 1);
    }
    
    // make sure all rows are computed
    groupList[problemCnt - 1] = m;
    std::sort(groupList.begin(), groupList.end());

    return groupList;
}

template <typename T>
void fill_random(std::vector<T> &data, float low = 0.0f, float high = 1.0f){
    for (auto& v : data) {
        float r = low + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (high - low);
        v = static_cast<T>(r);
    }
}

// B矩阵按列存储
template<typename ElementInput, typename ElementGolden, typename ElementGroupList>
void computeGroupedMatmul(
    std::vector<ElementInput> &hostA, std::vector<ElementInput> &hostB, std::vector<ElementGolden> &hostGolden,
    uint32_t m, uint32_t n, uint32_t k,
    std::vector<ElementGroupList> &hostGroupList
){
    size_t inGroupOffsetA = 0;
    size_t inGroupOffsetB = 0;
    size_t inGroupOffsetGolden = 0;
    for(int problemId = 0; problemId < hostGroupList.size(); ++problemId){
        uint32_t currentM = (problemId == 0) ? hostGroupList[problemId] : hostGroupList[problemId] - hostGroupList[problemId - 1];
        for(int i = 0; i < currentM; ++i){
            for(int j = 0; j < n; ++j){
                ElementGolden accumulator = 0;
                for(int kk = 0; kk < k; ++kk){
                    accumulator += (ElementGolden)hostA[inGroupOffsetA + i * k + kk] * (ElementGolden)hostB[inGroupOffsetB + j * k + kk];
                }
                hostGolden[inGroupOffsetGolden + i * n + j] = accumulator;
            }
        }
        inGroupOffsetA += currentM * k;
        inGroupOffsetB += k * n;
        inGroupOffsetGolden += currentM * n;
    }
}

template<class ElementResult, class ElementCompare>
std::vector<uint64_t> CompareData(const std::vector<ElementResult>& result, const std::vector<ElementCompare>& expect,
    uint32_t computeNum, uint32_t validNum)
{
    const uint32_t computeNumThreshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = computeNum < computeNumThreshold ? rtolGeneral : rtolOverThreshold;
    std::vector<uint64_t> errorIndices;
    for (uint64_t i = 0; i < validNum; ++i) {
        ElementCompare actualValue = static_cast<ElementCompare>(result[i]);
        ElementCompare expectValue = expect[i];
        ElementCompare diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            std::cout << "At " << i << " expected: " << expectValue << ", but got: " << actualValue << std::endl;
            errorIndices.push_back(i);
        }
    }
    return errorIndices;
}