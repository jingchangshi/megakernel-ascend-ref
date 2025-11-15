#pragma once

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <set>
#include <memory>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <queue>
#include <numeric>
#include <cctype>
#include <sstream>

#include "data_pack.h"

#include "megakernel.h"

#ifdef DEBUG
    #define DEBUG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)
#else
    #define DEBUG_PRINT(fmt, ...)
#endif

// ===== Op types =====
enum class OpType {
    MATMUL,
    ELEMENTWISE,
    SWIGLU,
    MoeInitRouting,
    GROUPEDMATMUL,
    UNKNOWN
};

inline std::string opTypeToString(OpType type) {
    switch (type) {
        case OpType::MATMUL:     return "matmul";
        case OpType::ELEMENTWISE:return "elementwise";
        case OpType::SWIGLU:     return "swiglu";
        case OpType::MoeInitRouting:    return "MoeInitRouting";
        default:                 return "unknown";
    }
}

/**
 * @brief 表示一个Tile的范围
 *
 * 支持与同一个tensor，不同shape下的overlap
 */
struct TileRegion {
    std::vector<std::pair<int, int>> ranges; // [start, end) for each dimension
    std::vector<int> dims;                   // dimension sizes

    TileRegion(std::vector<int> &dims_){
        ranges.resize(dims_.size());
        for(int i = 0; i < dims_.size(); i++){
            ranges[i] = {0, dims_[i]};
        }
        dims = dims_;
    }

    TileRegion(std::vector<int> upperbound, std::vector<int> &dims_){
        ranges.resize(dims_.size());
        for(int i=0; i<dims_.size(); ++i){
            ranges[i] = {0, upperbound[i]};
        }
        dims = dims_;
    }

    TileRegion(std::vector<std::pair<int, int>> ranges_, std::vector<int> &dims_){
        ranges.resize(dims_.size());
        for(int i=0; i<dims_.size(); ++i){
            ranges[i] = ranges_[i];
        }
        dims = dims_;
    }

    TileRegion(int mStart, int mEnd, int nStart, int nEnd, int M, int N){
        ranges.resize(2);
        dims.resize(2);
        ranges[0].first = mStart;
        ranges[0].second = mEnd;
        ranges[1].first = nStart;
        ranges[1].second = nEnd;
        dims[0] = M; dims[1] = N;
    }

    bool overlaps(const TileRegion& other) const
    {
        // 同一个tensor在不同的算子里可能呈现不同的shape，需要提前判断一下
        size_t total_size1 = std::accumulate(dims.begin(), dims.end(),
                                             1ULL, std::multiplies<size_t>());
        size_t total_size2 = std::accumulate(other.dims.begin(), other.dims.end(),
                                             1ULL, std::multiplies<size_t>());
        if (total_size1 != total_size2) {
            return false;
        }

        if (dims == other.dims) {
            // 如果维度相同，直接比较tiles的每个维度是否相同
            for (size_t i = 0; i < dims.size(); i++) {
                if (ranges[i].second <= other.ranges[i].first ||
                    other.ranges[i].second <= ranges[i].first) {
                    return false;
                }
            }
            return true;
        }

        if (dims.size() == 1) {
            return check1DOverlap(ranges[0].first, ranges[1].second, other);
        }
        if (other.dims.size() == 1) {
            return check1DOverlap(other.ranges[0].first, other.ranges[0].second, *this);
        }

        auto intervals1 = toLinearIntervals();
        auto intervals2 = other.toLinearIntervals();
        return intervalsOverlap(intervals1, intervals2);
    }

private:
    static bool check1DOverlap(int start, int end, const TileRegion& multi)
    {
        auto intervals = multi.toLinearIntervals();

        for (const auto& interval : intervals) {
            if (static_cast<size_t>(start) < interval.second &&
                interval.first < static_cast<size_t>(end)) {
                return true;
            }
        }
        return false;
    }

    std::vector<std::pair<size_t, size_t>> toLinearIntervals() const
    {
        std::vector<std::pair<size_t, size_t>> intervals;

        std::vector<size_t> strides(dims.size());
        strides.back() = 1;
        for (int i = dims.size() - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * dims[i + 1];
        }

        generateIntervals(0, 0, strides, intervals);

        return intervals;
    }

    void generateIntervals(size_t dim_idx, size_t base_offset,
                            const std::vector<size_t>& strides,
                            std::vector<std::pair<size_t, size_t>>& intervals) const
    {
        if (dim_idx == dims.size() - 1) {
            size_t start = base_offset + ranges[dim_idx].first * strides[dim_idx];
            size_t end = base_offset + ranges[dim_idx].second * strides[dim_idx];
            intervals.push_back({start, end});
        } else {
            for (int idx = ranges[dim_idx].first; idx < ranges[dim_idx].second; ++idx) {
                size_t offset = base_offset + idx * strides[dim_idx];
                generateIntervals(dim_idx + 1, offset, strides, intervals);
            }
        }
    }

    static bool intervalsOverlap(const std::vector<std::pair<size_t, size_t>>& intervals1,
                                const std::vector<std::pair<size_t, size_t>>& intervals2)
    {
        size_t i = 0, j = 0;

        while (i < intervals1.size() && j < intervals2.size()) {
            if (intervals1[i].first < intervals2[j].second && 
                intervals2[j].first < intervals1[i].second) {
                return true;
            }
            
            if (intervals1[i].second <= intervals2[j].second) {
                i++;
            } else {
                j++;
            }
        }
        
        return false;
    }
};

struct TileInfo {
    std::vector<int> tileSizes;
    
    TileInfo(int h, int w) : tileSizes({h, w}) {}
    TileInfo(const std::vector<int>& sizes) : tileSizes(sizes) {}
    
    int tileHeight() const { return tileSizes.size() >= 2 ? tileSizes[tileSizes.size()-2] : 1; }
    int tileWidth() const { return tileSizes.size() >= 1 ? tileSizes[tileSizes.size()-1] : 1; }
};

// ===== CSR Graph =====
struct CSRDependencyGraph {
    std::vector<int> row_ptr;
    std::vector<int> col_indices;
    int num_tiles = 0;

    void initialize(int n) {
        num_tiles = n;
        row_ptr.assign(n + 1, 0);
        col_indices.clear();
    }
    
    std::vector<int> getDependents(int tile_index) const {
        if (tile_index < 0 || tile_index >= num_tiles) return {};
        int start = row_ptr[tile_index];
        int end = row_ptr[tile_index + 1];
        std::vector<int> ret;
        ret.reserve(end - start);
        for (int i = start; i < end; ++i)
            ret.push_back(col_indices[i]);
        return ret;
    }
    
    void printGraph() const {
        std::cout << "=== CSR Dependency Graph ===" << std::endl;
        for (int i = 0; i < num_tiles; ++i) {
            std::cout << "Tile " << i << " -> ";
            for (int j = row_ptr[i]; j < row_ptr[i + 1]; ++j) {
                if (j > row_ptr[i]) std::cout << ", ";
                std::cout << col_indices[j];
            }
            std::cout << std::endl;
        }
    }
};

// ===== InputNode =====
class InputNode {
public:
    std::string name;
    std::vector<int> shape;
    void* data_ptr;
    
    InputNode(const std::string& name_, const std::vector<int>& shape_)
        : name(name_), shape(shape_), data_ptr(nullptr) {}
    
    InputNode(uint32_t layerId, void* data_ptr_, const std::vector<int>& shape_)
        : shape(shape_), data_ptr(data_ptr_) {
            name = std::to_string(reinterpret_cast<uintptr_t>(data_ptr_)) + std::to_string(layerId);
        }
    
    std::string getIdentifier() const { return name; }
};

// ===== OpNode =====
class OpNode {
public:
    int opId;
    std::vector<std::string> outputs;
    OpType opType;
    std::vector<std::string> inputs;
    std::vector<std::vector<int>> outputShapes;
    std::vector<TileInfo> tileInfos;
    int tileNum;
    const char* kernel_name;
    const char* obj_name;
    void* args;
    size_t args_size;
    int ktype; //kernel type 0:cube 1:vec 2:mix

    // debug用
    // 单输出 指定OpType
    OpNode(const std::string& outputName, OpType type,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape, const TileInfo& tileInfo)
        : opId(-1), outputs({outputName}), opType(type), inputs(inputs),
          outputShapes({shape}), tileInfos({tileInfo}) {}
    
    // 单输出 不指定OpType
    OpNode(const std::string& outputName, const std::vector<std::string>& inputs,
           const std::vector<int>& shape, const TileInfo& tileInfo)
        : OpNode(outputName, OpType::UNKNOWN, inputs, shape, tileInfo) {}

    // 多输出 指定OpType
    OpNode(const std::vector<std::string>& outputNames, OpType type,
           const std::vector<std::string>& inputs,
           const std::vector<std::vector<int>>& shapes,
           const std::vector<TileInfo>& tileInfos)
        : opId(-1), outputs(outputNames), opType(type), inputs(inputs),
          outputShapes(shapes), tileInfos(tileInfos) {
        assert(outputs.size() == outputShapes.size());
        assert(outputs.size() == tileInfos.size());
    }

    // 多输出 不指定OpType
    OpNode(const std::vector<std::string>& outputNames,
           const std::vector<std::string>& inputs,
           const std::vector<std::vector<int>>& shapes,
           const std::vector<TileInfo>& tileInfos)
        : OpNode(outputNames, OpType::UNKNOWN, inputs, shapes, tileInfos) {}

    // 单输出 指定OpType
    OpNode(void* outputAddr, OpType type, const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape, const TileInfo& tileInfo)
        : opId(-1), opType(type), outputShapes({shape}), tileInfos({tileInfo}) {
        outputs = {std::to_string(reinterpret_cast<uintptr_t>(outputAddr))};
        for(auto &i : inputsAddr) {
            inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
        }
    }

    // 单输出 不指定OpType
    OpNode(void* outputAddr, const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape, const TileInfo& tileInfo)
        : OpNode(outputAddr, OpType::UNKNOWN, inputsAddr, shape, tileInfo) {}
    
    // 多输出 指定OpType
    OpNode(const std::vector<void*>& outputAddrs, OpType type,
           const std::vector<void*>& inputsAddr,
           const std::vector<std::vector<int>>& shapes,
           const std::vector<TileInfo>& tileInfos)
        : opId(-1), opType(type), outputShapes(shapes), tileInfos(tileInfos) {
        assert(outputAddrs.size() == outputShapes.size());
        assert(outputAddrs.size() == tileInfos.size());
        
        for(auto &o : outputAddrs){
            outputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(o)));
        }
        for(auto &i : inputsAddr){
            inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
        }
    }

    // 多输出 不指定OpType
    OpNode(const std::vector<void*>& outputAddrs, const std::vector<void*>& inputsAddr,
           const std::vector<std::vector<int>>& shapes,
           const std::vector<TileInfo>& tileInfos)
        : OpNode(outputAddrs, OpType::UNKNOWN, inputsAddr, shapes, tileInfos) {}

    // 多输出 不指定OpType 提供kernel信息
    OpNode(const std::vector<void*>& outputAddrs, const std::vector<void*>& inputsAddr,
           const std::vector<std::vector<int>>& shapes,
           const std::vector<TileInfo>& tileInfos,
           const char* kernel_name_, const char* obj_name_,
           void* args_, size_t args_size_, int ktype_)
        : opId(-1), opType(OpType::UNKNOWN), outputShapes(shapes), tileInfos(tileInfos){

        for(auto &o : outputAddrs){
            outputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(o)));
        }
        for(auto &i : inputsAddr){
            inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
        }
        kernel_name = kernel_name_;
        obj_name = obj_name_;
        args = args_;
        args_size = args_size_;
        ktype = ktype_;
    }
    // 多输出 不指定OpType 提供kernel信息  ---  tileInfo改造
    OpNode(uint32_t layerId, const std::vector<void*>& outputAddrs, const std::vector<void*>& inputsAddr,
           const std::vector<std::vector<int>>& shapes,
           const int tileNum_,
           const char* kernel_name_, const char* obj_name_,
           void* args_, size_t args_size_, int ktype_)
        : opId(-1), opType(OpType::UNKNOWN), outputShapes(shapes), tileNum(tileNum_){

        for(auto &o : outputAddrs){
            outputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(o)) + std::to_string(layerId));
        }
        for(auto &i : inputsAddr){
            inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)) + std::to_string(layerId));
        }
        kernel_name = kernel_name_;
        obj_name = obj_name_;
        args = args_;
        args_size = args_size_;
        ktype = ktype_;
    }

    // 多输出 指定OpType 提供kernel信息  ---  tileInfo改造
    OpNode(uint32_t layerId, const std::vector<void*>& outputAddrs, OpType type,
           const std::vector<void*>& inputsAddr,
           const std::vector<std::vector<int>>& shapes,
           const int tileNum_,
           const char* kernel_name_, const char* obj_name_,
           void* args_, size_t args_size_, int ktype_)
        : opId(-1), opType(type), outputShapes(shapes), tileNum(tileNum_){

        for(auto &o : outputAddrs){
            outputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(o)) + std::to_string(layerId));
        }
        for(auto &i : inputsAddr){
            inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)) + std::to_string(layerId));
        }
        kernel_name = kernel_name_;
        obj_name = obj_name_;
        args = args_;
        args_size = args_size_;
        ktype = ktype_;
    }

    size_t getOutputCount() const { return outputs.size(); }
    
    const std::vector<int>& getOutputShape(int outputIndex) const {
        assert(outputIndex >= 0 && outputIndex < (int)outputShapes.size());
        return outputShapes[outputIndex];
    }

    const TileInfo& getTileInfo(int outputIndex) const {
        // assert(outputIndex >= 0 && outputIndex < (int)tileInfos.size());
        return tileInfos[outputIndex];
    }

    const std::string& getOutput(int outputIndex) const {
        assert(outputIndex >= 0 && outputIndex < (int)outputs.size());
        return outputs[outputIndex];
    }

    const std::string& getOutput() const { return getOutput(0); }
    const std::vector<int>& getOutputShape() const { return getOutputShape(0); }
    const TileInfo& getTileInfo() const { return getTileInfo(0); }

    bool isOutputInPlace(int outputIndex) const {
        const std::string& outputName = outputs[outputIndex];
        for (const auto& input : inputs) {
            if (input == outputName) return true;
        }
        return false;
    }
    
    int getInPlaceInputIndex(int outputIndex) const {
        if (!isOutputInPlace(outputIndex)) return -1;
        const std::string& outputName = outputs[outputIndex];
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i] == outputName) return static_cast<int>(i);
        }
        return -1;
    }
    
    bool hasInPlaceOutput() const {
        for (int i = 0; i < (int)outputs.size(); ++i) {
            if (isOutputInPlace(i)) return true;
        }
        return false;
    }
};

// ===== TileOp - 支持多输出 =====
class TileOp {
public:
    int originalOpId; // OpNode(output1, output2)
    std::vector<int> outputIndices;                // 支持多个输出索引
    std::vector<TileRegion> tileRegions;
    std::vector<std::string> originalOutputNames;  // 支持多个输出名称
    OpType opType;
    std::vector<int> inputTileIndices;
    int scoreboardIndex;

    // 多输出构造函数
    TileOp(int originalOpId_,
           const std::vector<int>& outputIndices_,
           const std::vector<std::string>& originalOutputNames_,
           OpType type,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_)
      : originalOpId(originalOpId_), outputIndices(outputIndices_),
        originalOutputNames(originalOutputNames_), opType(type),
        inputTileIndices(std::move(inputTileIndices_)),
        scoreboardIndex(scoreboardIndex_) {
        assert(outputIndices.size() == originalOutputNames.size());
    }

    TileOp(int originalOpId_,
           const std::vector<int>& outputIndices_,
           const std::vector<std::string>& originalOutputNames_,
           OpType type,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_,
           std::vector<TileRegion> tileRegions_)
      : originalOpId(originalOpId_), outputIndices(outputIndices_),
        originalOutputNames(originalOutputNames_), opType(type),
        inputTileIndices(std::move(inputTileIndices_)),
        scoreboardIndex(scoreboardIndex_), tileRegions(tileRegions_) {
        assert(outputIndices.size() == originalOutputNames.size());
    }

    // 单输出构造函数（兼容旧代码）
    TileOp(int originalOpId_,
           int outputIndex_,
           const std::string& originalOutputName_,
           OpType type,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_)
      : TileOp(originalOpId_, std::vector<int>{outputIndex_}, 
               std::vector<std::string>{originalOutputName_}, type,
               inputTileIndices_, scoreboardIndex_) {}

    // 默认outputIndex=0的构造函数
    // TileOp(int originalOpId_,
    //        const std::string& originalOutputName_,
    //        OpType type,
    //        std::vector<int> inputTileIndices_,
    //        int scoreboardIndex_)
    //   : TileOp(originalOpId_, 0, originalOutputName_, type,
    //            inputTileIndices_, scoreboardIndex_) {}
};

// ===== OpGraphTileConverter =====
class OpGraphTileConverter {
private:
    std::vector<std::shared_ptr<OpNode>> opGraphById_;
    int opNum_ = 0;
    std::unordered_map<std::string, std::pair<int, int>> nameToOpOutput_;

    std::vector<std::shared_ptr<InputNode>> inputNodes_;
    std::unordered_map<std::string, int> inputNameToIndex_;

    std::vector<std::shared_ptr<TileOp>> tileOps_;
    
    // 该Op的总tile数
    std::vector<int> tileCountByOpId_;
    std::vector<int> opBaseTileIndex_;
    std::vector<std::pair<int, int>> indexToOpOutput_;  // tileIndex -> (opId, localTileIndex)
    
    std::vector<int> scoreboard_;
    CSRDependencyGraph dependencyGraph_;
    int totalTiles_ = 0;

    // ===== Helper Functions =====
    // std::vector<int> getTileCount(const std::vector<int>& shape, const TileInfo& tileInfo) const {
    //     if (shape.empty()) return {1};
        
    //     size_t dims = shape.size();
    //     std::vector<int> effectiveTileSizes = tileInfo.tileSizes;
        
    //     while (effectiveTileSizes.size() < dims) {
    //         effectiveTileSizes.insert(effectiveTileSizes.begin(), 1);
    //     }
    //     if (effectiveTileSizes.size() > dims) {
    //         effectiveTileSizes = std::vector<int>(
    //             effectiveTileSizes.end() - dims, effectiveTileSizes.end());
    //     }
        
    //     std::vector<int> tileCounts;
    //     for (size_t i = 0; i < dims; ++i) {
    //         int tileCount = (shape[i] + effectiveTileSizes[i] - 1) / effectiveTileSizes[i];
    //         tileCounts.push_back(tileCount);
    //     }
        
    //     return tileCounts;
    // }

    // TileRegion calculateTileRegion(const std::vector<int>& shape, const TileInfo& tileInfo,
    //                                const std::vector<int>& tileCoords) {
    //     if (shape.empty()) return TileRegion();
        
    //     size_t dims = shape.size();
    //     std::vector<int> effectiveTileSizes = tileInfo.tileSizes;
        
    //     while (effectiveTileSizes.size() < dims) {
    //         effectiveTileSizes.insert(effectiveTileSizes.begin(), 1);
    //     }
    //     if (effectiveTileSizes.size() > dims) {
    //         effectiveTileSizes = std::vector<int>(
    //             effectiveTileSizes.end() - dims, effectiveTileSizes.end());
    //     }
        
    //     std::vector<std::pair<int, int>> ranges;
    //     for (size_t i = 0; i < dims; ++i) {
    //         int coord = (i < tileCoords.size()) ? tileCoords[i] : 0;
    //         int start = coord * effectiveTileSizes[i];
    //         int end = std::min(start + effectiveTileSizes[i], shape[i]);
    //         ranges.push_back({start, end});
    //     }
        
    //     return TileRegion(ranges);
    // }

    std::tuple<bool, int, int> resolveInput(const std::string& ref) const {
        auto inputIt = inputNameToIndex_.find(ref);
        if (inputIt != inputNameToIndex_.end()) {
            return {true, inputIt->second, 0};
        }
        
        auto it = nameToOpOutput_.find(ref);
        if (it != nameToOpOutput_.end()) {
            return {false, it->second.first, it->second.second};
        }

        std::cerr << "[OpGraphTileConverter] Unknown input reference: '" << ref << "'\n";
        assert(false && "Unknown input reference");
        return {false, -1, -1};
    }

    std::vector<int> findConsumerTiles(const std::string& tensorName, int currOpId = -1) {
        std::vector<int> consumers;
        
        for (int opId = 0; opId < (int)currOpId; ++opId) {
            const auto& opNode = opGraphById_[opId];
            bool foundConsumer = false;
            
            for (const auto& input : opNode->inputs) {
                if (input == tensorName) {
                    foundConsumer = true;
                    break;
                }
            }
            
            if (foundConsumer) {
                // 添加该op的所有tiles到消费者列表
                int baseIdx = 0;
                for (int i = 0; i < opId; ++i) {
                    baseIdx += tileCountByOpId_[i];
                }
                for (int i = 0; i < tileCountByOpId_[opId]; ++i) {
                    consumers.push_back(baseIdx + i);
                }
            }
        }
        
        return consumers;
    }

    void handleInPlaceMapping(const std::shared_ptr<OpNode>& opNode, int outputIdx) {
        if (opNode->isOutputInPlace(outputIdx)) {
            const std::string& tensorName = opNode->getOutput(outputIdx);
            
            auto inputIt = inputNameToIndex_.find(tensorName);
            if (inputIt != inputNameToIndex_.end()) {
                inputNameToIndex_.erase(inputIt);
                DEBUG_PRINT("Removed tensor '%s' from InputNode mapping due to in-place op %d\n",
                            tensorName.c_str(), opNode->opId);
            }
            
            nameToOpOutput_[tensorName] = {opNode->opId, outputIdx};
            DEBUG_PRINT("Updated in-place tensor '%s' mapping to Op %d, Output %d\n",
                        tensorName.c_str(), opNode->opId, outputIdx);
        }
    }

    // std::vector<std::vector<int>> generateAllTileCoords(const std::vector<int>& tileCounts) {
    //     std::vector<std::vector<int>> allCoords;
        
    //     if (tileCounts.empty()) {
    //         allCoords.push_back({});
    //         return allCoords;
    //     }
        
    //     int totalTiles = 1;
    //     for (int count : tileCounts) {
    //         totalTiles *= count;
    //     }
        
    //     for (int i = 0; i < totalTiles; ++i) {
    //         std::vector<int> coords;
    //         int temp = i;
            
    //         for (int dim = tileCounts.size() - 1; dim >= 0; --dim) {
    //             coords.insert(coords.begin(), temp % tileCounts[dim]);
    //             temp /= tileCounts[dim];
    //         }
            
    //         allCoords.push_back(coords);
    //     }
        
    //     return allCoords;
    // }

    // ===== 核心封装函数：创建Tile并分配索引 =====
    /**
     * 为单个tile分配全局索引并添加到tileOps_
     * @param opNode 当前操作节点
     * @param outputIdx 输出索引
     * @param inputIdxs 输入依赖的tile索引列表
     * @return 分配的全局tile索引
     */
    // int allocateTile(const std::shared_ptr<OpNode>& opNode,
    //                 int outputIdx,
    //                 const std::vector<int>& inputIdxs) {
    //     int globalIdx = totalTiles_++;
        
    //     indexToOpOutput_.push_back({opNode->opId, tileCountByOpId_[opNode->opId]});
    //     tileCountByOpId_[opNode->opId]++;

    //     std::vector<int> uniqInputIdx(inputIdxs.begin(), inputIdxs.end());
    //     std::sort(uniqInputIdx.begin(), uniqInputIdx.end());
    //     uniqInputIdx.erase(std::unique(uniqInputIdx.begin(), uniqInputIdx.end()), uniqInputIdx.end());
        
    //     auto tileOp = std::make_shared<TileOp>(
    //         opNode->opId, outputIdx, opNode->getOutput(outputIdx),
    //         opNode->opType, uniqInputIdx, globalIdx
    //     );
    //     tileOps_.push_back(tileOp);
        
    //     return globalIdx;
    // }

    /**
     * 为多输出tile分配全局索引并添加到tileOps_
     */
    int allocateTile(const std::shared_ptr<OpNode>& opNode,
                               const std::vector<int>& outputIndices,
                               const std::vector<int>& inputIdxs,
                               const std::vector<TileRegion>& tileRegions) {
        int globalIdx = totalTiles_++;
        
        indexToOpOutput_.push_back({opNode->opId, tileCountByOpId_[opNode->opId]});
        tileCountByOpId_[opNode->opId]++;
        
        std::vector<std::string> outputNames;
        for (int idx : outputIndices) {
            outputNames.push_back(opNode->getOutput(idx));
        }

        std::vector<int> uniqInputIdx(inputIdxs.begin(), inputIdxs.end());
        std::sort(uniqInputIdx.begin(), uniqInputIdx.end());
        uniqInputIdx.erase(std::unique(uniqInputIdx.begin(), uniqInputIdx.end()), uniqInputIdx.end());
        
        auto tileOp = std::make_shared<TileOp>(
            opNode->opId, outputIndices, outputNames,
            opNode->opType, uniqInputIdx, globalIdx,
            tileRegions
        );
        tileOps_.push_back(tileOp);
        
        return globalIdx;
    }

    // ===== Process Functions =====
    void processOpOutput(const std::shared_ptr<OpNode>& opNode) {
        switch (opNode->opType) {
            case OpType::MATMUL:
                processMatmulOpOutput(opNode);
                break;
            // case OpType::ELEMENTWISE:
            //     processElementwiseOpOutput(opNode);
            //     break;
            case OpType::SWIGLU:
                processSwiGLUElementwiseOpOutput(opNode);
                break;
            case OpType::MoeInitRouting:
                processMoeInitRoutingOpOutput(opNode);
                break;
            case OpType::GROUPEDMATMUL:
                processGroupedMatmulOpOutput(opNode);
                break;
            default:
                processUnknownOpOutput(opNode);
                break;
        }
    }

    // void processUnknownOpOutput(const std::shared_ptr<OpNode>& opNode) {
    //     auto tileCounts = getTileCount(opNode->getOutputShape(), opNode->getTileInfo());
    //     auto allCoords = generateAllTileCoords(tileCounts);
        
    //     std::vector<int> inPlaceConsumers;
    //     if (opNode->isOutputInPlace(0)) {
    //         const std::string& inPlaceTensorName = opNode->getOutput(0);
    //         inPlaceConsumers = findConsumerTiles(inPlaceTensorName, opNode->opId);
    //     }
        
    //     for (const auto& coords : allCoords) {
    //         std::vector<int> inputIdxs;
    //         if (!inPlaceConsumers.empty()) {
    //             inputIdxs.insert(inputIdxs.end(), inPlaceConsumers.begin(), inPlaceConsumers.end());
    //         }
            
    //         for (const std::string& inputRef : opNode->inputs) {
    //             auto [isInput, inputId, inputOutputIdx] = resolveInput(inputRef);
    //             if (isInput) continue;

    //             int baseIdx = 0;
    //             for (int i = 0; i < inputId; ++i) {
    //                 baseIdx += tileCountByOpId_[i];
    //             }
    //             for (int i = 0; i < tileCountByOpId_[inputId]; ++i) {
    //                 inputIdxs.push_back(baseIdx + i);
    //             }
    //         }

    //         allocateTile(opNode, 0, inputIdxs);
    //     }
    // }

    void processUnknownOpOutput(const std::shared_ptr<OpNode>& opNode) {
        const int numOutputs = static_cast<int>(opNode->getOutputCount());
        const int tileCnt = opNode->tileNum;
        // auto tileCounts = getTileCount(opNode->getOutputShape(0), opNode->getTileInfo(0));
        // auto allCoords = generateAllTileCoords(tileCounts);

        std::vector<int> inPlaceConsumers;
        for (int outIdx = 0; outIdx < numOutputs; ++outIdx) {
            if (opNode->isOutputInPlace(outIdx)) {
                const std::string& name = opNode->getOutput(outIdx);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers.insert(inPlaceConsumers.end(), consumers.begin(), consumers.end());
            }
        }
        std::sort(inPlaceConsumers.begin(), inPlaceConsumers.end());
        inPlaceConsumers.erase(std::unique(inPlaceConsumers.begin(), inPlaceConsumers.end()), inPlaceConsumers.end());

        // for (const auto &coord : allCoords){
        for (int tileIdx = 0; tileIdx < tileCnt; ++tileIdx) {
            std::vector<int> inputIdxs = inPlaceConsumers;

            std::vector<TileRegion> tileRegions;
            tileRegions.reserve(opNode->outputs.size()); // 返回完整的outputs的tensor shape
            for (int i = 0; i < opNode->outputs.size(); i++) {
                tileRegions.push_back(TileRegion(opNode->outputShapes[i]));
            }
            
            for (auto &inputRef: opNode->inputs) {
                auto [isInput, inputId, inputOutputIdx] = resolveInput(inputRef);
                if (isInput) continue;

                int baseIdx = getOpBaseTileIndex(inputId);
                for (int i = 0; i < tileCountByOpId_[inputId]; ++i) {
                    inputIdxs.push_back(baseIdx + i);
                }
            }

            std::vector<int> outputIndices(numOutputs);
            for (int i = 0; i < numOutputs; ++i) {
                outputIndices[i] = i;
            }

            allocateTile(opNode, outputIndices, inputIdxs, tileRegions);
        }
    }

    void processGroupedMatmulOpOutput(const std::shared_ptr<OpNode>& opNode) {
        auto [aIsInput, aId, aOutputIdx] = resolveInput(opNode->inputs[0]);
        auto [bIsInput, bId, bOutputIdx] = resolveInput(opNode->inputs[1]);
        auto [cIsInput, cId, cOutputIdx] = resolveInput(opNode->inputs[2]); // groupList

        auto tileCount = opNode->tileNum;

        struct GroupedMatmulArgs{
            void *A, *B, *C;
            uint64_t M, N, K;
            void* groupList;
            uint64_t TN;
        };

        GroupedMatmulArgs *tileInfo = (GroupedMatmulArgs*)opNode->args;
        int m = tileInfo->M;
        int n = tileInfo->N;
        int k = tileInfo->K;
        int tn = tileInfo->TN;
        int nDimNum = (n + tn - 1) / tn;

        for (int tileIdx = 0; tileIdx < tileCount; tileIdx++){
            std::vector<int> inputIdxs;
            int groupIdx = tileIdx / nDimNum;
            int nIdx     = tileIdx % nDimNum;
            int mStart = groupIdx;
            int mEnd   = groupIdx + 1;
            int nStart = nIdx * tn;
            int nEnd   = std::min(nStart + tn, n);

            std::vector<TileRegion> currTileRegion{TileRegion(mStart, mEnd, nStart, nEnd, m, n)};
            auto requiredATileRegion = TileRegion(mStart, mEnd, 0, k, m, k);
            if(!aIsInput){
                int baseIdx = getOpBaseTileIndex(aId);
                for(auto tid = 0; tid < tileCountByOpId_[aId]; ++tid) {
                    auto &tileOp = tileOps_[baseIdx + tid];
                    auto &tileRegion = tileOp->tileRegions[aOutputIdx];
                    if(tileRegion.overlaps(requiredATileRegion)){
                        inputIdxs.push_back(tileOp->scoreboardIndex);
                        continue;
                    }
                }
            }
            auto requiredBTileRegion = TileRegion(0, k, groupIdx * n + nStart, groupIdx * n + nEnd, k, tileCount * n);
            if(!bIsInput){
                int baseIdx = getOpBaseTileIndex(bId);
                for(auto tid = 0; tid < tileCountByOpId_[bId]; ++tid) {
                    auto &tileOp = tileOps_[baseIdx + tid];
                    auto &tileRegion = tileOp->tileRegions[bOutputIdx];
                    if(tileRegion.overlaps(requiredBTileRegion)){
                        inputIdxs.push_back(tileOp->scoreboardIndex);
                        continue;
                    }
                }
            }
            if(!cIsInput){
                int baseIdx = getOpBaseTileIndex(cId);
                for(auto tid = 0; tid < tileCountByOpId_[cId]; ++tid){
                    // TODO: 细粒度tile构建
                    inputIdxs.push_back(baseIdx + tid);
                }
            }
            allocateTile(opNode, {0}, inputIdxs, currTileRegion);
        }
    }

    void processMatmulOpOutput(const std::shared_ptr<OpNode>& opNode) {
        
        auto [aIsInput, aId, aOutputIdx] = resolveInput(opNode->inputs[0]);
        auto [bIsInput, bId, bOutputIdx] = resolveInput(opNode->inputs[1]);
        
        auto tileCount = opNode->tileNum;

        struct MatmulArgs{
            void *A, *B, *C;
            uint64_t M, N, K;
            uint64_t TM, TN;
        };

        MatmulArgs *tileInfo = (MatmulArgs *)opNode->args;
        int m = tileInfo->M;
        int n = tileInfo->N;
        int k = tileInfo->K;
        int tm = tileInfo->TM;
        int tn = tileInfo->TN;
        int tilePerRow = (m + tm - 1) / tm;
        int tilePerCol = (n + tn - 1) / tn;

        for (int tileIdx = 0; tileIdx < tileCount; tileIdx++) {
            std::vector<int> inputIdxs; // dependent tile index (globalIdx)
            // compute tileRegion
            int rowIdx = tileIdx / tilePerCol;
            int colIdx = tileIdx % tilePerCol;
            int mStart = rowIdx * tm;
            int mEnd   = std::min((rowIdx + 1) * tm, m);
            int nStart = colIdx * tn;
            int nEnd   = std::min((colIdx + 1) * tn, n);
            std::vector<TileRegion> currTileRegion{TileRegion(mStart, mEnd, nStart, nEnd, m, n)};
            // get requiredInputTileRegion
            auto requiredATileRegion = TileRegion(mStart, mEnd, 0, k, m, k);
            if(!aIsInput){
                int baseIdx = getOpBaseTileIndex(aId);
                for(auto tid = 0; tid < tileCountByOpId_[aId]; ++tid){
                    auto &tileOp = tileOps_[baseIdx + tid];
                    auto &tileRegion = tileOp->tileRegions[aOutputIdx];
                    if(tileRegion.overlaps(requiredATileRegion)){
                        inputIdxs.push_back(tileOp->scoreboardIndex);
                        continue;
                    }
                }
            }
            auto requiredBTileRegion = TileRegion(0, k, nStart, nEnd, k, n);
            if(!bIsInput){
                int baseIdx = getOpBaseTileIndex(bId);
                for(auto tid = 0; tid < tileCountByOpId_[bId]; ++tid){
                    auto &tileOp = tileOps_[baseIdx + tid];
                    auto &tileRegion = tileOp->tileRegions[bOutputIdx];
                    if(tileRegion.overlaps(requiredBTileRegion)){
                        inputIdxs.push_back(tileOp->scoreboardIndex);
                        continue;
                    }
                }
            }
            allocateTile(opNode, {0}, inputIdxs, currTileRegion);
        }

        // for (const auto& coords : allCoords) {
        //     TileRegion outputRegion = calculateTileRegion(
        //         opNode->getOutputShape(), opNode->getTileInfo(), coords);

        //     std::vector<int> inputIdxs;
        //     if (!inPlaceConsumers.empty()) {
        //         inputIdxs.insert(inputIdxs.end(), inPlaceConsumers.begin(), inPlaceConsumers.end());
        //     }

        //     if (!aIsInput) {
        //         int baseIdx = getOpBaseTileIndex(aId);
                
        //         auto aTileCounts = getTileCount(aShape, aTileInfo);
        //         auto aAllCoords = generateAllTileCoords(aTileCounts);
                
        //         for (size_t i = 0; i < aAllCoords.size(); ++i) {
        //             TileRegion aRegion = calculateTileRegion(aShape, aTileInfo, aAllCoords[i]);
        //             if (aRegion.ranges.size() >= 2 && outputRegion.ranges.size() >= 2) {
        //                 size_t rowDim = aRegion.ranges.size() - 2;
        //                 if (aRegion.ranges[rowDim].first < outputRegion.ranges[rowDim].second && 
        //                     aRegion.ranges[rowDim].second > outputRegion.ranges[rowDim].first) {
        //                     inputIdxs.push_back(baseIdx + i);
        //                 }
        //             }
        //         }
        //     }
            
        //     if (!bIsInput) {
        //         int baseIdx = getOpBaseTileIndex(bId);
                
        //         auto bTileCounts = getTileCount(bShape, bTileInfo);
        //         auto bAllCoords = generateAllTileCoords(bTileCounts);
                
        //         for (size_t i = 0; i < bAllCoords.size(); ++i) {
        //             TileRegion bRegion = calculateTileRegion(bShape, bTileInfo, bAllCoords[i]);
        //             if (bRegion.ranges.size() >= 1 && outputRegion.ranges.size() >= 1) {
        //                 size_t colDim = bRegion.ranges.size() - 1;
        //                 if (bRegion.ranges[colDim].first < outputRegion.ranges[colDim].second && 
        //                     bRegion.ranges[colDim].second > outputRegion.ranges[colDim].first) {
        //                     inputIdxs.push_back(baseIdx + i);
        //                 }
        //             }
        //         }
        //     }

        //     allocateTile(opNode, 0, inputIdxs);
        // }
    }

    // TODO: !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    // TODO: !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    // TODO: This function is not used currently
    // TODO: will change the function later!
    // void processElementwiseOpOutput(const std::shared_ptr<OpNode>& opNode) {
    //     assert(opNode->outputs.size() == 1 && "Elementwise operation must have exactly 1 output");

    //     auto tileCounts = getTileCount(opNode->getOutputShape(), opNode->getTileInfo());
    //     auto allCoords = generateAllTileCoords(tileCounts);
        
    //     std::vector<int> inPlaceConsumers;
    //     if (opNode->isOutputInPlace(0)) {
    //         const std::string& inPlaceTensorName = opNode->getOutput(0);
    //         inPlaceConsumers = findConsumerTiles(inPlaceTensorName, opNode->opId);
    //     }
        
    //     for (const auto& coords : allCoords) {
    //         TileRegion outputRegion = calculateTileRegion(
    //             opNode->getOutputShape(), opNode->getTileInfo(), coords);

    //         std::vector<int> inputIdxs;
    //         if (!inPlaceConsumers.empty()) {
    //             inputIdxs.insert(inputIdxs.end(), inPlaceConsumers.begin(), inPlaceConsumers.end());
    //         }
            
    //         for (const std::string& inputRef : opNode->inputs) {
    //             // 是否是weight，生产输入Tensor的Op，Op的第几个Output
    //             auto [isInput, inputOpId, inputOpOutputIdx] = resolveInput(inputRef);
    //             if (isInput) continue;

    //             int baseIdx = getOpBaseTileIndex(inputOpId);
                
    //             auto inputNode = opGraphById_[inputOpId];
    //             auto inputTileCounts = getTileCount(
    //                 inputNode->getOutputShape(inputOutputIdx),
    //                 inputNode->getTileInfo(inputOutputIdx));
    //             auto inputAllCoords = generateAllTileCoords(inputTileCounts);
                
    //             for (size_t i = 0; i < inputAllCoords.size(); ++i) {
    //                 TileRegion inReg = calculateTileRegion(
    //                     inputNode->getOutputShape(inputOutputIdx),
    //                     inputNode->getTileInfo(inputOutputIdx),
    //                     inputAllCoords[i]);
    //                 if (inReg.overlaps(outputRegion)) {
    //                     inputIdxs.push_back(baseIdx + i);
    //                 }
    //             }
    //         }

    //         allocateTile(opNode, 0, inputIdxs);
    //     }
    // }

    void processSwiGLUElementwiseOpOutput(const std::shared_ptr<OpNode>& opNode) {

        auto [inputIsInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[0]);

        auto tileCount = opNode->tileNum;

        struct SwiGluForwardTilingData {
            void *inData;
            void *outData;
            uint32_t rowLen; // 行数
            uint32_t colLen; // 列数, 输入x的一半
            uint32_t rowLenPerTile; // 每Tile处理行数
            uint32_t colLenPerTile; // 每Tile处理列数
            uint32_t tileNumPerLine; // 用于一行多Tile处理情况，处理每行的核数
            uint16_t basicRowLen; // 每次计算的行数
            uint16_t basicColLen; // 每次计算的列数，是32B对齐
            uint16_t dataType;
        };

        SwiGluForwardTilingData *tileInfo = (SwiGluForwardTilingData*)opNode->args;

        uint32_t rowLen = tileInfo->rowLen;
        uint32_t colLen = tileInfo->colLen;
        uint32_t rowLenPerTile = tileInfo->rowLenPerTile;
        uint32_t colLenPerTile = tileInfo->colLenPerTile;
        uint32_t tilePerRow = (rowLen + rowLenPerTile - 1) / rowLenPerTile;
        uint32_t tilePerCol = (colLen + colLenPerTile - 1) / colLenPerTile;

        for(int tileIdx = 0; tileIdx < tileCount; tileIdx++){
            std::vector<int> inputIdxs;
            int rowIdx = tileIdx / tilePerCol;
            int colIdx = tileIdx % tilePerCol;
            int mStart = rowIdx * rowLenPerTile;
            int mEnd   = std::min((rowIdx + 1) * rowLenPerTile, rowLen);
            int nStart = colIdx * colLenPerTile;
            int nEnd   = std::min((colIdx + 1) * colLenPerTile, colLen);
            std::vector<TileRegion> currTileRegion{TileRegion(mStart, mEnd, nStart, nEnd, rowLen, colLen)};
            std::vector<TileRegion> requiredTileRegions = {
                TileRegion(mStart, mEnd, nStart, nEnd, rowLen, colLen * 2),
                TileRegion(mStart, mEnd, nStart + colLen, nEnd + colLen, rowLen, colLen * 2)
            };
            int baseIdx = getOpBaseTileIndex(inputId);
            for(auto tid = 0; tid < tileCountByOpId_[inputId]; tid++){
                auto &tileOp = tileOps_[baseIdx + tid];
                auto tileRegion = tileOp->tileRegions[inputOutputIdx];
                for(auto &requiredTileRegion: requiredTileRegions){
                    if(requiredTileRegion.overlaps(tileRegion)){
                        inputIdxs.push_back(tileOp->scoreboardIndex);
                        break;
                    }
                }
            }
            allocateTile(opNode, {0}, inputIdxs, currTileRegion);
        }
        


        // assert(inputShape[1] == 2 * opNode->getOutputShape()[1] &&
        //     "Swiglu operation requires input shape to be twice the output shape");
        
        // std::vector<int> inPlaceConsumers;
        // if (opNode->isOutputInPlace(0)) {
        //     const std::string& inPlaceTensorName = opNode->getOutput(0);
        //     inPlaceConsumers = findConsumerTiles(inPlaceTensorName, opNode->opId);
        // }

        // for (const auto& coords : allCoords) {
        //     TileRegion outputRegion = calculateTileRegion(
        //         opNode->getOutputShape(), opNode->getTileInfo(), coords);

        //     std::vector<int> inputIdxs;
        //     if (!inPlaceConsumers.empty()) {
        //         inputIdxs.insert(inputIdxs.end(), inPlaceConsumers.begin(), inPlaceConsumers.end());
        //     }

        //     if (!inputIsInput) {
        //         int baseIdx = getOpBaseTileIndex(inputId);
                
        //         auto inputTileCounts = getTileCount(inputShape, inputTileInfo);
        //         auto inputAllCoords = generateAllTileCoords(inputTileCounts);
                
        //         for (size_t i = 0; i < inputAllCoords.size(); ++i) {
        //             TileRegion inReg = calculateTileRegion(inputShape, inputTileInfo, inputAllCoords[i]);
        //             if (inReg.ranges.size() >= 1 && inReg.ranges.back().first >= opNode->getOutputShape()[1]) {
        //                 TileRegion adjustedReg = inReg;
        //                 adjustedReg.ranges.back().first -= opNode->getOutputShape()[1];
        //                 adjustedReg.ranges.back().second -= opNode->getOutputShape()[1];
                        
        //                 if (adjustedReg.overlaps(outputRegion)){
        //                     inputIdxs.push_back(baseIdx + i);
        //                 }
        //             }
        //         }
        //     }

        //     allocateTile(opNode, 0, inputIdxs);
        // }
    }

    void processMoeInitRoutingOpOutput(const std::shared_ptr<OpNode>& opNode){
        assert(opNode->outputs.size() == 3 && "InitRouting operation must have exactly 1 output");
        assert(opNode->inputs.size() == 3 && "InitRouting should only have exactly 1 input");
        /*
        此时args类型为MoeInitRoutingTilingData
        struct MoeInitRoutingTilingData {
            int64_t coreNum = 0;
            int64_t n = 0;
            int64_t cols = 0;
            int64_t k = 0;
            VBSComputeTilingData vbsComputeParamsOp;
            VMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
            SortOutComputeTilingData sortOutComputeParamsOp;
            GatherOutComputeTilingData srcToDstComputeParamsOp;
            GatherOutComputeTilingData gatherOutComputeParamsOp;
            int64_t tilingkey = 0;
        };

        MoeInitRouting共有三个输入： x, rowIdx, expertIdx
        共有三个输出              ： expandedX, expandedRowIdx, expandedExpertIdx
        算子内部分为三个阶段：
        1. sort  这一阶段会接受输入 expertIdx, rowIdx，并计算得到输出 expandedExpertIdx
            1.1. blocksort 依赖输入 expertIdx, rowIdx
            1.2. mergesort 依赖子阶段1和子阶段2的输出结果，进行merge，直到剩余blockNum<=4为止
            1.3. 最后一轮mergesort+copyout tile数量为1，进行最后一轮merge，并将sort计算结果copyout到expandedExpertIdx

        2. srcTodst  这一阶段会接受阶段1的计算结果 expanededDstToSrcRow（从workspace中获取）作为输入，并计算得到输出 expandedRowIdx

        3. gatherout  这一阶段会接受原始输入x 和阶段2的计算结果 expandedRowIdx 作为输入，并计算得到输出 expandedX

    
        */
        const int VBSTilingNum = 10;
        const int VMSTilingNum = 1;
        const int SortOutTilingNum = 1;
        const int GatherOutTilingNum = 16;
        int64_t *ptr0 = (int64_t*)opNode->args;
        int64_t *ptr1 = ptr0 + 12;                               //vbsComputeParamsOp
        int64_t *ptr2 = ptr1 + VBSTilingNum;                    //vmsMiddleComputeParamsOp
        int64_t *ptr3 = ptr2 + VMSTilingNum;                    //sortOutComputeParamsOp
        int64_t *ptr4 = ptr3 + SortOutTilingNum;                //srcToDstComputeParamsOp
        int64_t *ptr5 = ptr4 + GatherOutTilingNum;              //gatherOutComputeParamsOp
        int64_t tilingkey = *(ptr5 + GatherOutTilingNum);

        const int numOutputs = static_cast<int>(opNode->getOutputCount());


        if(tilingkey == 0){
            /*
            所有tile都会做sort和srcTodst，但只有tile0会把sort和srcTodst的结果copy out
            只根据第三阶段gatherout部分做tile切分
            所有tile依赖完整三个输入
            */
            std::vector<int> inPlaceConsumers;
            for (int outIdx = 0; outIdx < numOutputs; ++outIdx) {
                if (opNode->isOutputInPlace(outIdx)) {
                    const std::string& name = opNode->getOutput(outIdx);
                    auto consumers = findConsumerTiles(name, opNode->opId);
                    inPlaceConsumers.insert(inPlaceConsumers.end(), consumers.begin(), consumers.end());
                }
            }

            for(int i=0; i<*ptr5; ++i){// gatherOut->needCoreNum个tile
                std::vector<TileRegion> tileRegions;
                tileRegions.reserve(opNode->outputs.size());
                for (int j = 0; j < opNode->outputs.size(); j++) {
                    tileRegions.push_back(TileRegion(opNode->outputShapes[j]));
                }
                std::vector<int> InputIdxs = inPlaceConsumers;
                for(int idx=0; idx<opNode->inputs.size(); ++idx){
                    auto [isInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[idx]);
                    if(isInput)continue;
                    int baseIdx = getOpBaseTileIndex(inputId);
                    for(int j=0; j<tileCountByOpId_[inputId]; ++j){
                        InputIdxs.push_back(baseIdx + j);
                    }
                }

                if(i == 0){
                    allocateTile(opNode, {0,1,2}, InputIdxs, tileRegions);
                }
                else {
                    allocateTile(opNode, {0}, InputIdxs, tileRegions);
                }
            }
        }
        else if(tilingkey == 1 || tilingkey == 3){
            /*
            第一阶段1个tile做整个sort，依赖输入2/3
            第二阶段正常做tile切分，只依赖第一阶段的计算结果
            第三阶段正常做tile切分，依赖输入1和第二阶段的输出
            */

            // ----------------- 
            // 第1个tile（sort tile)的依赖建立

            // std::cout<<"!!!"<<std::endl;
            std::vector<int> inPlaceConsumers0;
            if (opNode->isOutputInPlace(2)) {
                const std::string& name = opNode->getOutput(2);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers0.insert(inPlaceConsumers0.end(), consumers.begin(), consumers.end());
            }
            //依赖于第2/3个输入，idx从1开始
            std::vector<int> InputIdxs0 = inPlaceConsumers0;
            for(int idx=1; idx<opNode->inputs.size(); ++idx){
                auto [isInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[idx]);
                if(isInput)continue;

                int baseIdx = getOpBaseTileIndex(inputId);
                for(int j=0; j<tileCountByOpId_[inputId]; ++j){
                    InputIdxs0.push_back(baseIdx + j);
                }
            }

            std::vector<TileRegion> tileRegions0;
            tileRegions0.reserve(opNode->outputs.size());
            tileRegions0.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
            tileRegions0.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
            tileRegions0.push_back(TileRegion(opNode->outputShapes[2]));
            
            allocateTile(opNode, {2}, InputIdxs0, tileRegions0);

            // ---------------
            // 第二阶段srcTodst tile建立
            std::vector<int> inPlaceConsumers1;
            if (opNode->isOutputInPlace(1)) {
                const std::string& name = opNode->getOutput(1);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers1.insert(inPlaceConsumers1.end(), consumers.begin(), consumers.end());
            }
            //当前op的tile0完整计算了第一阶段，第二阶段的所有tile直接依赖当前op的tile0
            std::vector<int> InputIdxs1 = inPlaceConsumers1;
            InputIdxs1.push_back(getOpBaseTileIndex(opNode->opId));

            std::vector<TileRegion> tileRegions1;
            tileRegions1.reserve(opNode->outputs.size());
            tileRegions1.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
            tileRegions1.push_back(TileRegion(opNode->outputShapes[1]));
            tileRegions1.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));

            for(int i=0; i<*ptr4; ++i){
                allocateTile(opNode, {1}, InputIdxs1, tileRegions1);
            }

            // -----------------
            // 第三阶段gatherout tile建立
            std::vector<int> inPlaceConsumers2;
            if (opNode->isOutputInPlace(0)) {
                const std::string& name = opNode->getOutput(0);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers2.insert(inPlaceConsumers2.end(), consumers.begin(), consumers.end());
            }
            std::vector<int> InputIdxs2 = inPlaceConsumers2;
            auto [isInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[0]);
            //加入输入1的依赖
            if(!isInput){
                int baseIdx = getOpBaseTileIndex(inputId);
                for(int j=0; j<tileCountByOpId_[inputId]; ++j){
                    InputIdxs2.push_back(baseIdx + j);
                }
            }
            //加入阶段2输出的依赖
            for(int i=1; i<=*ptr4; ++i){
                InputIdxs2.push_back(getOpBaseTileIndex(opNode->opId) + i);
            }

            std::vector<TileRegion> tileRegions2;
            tileRegions2.reserve(opNode->outputs.size());
            tileRegions2.push_back(TileRegion(opNode->outputShapes[0]));
            tileRegions2.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
            tileRegions2.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));

            for(int i=0; i<*ptr5; ++i){
                allocateTile(opNode, {0}, InputIdxs2, tileRegions2);
            }
        }
        else if(tilingkey == 2 || tilingkey == 4){
            // 1. sort  这一阶段会接受输入 expertIdx, rowIdx，并计算得到输出 expandedExpertIdx
            //     1.1. blocksort 依赖输入 expertIdx, rowIdx
            //     1.2. mergesort 依赖子阶段1和子阶段2的输出结果，进行merge，直到剩余blockNum<=4为止
            //     1.3. 最后一轮mergesort+copyout tile数量为1，进行最后一轮merge，并将sort计算结果copyout到expandedExpertIdx

            // 2. srcTodst  这一阶段会接受阶段1的计算结果 expanededDstToSrcRow（从workspace中获取）作为输入，并计算得到输出 expandedRowIdx

            // 3. gatherout  这一阶段会接受原始输入x 和阶段2的输出 expandedRowIdx 作为输入，并计算得到输出 expandedX

            //-------------------- 1. sort
            //1.1 block sort
            int baseIdx = getOpBaseTileIndex(opNode->opId);
            int sort_tile = 0;
            for(int i=0; i<*ptr1; ++i){
                std::vector<int> InputIdxs;

                std::vector<TileRegion> tileRegions;
                tileRegions.reserve(opNode->outputs.size());
                tileRegions.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
                tileRegions.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
                tileRegions.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));

                int PerTileElement = *(ptr1 + 1);
                int l = i * PerTileElement, r = std::min((i + 1) * PerTileElement, opNode->outputShapes[2][0]);
                auto requireTileRegion = TileRegion(std::vector<std::pair<int, int>>{{l, r}}, opNode->outputShapes[2]);

                for(int idx=1; idx<opNode->inputs.size(); ++idx){
                    auto [isInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[idx]);
                    if(isInput)continue;
                    
                    int baseIdx = getOpBaseTileIndex(inputId);
                    for(int j=0; j<tileCountByOpId_[inputId]; ++j){
                        auto &tileOp = tileOps_[baseIdx + j];
                        auto &tileRegion = tileOp->tileRegions[inputOutputIdx];
                        if(requireTileRegion.overlaps(tileRegion)){
                            InputIdxs.push_back(baseIdx + j);
                        }
                    }
                }

                allocateTile(opNode, {2}, InputIdxs, tileRegions);
            }
            sort_tile = *ptr1;

            //1.2 merge sort
            auto RoundCeil = [](int a, int b) -> int {
                return (a+b-1)/b;
            };
            int block_cnt = *ptr1;
            std::vector<int>last_round(*ptr1);
            for(int i=0; i<*ptr1; ++i) last_round[i] = i + baseIdx;
            while(block_cnt > 4){
                int cur_tile = RoundCeil(block_cnt, 4);
                std::vector<int>cur_round(cur_tile);
                for(int i=0; i<cur_tile; ++i){
                    std::vector<int> inputIdxs;
                    if(i == cur_tile - 1){
                        for(int j=i<<2; j<block_cnt; ++j){
                            inputIdxs.push_back(last_round[j]);
                        }
                    }
                    else {
                        for(int j=i<<2; j<(i+1<<2); ++j){
                            inputIdxs.push_back(last_round[j]);
                        }
                    }
                    std::vector<TileRegion> tileRegions;
                    tileRegions.reserve(opNode->outputs.size());
                    tileRegions.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
                    tileRegions.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
                    tileRegions.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));

                    allocateTile(opNode, {2}, inputIdxs, tileRegions);
                    cur_round[i] = baseIdx + sort_tile + i;
                }
                sort_tile += cur_tile;
                block_cnt = cur_tile;
                last_round = cur_round;
            }

            //1.3 merge sort & copy out
            std::vector<int> inPlaceConsumers0;
            if (opNode->isOutputInPlace(2)) {
                const std::string& name = opNode->getOutput(2);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers0.insert(inPlaceConsumers0.end(), consumers.begin(), consumers.end());
            }
            std::vector<int> InputIdxs0 = inPlaceConsumers0;
            for(int i=0; i<block_cnt; ++i){
                InputIdxs0.push_back(last_round[i]);
            }

            std::vector<TileRegion> tileRegions0;
            tileRegions0.reserve(opNode->outputs.size());
            tileRegions0.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
            tileRegions0.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
            tileRegions0.push_back(TileRegion(opNode->outputShapes[2]));

            allocateTile(opNode, {2}, InputIdxs0, tileRegions0);
            ++sort_tile;

            //--------------------- 2. srcTodst
            std::vector<int> inPlaceConsumers1;
            if (opNode->isOutputInPlace(1)) {
                const std::string& name = opNode->getOutput(1);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers1.insert(inPlaceConsumers1.end(), consumers.begin(), consumers.end());
            }
            std::vector<int> InputIdxs1 = inPlaceConsumers1;
            InputIdxs1.push_back(baseIdx + sort_tile - 1);

            std::vector<TileRegion> tileRegions1;
            tileRegions1.reserve(opNode->outputs.size());
            tileRegions1.push_back(TileRegion(std::vector<int>{0, 0}, opNode->outputShapes[0]));
            tileRegions1.push_back(TileRegion(opNode->outputShapes[1]));
            tileRegions1.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));

            for(int i=0; i<*ptr4; ++i){
                allocateTile(opNode, {1}, InputIdxs1, tileRegions1);
            }

            //--------------------- 3. gatherout
            std::vector<int> inPlaceConsumers2;
            if (opNode->isOutputInPlace(0)) {
                const std::string& name = opNode->getOutput(0);
                auto consumers = findConsumerTiles(name, opNode->opId);
                inPlaceConsumers2.insert(inPlaceConsumers2.end(), consumers.begin(), consumers.end());
            }
            std::vector<int> InputIdxs2 = inPlaceConsumers2;
            auto [isInput, inputId, inputOutputIdx] = resolveInput(opNode->inputs[0]);
            //加入输入1的依赖
            if(!isInput){
                int baseIdx_ = getOpBaseTileIndex(inputId);
                for(int j=0; j<tileCountByOpId_[inputId]; ++j){
                    InputIdxs2.push_back(baseIdx_ + j);
                }
            }
            //加入阶段2输出的依赖
            for(int j=0; j<*ptr4; ++j){
                InputIdxs2.push_back(baseIdx + j + sort_tile);
            }

            std::vector<TileRegion> tileRegions2;
            tileRegions2.reserve(opNode->outputs.size());
            tileRegions2.push_back(TileRegion(opNode->outputShapes[0]));
            tileRegions2.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[1]));
            tileRegions2.push_back(TileRegion(std::vector<int>{0}, opNode->outputShapes[2]));
            for(int i=0; i<*ptr5; ++i){
                allocateTile(opNode, {0}, InputIdxs2, tileRegions2);
            }
        }
    }

    int getOpBaseTileIndex(int opId) const {
        assert(opId >= 0 && opId < (int)opBaseTileIndex_.size());
        return opBaseTileIndex_[opId];
    }

    void convertToTileOps() {
        tileOps_.clear();
        indexToOpOutput_.clear();
        totalTiles_ = 0;
        
        opBaseTileIndex_.resize(opNum_ + 1, 0);
        tileCountByOpId_.assign(opNum_, 0);

        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            auto& opNode = opGraphById_[opId];
            processOpOutput(opNode);
            // update tile count
            opBaseTileIndex_[opId + 1] = opBaseTileIndex_[opId] + tileCountByOpId_[opId];
            // update inplace op dependency
            for (int outputIdx = 0; outputIdx < (int)opNode->getOutputCount(); ++outputIdx) {
                handleInPlaceMapping(opNode, outputIdx);
            }
        }
    }

    void buildCSRDependencyGraph() {
        dependencyGraph_.initialize(totalTiles_);
        std::vector<std::vector<int>> adj(totalTiles_);

        for (int idx = 0; idx < (int)tileOps_.size(); ++idx) {
            auto& tileOp = tileOps_[idx];
            if (!tileOp) continue;
            int toIdx = idx;
            for (int fromIdx : tileOp->inputTileIndices) {
                adj[fromIdx].push_back(toIdx);
            }
        }

        dependencyGraph_.row_ptr[0] = 0;
        for (int i = 0; i < totalTiles_; ++i) {
            auto& v = adj[i];
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            dependencyGraph_.row_ptr[i + 1] = dependencyGraph_.row_ptr[i] + (int)v.size();
            for (int nb : v) dependencyGraph_.col_indices.push_back(nb);
        }
    }

    void calculateScoreboard() {
        scoreboard_.assign(totalTiles_, 0);
        for (int idx = 0; idx < (int)tileOps_.size(); ++idx) {
            auto& tileOp = tileOps_[idx];
            if (!tileOp) continue;
            scoreboard_[idx] = (int)tileOp->inputTileIndices.size();
        }
    }

public:
    void addOp(const std::shared_ptr<OpNode>& opNode) {
        opNode->opId = opNum_++;
        opGraphById_.push_back(opNode);
        tileCountByOpId_.push_back(0);  // 初始化tile计数为0
        
        for (int outputIdx = 0; outputIdx < (int)opNode->getOutputCount(); ++outputIdx) {
            const std::string& outputName = opNode->getOutput(outputIdx);
            auto it = nameToOpOutput_.find(outputName);
            if (it == nameToOpOutput_.end()) {
                nameToOpOutput_[outputName] = {opNode->opId, outputIdx};
            }
        }
    }

    void addInputNode(const std::shared_ptr<InputNode>& inputNode) {
        inputNameToIndex_[inputNode->getIdentifier()] = inputNodes_.size();
        inputNodes_.push_back(inputNode);
    }

    void process() {
        convertToTileOps();         // 转换为tile ops（内部分配索引）
        buildCSRDependencyGraph();  // 构建CSR依赖图
        calculateScoreboard();      // 计算scoreboard
    }

    std::string getTileInfo(int tileIndex) const {
        if (tileIndex < 0 || tileIndex >= (int)indexToOpOutput_.size())
            return "unknown[" + std::to_string(tileIndex) + "]";
        
        auto [opId, localIdx] = indexToOpOutput_[tileIndex];
        const auto& node = opGraphById_[opId];
        const auto& tileOp = tileOps_[tileIndex];
        
        std::string outputStr;
        if (tileOp->outputIndices.size() == 1) {
            outputStr = tileOp->originalOutputNames[0];
            if (node->getOutputCount() > 1) {
                outputStr += "_out" + std::to_string(tileOp->outputIndices[0]);
            }
            if (node->isOutputInPlace(tileOp->outputIndices[0])) {
                outputStr += "(inplace)";
            }
        } else {
            outputStr = "[";
            for (size_t i = 0; i < tileOp->outputIndices.size(); ++i) {
                if (i > 0) outputStr += ",";
                outputStr += tileOp->originalOutputNames[i];
            }
            outputStr += "]";
        }
        
        return outputStr + "[" + std::to_string(localIdx) + "]";
    }

    // Getters
    const std::vector<std::shared_ptr<TileOp>>& getTileOps() const { return tileOps_; }
    const int getOpNum() const { return opNum_; }
    const std::vector<int>& getScoreboard() const { return scoreboard_; }
    const CSRDependencyGraph& getDependencyGraph() const { return dependencyGraph_; }
    const std::vector<std::shared_ptr<OpNode>>& getOpGraph() const { return opGraphById_; }
    const std::vector<int>& getTileCountByOp() const { return tileCountByOpId_; }
    const std::vector<int>& getOpBaseTileIndex() const { return opBaseTileIndex_; }

    std::vector<OpHandle> generateOpHandles(){
        std::vector<OpHandle> opHandles;
        for (const auto& op: opGraphById_) {
            OpHandle handle;
            handle.kernel_name = op->kernel_name;
            handle.obj_name    = op->obj_name;
            handle.args        = op->args;
            handle.args_size   = op->args_size;
            handle.type        = op->ktype;
            opHandles.push_back(handle);
        }
        return opHandles;
    }

    std::vector<int> buildReadyList() const {
        std::vector<int> ready;
        for (int idx = 0; idx < totalTiles_; ++idx) {
            if (scoreboard_[idx] == 0 && tileOps_[idx]) {
                ready.push_back(idx);
            }
        }
        return ready;
    }

    DepCbCtx buildDepCbCtx() {
        DepCbCtx ctx;
        ctx.opNum = opNum_;
        ctx.opRangesSize = ctx.opNum;
        ctx.opRanges = (DepCbCtx::OpRange_*)malloc(sizeof(DepCbCtx::OpRange_) * ctx.opNum);
        for(int i = 0; i < ctx.opNum; ++i){
            ctx.opRanges[i].baseIndex = opBaseTileIndex_[i];
            ctx.opRanges[i].totalTiles = tileCountByOpId_[i];
        }
        ctx.scoreboard = scoreboard_.data();
        ctx.scoreboardSize = scoreboard_.size();
        ctx.row_ptr = dependencyGraph_.row_ptr.data();
        ctx.row_ptrSize = dependencyGraph_.row_ptr.size();
        ctx.col_indices = dependencyGraph_.col_indices.data();
        ctx.col_indicesSize = dependencyGraph_.col_indices.size();
        auto readyTiles = buildReadyList();
        int* readyTilesPtr = (int*)malloc(sizeof(int) * readyTiles.size());
        std::copy(readyTiles.begin(), readyTiles.end(), readyTilesPtr);
        ctx.readyTiles = readyTilesPtr;
        ctx.readyTilesSize = readyTiles.size();

        return ctx;
    }

    void printTileList(std::vector<int> &ready) const {
        std::cout << "=== Ready Tiles ===" << std::endl;
        if (ready.empty()) {
            std::cout << "(none)" << std::endl;
            return;
        }
        for (int idx : ready) {
            std::cout << "Tile " << idx << " (" << getTileInfo(idx) << ")"
                      << "  score=" << scoreboard_[idx] << std::endl;
        }
        std::cout << std::endl;
    }

    void printResults() const {
        std::cout << "=== INPUT Nodes ===" << std::endl;
        for (size_t i = 0; i < inputNodes_.size(); ++i) {
            const auto& inputNode = inputNodes_[i];
            std::cout << "InputId " << i << " (" << inputNode->name << "): INPUT, shape: [";
            for (size_t j = 0; j < inputNode->shape.size(); ++j) {
                if (j > 0) std::cout << ", ";
                std::cout << inputNode->shape[j];
            }
            std::cout << "]" << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Compute Operations ===" << std::endl;
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& op = opGraphById_[opId];
            std::cout << "OpId " << opId << ": " << opTypeToString(op->opType)
                      << ", inputs: [";
            for (size_t i = 0; i < op->inputs.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << op->inputs[i];
            }
            std::cout << "], tiles: " << tileCountByOpId_[opId];
            if (op->hasInPlaceOutput()) {
                std::cout << " (IN-PLACE)";
            }
            std::cout << std::endl;
            
            for (int outputIdx = 0; outputIdx < (int)op->getOutputCount(); ++outputIdx) {
                std::cout << "  Output " << outputIdx << " (" << op->getOutput(outputIdx) 
                          << "): shape: [";
                // std::cout<<"!!!"<<std::endl;
                const auto& shape = op->getOutputShape(outputIdx);
                for (size_t i = 0; i < shape.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << shape[i];
                }
                std::cout << "] " << std::endl; /*, tile_size: [";
                const auto& tileInfo = op->getTileInfo(outputIdx);
                for (size_t i = 0; i < tileInfo.tileSizes.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << tileInfo.tileSizes[i];
                }
                std::cout << "]";
                */
                if (op->isOutputInPlace(outputIdx)) {
                    std::cout << " (in-place)";
                }
                std::cout << std::endl;
            }
        }
        std::cout << std::endl;

        std::cout << "=== Tensor Mappings ===" << std::endl;
        std::cout << "Input Tensors:" << std::endl;
        for (const auto& [name, index] : inputNameToIndex_) {
            std::cout << "  '" << name << "' -> InputNode " << index << std::endl;
        }
        std::cout << "Compute Tensors:" << std::endl;
        for (const auto& [name, pair] : nameToOpOutput_) {
            std::cout << "  '" << name << "' -> Op " << pair.first << ", Output " << pair.second;
            if (pair.first >= 0 && pair.first < (int)opGraphById_.size()) {
                if (opGraphById_[pair.first]->isOutputInPlace(pair.second)) {
                    std::cout << " (in-place)";
                }
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Scoreboard ===" << std::endl;
        for (int i = 0; i < totalTiles_; ++i) {
            std::cout << "Tile " << i << " (" << getTileInfo(i) << "): score=" 
                      << scoreboard_[i] << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== CSR Dependency Graph ===" << std::endl;
        for (int i = 0; i < totalTiles_; ++i) {
            std::cout << "Tile " << i << " (" << getTileInfo(i) << ") -> ";
            auto dependents = dependencyGraph_.getDependents(i);
            for (size_t j = 0; j < dependents.size(); ++j) {
                if (j > 0) std::cout << ", ";
                std::cout << dependents[j] << " (" << getTileInfo(dependents[j]) << ")";
            }
            std::cout << std::endl;
        }
    }
};