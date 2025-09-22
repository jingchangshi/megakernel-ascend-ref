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
#include <cctype>

// #include "../../include/megakernel.h"

#ifdef DEBUG
    #define DEBUG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)
#else
    #define DEBUG_PRINT(fmt, ...)
#endif

// ===== Op types =====
enum class OpType {
    // INPUT,
    MATMUL,
    ELEMENTWISE,
    SWIGLU,
    UNKNOWN
};

struct OpRange {
    int baseIndex;
    std::vector<int> tileCounts;  // 所有维度的tile数量
    int totalTiles;
    
    int tileRows() const { return tileCounts.size() >= 2 ? tileCounts[tileCounts.size()-2] : 1; }
    int tileCols() const { return tileCounts.size() >= 1 ? tileCounts[tileCounts.size()-1] : 1; }
    
    OpRange() : baseIndex(0), totalTiles(0) {}
    OpRange(int base, const std::vector<int>& counts) 
        : baseIndex(base), tileCounts(counts) {
        totalTiles = 1;
        for (int count : tileCounts) {
            totalTiles *= count;
        }
    }
};

std::string opTypeToString(OpType type) {
    switch (type) {
        // case OpType::INPUT:      return "input";
        case OpType::MATMUL:     return "matmul";
        case OpType::ELEMENTWISE:return "elementwise";
        case OpType::SWIGLU:     return "swiglu";
        default:                 return "unknown";
    }
}

// ===== Geometry =====
struct TileRegion {
    std::vector<std::pair<int, int>> ranges;  // 每个维度的[start, end)范围
    
    TileRegion(int sr, int er, int sc, int ec) {
        ranges = {{sr, er}, {sc, ec}};
    }
    
    // 多维构造函数
    TileRegion(const std::vector<std::pair<int, int>>& ranges_) : ranges(ranges_) {}
    
    // 默认构造函数
    TileRegion() : ranges({{0, 0}, {0, 0}}) {}

    int startRow() const { return ranges.size() >= 2 ? ranges[ranges.size()-2].first : 0; }
    int endRow() const { return ranges.size() >= 2 ? ranges[ranges.size()-2].second : 0; }
    int startCol() const { return ranges.size() >= 1 ? ranges[ranges.size()-1].first : 0; }
    int endCol() const { return ranges.size() >= 1 ? ranges[ranges.size()-1].second : 0; }

    bool overlaps(const TileRegion& other) const {
        if (ranges.size() != other.ranges.size()) return false;
        
        for (size_t i = 0; i < ranges.size(); ++i) {
            if (ranges[i].second <= other.ranges[i].first || 
                ranges[i].first >= other.ranges[i].second) {
                return false;
            }
        }
        return true;
    }
    
    bool isEmpty() const {
        for (const auto& range : ranges) {
            if (range.first >= range.second) return true;
        }
        return false;
    }
};

struct TileInfo {
    std::vector<int> tileSizes;  // 每个维度的tile大小
    
    // 2D构造函数
    TileInfo(int h, int w) : tileSizes({h, w}) {}
    
    // 多维构造函数
    TileInfo(const std::vector<int>& sizes) : tileSizes(sizes) {}
    
    int tileHeight() const { return tileSizes.size() >= 2 ? tileSizes[tileSizes.size()-2] : 1; }
    int tileWidth() const { return tileSizes.size() >= 1 ? tileSizes[tileSizes.size()-1] : 1; }
};

// ===== CSR Graph =====
struct CSRDependencyGraph {
    std::vector<int> row_ptr;     // 每个tile的dependent开始位置
    std::vector<int> col_indices; // dependent tile的全局索引
    int num_tiles = 0;

    void initialize(int n) {
        num_tiles = n;
        row_ptr.assign(n + 1, 0);
        col_indices.clear();
    }
    std::vector<int> getDependents(int tile_index) const {
        if (tile_index < 0 || tile_index >= num_tiles) return {};
        std::vector<int> ret;
        for (int i = row_ptr[tile_index]; i < row_ptr[tile_index + 1]; ++i)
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

// ===== InputNode - 专门处理输入节点 =====
class InputNode {
public:
    std::string name;                    // 输入tensor名字
    std::vector<int> shape;              // 输入tensor形状
    void* data_ptr;                      // 数据指针
    
    // 使用tensor名字
    InputNode(const std::string& name_,
              const std::vector<int>& shape_)
        : name(name_), shape(shape_), data_ptr(nullptr) {}
    
    // 使用数据指针
    InputNode(void* data_ptr_,
              const std::vector<int>& shape_)
        : shape(shape_), data_ptr(data_ptr_) {
            name = std::to_string(reinterpret_cast<uintptr_t>(data_ptr_));
        }
    
    // 获取输入节点的唯一标识
    std::string getIdentifier() const {
        return name;
    }
};

class OpNode {
public:
    int opId;                            // op索引
    std::string output;                  // 输出tensor名字
    OpType opType;
    std::vector<std::string> inputs;     // 输入tensor的名字
    std::vector<int> outputShape;
    TileInfo tileInfo;
    std::string kernel_name;
    std::string obj_name;
    void* args;
    size_t args_size;
    int ktype;

    OpNode(const std::string& outputName,
           OpType type,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo)
        : opId(-1), output(outputName), opType(type), inputs(inputs),
          outputShape(shape), tileInfo(tileInfo){}
    
    OpNode(const std::string& outputName,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo)
        : opId(-1), output(outputName), opType(OpType::UNKNOWN), inputs(inputs),
          outputShape(shape), tileInfo(tileInfo){}

    OpNode(void* outputAddr,
           OpType type,
           const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape,
           const TileInfo& tileInfo)
        : opId(-1), opType(type),
          outputShape(shape), tileInfo(tileInfo){
            output = std::to_string(reinterpret_cast<uintptr_t>(outputAddr));
            for(auto &i : inputsAddr){
                inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
            }
          }
    
    OpNode(void* outputAddr,
           const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape,
           const TileInfo& tileInfo)
        : opId(-1), opType(OpType::UNKNOWN),
          outputShape(shape), tileInfo(tileInfo){
            output = std::to_string(reinterpret_cast<uintptr_t>(outputAddr));
            for(auto &i : inputsAddr){
                inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
            }
          }

    OpNode(const std::string& outputName,
           OpType type,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo,
           const std::string& kernel_name,
           const std::string& obj_name,
           void* args,
           size_t args_size, int ktype)
        : opId(-1), output(outputName), opType(type), inputs(inputs),
          outputShape(shape), tileInfo(tileInfo), 
          kernel_name(kernel_name), obj_name(obj_name), 
          args(args), args_size(args_size), ktype(ktype) {}
    
    OpNode(const std::string& outputName,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo,
           const std::string& kernel_name,
           const std::string& obj_name,
           void* args,
           size_t args_size, int ktype)
        : opId(-1), output(outputName), opType(OpType::UNKNOWN), inputs(inputs),
          outputShape(shape), tileInfo(tileInfo), 
          kernel_name(kernel_name), obj_name(obj_name), 
          args(args), args_size(args_size), ktype(ktype) {}

    OpNode(void* outputAddr,
           OpType type,
           const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape,
           const TileInfo& tileInfo,
           const std::string& kernel_name,
           const std::string& obj_name,
           void* args,
           size_t args_size, int ktype)
        : opId(-1), opType(type),
          outputShape(shape), tileInfo(tileInfo), 
          kernel_name(kernel_name), obj_name(obj_name), 
          args(args), args_size(args_size), ktype(ktype) {
            output = std::to_string(reinterpret_cast<uintptr_t>(outputAddr));
            for(auto &i : inputsAddr){
                inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
            }
          }

    OpNode(void* outputAddr,
           const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape,
           const TileInfo& tileInfo,
           const std::string& kernel_name,
           const std::string& obj_name,
           void* args,
           size_t args_size, int ktype)
        : opId(-1), opType(OpType::UNKNOWN),
          outputShape(shape), tileInfo(tileInfo), 
          kernel_name(kernel_name), obj_name(obj_name), 
          args(args), args_size(args_size), ktype(ktype) {
            output = std::to_string(reinterpret_cast<uintptr_t>(outputAddr));
            for(auto &i : inputsAddr){
                inputs.push_back(std::to_string(reinterpret_cast<uintptr_t>(i)));
            }
          }

    // 这个构造函数好像可以删掉
    OpNode(int opId_,
           const std::string& outputName,
           OpType type,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo)
        : opId(opId_), output(outputName), opType(type), inputs(inputs),
          outputShape(shape), tileInfo(tileInfo) {}
};

class TileOp {
public:
    int originalOpId;                  // 属于哪个 op
    std::string originalOutputName;
    OpType opType;
    std::vector<int> tileCoords;       // 多维坐标
    TileRegion region;
    std::vector<int> inputTileIndices; // 输入依赖
    int scoreboardIndex;               // 全局 tile 索引

    TileOp(int originalOpId_,
           const std::string& originalOutputName_,
           OpType type,
           const std::vector<int>& coords,
           const TileRegion& region_,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_)
      : originalOpId(originalOpId_), originalOutputName(originalOutputName_), opType(type),
        tileCoords(coords), region(region_), inputTileIndices(std::move(inputTileIndices_)),
        scoreboardIndex(scoreboardIndex_) {}
        
    // 2D构造函数
    TileOp(int originalOpId_,
           const std::string& originalOutputName_,
           OpType type,
           const std::pair<int,int>& coords,
           const TileRegion& region_,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_)
      : originalOpId(originalOpId_), originalOutputName(originalOutputName_), opType(type),
        tileCoords({coords.first, coords.second}), region(region_), 
        inputTileIndices(std::move(inputTileIndices_)), scoreboardIndex(scoreboardIndex_) {}
};

class OpGraphTileConverter {
private:
    std::vector<std::shared_ptr<OpNode>> opGraphById_;
    int opNum_ = 0;
    std::unordered_map<std::string, int> nameToId_;

    // INPUT Node的单独管理
    std::vector<std::shared_ptr<InputNode>> inputNodes_;
    std::unordered_map<std::string, int> inputNameToIndex_;

    std::vector<std::shared_ptr<TileOp>> tileOps_; // 下标 = 全局 tile index
    std::vector<TileRegion> tileRegionsByIndex_;   // 下标 = 全局 tile index
    
    std::vector<OpRange> rangesByOpId_;             // 下标 == opId
    std::vector<int> indexToOpId_;                  // 全局 tileIndex -> opId
    
    // scoreboard / CSR
    std::vector<int> scoreboard_;
    CSRDependencyGraph dependencyGraph_;
    int totalTiles_ = 0;

    std::vector<int> getTileCount(const std::vector<int>& shape, const TileInfo& tileInfo) const {
        if (shape.empty()) return {1};
        
        // 确保tileSizes维度数匹配shape维度数
        size_t dims = shape.size();
        std::vector<int> effectiveTileSizes = tileInfo.tileSizes;
        
        // 如果tileInfo维度不够，用1填充前面的维度
        while (effectiveTileSizes.size() < dims) {
            effectiveTileSizes.insert(effectiveTileSizes.begin(), 1);
        }
        
        // 如果tileInfo维度太多，只取后面匹配的维度
        if (effectiveTileSizes.size() > dims) {
            effectiveTileSizes = std::vector<int>(
                effectiveTileSizes.end() - dims, effectiveTileSizes.end());
        }
        
        std::vector<int> tileCounts;
        for (size_t i = 0; i < dims; ++i) {
            int tileCount = (shape[i] + effectiveTileSizes[i] - 1) / effectiveTileSizes[i];
            tileCounts.push_back(tileCount);
        }
        
        return tileCounts; // 每个维度的tile数量
    }

    TileRegion calculateTileRegion(const std::vector<int>& shape, const TileInfo& tileInfo,
                                   const std::vector<int>& tileCoords) {
        if (shape.empty()) return TileRegion();
        
        size_t dims = shape.size();
        std::vector<int> effectiveTileSizes = tileInfo.tileSizes;
        
        // 确保tileSizes维度数匹配
        while (effectiveTileSizes.size() < dims) {
            effectiveTileSizes.insert(effectiveTileSizes.begin(), 1);
        }
        if (effectiveTileSizes.size() > dims) {
            effectiveTileSizes = std::vector<int>(
                effectiveTileSizes.end() - dims, effectiveTileSizes.end());
        }
        
        std::vector<std::pair<int, int>> ranges;
        for (size_t i = 0; i < dims; ++i) {
            int coord = (i < tileCoords.size()) ? tileCoords[i] : 0;
            int start = coord * effectiveTileSizes[i];
            int end = std::min(start + effectiveTileSizes[i], shape[i]);
            ranges.push_back({start, end});
        }
        
        return TileRegion(ranges);
    }
    
    // 2D
    TileRegion calculateTileRegion(const std::vector<int>& shape, const TileInfo& tileInfo,
                                   int tileRow, int tileCol) {
        return calculateTileRegion(shape, tileInfo, {tileRow, tileCol});
    }

    // 支持从INPUT容器中查找
    std::pair<bool, int> resolveInput(const std::string& ref) const {
        // 首先检查是否是INPUT Node
        auto inputIt = inputNameToIndex_.find(ref);
        if (inputIt != inputNameToIndex_.end()) {
            return {true, inputIt->second}; // 返回{isInput, index}
        }
        
        // 检查计算op
        auto it = nameToId_.find(ref);
        if (it != nameToId_.end()) {
            return {false, it->second};
        }

        std::cerr << "[OpGraphTileConverter] Unknown input reference: '" << ref << "'\n";
        assert(false && "Unknown input reference");
        return {false, -1};
    }

    void setupIndexMapping() {
        rangesByOpId_.assign(opGraphById_.size(), OpRange{});
        indexToOpId_.clear();
        totalTiles_ = 0;

        // 只为计算op分配索引（INPUT Node已经单独管理）
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& opNode = opGraphById_[opId];
            if (!opNode) continue;
            auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
            
            // 计算总tile数（所有维度的乘积）
            int totalOpTiles = 1;
            for (int count : tileCounts) {
                totalOpTiles *= count;
            }

            rangesByOpId_[opId] = OpRange{ totalTiles_, tileCounts };
            
            for (int i = 0; i < totalOpTiles; ++i){
                indexToOpId_.push_back(opId);
            }

            totalTiles_ += totalOpTiles;
        }

        DEBUG_PRINT("Total tiles: %d\n", totalTiles_);
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& node = opGraphById_[opId];
            const auto& r = rangesByOpId_[opId];
            DEBUG_PRINT("Op %d('%s'): base=%d, tileCounts=[", opId, node->output.c_str(), r.baseIndex);
            for (size_t i = 0; i < r.tileCounts.size(); ++i) {
                if (i > 0) DEBUG_PRINT(",");
                DEBUG_PRINT("%d", r.tileCounts[i]);
            }
            DEBUG_PRINT("], total=%d\n", r.totalTiles);
        }
    }

    // 多维坐标到全局索引的转换
    int getTileScoreboardIndex(int opId, const std::vector<int>& tileCoords) const {
        const auto& r = rangesByOpId_[opId];
        const auto& opNode = opGraphById_[opId];
        auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
        
        int linearIndex = 0;
        int multiplier = 1;
        
        // 从最后一个维度开始计算线性索引（类似于row-major order）
        for (int i = tileCounts.size() - 1; i >= 0; --i) {
            int coord = (i < (int)tileCoords.size()) ? tileCoords[i] : 0;
            linearIndex += coord * multiplier;
            multiplier *= tileCounts[i];
        }
        
        return r.baseIndex + linearIndex;
    }
    
    // 2D
    int getTileScoreboardIndex(int opId, int tileRow, int tileCol) const {
        return getTileScoreboardIndex(opId, {tileRow, tileCol});
    }

    // 生成所有tile坐标
    std::vector<std::vector<int>> generateAllTileCoords(const std::vector<int>& tileCounts) {
        std::vector<std::vector<int>> allCoords;
        
        if (tileCounts.empty()) {
            allCoords.push_back({});
            return allCoords;
        }
        
        // 计算总数
        int totalTiles = 1;
        for (int count : tileCounts) {
            totalTiles *= count;
        }
        
        // 生成所有坐标组合
        for (int i = 0; i < totalTiles; ++i) {
            std::vector<int> coords;
            int temp = i;
            
            // 从最后一个维度开始计算坐标
            for (int dim = tileCounts.size() - 1; dim >= 0; --dim) {
                coords.insert(coords.begin(), temp % tileCounts[dim]);
                temp /= tileCounts[dim];
            }
            
            allCoords.push_back(coords);
        }
        
        return allCoords;
    }

    // ===== tiling for each op =====
    void processUnknownOp(const std::shared_ptr<OpNode>& opNode){
        auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
        auto allCoords = generateAllTileCoords(tileCounts);
        
        for (const auto& coords : allCoords) {
            TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, coords);
            int curIdx = getTileScoreboardIndex(opNode->opId, coords);

            std::vector<int> inputIdxs;
            for(const std::string& inputRef : opNode->inputs) {
                auto [isInput, inputId] = resolveInput(inputRef);
                if (isInput) {
                    continue; // INPUT总是ready的，无需添加到依赖中
                }

                auto inputNode = opGraphById_[inputId];
                auto inputTileCounts = getTileCount(inputNode->outputShape, inputNode->tileInfo);
                auto inputAllCoords = generateAllTileCoords(inputTileCounts);
                
                // 依赖整个前序Op
                for (const auto& inputCoords : inputAllCoords) {
                    inputIdxs.push_back(getTileScoreboardIndex(inputId, inputCoords));
                }
            }
            tileRegionsByIndex_[curIdx] = outputRegion;

            auto tileOp = std::make_shared<TileOp>(
                opNode->opId, opNode->output, opNode->opType,
                coords, outputRegion, std::move(inputIdxs), curIdx
            );
            tileOps_[curIdx] = tileOp;
        }
    }

    void processMatmulOp(const std::shared_ptr<OpNode>& opNode) {
        if (opNode->inputs.size() != 2) {
            std::cerr << "Error: Matmul operation must have exactly 2 inputs" << std::endl;
            return;
        }
        
        auto [aIsInput, aId] = resolveInput(opNode->inputs[0]);
        auto [bIsInput, bId] = resolveInput(opNode->inputs[1]);

        // 获取A和B的信息，区分InputNode和OpNode
        std::vector<int> aShape, bShape;
        TileInfo aTileInfo(1, 1), bTileInfo(1, 1);

        if (aIsInput) {
            aShape = inputNodes_[aId]->shape;
        } else {
            aShape = opGraphById_[aId]->outputShape;
            aTileInfo = opGraphById_[aId]->tileInfo;
        }

        if (bIsInput) {
            bShape = inputNodes_[bId]->shape;
        } else {
            bShape = opGraphById_[bId]->outputShape;
            bTileInfo = opGraphById_[bId]->tileInfo;
        }
        
        auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
        auto allCoords = generateAllTileCoords(tileCounts);

        for (const auto& coords : allCoords) {
            TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, coords);
            int curIdx = getTileScoreboardIndex(opNode->opId, coords);

            std::vector<int> inputIdxs;

            // A 的行重叠（只检查最后两个维度）
            if (!aIsInput) {
                auto aTileCounts = getTileCount(aShape, aTileInfo);
                auto aAllCoords = generateAllTileCoords(aTileCounts);
                
                for (const auto& aCoords : aAllCoords) {
                    TileRegion aRegion = calculateTileRegion(aShape, aTileInfo, aCoords);
                    // 对于matmul，主要关心最后两个维度的重叠（行维度）
                    if (aRegion.ranges.size() >= 2 && outputRegion.ranges.size() >= 2) {
                        size_t rowDim = aRegion.ranges.size() - 2;
                        if (aRegion.ranges[rowDim].first < outputRegion.ranges[rowDim].second && 
                            aRegion.ranges[rowDim].second > outputRegion.ranges[rowDim].first) {
                            inputIdxs.push_back(getTileScoreboardIndex(aId, aCoords));
                        }
                    }
                }
            }
            
            // B 的列重叠（只检查最后两个维度）
            if (!bIsInput) {
                auto bTileCounts = getTileCount(bShape, bTileInfo);
                auto bAllCoords = generateAllTileCoords(bTileCounts);
                
                for (const auto& bCoords : bAllCoords) {
                    TileRegion bRegion = calculateTileRegion(bShape, bTileInfo, bCoords);
                    // 对于matmul，主要关心最后两个维度的重叠（列维度）
                    if (bRegion.ranges.size() >= 1 && outputRegion.ranges.size() >= 1) {
                        size_t colDim = bRegion.ranges.size() - 1;
                        if (bRegion.ranges[colDim].first < outputRegion.ranges[colDim].second && 
                            bRegion.ranges[colDim].second > outputRegion.ranges[colDim].first) {
                            inputIdxs.push_back(getTileScoreboardIndex(bId, bCoords));
                        }
                    }
                }
            }

            tileRegionsByIndex_[curIdx] = outputRegion;

            auto tileOp = std::make_shared<TileOp>(
                opNode->opId, opNode->output, opNode->opType,
                coords, outputRegion, std::move(inputIdxs), curIdx
            );
            tileOps_[curIdx] = tileOp;
        }
    }

    void processElementwiseOp(const std::shared_ptr<OpNode>& opNode) {
        auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
        auto allCoords = generateAllTileCoords(tileCounts);
        
        for (const auto& coords : allCoords) {
            TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, coords);
            int curIdx = getTileScoreboardIndex(opNode->opId, coords);

            std::vector<int> inputIdxs;
            for (const std::string& inputRef : opNode->inputs) {
                auto [isInput, inputId] = resolveInput(inputRef);
                if (isInput) {
                    continue;
                }

                auto inputNode = opGraphById_[inputId];
                auto inputTileCounts = getTileCount(inputNode->outputShape, inputNode->tileInfo);
                auto inputAllCoords = generateAllTileCoords(inputTileCounts);
                
                for (const auto& inputCoords : inputAllCoords) {
                    TileRegion inReg = calculateTileRegion(inputNode->outputShape, inputNode->tileInfo, inputCoords);
                    if (inReg.overlaps(outputRegion)) {
                        inputIdxs.push_back(getTileScoreboardIndex(inputId, inputCoords));
                    }
                }
            }

            tileRegionsByIndex_[curIdx] = outputRegion;

            auto tileOp = std::make_shared<TileOp>(
                opNode->opId, opNode->output, opNode->opType,
                coords, outputRegion, std::move(inputIdxs), curIdx
            );
            tileOps_[curIdx] = tileOp;
        }
    }

    void processSwiGLUElementwiseOp(const std::shared_ptr<OpNode>& opNode){
        assert(opNode->inputs.size() == 1); // 该算子只有一个输入
        auto tileCounts = getTileCount(opNode->outputShape, opNode->tileInfo);
        auto allCoords = generateAllTileCoords(tileCounts);

        auto [inputIsInput, inputId] = resolveInput(opNode->inputs[0]);
        
        // 获取输入的信息
        std::vector<int> inputShape;
        TileInfo inputTileInfo(1, 1);

        if (inputIsInput) {
            inputShape = inputNodes_[inputId]->shape;
        } else {
            inputShape = opGraphById_[inputId]->outputShape;
            inputTileInfo = opGraphById_[inputId]->tileInfo;
        }

        assert(inputShape[1] == 2 * opNode->outputShape[1]);

        for (const auto& coords : allCoords) {
            TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, coords);
            int curIdx = getTileScoreboardIndex(opNode->opId, coords);

            std::vector<int> inputIdxs;

            if(!inputIsInput){
                auto inputTileCounts = getTileCount(inputShape, inputTileInfo);
                auto inputAllCoords = generateAllTileCoords(inputTileCounts);
                
                for (const auto& inputCoords : inputAllCoords) {
                    TileRegion inReg = calculateTileRegion(inputShape, inputTileInfo, inputCoords);
                    
                    // 处理SwiGLU的特殊逻辑：调整列范围
                    if (inReg.ranges.size() >= 1 && inReg.ranges.back().first >= opNode->outputShape[1]) {
                        // 创建调整后的region副本
                        TileRegion adjustedReg = inReg;
                        adjustedReg.ranges.back().first -= opNode->outputShape[1];
                        adjustedReg.ranges.back().second -= opNode->outputShape[1];
                        
                        if (adjustedReg.overlaps(outputRegion)){
                            inputIdxs.push_back(getTileScoreboardIndex(inputId, inputCoords));
                        }
                    }
                }
            }

            tileRegionsByIndex_[curIdx] = outputRegion;

            auto tileOp = std::make_shared<TileOp>(
                opNode->opId, opNode->output, opNode->opType,
                coords, outputRegion, std::move(inputIdxs), curIdx
            );
            tileOps_[curIdx] = tileOp;
        }
    }

    void convertToTileOps() {
        tileOps_.assign(totalTiles_, nullptr);
        tileRegionsByIndex_.assign(totalTiles_, TileRegion{});

        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            auto& opNode = opGraphById_[opId];
            switch (opNode->opType) {
                case OpType::MATMUL:
                    processMatmulOp(opNode);
                    break;
                case OpType::ELEMENTWISE:
                    processElementwiseOp(opNode);
                    break;
                case OpType::SWIGLU:
                    processSwiGLUElementwiseOp(opNode);
                    break;
                default:
                    processUnknownOp(opNode);
                    break;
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
        // if (opNode->opType == OpType::INPUT) {
        //     addInputOp(opNode);
        // } else {
        opNode->opId = opNum_++;
        opGraphById_.push_back(opNode);
        nameToId_[opNode->output] = opNode->opId;
        // }
    }

    // 添加输入节点
    void addInputNode(const std::shared_ptr<InputNode>& inputNode) {
        inputNameToIndex_[inputNode->getIdentifier()] = inputNodes_.size();
        inputNodes_.push_back(inputNode);
    }

    void process() {
        setupIndexMapping();        // 设置索引映射
        convertToTileOps();         // 转换为 tile ops
        buildCSRDependencyGraph();  // 构建 CSR 依赖图
        calculateScoreboard();      // 计算 scoreboard
    }

    // 根据全局 tile 索引获取对应的 op 名与局部坐标
    std::string getTileInfo(int tileIndex) const {
        if (tileIndex < 0 || tileIndex >= (int)indexToOpId_.size())
            return "unknown[" + std::to_string(tileIndex) + "]";
        int opId = indexToOpId_[tileIndex];
        const auto& node = opGraphById_[opId];
        const auto& r = rangesByOpId_[opId];
        
        auto tileCounts = getTileCount(node->outputShape, node->tileInfo);
        int local = tileIndex - r.baseIndex;
        
        std::vector<int> coords;
        int temp = local;
        
        // 从最后一个维度开始计算坐标
        for (int dim = tileCounts.size() - 1; dim >= 0; --dim) {
            coords.insert(coords.begin(), temp % tileCounts[dim]);
            temp /= tileCounts[dim];
        }
        
        // 构造坐标字符串
        std::string coordStr = "[";
        for (size_t i = 0; i < coords.size(); ++i) {
            if (i > 0) coordStr += ",";
            coordStr += std::to_string(coords[i]);
        }
        coordStr += "]";
        
        return node->output + coordStr;
    }

    // Getters
    const std::vector<std::shared_ptr<TileOp>>& getTileOps() const {
        return tileOps_;
    }

    const int getOpNum() const {
        return opNum_;
    }

    // 好像用const也可以，反正GM里的东西
    const std::vector<int>& getScoreboard() const {
        return scoreboard_;
    }

    // std::vector<int> getScoreboard() const {
    //     return scoreboard_;
    // }

    const CSRDependencyGraph& getDependencyGraph() const {
        return dependencyGraph_;
    }
    const std::vector<std::shared_ptr<OpNode>>& getOpGraph() const {
        return opGraphById_;
    }
    const std::vector<TileRegion>& getTileRegions() const {
        return tileRegionsByIndex_;
    }
    const std::vector<OpRange>& getOpRanges() const {
        return rangesByOpId_;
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

    // std::vector<OpHandle> generateOpHandles() const {
    //     std::vector<OpHandle> handles;
    //     std::vector<OpHandle> generateOpHandles() const {
    //     std::vector<OpHandle> opHandles;

    //     for (const auto& opNode : opGraphById_) {
    //         if (opNode && opNode->opType != OpType::INPUT) {  // 排除 INPUT 类型
    //             OpHandle opHandle;
    //             opHandle.kernel_name = opNode->kernel_name.c_str();
    //             opHandle.obj_name = opNode->obj_name.c_str();
    //             opHandle.args = opNode->args;
    //             opHandle.args_size = opNode->args_size;
    //             opHandle.type = OpNode->ktype;

    //             opHandles.push_back(opHandle);
    //         }
    //     }

    //     return opHandles;
    // }

    void printTileList(std::vector<int> &ready) const {

        std::cout << "=== Ready Tiles ===" << std::endl;
        if (ready.empty()) {
            std::cout << "(none)" << std::endl;
            return;
        }
        for (int idx : ready) {
            std::cout << "Tile " << idx
                    << " (" << getTileInfo(idx) << ")"
                    << "  score=" << scoreboard_[idx]
                    << std::endl;
        }
        std::cout << std::endl;

    }

    void printResults() const {
        std::cout << "=== INPUT Nodes ===" << std::endl;
        for (size_t i = 0; i < inputNodes_.size(); ++i) {
            const auto& inputNode = inputNodes_[i];
            std::cout << "InputId " << i << " (" << inputNode->name << "): INPUT"
                      << ", shape: [";
            for (size_t j = 0; j < inputNode->shape.size(); ++j) {
                if (j > 0) std::cout << ", ";
                std::cout << inputNode->shape[j];
            }
            // std::cout << "], tile_size: [";
            // for (size_t j = 0; j < inputNode->tileInfo.tileSizes.size(); ++j) {
            //     if (j > 0) std::cout << ", ";
            //     std::cout << inputNode->tileInfo.tileSizes[j];
            // }
            std::cout << "]" << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Compute Operations ===" << std::endl;
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& op = opGraphById_[opId];
            std::cout << "OpId " << opId << " (" << op->output << "): " << opTypeToString(op->opType)
                      << ", inputs: [";
            for (size_t i = 0; i < op->inputs.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << op->inputs[i];
            }
            std::cout << "], shape: [";
            for (size_t i = 0; i < op->outputShape.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << op->outputShape[i];
            }
            std::cout << "], tile_size: [";
            for (size_t i = 0; i < op->tileInfo.tileSizes.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << op->tileInfo.tileSizes[i];
            }
            std::cout << "]" << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Op Index Ranges ===" << std::endl;
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& node = opGraphById_[opId];
            const auto& r = rangesByOpId_[opId];
            std::cout << "OpId " << opId << " ('" << node->output << "'): base_index="
                      << r.baseIndex << ", tileCounts=[";
            for (size_t i = 0; i < r.tileCounts.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << r.tileCounts[i];
            }
            std::cout << "], total=" << r.totalTiles << std::endl;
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