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
    INPUT,
    MATMUL,
    ELEMENTWISE,
    SWIGLU,
    UNKNOWN
};

struct OpRange {
    int baseIndex;
    int tileRows;
    int tileCols;
    int padding = 0; // to make sure 8bytes aligned
};

std::string opTypeToString(OpType type) {
    switch (type) {
        case OpType::INPUT:      return "input";
        case OpType::MATMUL:     return "matmul";
        case OpType::ELEMENTWISE:return "elementwise";
        case OpType::SWIGLU:     return "swiglu";
        default:                 return "unknown";
    }
}

// ===== Geometry =====
struct TileRegion {
    int startRow, endRow;  // [startRow, endRow)
    int startCol, endCol;  // [startCol, endCol)

    TileRegion(int sr, int er, int sc, int ec)
        : startRow(sr), endRow(er), startCol(sc), endCol(ec) {}
    TileRegion() : startRow(0), endRow(0), startCol(0), endCol(0) {}

    bool overlaps(const TileRegion& other) const {
        return !(endRow <= other.startRow || startRow >= other.endRow ||
                 endCol <= other.startCol || startCol >= other.endCol);
    }
    bool isEmpty() const {
        return startRow >= endRow || startCol >= endCol;
    }
};

struct TileInfo {
    int tileHeight;
    int tileWidth;
    TileInfo(int h, int w) : tileHeight(h), tileWidth(w) {}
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
    std::pair<int,int> tileCoords;     // (i,j)
    TileRegion region;
    std::vector<int> inputTileIndices; // 输入依赖
    int scoreboardIndex;               // 全局 tile 索引

    TileOp(int originalOpId_,
           const std::string& originalOutputName_,
           OpType type,
           const std::pair<int,int>& coords,
           const TileRegion& region_,
           std::vector<int> inputTileIndices_,
           int scoreboardIndex_)
      : originalOpId(originalOpId_), originalOutputName(originalOutputName_), opType(type),
        tileCoords(coords), region(region_), inputTileIndices(std::move(inputTileIndices_)),
        scoreboardIndex(scoreboardIndex_) {}
};

class OpGraphTileConverter {
private:
    std::vector<std::shared_ptr<OpNode>> opGraphById_;
    int opNum_ = 0;
    // output 名称 -> opId（生成该output的op）
    std::unordered_map<std::string, int> nameToId_;

    // INPUT Op的单独管理
    std::vector<std::shared_ptr<OpNode>> inputOps_;
    std::unordered_map<std::string, int> inputNameToIndex_;

    std::vector<std::shared_ptr<TileOp>> tileOps_; // 下标 = 全局 tile index
    std::vector<TileRegion> tileRegionsByIndex_;   // 下标 = 全局 tile index
    
    std::vector<OpRange> rangesByOpId_;             // 下标 == opId
    std::vector<int> indexToOpId_;                  // 全局 tileIndex -> opId
    
    // scoreboard / CSR
    std::vector<int> scoreboard_;
    CSRDependencyGraph dependencyGraph_;
    int totalTiles_ = 0;

    std::pair<int, int> getTileCount(const std::vector<int>& shape, const TileInfo& tileInfo) {
        if (shape.size() < 2) return {1, 1};

        int h = shape[shape.size() - 2];
        int w = shape[shape.size() - 1];
        
        int tileRows = (h + tileInfo.tileHeight - 1) / tileInfo.tileHeight;
        int tileCols = (w + tileInfo.tileWidth - 1) / tileInfo.tileWidth;
        
        return {tileRows, tileCols};
    }

    TileRegion calculateTileRegion(const std::vector<int>& shape, const TileInfo& tileInfo,
                                   int tileRow, int tileCol) {
        if (shape.size() < 2) return TileRegion(0, 1, 0, 1);

        int h = shape[shape.size() - 2];
        int w = shape[shape.size() - 1];
        
        int startRow = tileRow * tileInfo.tileHeight;
        int endRow   = std::min(startRow + tileInfo.tileHeight, h);
        
        int startCol = tileCol * tileInfo.tileWidth;
        int endCol   = std::min(startCol + tileInfo.tileWidth, w);

        return TileRegion(startRow, endRow, startCol, endCol);
    }

    // 把外部的字符串输入解析成内部整型 opId
    std::pair<bool, int> resolveInput(const std::string& ref) const {
        // 首先检查是否是INPUT op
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
        rangesByOpId_.assign(opGraphById_.size(), OpRange{0,0,0});
        indexToOpId_.clear();
        totalTiles_ = 0;

        // 顺序按 opId（0..opNum_-1）
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& opNode = opGraphById_[opId];
            if (!opNode) continue; // 理论上不会发生
            auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
            int totalOpTiles = tileRows * tileCols;

            rangesByOpId_[opId] = OpRange{ totalTiles_, tileRows, tileCols };
            
            for (int i = 0; i < totalOpTiles; ++i){
                indexToOpId_.push_back(opId);
            }

            totalTiles_ += totalOpTiles;
        }

        DEBUG_PRINT("Total tiles: %d\n", totalTiles_);
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& node = opGraphById_[opId];
            const auto& r = rangesByOpId_[opId];
            DEBUG_PRINT("Op %d('%s'): base=%d, tiles=%dx%d, total=%d\n",
                opId, node->output.c_str(), r.baseIndex, r.tileRows, r.tileCols, r.tileRows * r.tileCols);
        }
    }

    // 全局 tile 索引
    int getTileScoreboardIndex(int opId, int tileRow, int tileCol) const {
        const auto& r = rangesByOpId_[opId];
        return r.baseIndex + tileRow * r.tileCols + tileCol;
    }

    // ===== tiling for each op =====
    void processUnknownOp(const std::shared_ptr<OpNode>& opNode){
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
        for(int i = 0; i < tileRows; ++i){
            for(int j = 0; j < tileCols; ++j){
                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int curIdx              = getTileScoreboardIndex(opNode->opId, i, j);

                std::vector<int> inputIdxs;
                for(const std::string& inputRef : opNode->inputs) {
                    auto [isInput, inputId] = resolveInput(inputRef);
                    if (isInput) {
                        continue; // INPUT总是ready的，无需添加到依赖中
                    }

                    auto inputNode = opGraphById_[inputId];
                    auto [iRows, iCols] = getTileCount(inputNode->outputShape, inputNode->tileInfo);
                    // 依赖整个前序Op
                    for(int ii = 0; ii < iRows; ++ii){
                        for( int jj = 0; jj < iCols; ++jj){
                            inputIdxs.push_back(getTileScoreboardIndex(inputId, ii, jj));
                        }
                    }
                }
                tileRegionsByIndex_[curIdx] = outputRegion;

                auto tileOp = std::make_shared<TileOp>(
                    opNode->opId, opNode->output, opNode->opType,
                    std::make_pair(i, j), outputRegion, std::move(inputIdxs), curIdx
                );
                tileOps_[curIdx] = tileOp;
            }
        }
    }

    // void processInputOp(const std::shared_ptr<OpNode>& opNode) {
    //     auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
    //     for (int i = 0; i < tileRows; ++i) {
    //         for (int j = 0; j < tileCols; ++j) {
    //             TileRegion region = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
    //             int curIdx        = getTileScoreboardIndex(opNode->opId, i, j);

    //             tileRegionsByIndex_[curIdx] = region;

    //             // auto tileOp = std::make_shared<TileOp>(
    //             //     opNode->opId, opNode->output, opNode->opType,
    //             //     std::make_pair(i, j), region, std::vector<int>{}, curIdx
    //             // );
    //             // tileOps_[curIdx] = tileOp;
    //         }
    //     }
    // }

    void processMatmulOp(const std::shared_ptr<OpNode>& opNode) {
        if (opNode->inputs.size() != 2) {
            std::cerr << "Error: Matmul operation must have exactly 2 inputs" << std::endl;
            return;
        }
        
        auto [aIsInput, aId] = resolveInput(opNode->inputs[0]);
        auto [bIsInput, bId] = resolveInput(opNode->inputs[1]);

        std::shared_ptr<OpNode> aNode = aIsInput ? inputOps_[aId] : opGraphById_[aId];
        std::shared_ptr<OpNode> bNode = bIsInput ? inputOps_[bId] : opGraphById_[bId];
        
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);

        for (int i = 0; i < tileRows; ++i) {
            for (int j = 0; j < tileCols; ++j) {
                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int curIdx              = getTileScoreboardIndex(opNode->opId, i, j);

                std::vector<int> inputIdxs;

                // A 的行重叠
                if (!aIsInput) {
                    auto [aTileRows, aTileCols] = getTileCount(aNode->outputShape, aNode->tileInfo);
                    for (int aRow = 0; aRow < aTileRows; ++aRow) {
                        for (int aCol = 0; aCol < aTileCols; ++aCol) {
                            TileRegion aRegion = calculateTileRegion(aNode->outputShape, aNode->tileInfo, aRow, aCol);
                            if (aRegion.startRow < outputRegion.endRow && aRegion.endRow > outputRegion.startRow) {
                                inputIdxs.push_back(getTileScoreboardIndex(aId, aRow, aCol));
                            }
                        }
                    }
                }
                // B 的列重叠
                if (!bIsInput) {
                    auto [bTileRows, bTileCols] = getTileCount(bNode->outputShape, bNode->tileInfo);
                    for (int bRow = 0; bRow < bTileRows; ++bRow) {
                        for (int bCol = 0; bCol < bTileCols; ++bCol) {
                            TileRegion bRegion = calculateTileRegion(bNode->outputShape, bNode->tileInfo, bRow, bCol);
                            if (bRegion.startCol < outputRegion.endCol && bRegion.endCol > outputRegion.startCol) {
                                inputIdxs.push_back(getTileScoreboardIndex(bId, bRow, bCol));
                            }
                        }
                    }
                }

                tileRegionsByIndex_[curIdx] = outputRegion;

                auto tileOp = std::make_shared<TileOp>(
                    opNode->opId, opNode->output, opNode->opType,
                    std::make_pair(i, j), outputRegion, std::move(inputIdxs), curIdx
                );
                tileOps_[curIdx] = tileOp;
            }
        }
    }

    void processElementwiseOp(const std::shared_ptr<OpNode>& opNode) {
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
        for (int i = 0; i < tileRows; ++i) {
            for (int j = 0; j < tileCols; ++j) {
                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int curIdx              = getTileScoreboardIndex(opNode->opId, i, j);

                std::vector<int> inputIdxs;
                for (const std::string& inputRef : opNode->inputs) {
                    auto [isInput, inputId] = resolveInput(inputRef);
                    if (isInput) {
                        continue;
                    }

                    auto inputNode = opGraphById_[inputId];
                    auto [iRows, iCols] = getTileCount(inputNode->outputShape, inputNode->tileInfo);
                    for (int ii = 0; ii < iRows; ++ii) {
                        for (int jj = 0; jj < iCols; ++jj) {
                            TileRegion inReg = calculateTileRegion(inputNode->outputShape, inputNode->tileInfo, ii, jj);
                            if (inReg.overlaps(outputRegion)) {
                                inputIdxs.push_back(getTileScoreboardIndex(inputId, ii, jj));
                            }
                        }
                    }
                }

                tileRegionsByIndex_[curIdx] = outputRegion;

                auto tileOp = std::make_shared<TileOp>(
                    opNode->opId, opNode->output, opNode->opType,
                    std::make_pair(i, j), outputRegion, std::move(inputIdxs), curIdx
                );
                tileOps_[curIdx] = tileOp;
            }
        }
    }

    void processSwiGLUElementwiseOp(const std::shared_ptr<OpNode>& opNode){
        assert(opNode->inputs.size() == 1); // 该算子只有一个输入
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);

        auto [inputIsInput, inputId] = resolveInput(opNode->inputs[0]);
        std::shared_ptr<OpNode> inputNode = inputIsInput ? inputOps_[inputId] : opGraphById_[inputId];

        assert(inputNode->outputShape[1] == 2 * opNode->outputShape[1]);

        for (int i = 0; i < tileRows; ++i){
            for (int j = 0; j < tileCols; ++j){
                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int curIdx              = getTileScoreboardIndex(opNode->opId, i, j);

                std::vector<int> inputIdxs;

                if(!inputIsInput){
                    auto [iRows, iCols] = getTileCount(inputNode->outputShape, inputNode->tileInfo);
                    for (int ii = 0; ii < iRows; ++ii){
                        for (int jj = 0; jj < iCols; ++jj){
                            TileRegion inReg = calculateTileRegion(inputNode->outputShape, inputNode->tileInfo, ii, jj);
                            if (inReg.startCol >= opNode->outputShape[1]) {
                                inReg.startCol -= opNode->outputShape[1];
                                inReg.endCol   -= opNode->outputShape[1];
                            }
                            if (inReg.overlaps(outputRegion)){
                                inputIdxs.push_back(getTileScoreboardIndex(inputId, ii, jj));
                            }
                        }
                    }
                }

                tileRegionsByIndex_[curIdx] = outputRegion;

                auto tileOp = std::make_shared<TileOp>(
                    opNode->opId, opNode->output, opNode->opType,
                    std::make_pair(i, j), outputRegion, std::move(inputIdxs), curIdx
                );
                tileOps_[curIdx] = tileOp;
            }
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
    // addOp：自动分配连续 opId（0..N-1），并建立名称映射
    void addOp(const std::shared_ptr<OpNode>& opNode) {
        if (opNode->opType == OpType::INPUT) {
            addInputOp(opNode);
        } else {
            opNode->opId = opNum_++;
            opGraphById_.push_back(opNode);
            nameToId_[opNode->output] = opNode->opId;
        }
    }

    void addInputOp(const std::shared_ptr<OpNode>& inputOp) {
        assert(inputOp->opType == OpType::INPUT);
        inputNameToIndex_[inputOp->output] = inputOps_.size();
        inputOps_.push_back(inputOp);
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
        int local = tileIndex - r.baseIndex;
        int i = local / r.tileCols;
        int j = local % r.tileCols;
        return node->output + "[" + std::to_string(i) + "," + std::to_string(j) + "]";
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
        std::cout << "=== INPUT Operations ===" << std::endl;
        for (size_t i = 0; i < inputOps_.size(); ++i) {
            const auto& op = inputOps_[i];
            std::cout << "InputId " << i << " (" << op->output << "): " << opTypeToString(op->opType)
                      << ", shape: [";
            for (size_t j = 0; j < op->outputShape.size(); ++j) {
                if (j > 0) std::cout << ", ";
                std::cout << op->outputShape[j];
            }
            std::cout << "], tile_size: " << op->tileInfo.tileHeight
                      << "x" << op->tileInfo.tileWidth << std::endl;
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
            std::cout << "], tile_size: " << op->tileInfo.tileHeight
                      << "x" << op->tileInfo.tileWidth << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Op Index Ranges ===" << std::endl;
        for (int opId = 0; opId < (int)opGraphById_.size(); ++opId) {
            const auto& node = opGraphById_[opId];
            const auto& r = rangesByOpId_[opId];
            std::cout << "OpId " << opId << " ('" << node->output << "'): base_index="
                      << r.baseIndex << ", tiles=" << r.tileRows << "x" << r.tileCols
                      << ", total=" << (r.tileRows * r.tileCols) << std::endl;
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