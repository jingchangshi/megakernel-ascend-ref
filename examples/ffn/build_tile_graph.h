#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <memory>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <queue>

#ifdef DEBUG
    #define DEBUG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)
#else
    #define DEBUG_PRINT(fmt, ...) // 空宏，编译时会被删除
#endif

enum class OpType {
    INPUT,
    MATMUL,
    ELEMENTWISE,
    SWIGLU
};

std::string opTypeToString(OpType type) {
    switch (type) {
        case OpType::INPUT: return "input";
        case OpType::MATMUL: return "matmul";
        case OpType::ELEMENTWISE: return "elementwise";
        case OpType::SWIGLU: return "swigly";
        default: return "unknown";
    }
}

struct TileRegion {
    int startRow, endRow;  // [startRow, endRow)
    int startCol, endCol;  // [startCol, endCol)

    TileRegion(int sr, int er, int sc, int ec)
            : startRow(sr), endRow(er), startCol(sc), endCol(ec) {}

    TileRegion() : startRow(0), endRow(0), startCol(0), endCol(0) {}

    // 检查两个区域是否有重叠
    bool overlaps(const TileRegion& other) const {
        return !(endRow <= other.startRow || startRow >= other.endRow ||
                 endCol <= other.startCol || startCol >= other.endCol);
    }

    bool isEmpty() const {
        return startRow >= endRow || startCol >= endCol;
    }
};

struct TileInfo { // for FFN, two dimension is enough
    int tileHeight;
    int tileWidth;

    TileInfo(int h, int w) : tileHeight(h), tileWidth(w) {}
};

struct OpTileMapping {
    std::string opId;
    int baseIndex;           // 该op在scoreboard中的起始索引
    int tileRows;
    int tileCols;
    int totalTiles;          // tileRows * tileCols
    
    OpTileMapping(const std::string& id, int base, int rows, int cols)
        : opId(id), baseIndex(base), tileRows(rows), tileCols(cols), totalTiles(rows * cols) {}
    
    // 计算tile[i,j]在scoreboard中的索引
    int getTileIndex(int i, int j) const {
        return baseIndex + i * tileCols + j;
    }
    
    // 从索引反推tile坐标
    std::pair<int, int> getTileCoords(int index) const {
        int localIndex = index - baseIndex;
        return {localIndex / tileCols, localIndex % tileCols};
    }
};

// CSR格式的依赖图
struct CSRDependencyGraph {
    std::vector<int> row_ptr;        // 每个tile的dependent开始位置
    std::vector<int> col_indices;    // dependent tile的索引
    int num_tiles;
    
    CSRDependencyGraph() : num_tiles(0) {}
    
    void initialize(int n) {
        num_tiles = n;
        row_ptr.assign(n + 1, 0);
        col_indices.clear();
    }
    
    // 添加依赖关系：当tile_from完成时，tile_to的score需要减1
    void addDependency(int tile_from, int tile_to) {
        // 暂时使用临时结构，最后统一构建CSR
    }
    
    // 获取tile完成后需要更新的dependent tiles
    std::vector<int> getDependents(int tile_index) const {
        if (tile_index >= num_tiles) return {};
        
        std::vector<int> dependents;
        for (int i = row_ptr[tile_index]; i < row_ptr[tile_index + 1]; ++i) {
            dependents.push_back(col_indices[i]);
        }
        return dependents;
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

class OpNode { // tensor level
public:
    std::string id;
    OpType opType;
    std::vector<std::string> inputs;
    std::vector<int> outputShape;
    TileInfo tileInfo;

    OpNode(const std::string& id, OpType type, const std::vector<std::string>& inputs,
           const std::vector<int>& shape, const TileInfo& tileInfo)
            : id(id), opType(type), inputs(inputs), outputShape(shape), tileInfo(tileInfo) {}
};

class TileOp {
public:
    std::string id;
    std::string originalOpId;
    OpType opType;
    std::pair<int, int> tileCoords;
    TileRegion region;  // 范围用于判断是否交叠
    std::vector<std::string> inputTiles;
    std::string outputTileId;
    int scoreboardIndex;  // 在scoreboard中的索引

    TileOp(const std::string& id, const std::string& originalOpId, OpType type,
           const std::pair<int, int>& coords, const TileRegion& region,
           const std::vector<std::string>& inputTiles, const std::string& outputTileId,
           int scoreboardIndex)
            : id(id), originalOpId(originalOpId), opType(type), tileCoords(coords),
              region(region), inputTiles(inputTiles), outputTileId(outputTileId), 
              scoreboardIndex(scoreboardIndex) {}
};

class OpGraphTileConverter {
private:
    std::map<std::string, std::shared_ptr<OpNode>> opGraph_;
    std::map<std::string, std::shared_ptr<TileOp>> tileOps_;
    std::map<std::string, TileRegion> tileRegions_;  // Tile ID到空间区域的映射
    std::map<std::string, std::set<std::string>> tileDependencies_;
    
    // 整型索引
    std::vector<OpTileMapping> opMappings_;          // op到索引范围的映射
    std::map<std::string, int> opToMappingIndex_;    // opId到mapping索引的映射
    std::map<std::string, int> tileToScoreIndex_;    // tileId到scoreboard索引的映射
    
    // 整型索引的scoreboard和依赖图
    std::vector<int> scoreboard_;                    // 整型索引的scoreboard
    CSRDependencyGraph dependencyGraph_;             // CSR格式的依赖图
    int totalTiles_;                                 // 总tile数量

    std::pair<int, int> getTileCount(const std::vector<int>& shape, const TileInfo& tileInfo) {
        if (shape.size() < 2) return {1, 1};

        int h = shape[shape.size() - 2];
        int w = shape[shape.size() - 1];

        int tileRows = (h + tileInfo.tileHeight - 1) / tileInfo.tileHeight;
        int tileCols = (w + tileInfo.tileWidth - 1) / tileInfo.tileWidth;

        return {tileRows, tileCols};
    }

    std::string generateTileId(const std::string& opId, int tileRow, int tileCol) {
        return opId + "_tile_" + std::to_string(tileRow) + "_" + std::to_string(tileCol);
    }

    std::string generateTileOpId(const std::string& opId, int tileRow, int tileCol) {
        return opId + "_tileop_" + std::to_string(tileRow) + "_" + std::to_string(tileCol);
    }

    TileRegion calculateTileRegion(const std::vector<int>& shape, const TileInfo& tileInfo,
                                   int tileRow, int tileCol) {
        if (shape.size() < 2) return TileRegion(0, 1, 0, 1);

        int h = shape[shape.size() - 2];
        int w = shape[shape.size() - 1];

        int startRow = tileRow * tileInfo.tileHeight;
        int endRow = std::min(startRow + tileInfo.tileHeight, h);
        int startCol = tileCol * tileInfo.tileWidth;
        int endCol = std::min(startCol + tileInfo.tileWidth, w);

        return TileRegion(startRow, endRow, startCol, endCol);
    }

    void setupIndexMapping() {
        opMappings_.clear();
        opToMappingIndex_.clear();
        totalTiles_ = 0;
        
        int mappingIndex = 0;
        for (auto& [opId, opNode] : opGraph_) {
            auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
            int totalOpTiles = tileRows * tileCols;
            
            opMappings_.emplace_back(opId, totalTiles_, tileRows, tileCols);
            opToMappingIndex_[opId] = mappingIndex++;
            
            totalTiles_ += totalOpTiles;
        }
        
        DEBUG_PRINT("Total tiles: %d\n", totalTiles_);
        for (const auto& mapping : opMappings_) {
            DEBUG_PRINT("Op %s: base=%d, tiles=%dx%d, total=%d\n", 
                       mapping.opId.c_str(), mapping.baseIndex, 
                       mapping.tileRows, mapping.tileCols, mapping.totalTiles);
        }
    }

    int getTileScoreboardIndex(const std::string& opId, int tileRow, int tileCol) {
        int mappingIdx = opToMappingIndex_[opId];
        return opMappings_[mappingIdx].getTileIndex(tileRow, tileCol);
    }

    void processInputOp(std::shared_ptr<OpNode> opNode) {
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);

        for (int i = 0; i < tileRows; ++i) {
            for (int j = 0; j < tileCols; ++j) {
                std::string tileOpId = generateTileOpId(opNode->id, i, j);
                std::string outputTileId = generateTileId(opNode->id, i, j);

                TileRegion region = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int scoreIndex = getTileScoreboardIndex(opNode->id, i, j);

                auto tileOp = std::make_shared<TileOp>(
                        tileOpId,
                        opNode->id,
                        opNode->opType,
                        std::make_pair(i, j),
                        region,
                        std::vector<std::string>(), // 输入为空
                        outputTileId,
                        scoreIndex
                );

                tileOps_[tileOpId] = tileOp;
                tileRegions_[outputTileId] = region;
                tileToScoreIndex_[outputTileId] = scoreIndex;
            }
        }
    }

    void processMatmulOp(std::shared_ptr<OpNode> opNode) {
        if (opNode->inputs.size() != 2) {
            std::cerr << "Error: Matmul operation must have exactly 2 inputs" << std::endl;
            return;
        }

        const std::string& inputAId = opNode->inputs[0];
        const std::string& inputBId = opNode->inputs[1];

        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);
        auto aNode = opGraph_[inputAId];
        auto bNode = opGraph_[inputBId];

        for (int i = 0; i < tileRows; ++i) {
            for (int j = 0; j < tileCols; ++j) {
                DEBUG_PRINT("processing tile (%d,%d)\n", i, j);
                std::string tileOpId = generateTileOpId(opNode->id, i, j);
                std::string outputTileId = generateTileId(opNode->id, i, j);

                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int scoreIndex = getTileScoreboardIndex(opNode->id, i, j);

                std::vector<std::string> inputTiles;

                // C[i,j] = sum_k(A[i,k] * B[k,j])

                auto [aTileRows, aTileCols] = getTileCount(aNode->outputShape, aNode->tileInfo);
                for (int aRow = 0; aRow < aTileRows; ++aRow) {
                    for (int aCol = 0; aCol < aTileCols; ++aCol) {
                        DEBUG_PRINT("processing a Tile (%d,%d)\n", aRow, aCol);
                        TileRegion aRegion = calculateTileRegion(aNode->outputShape, aNode->tileInfo, aRow, aCol);

                        // 检查 A Tile 的行范围是否与输出 Tile 的行范围重叠
                        if (aRegion.startRow < outputRegion.endRow && aRegion.endRow > outputRegion.startRow) {
                            std::string aTileId = generateTileId(inputAId, aRow, aCol);
                            inputTiles.push_back(aTileId);
                        }
                    }
                }

                auto [bTileRows, bTileCols] = getTileCount(bNode->outputShape, bNode->tileInfo);
                for (int bRow = 0; bRow < bTileRows; ++bRow) {
                    for (int bCol = 0; bCol < bTileCols; ++bCol) {
                        TileRegion bRegion = calculateTileRegion(bNode->outputShape, bNode->tileInfo, bRow, bCol);

                        // 检查 B Tile 的列范围是否与输出 Tile 的列范围重叠
                        if (bRegion.startCol < outputRegion.endCol && bRegion.endCol > outputRegion.startCol) {
                            std::string bTileId = generateTileId(inputBId, bRow, bCol);
                            inputTiles.push_back(bTileId);
                        }
                    }
                }

                auto tileOp = std::make_shared<TileOp>(
                        tileOpId,
                        opNode->id,
                        opNode->opType,
                        std::make_pair(i, j),
                        outputRegion,
                        inputTiles,
                        outputTileId,
                        scoreIndex
                );

                tileOps_[tileOpId] = tileOp;
                tileRegions_[outputTileId] = outputRegion;
                tileToScoreIndex_[outputTileId] = scoreIndex;
            }
        }
    }

    void processElementwiseOp(std::shared_ptr<OpNode> opNode) {
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);

        for (int i = 0; i < tileRows; ++i) {
            for (int j = 0; j < tileCols; ++j) {
                std::string tileOpId = generateTileOpId(opNode->id, i, j);
                std::string outputTileId = generateTileId(opNode->id, i, j);

                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j);
                int scoreIndex = getTileScoreboardIndex(opNode->id, i, j);

                std::vector<std::string> inputTiles;

                for (const std::string& inputOpId : opNode->inputs) {
                    auto inputNode = opGraph_[inputOpId];
                    auto [inputTileRows, inputTileCols] = getTileCount(inputNode->outputShape, inputNode->tileInfo);

                    for (int iRow = 0; iRow < inputTileRows; ++iRow) {
                        for (int iCol = 0; iCol < inputTileCols; ++iCol) {
                            TileRegion inputRegion = calculateTileRegion(inputNode->outputShape, inputNode->tileInfo, iRow, iCol);

                            // 检查输入 Tile 与 Tile 是否有重叠
                            if (inputRegion.overlaps(outputRegion)) {
                                std::string inputTileId = generateTileId(inputOpId, iRow, iCol);
                                inputTiles.push_back(inputTileId);
                            }
                        }
                    }
                }

                auto tileOp = std::make_shared<TileOp>(
                        tileOpId,
                        opNode->id,
                        opNode->opType,
                        std::make_pair(i, j),
                        outputRegion,
                        inputTiles,
                        outputTileId,
                        scoreIndex
                );

                tileOps_[tileOpId] = tileOp;
                tileRegions_[outputTileId] = outputRegion;
                tileToScoreIndex_[outputTileId] = scoreIndex;
            }
        }
    }

    void processSwiGLUElementwiseOp(std::shared_ptr<OpNode> opNode){
        auto [tileRows, tileCols] = getTileCount(opNode->outputShape, opNode->tileInfo);

        assert(opNode->inputs.size() == 1); // 该算子只有一个输入

        for(int i = 0; i < tileRows; ++i){
            for(int j = 0; j < tileCols; ++j){
                std::string tileOpId = generateTileOpId(opNode->id, i, j);
                std::string outputTileId = generateTileId(opNode->id, i, j);

                TileRegion outputRegion = calculateTileRegion(opNode->outputShape, opNode->tileInfo, i, j); 
                int scoreIndex = getTileScoreboardIndex(opNode->id, i, j);

                std::vector<std::string> inputTiles;

                auto inputOpId = opNode->inputs[0];
                auto inputNode = opGraph_[inputOpId];

                assert(inputNode->outputShape[1] == 2 * opNode->outputShape[1]);

                auto [inputTileRows, inputTileCols] = getTileCount(inputNode->outputShape, inputNode->tileInfo);

                for(int iRow = 0; iRow < inputTileRows; ++iRow){
                    for(int iCol = 0; iCol < inputTileCols; ++iCol){
                        TileRegion inputRegion = calculateTileRegion(inputNode->outputShape, inputNode->tileInfo, iRow, iCol);

                        if(inputRegion.startCol >= opNode->outputShape[1]){
                            inputRegion.startCol -= opNode->outputShape[1];
                            inputRegion.endCol   -= opNode->outputShape[1];
                        } // 输入存储在左右两部分，所以需要这样算一下。

                        if(inputRegion.overlaps(outputRegion)){
                            std::string inputTileId = generateTileId(inputOpId, iRow, iCol);
                            inputTiles.push_back(inputTileId);
                        }
                    }
                }

                auto tileOp = std::make_shared<TileOp>(
                    tileOpId,
                    opNode->id,
                    opNode->opType,
                    std::make_pair(i, j),
                    outputRegion,
                    inputTiles,
                    outputTileId,
                    scoreIndex
                );

                tileOps_[tileOpId] = tileOp;
                tileRegions_[outputTileId] = outputRegion;
                tileToScoreIndex_[outputTileId] = scoreIndex;
            }
        }
    }

    void convertToTileOps() {
        tileOps_.clear();
        tileRegions_.clear();
        tileToScoreIndex_.clear();

        for (auto& [opId, opNode] : opGraph_) {
            switch (opNode->opType) {
                case OpType::INPUT:
                    processInputOp(opNode);
                    break;
                case OpType::MATMUL:
                    processMatmulOp(opNode);
                    break;
                case OpType::ELEMENTWISE:
                    processElementwiseOp(opNode);
                    break;
                case OpType::SWIGLU:
                    processSwiGLUElementwiseOp(opNode);
                    break;
            }
        }
    }

    void buildDependencies() {
        tileDependencies_.clear();

        for (auto& [tileOpId, tileOp] : tileOps_) {
            std::set<std::string> dependencies;

            for (const std::string& inputTileId : tileOp->inputTiles) {
                for (auto& [otherTileOpId, otherTileOp] : tileOps_) {
                    if (otherTileOp->outputTileId == inputTileId) {
                        dependencies.insert(otherTileOpId);
                        break;
                    }
                }
            }

            tileDependencies_[tileOpId] = dependencies;
        }
    }

    void buildCSRDependencyGraph() {
        // 初始化CSR图
        dependencyGraph_.initialize(totalTiles_);
        
        // 构建临时的邻接表：from_tile -> [to_tile1, to_tile2, ...]
        std::vector<std::vector<int>> tempAdjList(totalTiles_);
        
        // 遍历所有依赖关系
        for (auto& [tileOpId, dependencies] : tileDependencies_) {
            auto tileOp = tileOps_[tileOpId];
            int toTileIndex = tileOp->scoreboardIndex;
            
            for (const std::string& depTileOpId : dependencies) {
                auto depTileOp = tileOps_[depTileOpId];
                int fromTileIndex = depTileOp->scoreboardIndex;
                
                // 当fromTileIndex完成时，toTileIndex的score应该减1
                tempAdjList[fromTileIndex].push_back(toTileIndex);
            }
        }
        
        // 构建CSR格式
        dependencyGraph_.row_ptr[0] = 0;
        for (int i = 0; i < totalTiles_; ++i) {
            // 排序并去重
            std::sort(tempAdjList[i].begin(), tempAdjList[i].end());
            tempAdjList[i].erase(std::unique(tempAdjList[i].begin(), tempAdjList[i].end()), 
                                tempAdjList[i].end());
            
            dependencyGraph_.row_ptr[i + 1] = dependencyGraph_.row_ptr[i] + tempAdjList[i].size();
            
            for (int neighbor : tempAdjList[i]) {
                dependencyGraph_.col_indices.push_back(neighbor);
            }
        }
    }

    void calculateScoreboard() {
        scoreboard_.assign(totalTiles_, 0);

        for (auto& [tileOpId, dependencies] : tileDependencies_) {
            auto tileOp = tileOps_[tileOpId];
            scoreboard_[tileOp->scoreboardIndex] = static_cast<int>(dependencies.size());
        }
    }

public:
    void addOp(std::shared_ptr<OpNode> opNode) {
        opGraph_[opNode->id] = opNode;
    }

    void process() {
        setupIndexMapping();        // 设置索引映射
        convertToTileOps();        // 转换为tile ops
        buildDependencies();       // 构建依赖关系
        buildCSRDependencyGraph(); // 构建CSR依赖图
        calculateScoreboard();     // 计算scoreboard
    }


    // 根据tile索引获取对应的op信息
    std::string getTileInfo(int tileIndex) const {
        for (const auto& mapping : opMappings_) {
            if (tileIndex >= mapping.baseIndex && 
                tileIndex < mapping.baseIndex + mapping.totalTiles) {
                auto [i, j] = mapping.getTileCoords(tileIndex);
                return mapping.opId + "[" + std::to_string(i) + "," + std::to_string(j) + "]";
            }
        }
        return "unknown[" + std::to_string(tileIndex) + "]";
    }

    // Getters
    const std::map<std::string, std::shared_ptr<TileOp>>& getTileOps() const {
        return tileOps_;
    }

    const std::map<std::string, std::set<std::string>>& getDependencies() const {
        return tileDependencies_;
    }

    const std::vector<int>& getScoreboard() const {
        return scoreboard_;
    }

    const CSRDependencyGraph& getDependencyGraph() const {
        return dependencyGraph_;
    }

    const std::vector<OpTileMapping>& getOpMappings() const {
        return opMappings_;
    }

    const std::map<std::string, std::shared_ptr<OpNode>>& getOpGraph() const {
        return opGraph_;
    }

    const std::map<std::string, TileRegion>& getTileRegions() const {
        return tileRegions_;
    }

    void printResults() const {
        std::cout << "=== Operation Graph ===" << std::endl;
        for (const auto& [opId, op] : opGraph_) {
            std::cout << "Op " << opId << ": " << opTypeToString(op->opType)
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

        std::cout << "=== Op Index Mappings ===" << std::endl;
        for (const auto& mapping : opMappings_) {
            std::cout << "Op " << mapping.opId << ": base_index=" << mapping.baseIndex
                      << ", tiles=" << mapping.tileRows << "x" << mapping.tileCols
                      << ", total=" << mapping.totalTiles << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Integer Scoreboard ===" << std::endl;
        for (int i = 0; i < totalTiles_; ++i) {
            std::cout << "Tile " << i << " (" << getTileInfo(i) << "): score=" 
                      << scoreboard_[i] << std::endl;
        }
        std::cout << std::endl;

        // 打印依赖图的一小部分作为示例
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