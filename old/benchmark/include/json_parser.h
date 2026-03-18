#pragma once

#include <iostream>
#include <fstream>
#include <nlohmann/json.hpp>
#include <vector>
#include <string>

using json = nlohmann::json;

class JsonParser {
public:
    JsonParser() = default;
    ~JsonParser() = default;

    int parseJson(const std::string& filePath) {
        std::ifstream inputJson(filePath);
        if (!inputJson.is_open()) {
            std::cerr << "无法打开json文件" << std::endl;
            return -1;
        }

        json j;
        inputJson >> j;

        operatorType = j["operator"];

        dataType = j["dtype"];

        shapeRanges.clear();
        for (const auto& dim : j["shape"]) {
            if (dim.contains("name") && dim["name"].is_string()) {
                shapeNames.push_back(dim["name"]);
            } else {
                shapeNames.push_back("s" + std::to_string(shapeNames.size()));
            }

            auto shape = dim["range"];

            if (dim.contains("range_type") && dim["range_type"].is_string() && dim["range_type"] == "list") {
                shapeRanges.push_back(shape);
            } else { // 默认是stride形式
                shapeRanges.push_back(generateRange(shape[0], shape[1], shape[2]));
            }
        }

        tileShapeRanges.clear();
        for (const auto& dim : j["tile_shape"]) {
            if (dim.contains("name") && dim["name"].is_string()) {
                tileShapeNames.push_back(dim["name"]);
            } else {
                tileShapeNames.push_back("t" + std::to_string(tileShapeNames.size()));
            }

            auto shape = dim["range"];

            if (dim.contains("range_type") && dim["range_type"].is_string() && dim["range_type"] == "list") {
                tileShapeRanges.push_back(shape);
            } else { // 默认是stride形式
                tileShapeRanges.push_back(generateRange(shape[0], shape[1], shape[2]));
            }
        }

        std::vector<uint64_t> currentShapeCombination(shapeRanges.size());
        generateCombinationsRecursive(shapeRanges, 0, currentShapeCombination, allShapeCombinations);

        std::vector<uint64_t> currentTileShapeCombination(tileShapeRanges.size());
        generateCombinationsRecursive(tileShapeRanges, 0, currentTileShapeCombination, allTileShapeCombinations);

        return 0;
    }

    std::string getOperatorType() const {
        return operatorType;
    }

    std::string getDataType() const {
        return dataType;
    }

    const std::vector<std::vector<uint64_t>>& getShapeCombinations() const {
        return allShapeCombinations;
    }

    const std::vector<std::vector<uint64_t>>& getTileShapeCombinations() const {
        return allTileShapeCombinations;
    }

    std::string getAllDimNamesCSV() const {
        std::ostringstream oss;
        bool first = true;
        for (const auto& n : shapeNames) {
            if (!first) oss << ',';
            oss << n;
            first = false;
        }
        for (const auto& n : tileShapeNames) {
            if (!first) oss << ',';
            oss << n;
        }
        return oss.str();
    }

    /**
     * @brief 写一行 shape + tileShape 到 CSV
     *
     * 行格式：
     *   shape..., tileShape...
     *
     * Header（shapeNames + tileShapeNames）会在文件为空时自动写入一次
     *
     * @param out 已打开的 CSV 输出流（生命周期由调用方管理）
     * @param shape 当前 shape（vector<uint64_t>）
     * @param tileShape 当前 tileShape（vector<uint64_t>）
     */
    inline void writeShapeTileCsvRow(
        std::ofstream& out,
        const std::vector<uint64_t>& shape,
        const std::vector<uint64_t>& tileShape
    ) const {
        if (!out.is_open()) {
            throw std::runtime_error("writeShapeTileCsvRow: CSV 输出流未打开");
        }
        if (shape.size() != shapeNames.size()) {
            throw std::runtime_error("writeShapeTileCsvRow: shape 维度数量与 JSON 中 shape.name 不一致");
        }
        if (tileShape.size() != tileShapeNames.size()) {
            throw std::runtime_error("writeShapeTileCsvRow: tileShape 维度数量与 JSON 中 tile_shape.name 不一致");
        }

        // ---- 自动写 header（仅一次）----
        if (out.tellp() == std::streampos(0)) {
            out << getAllDimNamesCSV() << '\n';
        }

        // ---- 写数据行 ----
        bool first = true;
        for (auto v : shape) {
            if (!first) out << ',';
            out << v;
            first = false;
        }
        for (auto v : tileShape) {
            if (!first) out << ',';
            out << v;
            first = false;
        }
        out << '\n';
    }

private:
    // 生成从 start 到 end 的所有步幅为 stride 的组合
    std::vector<uint64_t> generateRange(uint64_t start, uint64_t end, uint64_t stride) {
        std::vector<uint64_t> range;
        for (uint64_t i = start; i <= end; i += stride) {
            range.push_back(i);
        }
        return range;
    }

    // 递归生成维度组合
    void generateCombinationsRecursive(const std::vector<std::vector<uint64_t>>& ranges, size_t dim,
                                       std::vector<uint64_t>& current, std::vector<std::vector<uint64_t>>& result) {
        if (dim == ranges.size()) {
            result.push_back(current);
            return;
        }

        for (auto val : ranges[dim]) {
            current[dim] = val;
            generateCombinationsRecursive(ranges, dim + 1, current, result);
        }
    }

    std::string operatorType;
    std::string dataType;
    std::vector<std::vector<uint64_t>> shapeRanges;
    std::vector<std::vector<uint64_t>> tileShapeRanges;
    std::vector<std::vector<uint64_t>> allShapeCombinations;
    std::vector<std::vector<uint64_t>> allTileShapeCombinations;
    std::vector<std::string> shapeNames;
    std::vector<std::string> tileShapeNames;
};
