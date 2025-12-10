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
