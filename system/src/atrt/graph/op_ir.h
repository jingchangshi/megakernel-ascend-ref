#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "atrt/graph/affine.h"
#include "atrt/graph/op_public.h"

namespace mk {

enum class IteratorType : uint8_t {
    Parallel,
    Reduction,
};

enum class TileViewSourceKind : uint8_t {
    Input,
    Output,
};

struct TileTensorView {
    TileViewSourceKind sourceKind{TileViewSourceKind::Input};
    uint16_t sourceIndex{0};
    Shape shape;
    AffineMap sourceMap;
};

enum class TileAxisBindingKind : uint8_t {
    LoopSpan,
    Full,
    Point,
    OffsetSpan,
};

struct TileAxisBinding {
    TileAxisBindingKind kind{TileAxisBindingKind::LoopSpan};
    uint16_t loopIndex{0};
    int64_t point{0};
    int64_t offset{0};
};

struct TileTensorBinding {
    uint16_t viewIndex{0};
    std::vector<TileAxisBinding> axisBindings;
};

struct TileOpSpec {
    std::vector<TileTensorView> views;
    std::vector<IteratorType> iteratorTypes;
    std::vector<TileTensorBinding> inputs;
    std::vector<TileTensorBinding> outputs;
};

namespace tileop {

inline TileTensorView inputView(uint16_t inputIndex, Shape shape, AffineMap sourceMap) {
    return TileTensorView{
        TileViewSourceKind::Input,
        inputIndex,
        std::move(shape),
        std::move(sourceMap),
    };
}

inline TileTensorView outputView(uint16_t outputIndex, Shape shape, AffineMap sourceMap) {
    return TileTensorView{
        TileViewSourceKind::Output,
        outputIndex,
        std::move(shape),
        std::move(sourceMap),
    };
}

inline TileAxisBinding loopSpan(uint16_t loopIndex) {
    return TileAxisBinding{
        TileAxisBindingKind::LoopSpan,
        loopIndex,
        0,
        0,
    };
}

inline TileAxisBinding fullAxis() {
    return TileAxisBinding{
        TileAxisBindingKind::Full,
        0,
        0,
        0,
    };
}

inline TileAxisBinding pointAxis(int64_t point) {
    return TileAxisBinding{
        TileAxisBindingKind::Point,
        0,
        point,
        0,
    };
}

inline TileAxisBinding offsetSpan(uint16_t loopIndex, int64_t offset) {
    return TileAxisBinding{
        TileAxisBindingKind::OffsetSpan,
        loopIndex,
        0,
        offset,
    };
}

inline TileTensorBinding bind(uint16_t viewIndex, std::vector<TileAxisBinding> axisBindings) {
    return TileTensorBinding{viewIndex, std::move(axisBindings)};
}

inline TileOpSpec spec(std::vector<TileTensorView> views,
    std::vector<IteratorType> iteratorTypes,
    std::vector<TileTensorBinding> inputs,
    std::vector<TileTensorBinding> outputs) {
    return TileOpSpec{
        std::move(views),
        std::move(iteratorTypes),
        std::move(inputs),
        std::move(outputs),
    };
}

} // namespace tileop

} // namespace mk
