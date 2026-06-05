#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "atrt/graph/affine.h"
#include "atrt/graph/shape_expr.h"

namespace mk {

// --- AxisMap: how one axis of an input tensor maps to an output tile's coordinates ---

struct AxisMap {
    enum class Kind : uint8_t {
        Dim,            // Follow output tile's named dimension
        All,            // Read entire axis
        Slice,          // Fixed interval [lo, hi)
        Offset,         // Follow named dimension with constant offset
        Affine,         // General affine expression of tile dims
        DataDependent,  // Data-dependent indexing, conservative
    };

    Kind kind{Kind::Dim};
    std::string dimRef;              // Dim, Offset: which output tileDim to follow
    int64_t lo{0}, hi{0};           // Slice: fixed interval [lo, hi)
    int64_t offset{0};              // Offset: constant shift (resolved form)
    // Offset (dynamic form): if set, planner resolves to int64_t offset at
    // lowering time from the schema's actual input shapes. Once resolved
    // the pointer is cleared and only `offset` is meaningful.
    std::shared_ptr<ShapeDimExpr> offsetExpr;
    AffineExpr affineExpr;          // Affine (single-expr): read region from expr
    AffineExpr affineHiExpr;        // Affine (two-expr): hi bound expression
    bool hasTwoExpr{false};         // true if affine uses (lo_expr, hi_expr) form
};

// --- InputRegionMap: one output's read declaration for one input tensor ---

struct InputRegionMap {
    int inputIndex{-1};              // index into the schema's inputs() list
    std::vector<AxisMap> axes;       // one per input tensor axis
};

// --- OutputTileSpec: per-output tiling and dependency declaration ---

struct OutputTileSpec {
    std::string outputName;
    std::vector<std::string> tileDimNames;           // one per output axis
    std::vector<InputRegionMap> inputRegions;         // reads declarations
};

// --- TileSize: tilingFunc return type ---

struct RepeatedTile {
    std::vector<int64_t> tileSizes;  // physical output partition tile sizes
    uint32_t repeat{1};              // logical tiles per physical tile
};

struct TileSize {
    std::string outputName;
    std::variant<
        std::vector<int64_t>,              // Regular: one size per tileDim
        std::vector<std::vector<int64_t>>,  // Irregular: per-tile sizes per tileDim
        RepeatedTile                       // Repeated: repeat every physical tile
    > sizes;
};

inline TileSize repeatedTile(
    std::string_view outputName,
    std::vector<int64_t> tileSizes,
    int64_t repeat)
{
    if (repeat <= 0) {
        throw std::runtime_error("repeatedTile repeat must be positive");
    }
    return TileSize{
        std::string(outputName),
        RepeatedTile{std::move(tileSizes), static_cast<uint32_t>(repeat)},
    };
}

// --- OpTileSpec: all outputs' tile specs for one operator ---

struct OpTileSpec {
    std::vector<OutputTileSpec> outputs;
};

// --- AxisMap factory functions ---

namespace axismap {

inline AxisMap dim(std::string_view name) {
    AxisMap m;
    m.kind = AxisMap::Kind::Dim;
    m.dimRef = std::string(name);
    return m;
}

inline AxisMap all() {
    AxisMap m;
    m.kind = AxisMap::Kind::All;
    return m;
}

inline AxisMap slice(int64_t lo, int64_t hi) {
    AxisMap m;
    m.kind = AxisMap::Kind::Slice;
    m.lo = lo;
    m.hi = hi;
    return m;
}

inline AxisMap offset(std::string_view name, int64_t off) {
    AxisMap m;
    m.kind = AxisMap::Kind::Offset;
    m.dimRef = std::string(name);
    m.offset = off;
    return m;
}

// Shape-derived offset: resolves to a concrete int64_t at planning time
// once input shapes are known. Use this when the offset depends on a
// tensor dimension (e.g. "second half of axis 1" → offset by shape[1]/2).
inline AxisMap offset(std::string_view name, ShapeDimExpr off) {
    AxisMap m;
    m.kind = AxisMap::Kind::Offset;
    m.dimRef = std::string(name);
    m.offsetExpr = std::make_shared<ShapeDimExpr>(std::move(off));
    return m;
}

inline AxisMap affine(AffineExpr expr) {
    AxisMap m;
    m.kind = AxisMap::Kind::Affine;
    m.affineExpr = std::move(expr);
    m.hasTwoExpr = false;
    return m;
}

inline AxisMap affine(AffineExpr loExpr, AffineExpr hiExpr) {
    AxisMap m;
    m.kind = AxisMap::Kind::Affine;
    m.affineExpr = std::move(loExpr);
    m.affineHiExpr = std::move(hiExpr);
    m.hasTwoExpr = true;
    return m;
}

inline AxisMap dataDep() {
    AxisMap m;
    m.kind = AxisMap::Kind::DataDependent;
    return m;
}

} // namespace axismap

} // namespace mk
