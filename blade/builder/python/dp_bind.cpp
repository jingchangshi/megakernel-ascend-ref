/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <torch/extension.h>

#include "bind.h"
#include "common/types.h"

namespace py = pybind11;


PYBIND11_MODULE(ascendmk_dp, m) {
    py::enum_<mk::MemoryPool>(m, "MemoryPool")
        .value("Persistent", mk::MemoryPool::Persistent)
        .value("Recyclable", mk::MemoryPool::Recyclable)
        .value("External", mk::MemoryPool::External)
        .value("ShmemRecyclable", mk::MemoryPool::ShmemRecyclable)
        .value("ShmemPersistent", mk::MemoryPool::ShmemPersistent)
        .export_values();

    py::class_<OutputTileBuilderBind>(m, "OutputTileBuilder").def(py::init<mk::OutputTileBuilder>())
        .def("tileDims", &OutputTileBuilderBind::tileDims).def("reads", &OutputTileBuilderBind::reads);

    py::class_<SchemaBuilderBind>(m, "SchemaBuilder").def(py::init<std::string>(), py::arg("opType"))
        .def("inputs", &SchemaBuilderBind::inputs).def("outputs", &SchemaBuilderBind::outputs)
        .def("workspaces", &SchemaBuilderBind::workspaces).def("coarse", &SchemaBuilderBind::coarse)
        .def("input", &SchemaBuilderBind::input).def("output", &SchemaBuilderBind::output)
        .def("workspace", &SchemaBuilderBind::workspace).def("outputTile", &SchemaBuilderBind::outputTile)
        .def("opType", &SchemaBuilderBind::opType);

    py::class_<mk::TensorHandle>(m, "TensorHandle").def(py::init<>())
        .def("slice", (mk::TensorHandle (mk::TensorHandle::*)(int64_t) const) &mk::TensorHandle::slice, py::arg("index"))
        .def("slice", (mk::TensorHandle (mk::TensorHandle::*)(size_t, int64_t) const) &mk::TensorHandle::slice, py::arg("axis"), py::arg("index"))
        .def("offset", &mk::TensorHandle::offset).def("take", &mk::TensorHandle::take)
        .def("affineView", &mk::TensorHandle::affineView).def("shapeLike", &mk::TensorHandle::shapeLike)
        .def("like", &mk::TensorHandle::like).def("dtype", &mk::TensorHandle::dtype)
        .def("layout", &mk::TensorHandle::layout).def("poolHint", &mk::TensorHandle::poolHint)
        .def("shape", py::overload_cast<std::vector<mk::ShapeDimExpr>>(&mk::TensorHandle::shape), py::arg("dims"))
        .def("shape", py::overload_cast<std::initializer_list<mk::ShapeDimExpr>>(&mk::TensorHandle::shape), py::arg("dims"))
        .def("name", &mk::TensorHandle::name).def("valid", &mk::TensorHandle::valid);

    py::enum_<mk::ShapeDimExpr::Kind>(m, "Kind").value("Constant", mk::ShapeDimExpr::Kind::Constant)
        .value("TensorDim", mk::ShapeDimExpr::Kind::TensorDim).value("Add", mk::ShapeDimExpr::Kind::Add)
        .value("Sub", mk::ShapeDimExpr::Kind::Sub).value("Mul", mk::ShapeDimExpr::Kind::Mul)
        .value("Div", mk::ShapeDimExpr::Kind::Div).export_values();

    py::class_<mk::ShapeDimExpr>(m, "ShapeDimExpr").def(py::init<>()).def_readwrite("kind", &mk::ShapeDimExpr::kind)
        .def_readwrite("constant", &mk::ShapeDimExpr::constant).def_readwrite("tensorName", &mk::ShapeDimExpr::tensorName)
        .def_readwrite("axis", &mk::ShapeDimExpr::axis).def_readwrite("lhs", &mk::ShapeDimExpr::lhs)
        .def_readwrite("rhs", &mk::ShapeDimExpr::rhs).def_static("constantValue", &mk::ShapeDimExpr::constantValue, py::arg("value"))
        .def_static("tensorDim", &mk::ShapeDimExpr::tensorDim, py::arg("name"), py::arg("axisIndex"));

    py::enum_<mk::AxisMap::Kind>(m, "AxisMapKind").value("Dim", mk::AxisMap::Kind::Dim).value("All", mk::AxisMap::Kind::All)
        .value("Slice", mk::AxisMap::Kind::Slice).value("Offset", mk::AxisMap::Kind::Offset).value("Affine", mk::AxisMap::Kind::Affine)
        .value("DataDependent", mk::AxisMap::Kind::DataDependent).export_values();

    py::class_<mk::AxisMap>(m, "AxisMap").def(py::init<>()).def_readwrite("kind", &mk::AxisMap::kind)
        .def_readwrite("dimRef", &mk::AxisMap::dimRef).def_readwrite("lo", &mk::AxisMap::lo)
        .def_readwrite("hi", &mk::AxisMap::hi).def_readwrite("offset", &mk::AxisMap::offset)
        .def_readwrite("offsetExpr", &mk::AxisMap::offsetExpr).def_readwrite("affineExpr", &mk::AxisMap::affineExpr)
        .def_readwrite("affineHiExpr", &mk::AxisMap::affineHiExpr).def_readwrite("hasTwoExpr", &mk::AxisMap::hasTwoExpr);

    py::enum_<mk::AffineExprKind>(m, "AffineExprKind").value("Dim", mk::AffineExprKind::Dim).value("Symbol", mk::AffineExprKind::Symbol)
        .value("Constant", mk::AffineExprKind::Constant).value("Add", mk::AffineExprKind::Add).value("Mul", mk::AffineExprKind::Mul)
        .value("FloorDiv", mk::AffineExprKind::FloorDiv).value("Mod", mk::AffineExprKind::Mod).export_values();

    py::class_<mk::AffineExpr>(m, "AffineExpr").def(py::init<>()).def_readwrite("kind", &mk::AffineExpr::kind)
        .def_readwrite("value", &mk::AffineExpr::value).def_readwrite("dimOrSym", &mk::AffineExpr::dimOrSym)
        .def_readwrite("a", &mk::AffineExpr::a).def_readwrite("b", &mk::AffineExpr::b);

    m.def("dim", &mk::axismap::dim);
    m.def("all", &mk::axismap::all);
    m.def("slice", &mk::axismap::slice);
    m.def("offset", (mk::AxisMap (*)(std::string_view, int64_t)) &mk::axismap::offset, py::arg("name"), py::arg("off"));
    m.def("offset", (mk::AxisMap (*)(std::string_view, mk::ShapeDimExpr)) &mk::axismap::offset, py::arg("name"), py::arg("off"));
    m.def("affine", (mk::AxisMap (*)(mk::AffineExpr)) &mk::axismap::affine, py::arg("expr"));
    m.def("affine", (mk::AxisMap (*)(mk::AffineExpr, mk::AffineExpr)) &mk::axismap::affine, py::arg("loExpr"), py::arg("hiExpr"));
    m.def("dataDep", &mk::axismap::dataDep);
}