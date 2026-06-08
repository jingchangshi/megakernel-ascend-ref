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
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <securec.h>

#include "fp16_t.h"
#include "bfloat16.h"
#include "atrt/atrt.h"
#include "core/megakernel.h"
#include "core/utils.h"
#include "atrt/registry/kernel_operator.h"
#include "callbacks/print_callback.h"
#include "atrt/graph/tile_spec.h"
#include "atrt/registry/op_builder.h"
#include "atrt/registry/op_macros.h"
#include "atrt/registry/op_registry_private.h"
#include "atrt/tiling/tile_partition_private.h"
#include "atrt/runtime/launch_plan.h"
#include "atrt/common/types.h"
#include "atrt/graph/tensor.h"
#include "../../callbacks/print_callback.h"
#include "atrt/graph/tile_spec.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

namespace py = pybind11;

struct TritonTensor {
    std::string name;
    std::vector<int64_t> shape;
    at::Tensor tensor;
    mk::GraphTensor gTensor;
};

std::map<int, TritonTensor> g_tensorMap; // 记录输入tensor数据
int g_outshapeSize; // 记录输出tensor的shape

class OutputTileBuilderBind {
public:
    mk::OutputTileBuilder builder_;
    explicit OutputTileBuilderBind(mk::OutputTileBuilder builder): builder_(builder) {}

    OutputTileBuilderBind& tileDims(std::vector<std::string_view> names)
    {
        builder_.tileDims(names);
        return *this;
    }

    OutputTileBuilderBind& reads(std::string inputName, std::vector<mk::AxisMap> axes)
    {
        builder_.reads(inputName, axes);
        return *this;
    }
};

class SchemaBuilderBind {
public:
    mk::SchemaBuilder builder_;
    explicit SchemaBuilderBind(std::string opType): builder_(opType) {}

    SchemaBuilderBind& inputs(std::vector<std::string_view> names)
    {
        builder_.inputs(names);
        return *this;
    }

    SchemaBuilderBind& outputs(std::vector<std::string_view> names)
    {
        builder_.outputs(names);
        return *this;
    }

    SchemaBuilderBind& workspaces(std::vector<std::string_view> names)
    {
        builder_.workspaces(names);
        return *this;
    }

    SchemaBuilderBind& coarse()
    {
        builder_.coarse();
        return *this;
    }

    mk::TensorHandle input(std::string_view name)
    {
        return builder_.input(name);
    }

    mk::TensorHandle output(std::string_view name)
    {
        return builder_.output(name);
    }

    mk::TensorHandle workspace(std::string_view name)
    {
        return builder_.workspace(name);
    }

    OutputTileBuilderBind outputTile(std::string_view name)
    {
        return OutputTileBuilderBind(builder_.outputTile(name));
    }

    const std::string& opType() const
    {
        return builder_.opType();
    }
};

// 处理tile信息生成运行时元数据
mk::InternalOpTilingResult handleTilingResult(const std::string &output_name, 
    std::vector<uint64_t> &tiling_data, int kernel_type)
{
    mk::operators::MatmulOpArgs tilingData{tiling_data[0], tiling_data[1],
        tiling_data[2], tiling_data[3], tiling_data[4]};
    std::vector<int64_t> tileSize = {static_cast<int64_t>(tiling_data[3]), static_cast<int64_t>(tiling_data[4])};
    std::vector<mk::TileSize> tileSizes = {{output_name, tileSize}};
    mk::detail::SerializedTilingPayload payload;
    payload.tileSizes = std::move(tileSizes);
    payload.tilingData.resize(sizeof(mk::operators::MatmulOpArgs));
    payload.tilingDataAlign = alignof(mk::operators::MatmulOpArgs);
    memcpy_s(payload.tilingData.data(), payload.tilingData.size(), &tilingData, sizeof(mk::operators::MatmulOpArgs));
    mk::OpHandle handle;
    if (!payload.tilingData.empty()) {
        handle.assignTilingDataBytes(payload.tilingData.data(), payload.tilingData.size(), payload.tilingDataAlign);
        handle.type = kernel_type;
    }
    return {std::move(payload.tileSizes), std::move(handle)};
}

// 处理tile拆分
std::vector<std::vector<mk::TileSpan>> handleTileSpan(std::vector<std::vector<std::vector<int64_t>>> &tiling_info)
{
    std::vector<std::vector<mk::TileSpan>> tile_spans(tiling_info.size());
    for (size_t i = 0; i < tiling_info.size(); i++) {
        for (size_t j = 0; j < tiling_info[i].size(); j++) {
            tile_spans[i].push_back(mk::TileSpan{tiling_info[i][j][0], tiling_info[i][j][1]});
        }
    }
    return tile_spans;
}

// 运行triton算子
std::vector<bfloat16> run(int &outPut, mk::LaunchPlan<mk::callbacks::PrintCtx> &plan, aclrtStream &stm,
    std::string lib_file, int block_dim, int aicpu_block_dim)
{
    mk::BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存
    for (const auto& pair : g_tensorMap) {
        bufferManager.copyToTensor(pair.second.name, pair.second.tensor.data_ptr()); // 提供输入
    }
    bufferManager.bindOpHandles();

    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
        block_dim, aicpu_block_dim, stm, lib_file, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    std::vector<bfloat16> hostResult(g_outshapeSize);
    bufferManager.copyFromTensor(hostResult.data(), outPut);
    std::cout<<"resutl is "<<hostResult[0]<<std::endl;
    return hostResult;
}

int pyAclrtAddTensor(std::string name, const at::Tensor& py_tensor)
{
    at::Tensor cTensor = py_tensor.contiguous();
    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    std::vector<int64_t> shape = cTensor.sizes().vec();
    mk::GraphTensor input = gb.tensor(name, shape, mk::DType::FP16);
    g_tensorMap[input.id()] = TritonTensor{name, shape, cTensor, input};
    return input.id();
}

int pyAclrtOperatorTensor(std::string kernel_name, int tensorAId, int tensorBId, int numel)
{
    g_outshapeSize = numel;
    mk::globalOpRegistry().setOpType(kernel_name);
    TritonTensor tensorA = g_tensorMap[tensorAId];
    TritonTensor tensorB = g_tensorMap[tensorBId];
    auto mm = mk::operatorKernel(kernel_name, tensorA.gTensor, tensorB.gTensor);
    auto outId = mm.id();
    return outId;
}

void pyAclrtRegistryTile(std::vector<uint64_t> tiling_data,
    std::vector<std::vector<std::vector<int64_t>>> tiling_info, int kernel_type)
{
    mk::InternalOpTilingResult tilling_result = handleTilingResult("C", tiling_data, kernel_type);
    std::vector<std::vector<mk::TileSpan>> tile_spans = handleTileSpan(tiling_info);
    mk::globalOpRegistry().registerTritonTileInfo(tilling_result, tile_spans);
    mk::globalOpRegistry().setTritonFlag(true);
}

void pyAclrtRegistryBinary(const std::string kernel_name, const std::string object_name,
    const std::string binary_file_path, SchemaBuilderBind schema_builder, int kernel_type)
{
    mk::OpDefinition<mk::operators::MatmulOpArgs> def{
        schema_builder.builder_,
        kernel_name,
        object_name,
        binary_file_path,
        kernel_type,
        mk::operators::MatmulTilingFunc
    };
    mk::registerOp<mk::operators::MatmulOpArgs>(std::move(def));
}

void pyAclrtBuildAndRun(int output_id, std::string lib_file, int device_id, int block_dim, int aicpu_block_dim)
{
    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(device_id));
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    mk::LaunchPlanner planner;
    mk::CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    mk::LaunchPlan<mk::callbacks::PrintCtx> plan =
        planner.buildLaunchPlan<mk::callbacks::PrintCtx>(gb.buildOpGraph(), compileOpts);
    plan.ctx.totalTiles = 0;
    mk::TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    mk::dumpTileGraph(plan.tileGraph, std::cout, opts);
    std::vector<bfloat16> result = run(output_id, plan, stm, lib_file, block_dim, aicpu_block_dim);

    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(device_id));
}

PYBIND11_MODULE(ascendmk_rt, m) {
    m.doc() = "Unified Binding for registry and graph";

    m.def("aclrt_add_tensor", &pyAclrtAddTensor, py::arg("name"), py::arg("py_tensor"));

    m.def("aclrt_operator_tensor", &pyAclrtOperatorTensor,
        py::arg("kernel_name"), py::arg("tensorAId"), py::arg("tensorBId"), py::arg("numel"));

    m.def("aclrt_registry_tile", &pyAclrtRegistryTile, py::arg("tiling_data"),
        py::arg("tiling_info"), py::arg("op_type"));

    m.def("aclrt_registry_binary", &pyAclrtRegistryBinary, py::arg("kernel_name"), py::arg("object_name"),
        py::arg("binary_file_path"), py::arg("schema_builder"), py::arg("op_type"));

    m.def("aclrt_run", &pyAclrtBuildAndRun, py::arg("output_id"), py::arg("lib_file"),
        py::arg("device_id"), py::arg("block_dim"), py::arg("aicpu_block_dim"));

    py::class_<OutputTileBuilderBind>(m, "OutputTileBuilder")
        .def(py::init<mk::OutputTileBuilder>())
        .def("tileDims", &OutputTileBuilderBind::tileDims)
        .def("reads", &OutputTileBuilderBind::reads);

    py::class_<SchemaBuilderBind>(m, "SchemaBuilder")
        .def(py::init<std::string>(), py::arg("opType"))
        .def("inputs", &SchemaBuilderBind::inputs, py::arg("names"))
        .def("outputs", &SchemaBuilderBind::outputs, py::arg("names"))
        .def("workspaces", &SchemaBuilderBind::workspaces, py::arg("names"))
        .def("coarse", &SchemaBuilderBind::coarse)
        .def("input", &SchemaBuilderBind::input, py::arg("name"))
        .def("output", &SchemaBuilderBind::output, py::arg("name"))
        .def("workspace", &SchemaBuilderBind::workspace, py::arg("name"))
        .def("outputTile", &SchemaBuilderBind::outputTile, py::arg("name"))
        .def("opType", &SchemaBuilderBind::opType);

    py::class_<mk::TensorHandle>(m, "TensorHandle")
        .def(py::init<>())  // 默认构造函数
        .def("slice", (mk::TensorHandle (mk::TensorHandle::*)(int64_t) const) &mk::TensorHandle::slice, py::arg("index"))
        .def("slice", (mk::TensorHandle (mk::TensorHandle::*)(size_t, int64_t) const) &mk::TensorHandle::slice, py::arg("axis"), py::arg("index"))
        .def("offset", &mk::TensorHandle::offset, py::arg("axis"), py::arg("delta"))
        .def("take", &mk::TensorHandle::take, py::arg("axis"), py::arg("extent"))
        .def("affineView", &mk::TensorHandle::affineView, py::arg("name"), py::arg("shape"), py::arg("sourceMap"))
        .def("shapeLike", &mk::TensorHandle::shapeLike, py::arg("other"))
        .def("like", &mk::TensorHandle::like, py::arg("other"))
        .def("dtype", &mk::TensorHandle::dtype, py::arg("dtype"))
        .def("layout", &mk::TensorHandle::layout, py::arg("layout"))
        .def("poolHint", &mk::TensorHandle::poolHint, py::arg("pool"))
        .def("shape", py::overload_cast<std::vector<mk::ShapeDimExpr>>(&mk::TensorHandle::shape), py::arg("dims"))
        .def("shape", py::overload_cast<std::initializer_list<mk::ShapeDimExpr>>(&mk::TensorHandle::shape), py::arg("dims"))
        .def("name", &mk::TensorHandle::name)
        .def("valid", &mk::TensorHandle::valid);

    py::enum_<mk::ShapeDimExpr::Kind>(m, "Kind")
        .value("Constant", mk::ShapeDimExpr::Kind::Constant)
        .value("TensorDim", mk::ShapeDimExpr::Kind::TensorDim)
        .value("Add", mk::ShapeDimExpr::Kind::Add)
        .value("Sub", mk::ShapeDimExpr::Kind::Sub)
        .value("Mul", mk::ShapeDimExpr::Kind::Mul)
        .value("Div", mk::ShapeDimExpr::Kind::Div)
        .export_values();

    py::class_<mk::ShapeDimExpr>(m, "ShapeDimExpr")
        .def(py::init<>())
        .def_readwrite("kind", &mk::ShapeDimExpr::kind)
        .def_readwrite("constant", &mk::ShapeDimExpr::constant)
        .def_readwrite("tensorName", &mk::ShapeDimExpr::tensorName)
        .def_readwrite("axis", &mk::ShapeDimExpr::axis)
        .def_readwrite("lhs", &mk::ShapeDimExpr::lhs)
        .def_readwrite("rhs", &mk::ShapeDimExpr::rhs)
        .def_static("constantValue", &mk::ShapeDimExpr::constantValue, py::arg("value"))
        .def_static("tensorDim", &mk::ShapeDimExpr::tensorDim, py::arg("name"), py::arg("axisIndex"));

    py::enum_<mk::AxisMap::Kind>(m, "AxisMapKind")
        .value("Dim", mk::AxisMap::Kind::Dim)
        .value("All", mk::AxisMap::Kind::All)
        .value("Slice", mk::AxisMap::Kind::Slice)
        .value("Offset", mk::AxisMap::Kind::Offset)
        .value("Affine", mk::AxisMap::Kind::Affine)
        .value("DataDependent", mk::AxisMap::Kind::DataDependent)
        .export_values();

    py::class_<mk::AxisMap>(m, "AxisMap")
        .def(py::init<>())
        .def_readwrite("kind", &mk::AxisMap::kind)
        .def_readwrite("dimRef", &mk::AxisMap::dimRef)
        .def_readwrite("lo", &mk::AxisMap::lo)
        .def_readwrite("hi", &mk::AxisMap::hi)
        .def_readwrite("offset", &mk::AxisMap::offset)
        .def_readwrite("offsetExpr", &mk::AxisMap::offsetExpr)
        .def_readwrite("affineExpr", &mk::AxisMap::affineExpr)
        .def_readwrite("affineHiExpr", &mk::AxisMap::affineHiExpr)
        .def_readwrite("hasTwoExpr", &mk::AxisMap::hasTwoExpr);
    
    py::enum_<mk::AffineExprKind>(m, "AffineExprKind")
        .value("Dim", mk::AffineExprKind::Dim)
        .value("Symbol", mk::AffineExprKind::Symbol)
        .value("Constant", mk::AffineExprKind::Constant)
        .value("Add", mk::AffineExprKind::Add)
        .value("Mul", mk::AffineExprKind::Mul)
        .value("FloorDiv", mk::AffineExprKind::FloorDiv)
        .value("Mod", mk::AffineExprKind::Mod)
        .export_values();

    py::class_<mk::AffineExpr>(m, "AffineExpr")
        .def(py::init<>())
        .def_readwrite("kind", &mk::AffineExpr::kind)
        .def_readwrite("value", &mk::AffineExpr::value)
        .def_readwrite("dimOrSym", &mk::AffineExpr::dimOrSym)
        .def_readwrite("a", &mk::AffineExpr::a)
        .def_readwrite("b", &mk::AffineExpr::b);

    m.def("dim", &mk::axismap::dim, py::arg("name"));
    m.def("all", &mk::axismap::all);
    m.def("slice", &mk::axismap::slice, py::arg("lo"), py::arg("hi"));
    m.def("offset", (mk::AxisMap (*)(std::string_view, int64_t)) &mk::axismap::offset, py::arg("name"), py::arg("off"));
    m.def("offset", (mk::AxisMap (*)(std::string_view, mk::ShapeDimExpr)) &mk::axismap::offset, py::arg("name"), py::arg("off"));
    m.def("affine", (mk::AxisMap (*)(mk::AffineExpr)) &mk::axismap::affine, py::arg("expr"));
    m.def("affine", (mk::AxisMap (*)(mk::AffineExpr, mk::AffineExpr)) &mk::axismap::affine, py::arg("loExpr"), py::arg("hiExpr"));
    m.def("dataDep", &mk::axismap::dataDep);
}
