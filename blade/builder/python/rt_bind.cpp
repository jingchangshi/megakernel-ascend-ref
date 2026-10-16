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
#include "bind.h"
#include "blade.h"
#include "megakernel.h"
#include "utils.h"
#include "registry/kernel_operator.h"
#include "../src/registry/op_registry_private.h"
#include "../src/tiling/tile_partition_private.h"
#include "launch_plan/session.h"
#include "launch_plan/launch_plan.h"
#include "common/types.h"
#include "graph/tensor.h"
#include "print_callback/print_callback.h"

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
        handle.kernel_type = static_cast<MK_KernelType>(kernel_type);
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
    return hostResult;
}

// Generic Triton op registration — uses SerializedOpDefinition directly,
// no dependency on a specific TilingData type.
// For Triton ops, tiling is pre-computed on the Python side and registered
// separately via pyAclrtRegistryOpTiling. The tiling func here is a
// placeholder that should never be called (tiling comes from per-op storage).
//! note: for triton: op_type = op_reg_name
void pyAclrtRegistryTritonOp(const std::string op_type,
    const std::string kernel_name, const std::string object_name,
    const std::string binary_file_path, SchemaBuilderBind schema_builder,
    int kernel_type, size_t output_count)
{
    MK_KernelType kernel_type_val = static_cast<MK_KernelType>(kernel_type);
    mk::detail::SerializedOpDefinition erased{
        .schema = std::move(schema_builder.builder_),
        .opRegName = op_type,
        .kernelName = kernel_name,
        .objectName = object_name,
        .sourcePath = binary_file_path,
        .tileOpType = kernel_type_val,
        .staticFusion = false,
        .tilingFunc =
            [op_type](const mk::OpTilingContext &ctx) -> mk::detail::SerializedTilingPayload {
                auto tilingResult = mk::globalOpRegistry().getOpTiling(op_type);
                if (tilingResult.has_value()) {
                    mk::detail::SerializedTilingPayload payload;
                    payload.tileSizes = std::move(tilingResult->tileSizes);
                    if (tilingResult->opHandle.tilingDataSize > 0) {
                        payload.tilingData.resize(tilingResult->opHandle.tilingDataSize);
                        std::memcpy(payload.tilingData.data(),
                            tilingResult->opHandle.tilingData,
                            tilingResult->opHandle.tilingDataSize);
                    }
                    payload.tilingDataAlign = alignof(std::max_align_t);
                    return payload;
                }
                throw std::runtime_error("Triton op tiling not registered for: " + op_type);
            },
        .expectedOutputCount = output_count,
    };
    std::cout << "registerTritonOp:" << erased.kernelName << " type:" << op_type << std::endl;
    mk::detail::registerOpSerialized(std::move(erased));
}


// Register pre-computed tiling for a specific Triton op.
// tile_sizes_list: list of (output_name, [size_dim0, size_dim1, ...])
void pyAclrtRegistryOpTiling(const std::string op_type,
    std::vector<std::pair<std::string, std::vector<int64_t>>> tile_sizes_list,
    int kernel_type)
{
    mk::OpHandle handle;
    handle.kernel_type = static_cast<MK_KernelType>(kernel_type);

    std::vector<mk::TileSize> tileSizes;
    for (const auto &[name, sizes] : tile_sizes_list) {
        tileSizes.push_back(mk::TileSize{name, sizes});
    }

    mk::InternalOpTilingResult tilingResult{std::move(tileSizes), std::move(handle)};
    mk::globalOpRegistry().registerOpTiling(op_type, std::move(tilingResult));

    // std::cout << format_tiling_log(op_type, static_cast<MK_KernelType>(kernel_type), tile_sizes_list) << std::endl;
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
        std::move(schema_builder.builder_),
        kernel_name,
        kernel_name,
        object_name,
        binary_file_path,
        static_cast<MK_KernelType>(kernel_type)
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
#ifdef ENABLE_TENSOR_DUMP
    m.attr("TENSOR_DUMP_ENABLED") = true;
#else
    m.attr("TENSOR_DUMP_ENABLED") = false;
#endif

    m.def("aclrt_add_tensor", &pyAclrtAddTensor, py::arg("name"), py::arg("py_tensor"));

    m.def("aclrt_operator_tensor", &pyAclrtOperatorTensor,
        py::arg("kernel_name"), py::arg("tensorAId"), py::arg("tensorBId"), py::arg("numel"));

    m.def("aclrt_registry_tile", &pyAclrtRegistryTile, py::arg("tiling_data"),
        py::arg("tiling_info"), py::arg("kernel_type"));

    m.def("aclrt_registry_binary", &pyAclrtRegistryBinary, py::arg("kernel_name"), py::arg("object_name"),
        py::arg("binary_file_path"), py::arg("schema_builder"), py::arg("kernel_type"));

    m.def("aclrt_run", &pyAclrtBuildAndRun, py::arg("output_id"), py::arg("lib_file"),
        py::arg("device_id"), py::arg("block_dim"), py::arg("aicpu_block_dim"));
    
    m.def("aclrt_registry_triton_op", &pyAclrtRegistryTritonOp,
        py::arg("op_type"), py::arg("kernel_name"), py::arg("object_name"),
        py::arg("binary_file_path"), py::arg("schema_builder"),
        py::arg("kernel_type"), py::arg("output_count"));

    m.def("aclrt_registry_op_tiling", &pyAclrtRegistryOpTiling,
        py::arg("op_type"), py::arg("tile_sizes"),
        py::arg("kernel_type"));

    py::enum_<mk::DType>(m, "DType")
        .value("FP16", mk::DType::FP16)
        .value("BF16", mk::DType::BF16)
        .value("FP8_E4M3", mk::DType::FP8_E4M3)
        .value("F32", mk::DType::F32)
        .value("I32", mk::DType::I32)
        .value("I64", mk::DType::I64)
        .value("UNKNOWN", mk::DType::UNKNOWN)
        .export_values();
    
    py::class_<mk::TensorDesc>(m, "TensorDesc")
        .def(py::init<>())
        .def_readwrite("shape", &mk::TensorDesc::shape)
        .def_readwrite("stride", &mk::TensorDesc::stride)
        .def_readwrite("dtype", &mk::TensorDesc::dtype);

    // Python dict → OpAttributes converter
    auto pyDictToAttrs = [](py::dict d) -> mk::OpAttributes {
        mk::OpAttributes attrs;
        for (auto [k, v] : d) {
            std::string key = py::cast<std::string>(k);
            if (py::isinstance<py::int_>(v)) {
                attrs.items[key] = py::cast<int64_t>(v);
            } else if (py::isinstance<py::float_>(v)) {
                attrs.items[key] = py::cast<double>(v);
            } else if (py::isinstance<py::str>(v)) {
                attrs.items[key] = py::cast<std::string>(v);
            } else if (py::isinstance<py::list>(v)) {
                attrs.items[key] = py::cast<std::vector<int64_t>>(v);
            }
        }
        return attrs;
    };

    // Session bindings
    py::class_<mk::SessionOpDesc>(m, "SessionOpDesc")
        .def(py::init<>())
        .def_readwrite("op_type", &mk::SessionOpDesc::op_type)
        .def_readwrite("op_name", &mk::SessionOpDesc::op_name)
        .def_readwrite("inputIndices", &mk::SessionOpDesc::inputIndices)
        .def_readwrite("inputShapes", &mk::SessionOpDesc::inputShapes)
        .def_readwrite("outputIndices", &mk::SessionOpDesc::outputIndices)
        .def("set_attrs", [pyDictToAttrs](mk::SessionOpDesc &od, py::dict d) {
            od.attrs = pyDictToAttrs(d);
        });

    py::class_<mk::SessionDesc>(m, "SessionDesc")
        .def(py::init<>())
        .def_readwrite("tensors", &mk::SessionDesc::tensors)
        .def_readwrite("tensorNames", &mk::SessionDesc::tensorNames)
        .def_readwrite("tensorAddrs", &mk::SessionDesc::tensorAddrs)
        .def_readwrite("retainedOutputIndices", &mk::SessionDesc::retainedOutputIndices)
        .def_readwrite("ops", &mk::SessionDesc::ops)
        .def_readwrite("megaKernelHome", &mk::SessionDesc::megaKernelHome)
        .def_readwrite("callbackLibPath", &mk::SessionDesc::callbackLibPath)
        .def_readwrite("aicpuBlockDim", &mk::SessionDesc::aicpuBlockDim)
        .def_readwrite("aicoreBlockDim", &mk::SessionDesc::aicoreBlockDim)
        .def_readwrite("numExperts", &mk::SessionDesc::numExperts)
        .def_readwrite("skipSteps", &mk::SessionDesc::skipSteps)
        .def_readwrite("moeExpertsPerTile", &mk::SessionDesc::moeExpertsPerTile)
        .def_readwrite("enableStaticFusion", &mk::SessionDesc::enableStaticFusion)
        .def_readwrite("staticScheduling", &mk::SessionDesc::staticScheduling);

    py::class_<mk::Session>(m, "Session")
        .def("build", &mk::Session::build)
        .def("_warmup_static", [](mk::Session &session, uint64_t stream, py::object timingReducer) {
            std::function<double(double)> reduceTiming;
            if (!timingReducer.is_none())
                reduceTiming = [&](double elapsed) { return timingReducer(elapsed).cast<double>(); };
            const auto tuning = session.warmupStatic(stream, reduceTiming);
            py::dict result;
            result["selected"] = tuning.selected;
            result["baseline_ms"] = tuning.baselineMs;
            result["candidate_ms"] = tuning.candidateMs;
            result["samples"] = tuning.samples;
            result["policy"] = tuning.policy;
            py::dict candidates;
            for (const auto &candidate : tuning.candidates)
                candidates[py::str(candidate.policy)] = candidate.milliseconds;
            result["candidates_ms"] = candidates;
            return result;
        }, py::arg("stream"), py::arg("timing_reducer") = py::none())
        .def("run", [](mk::Session& s,
                       uint64_t streamAddr) {
            s.run(streamAddr);
        })
        .def("get_device_ptr", [](mk::Session& s, const std::string& name) -> uint64_t {
            return reinterpret_cast<uint64_t>(s.getDevicePtr(name));
        })
        .def("set_shmem_memory", [](mk::Session& s, uint64_t shmemBase, size_t shmemSize) {
            s.setShmemMemory(reinterpret_cast<void*>(shmemBase), shmemSize);
        })
        .def("get_device_ptr_by_desc_index", [](mk::Session& s, int descIndex) -> uint64_t {
            return reinterpret_cast<uint64_t>(s.getDevicePtrByDescIndex(descIndex));
        })
        .def("get_graph_id", [](mk::Session& s) -> uint64_t {
            return s.graphId();
        })
        .def("get_op_names", [](mk::Session& s) -> std::vector<std::string> {
            return s.getOpNames();
        });

    m.def("create_session", [](const mk::SessionDesc& desc) -> std::unique_ptr<mk::Session> {
        return std::make_unique<mk::Session>(desc);
    });
}
