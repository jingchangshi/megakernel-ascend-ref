#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <iostream>

#include "fp16_t.h"
#include "bfloat16.h"
#include "atrt/atrt.h"
#include "core/megakernel.h"
#include "core/utils.h"
#include "operators/matmul/register_matmul.h"
#include "callbacks/print_callback.h"
#include "atrt/graph/tile_spec.h"
#include "atrt/registry/op_builder.h"
#include "atrt/registry/op_macros.h"
#include "atrt/registry/op_registry_private.h"
#include "atrt/tiling/tile_partition_private.h"
#include "atrt/runtime/launch_plan.h"
#include "atrt/common/types.h"
#include "atrt/graph/tensor.h"
#include "../../../callbacks/print_callback.h"
#include "../../../operators/matmul/register_matmul.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

namespace py = pybind11;

struct TritonTensor{
    int id;
    std::string name;
    std::vector<int64_t> shape;
    std::vector<bfloat16> tensor;
};


std::map<int, TritonTensor> g_tensorMap2; // 记录输入tensor数据
std::vector<int64_t> g_outResultShpae; // 记录输出tensor的shape

// 处理tile信息生成运行时元数据
mk::InternalOpTilingResult handleTilingResult(const std::string &output_name, std::vector<uint64_t> &tiling_data) 
{
    mk::operators::MatmulOpArgs tilingData{tiling_data[0], tiling_data[1], tiling_data[2], tiling_data[3], tiling_data[4]};
    std::vector<int64_t> tileSize = {tiling_data[3], tiling_data[4]};
    std::vector<mk::TileSize> tileSizes = {{output_name, tileSize}};
    mk::detail::SerializedTilingPayload payload;
    payload.tileSizes = std::move(tileSizes);
    payload.tilingData.resize(sizeof(mk::operators::MatmulOpArgs));
    payload.tilingDataAlign = alignof(mk::operators::MatmulOpArgs);
    std::memcpy(payload.tilingData.data(), &tilingData, sizeof(mk::operators::MatmulOpArgs));
    mk::OpHandle handle;
    if (!payload.tilingData.empty()) {
        handle.assignTilingDataBytes(payload.tilingData.data(), payload.tilingData.size(), payload.tilingDataAlign);
        handle.type = 256;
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
void runTriton(int &outPut, mk::LaunchPlan<mk::callbacks::PrintCtx> &plan, aclrtStream &stm, std::string lib_file)
{
    mk::BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存
    for (const auto& pair : g_tensorMap2) {
        bufferManager.copyToTensor(pair.second.name, pair.second.tensor.data()); // 提供输入
    }
    bufferManager.bindOpHandles();
    

    CHECK_ACL(aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm, lib_file,
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));
    CHECK_ACL(aclrtSynchronizeStream(stm));

    std::vector<bfloat16> hostResult(g_outResultShpae[0] * g_outResultShpae[1]);
    bufferManager.copyFromTensor(outPut, hostResult.data());
    std::cout<<"hostResult[0] is "<< hostResult[0]<<"\n";
}

// 处理字节流并转换为 op::bfloat16
std::vector<bfloat16> process_bfloat16(const py::buffer& byte_data) {
    py::buffer_info info = byte_data.request();
    if (info.format != py::format_descriptor<uint8_t>::format() || info.ndim != 1) {
        throw std::runtime_error("Invalid buffer format or dimensions");
    }

    std::vector<uint8_t> byte_vector(static_cast<const uint8_t*>(info.ptr), static_cast<const uint8_t*>(info.ptr) + info.size);
    std::vector<float> float_data(byte_vector.size() / sizeof(float));
    std::memcpy(float_data.data(), byte_vector.data(), byte_vector.size());

    std::vector<bfloat16> bfloat16_data(float_data.size());
    for (size_t i = 0; i < float_data.size(); ++i) {
        bfloat16_data[i] = bfloat16(float_data[i]);
    }
    return bfloat16_data;
}

int py_aclrt_add_tensor(std::string name, std::vector<int64_t> shape, py::buffer& byte_data)
{
    std::vector<bfloat16> tensor = process_bfloat16(byte_data);
    mk::TensorDesc input = mk::TensorDesc::make(shape, mk::DType::F16);
    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    int tensorId = gb.addTensor(name, input);
    g_tensorMap2[tensorId] = TritonTensor{tensorId, name, shape, tensor};
    return tensorId;
} 

int py_aclrt_matmul_tensor(int tensorAId, int tensorBId)
{
    std::vector<int64_t> tensorShapeA = g_tensorMap2[tensorAId].shape;
    std::vector<int64_t> tensorShapeB = g_tensorMap2[tensorBId].shape;
    g_outResultShpae = {tensorShapeA[0], tensorShapeA[1] == tensorShapeB[0] ? tensorShapeB[1] : tensorShapeB[0]};
    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    auto mm = mk::ops::Matmul(gb, {tensorAId, tensorBId});
    auto outPutId = mm.output();
    return outPutId;
}

void py_aclrt_registry_tile(const std::string output_name, std::vector<uint64_t> tiling_data, 
    std::vector<std::vector<std::vector<int64_t>>> tiling_info)
{
    mk::InternalOpTilingResult tilling_result = handleTilingResult(output_name, tiling_data);
    std::vector<std::vector<mk::TileSpan>> tile_spans = handleTileSpan(tiling_info);
    mk::globalOpRegistry().registerTritonTileInfo(tilling_result, tile_spans);
}

void py_aclrt_registry_binary(const std::string kernel_name, const std::string binary_file_path, int tile_op_type)
{
    mk::OpDefinition<mk::operators::MatmulOpArgs> def{
        mk::operators::defineMatmulSchema(), 
        kernel_name, 
        binary_file_path, 
        tile_op_type, 
        mk::operators::MatmulTilingFunc
    };
    mk::registerOp<mk::operators::MatmulOpArgs>(std::move(def));
}

void py_aclrt_build_and_run(int32_t device_id, int outPutId, std::string lib_file) 
{
    aclrtStream stm = nullptr;
    CHECK_ACL(aclrtSetDevice(device_id));
    CHECK_ACL(aclrtCreateStream(&stm));

    mk::globalOpRegistry().setTritonFlag(true);
    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    mk::LaunchPlanner planner;
    mk::LaunchPlan<mk::callbacks::PrintCtx> plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(gb.buildOpGraph());
    plan.ctx.totalTiles = 0;
    mk::TileGraphDumpOptions opts;
    opts.maxEdges = 200;
    mk::dumpTileGraph(plan.tileGraph, std::cout, opts);
    runTriton(outPutId, plan, stm, lib_file);

    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(device_id));
}

PYBIND11_MODULE(ascendmk_rt, m) {
    m.doc() = "Unified Binding for registry and graph";

    m.def("aclrt_add_tensor",
        &py_aclrt_add_tensor,
        "add tensor in graph",
        py::arg("name"),
        py::arg("shape"),
        py::arg("byte_data")
    );
    
    m.def("aclrt_matmul_tensor",
        &py_aclrt_matmul_tensor,
        "matmul tensor in graph",
        py::arg("tensorAId"),
        py::arg("tensorBId")
    );

    m.def("aclrt_registry_tile",
        &py_aclrt_registry_tile,
        "registry tiling data",
        py::arg("output_name"),
        py::arg("tiling_data"),
        py::arg("tiling_info")
    );

    m.def("aclrt_registry_binary",
        &py_aclrt_registry_binary,
        "registry binary file",
        py::arg("kernel_name"),
        py::arg("binary_file_path"),
        py::arg("tile_op_type")
    );

    m.def("aclrt_run",
        &py_aclrt_build_and_run,
        "build graph and run",
        py::arg("device_id"),
        py::arg("shapes"),
        py::arg("lib_file")
    );
}