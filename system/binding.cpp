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
#include "atrt/graph/graph.h"
#include "../../callbacks/print_callback.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

namespace py = pybind11;

struct TritonTensor{
    std::string name;
    std::vector<int64_t> shape;
    void* tensor;
    mk::GraphTensor gTensor;
};


std::map<int, TritonTensor> g_tensorMap; // 记录输入tensor数据
int g_outshapeSize; // 记录输出tensor的shape

// 处理tile信息生成运行时元数据
mk::InternalOpTilingResult handleTilingResult(const std::string &output_name, std::vector<uint64_t> &tiling_data)
{
    mk::operators::MatmulOpArgs tilingData{tiling_data[0], tiling_data[1],
        tiling_data[2], tiling_data[3], tiling_data[4]};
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
std::vector<bfloat16> run(int &outPut, mk::LaunchPlan<mk::callbacks::PrintCtx> &plan, aclrtStream &stm,
    std::string lib_file, int block_dim, int aicpu_block_dim)
{
    mk::BufferManager bufferManager(plan); // 创建管理器
    bufferManager.allocate(); // 分配显存
    for (const auto& pair : g_tensorMap) {
        bufferManager.copyToTensor(pair.second.name, pair.second.tensor); // 提供输入
    }
    bufferManager.bindOpHandles();

    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(),
                                    block_dim, aicpu_block_dim, stm, lib_file, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

    std::vector<bfloat16> hostResult(g_outshapeSize);
    bufferManager.copyFromTensor(hostResult.data(), outPut);
    return hostResult;
}

// 计算输出的大小
int calculate_out_size(std::vector<int64_t> shape)
{
    int size = 1;
    for (int i = 0; i < shape.size(); i++) {
        size *= shape[i];
    }
    return size;
}

int py_aclrt_add_tensor(std::string name, const at::Tensor& py_tensor)
{
    if (py_tensor.scalar_type() != at::kBFloat16) {
        throw std::runtime_error("Tensor must be of type bfloat16");
    }
    mk::GraphBuilder &gb = mk::globalOpRegistry().getGrappBuilder();
    std::vector<int64_t> shape = py_tensor.sizes().vec();
    mk::GraphTensor input = gb.tensor(name, shape, mk::DType::FP16);
    g_tensorMap[input.id()] = TritonTensor{name, shape, py_tensor.data_ptr<c10::BFloat16>(), input};
    return input.id();
}

int py_aclrt_matmul_tensor(int tensorAId, int tensorBId, std::vector<int64_t> out_shape)
{
    TritonTensor tensorA = g_tensorMap[tensorAId];
    TritonTensor tensorB = g_tensorMap[tensorBId];
    g_outshapeSize = calculate_out_size(out_shape);
    auto mm = mk::ops::Matmul(tensorA.gTensor, tensorB.gTensor);
    auto outPutId = mm.id();
    return outPutId;
}

void py_aclrt_registry_tile(std::vector<uint64_t> tiling_data,
    std::vector<std::vector<std::vector<int64_t>>> tiling_info)
{
    mk::InternalOpTilingResult tilling_result = handleTilingResult("C", tiling_data);
    std::vector<std::vector<mk::TileSpan>> tile_spans = handleTileSpan(tiling_info);
    mk::globalOpRegistry().registerTritonTileInfo(tilling_result, tile_spans);
    mk::globalOpRegistry().setTritonFlag(true);
}

void py_aclrt_registry_binary(const std::string kernel_name, const std::string object_name,
    const std::string binary_file_path)
{
    MK_KernelType tile_op_type = mk::globalOpRegistry().isTritonFlag() ?
                                                                       MK_KernelType::TRITON_CUBE : MK_KernelType::CUBE;
    mk::OpDefinition<mk::operators::MatmulOpArgs> def{
        mk::operators::defineMatmulSchema(),
        kernel_name,
        object_name,
        binary_file_path,
        static_cast<int>(tile_op_type),
        mk::operators::MatmulTilingFunc
    };
    mk::registerOp<mk::operators::MatmulOpArgs>(std::move(def));
}

void py_aclrt_build_and_run(int output_id, std::string lib_file, int device_id, int block_dim, int aicpu_block_dim)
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

    m.def("aclrt_add_tensor",
        &py_aclrt_add_tensor,
        "add tensor in graph",
        py::arg("name"),
        py::arg("py_tensor")
    );

    m.def("aclrt_matmul_tensor",
        &py_aclrt_matmul_tensor,
        "matmul tensor in graph",
        py::arg("tensorAId"),
        py::arg("tensorBId"),
        py::arg("out_shape")
    );

    m.def("aclrt_registry_tile",
        &py_aclrt_registry_tile,
        "registry tiling data",
        py::arg("tiling_data"),
        py::arg("tiling_info")
    );

    m.def("aclrt_registry_binary",
        &py_aclrt_registry_binary,
        "registry binary file",
        py::arg("kernel_name"),
        py::arg("object_name"),
        py::arg("binary_file_path")
    );

    m.def("aclrt_run",
        &py_aclrt_build_and_run,
        "build graph and run",
        py::arg("output_id"),
        py::arg("lib_file"),
        py::arg("device_id"),
        py::arg("block_dim"),
        py::arg("aicpu_block_dim")
    );
}