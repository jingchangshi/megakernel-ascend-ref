#include "graph/graph.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

#include "logger.h"

#include "fusion/kernel_fusion.h"
#include "launch_planner.h"
#include "../registry/op_registry_private.h"
#include "../registry/op_schema_private.h"

#ifndef MK_PROJECT_SOURCE_DIR
#define MK_PROJECT_SOURCE_DIR "."
#endif
#ifndef MK_BUILD_DIR
#define MK_BUILD_DIR "./build"
#endif
#ifndef ASCEND_TOOLKIT_HOME
#define ASCEND_TOOLKIT_HOME "/usr/local"
#endif
#ifndef TRDPARTY_SRC_DIR
#define TRDPARTY_SRC_DIR "/"
#endif
#ifdef __x86_64__
#define MACHINE_PLATFORM "x86_64-linux"
#else
#ifdef __aarch64__
#define MACHINE_PLATFORM "aarch64-linux"
#endif
#endif

namespace mk {

GraphBuilder::GraphBuilder() = default;

int GraphTensor::id() const
{
    if (!valid()) {
        throw std::runtime_error("invalid GraphTensor");
    }
    return tensorId_;
}

int GraphTensor::producerOpId() const
{
    if (!valid()) {
        throw std::runtime_error("invalid GraphTensor");
    }
    return producerOpId_;
}

GraphBuilder &GraphTensor::graph() const
{
    if (!valid()) {
        throw std::runtime_error("invalid GraphTensor");
    }
    return *graph_;
}

const std::string &GraphTensor::name() const
{
    return graph().g_.tensors.at(static_cast<size_t>(tensorId_)).name;
}

const TensorDesc &GraphTensor::desc() const
{
    return graph().g_.tensors.at(static_cast<size_t>(tensorId_)).desc;
}

GraphTensor &GraphTensor::pool(MemoryPool pool)
{
    graph().g_.tensors.at(static_cast<size_t>(tensorId_)).desc.pool(pool);
    return *this;
}

GraphTensor &GraphTensor::addr(void *addr)
{
    graph().g_.tensors.at(static_cast<size_t>(tensorId_)).desc.addr(addr);
    return *this;
}

GraphTensor &GraphTensor::withLayout(LayoutTag layout)
{
    graph().g_.tensors.at(static_cast<size_t>(tensorId_)).desc.withLayout(layout);
    return *this;
}

int GraphBuilder::addTensor(const std::string &name, const TensorDesc &desc)
{
    if (tensorIdByName_.find(name) != tensorIdByName_.end()) {
        throw std::runtime_error("duplicate tensor name in graph builder: " + name);
    }
    if (desc.poolHint == MemoryPool::External && desc.externalAddr == nullptr) {
        throw std::runtime_error("External tensor must specify non-null address: " + name);
    }
    int id = static_cast<int>(g_.tensors.size());
    Tensor t;
    t.id = id;
    t.name = name;
    t.desc = desc;
    if (t.desc.stride.empty()) {
        t.desc.stride = TensorDesc::defaultStride(t.desc.shape, t.desc.layout);
    }
    g_.tensors.push_back(t);
    tensorIdByName_.emplace(name, id);
    return id;
}

GraphTensor GraphBuilder::tensor(int tensorId, int producerOpId)
{
    g_.tensors.at(static_cast<size_t>(tensorId));
    return GraphTensor(this, tensorId, producerOpId);
}

GraphTensor GraphBuilder::tensor(const std::string &name, const TensorDesc &desc)
{
    return GraphTensor(this, addTensor(name, desc));
}

GraphTensor GraphBuilder::tensor(const std::string &name, Shape shape, DType dtype)
{
    return tensor(name, TensorDesc::make(std::move(shape), dtype));
}

OpResult GraphBuilder::addOp(const std::string &type, const std::string &name,
    const std::vector<int> &inputs,
    const std::vector<int> &outputs,
    const OpAttributes &attrs)
{
    const auto *entry = globalOpRegistry().find(type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + type);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + type + ")");
    }

    std::vector<TensorDesc> inputDescs;
    inputDescs.reserve(inputs.size());
    for (int tid : inputs) {
        inputDescs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }
    std::vector<TensorDesc> outputDescs;
    outputDescs.reserve(outputs.size());
    for (int tid : outputs) {
        outputDescs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }

    int id = static_cast<int>(g_.ops.size());
    std::vector<int> workspaceIds;
    if (schema->inferWorkspaces) {
        auto workspaceDescs = schema->inferWorkspaces(inputDescs, outputDescs, attrs);
        workspaceIds.reserve(workspaceDescs.size());
        for (size_t i = 0; i < workspaceDescs.size(); ++i) {
            std::string wname = name + std::to_string(id) + ".";
            wname += (i < schema->workspaceNames.size())
                         ? schema->workspaceNames[i]
                         : ("workspace" + std::to_string(i));
            workspaceIds.push_back(addTensor(wname, workspaceDescs[i]));
        }
    }

    OpNode op;
    op.id = id;
    op.type = type;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputs;
    op.workspaces = workspaceIds;
    op.attrs = attrs;
    mk_info("schema->coarse = %d", (uint32_t)schema->coarse);
    op.coarse = schema->coarse;

    g_.ops.push_back(op);
    return OpResult{id, outputs};
}

const OpSchema* getSchema(std::string &opTypeStr)
{
    const auto *entry = globalOpRegistry().find(opTypeStr);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + opTypeStr);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category + " (type: " + opTypeStr + ")");
    }
    return schema;
}

OpResult GraphBuilder::addOpWithShapeInfer(const std::string &opType, const std::string &name,
    const std::vector<int> &inputs, const OpAttributes &attrs, MemoryPool outputMemoryPool)
{
    std::vector<TensorDesc> inputDescs;
    inputDescs.reserve(inputs.size());
    for (int tid : inputs) {
        inputDescs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }

    std::string opTypeStr = globalOpRegistry().getOpType().empty() ? opType : globalOpRegistry().getOpType();
    const auto *schema = getSchema(opTypeStr);

    std::vector<TensorDesc> outs;
    if (!schema->inferOutputs) {
        throw std::runtime_error("schema missing inferOutputs for op type: " + opTypeStr);
    }
    outs = schema->inferOutputs(inputDescs, attrs);
    for (auto &out : outs) {
        (void)out.pool(outputMemoryPool);
    }

    std::vector<int> outputIds;
    outputIds.reserve(outs.size());
    int id = static_cast<int>(g_.ops.size());

    for (size_t i = 0; i < outs.size(); ++i) {
        std::string oname = name + std::to_string(id) + ".out";
        if (i > 0) {
            oname += std::to_string(i);
        }
        outputIds.push_back(addTensor(oname, outs[i]));
    }

    std::vector<int> workspaceIds;
    if (schema->inferWorkspaces) {
        auto workspaceDescs = schema->inferWorkspaces(inputDescs, outs, attrs);
        workspaceIds.reserve(workspaceDescs.size());
        for (size_t i = 0; i < workspaceDescs.size(); ++i) {
            std::string wname = name + std::to_string(id) + ".";
            wname += (i < schema->workspaceNames.size()) ? (schema->workspaceNames[i]) :
                ("workspace" + std::to_string(i));
            workspaceIds.push_back(addTensor(wname, workspaceDescs[i]));
        }
    }

    OpNode op;
    op.id = id;
    op.type = opTypeStr;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputIds;
    op.workspaces = workspaceIds;
    op.attrs = attrs;
    op.coarse = schema->coarse;
    mk_info("schema->coarse = %d", (uint32_t)schema->coarse);

    g_.ops.push_back(op);
    return OpResult{id, outputIds};
}

int GraphBuilder::getOutputFromOpId(int opId, size_t idx) const
{
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.outputs.at(idx);
}

int GraphBuilder::getInputFromOpId(int opId, size_t idx) const
{
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.inputs.at(idx);
}

void GraphBuilder::fuseOps(const std::vector<int> &opIds, const FusionOptions &opts)
{
    if (opIds.size() < 2) {
        throw std::runtime_error("fuseOps requires at least 2 ops");
    }
    fusionGroups_.push_back({opIds, opts});
}

OpGraph GraphBuilder::buildOpGraph()
{
    if (fusionGroups_.empty()) {
        return g_;
    }

    OpGraph result = g_;

    for (const auto &group : fusionGroups_) {
        // Collect all tensor ids produced and consumed within the group.
        std::unordered_set<int> groupOpSet(group.opIds.begin(), group.opIds.end());
        std::unordered_set<int> producedByGroup;
        std::unordered_set<int> consumedByGroup;

        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            for (int tid : op.outputs) producedByGroup.insert(tid);
            for (int tid : op.inputs) consumedByGroup.insert(tid);
        }

        // External inputs: consumed by group but not produced by group.
        // Intermediate: produced by one group op, consumed by another group op.
        // External outputs: produced by group, consumed by non-group ops or terminal.
        std::vector<int> externalInputs;
        std::vector<int> intermediates;
        std::vector<int> externalOutputs;

        for (int tid : consumedByGroup) {
            if (producedByGroup.count(tid) == 0) {
                externalInputs.push_back(tid);
            }
        }

        // Intermediate = produced AND consumed within group
        for (int tid : producedByGroup) {
            if (consumedByGroup.count(tid)) {
                intermediates.push_back(tid);
            }
        }

        // External outputs = produced by group, not consumed only internally
        // (i.e., consumed by some op outside group, or not consumed at all)
        for (int tid : producedByGroup) {
            bool consumedOutside = false;
            for (const auto &op : result.ops) {
                if (groupOpSet.count(op.id)) continue;
                for (int in : op.inputs) {
                    if (in == tid) { consumedOutside = true; break; }
                }
                if (consumedOutside) break;
            }
            bool isIntermediate = consumedByGroup.count(tid) && producedByGroup.count(tid);
            if (consumedOutside || !isIntermediate) {
                externalOutputs.push_back(tid);
            }
        }

        // Build fused op type name.
        std::string fusedType = "fused";
        for (int opId : group.opIds) {
            fusedType += "_" + result.ops.at(static_cast<size_t>(opId)).type;
        }

        // ── Compute fusedTileCount + collect tilingDataSizes ──
        uint32_t maxInnerTiles = 0;
        std::vector<size_t> tilingDataSizes;
        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            const auto *entry = globalOpRegistry().find(op.type);
            if (!entry || !entry->tilingFunc) {
                tilingDataSizes.push_back(0);
                continue;
            }

            std::vector<TensorDesc> inDescs, outDescs;
            for (int tid : op.inputs) inDescs.push_back(result.tensor(tid).desc);
            for (int tid : op.outputs) outDescs.push_back(result.tensor(tid).desc);
            OpTilingContext ctx{op.type, inDescs, outDescs, op.attrs};
            auto tilingResult = entry->tilingFunc(ctx);

            tilingDataSizes.push_back(tilingResult.opHandle.tilingDataSize);

            uint32_t opTiles = 0;
            for (const auto &ts : tilingResult.tileSizes) {
                const auto *regular = std::get_if<std::vector<int64_t>>(&ts.sizes);
                if (!regular) continue;
                // Find matching output by name.
                for (size_t oi = 0; oi < outDescs.size(); ++oi) {
                    uint32_t tilesForOutput = 1;
                    const auto &shape = outDescs[oi].shape;
                    for (size_t d = 0; d < shape.size() && d < regular->size(); ++d) {
                        int64_t s = (*regular)[d];
                        if (s > 0) tilesForOutput *= static_cast<uint32_t>(
                            (shape[d] + s - 1) / s);
                    }
                    opTiles += tilesForOutput;
                    break; // one TileSize per output
                }
            }
            maxInnerTiles = std::max(maxInnerTiles, opTiles);
        }
        const uint32_t numCores = group.opts.numCores;
        const uint32_t fusedTileCount =
            (maxInnerTiles > 0) ? std::min(numCores, maxInnerTiles) : numCores;

        // ── IO layout ──
        // Concatenate each original op's full io: [opA.inputs, opA.outputs, opA.workspaces, opB.inputs, ...]
        // Each phase's _impl sees exactly its original io layout at ioArr + offset.
        // Intermediate tensors may appear twice (as one op's output AND next op's input).
        // fusedInputs carries the full concatenated list (BufferManager fills io[] from it).
        // fusedOutputs = external outputs only (controls external tile count in planner).
        std::vector<int> fusedInputs;
        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            for (int tid : op.inputs) fusedInputs.push_back(tid);
            for (int tid : op.outputs) fusedInputs.push_back(tid);
            for (int tid : op.workspaces) fusedInputs.push_back(tid);
        }
        std::vector<int> fusedOutputs = externalOutputs;

        // Scoreboard tensor: an HBM buffer sized for all inner tiles.
        // Placed after fusedInputs + fusedOutputs in io[].
        // We create a "tensor" whose bytes = innerTotalTiles * sizeof(int32_t)
        // so BufferManager allocates it and binds it to io[scoreboardSlot].
        uint32_t innerTotalForScoreboard = 0;
        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            const auto *entry = globalOpRegistry().find(op.type);
            if (!entry || !entry->tilingFunc) continue;
            std::vector<TensorDesc> inD, outD;
            for (int tid : op.inputs) inD.push_back(result.tensor(tid).desc);
            for (int tid : op.outputs) outD.push_back(result.tensor(tid).desc);
            OpTilingContext tctx{op.type, inD, outD, op.attrs};
            auto tr = entry->tilingFunc(tctx);
            for (const auto &ts : tr.tileSizes) {
                const auto *reg = std::get_if<std::vector<int64_t>>(&ts.sizes);
                if (!reg) continue;
                uint32_t n = 1;
                for (size_t oi = 0; oi < outD.size(); ++oi) {
                    for (size_t d = 0; d < outD[oi].shape.size() && d < reg->size(); ++d) {
                        int64_t s = (*reg)[d];
                        if (s > 0) n *= static_cast<uint32_t>((outD[oi].shape[d] + s - 1) / s);
                    }
                    break;
                }
                innerTotalForScoreboard += n;
            }
        }
        // Create managed tensors for HBM buffers: scoreboard, rowPtr, colIdx.
        // All three are auto-initialized by BufferManager via tensorInitData.
        {
            auto addHbmTensor = [&](const std::string &suffix, int64_t count) -> int {
                TensorDesc desc;
                desc.shape = {count};
                desc.dtype = DType::I32;
                desc.layout = LayoutTag::RowMajor;
                desc.stride = TensorDesc::defaultStride(desc.shape);
                desc.poolHint = MemoryPool::Recyclable;
                int tid = static_cast<int>(result.tensors.size());
                Tensor t;
                t.id = tid;
                t.name = fusedType + suffix;
                t.desc = desc;
                result.tensors.push_back(t);
                fusedInputs.push_back(tid);
                return tid;
            };

            addHbmTensor("_scoreboard", static_cast<int64_t>(innerTotalForScoreboard));
            // rowPtr and colIdx sizes will be set from codegen result (see JIT block below).
            // Reserve slots — actual tensors are created after codegen.
            // For now, add placeholders with size 1 (updated after JIT).
            addHbmTensor("_rowPtr", 1);
            addHbmTensor("_colIdx", 1);
        }

        // Collect the output TensorDescs for the fused schema's inferOutputs.
        std::vector<TensorDesc> fusedOutputDescs;
        for (int tid : fusedOutputs) {
            fusedOutputDescs.push_back(result.tensor(tid).desc);
        }

        // ── Dynamically register coarse schema ──
        OpSchema fusedSchema;
        fusedSchema.category = fusedType;
        fusedSchema.inferOutputs =
            [descs = std::move(fusedOutputDescs)](
                const std::vector<TensorDesc> &, const OpAttributes &) {
                return descs;
            };
        fusedSchema.coarse = true;
        fusedSchema.tileSpec =
            [](const std::vector<TensorDesc> &,
               const std::vector<TensorDesc> &outputs,
               const OpAttributes &) {
                OpTileSpec spec;
                for (size_t oi = 0; oi < outputs.size(); ++oi) {
                    OutputTileSpec outSpec;
                    outSpec.outputName = "out" + std::to_string(oi);
                    for (size_t d = 0; d < outputs[oi].shape.size(); ++d) {
                        outSpec.tileDimNames.push_back("dim" + std::to_string(d));
                    }
                    spec.outputs.push_back(std::move(outSpec));
                }
                return spec;
            };
        defaultOpSchemaRegistry().registerSchema(fusedSchema);

        // ── Register tilingFunc that produces exactly fusedTileCount tiles ──
        // Split the first dim of each external output so the partition yields
        // fusedTileCount tiles per output. Since the fused op is coarse and
        // there's typically 1 external output, total tile nodes ≈ fusedTileCount.
        // Precompute per-original-op data for the packed tilingFunc closure.
        struct OrigOpInfo {
            std::string type;
            std::vector<TensorDesc> inDescs;
            std::vector<TensorDesc> outDescs;
        };
        std::vector<OrigOpInfo> origOps;
        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            OrigOpInfo info;
            info.type = op.type;
            for (int tid : op.inputs) info.inDescs.push_back(result.tensor(tid).desc);
            for (int tid : op.outputs) info.outDescs.push_back(result.tensor(tid).desc);
            origOps.push_back(std::move(info));
        }

        globalOpRegistry().registerEntry(fusedType, OpRegistryEntry{
            fusedType,
            "",  // libraryPath
            fusedType,
            "",  // sourcePath
            MK_KernelType::CUBE,
            [fusedTileCount, origOps = std::move(origOps)](const OpTilingContext &ctx)
                -> InternalOpTilingResult {
                std::vector<TileSize> tileSizes;
                for (size_t oi = 0; oi < ctx.outputs.size(); ++oi) {
                    const auto &out = ctx.outputs[oi];
                    std::vector<int64_t> sizes;
                    for (size_t d = 0; d < out.shape.size(); ++d) {
                        if (d == 0) {
                            int64_t ts = (out.shape[d] + fusedTileCount - 1) / fusedTileCount;
                            sizes.push_back(std::max<int64_t>(ts, 1));
                        } else {
                            sizes.push_back(out.shape[d]);
                        }
                    }
                    tileSizes.push_back(TileSize{"out" + std::to_string(oi), sizes});
                }

                // Pack each original op's TilingData into one buffer.
                OpHandle packedHandle;
                std::vector<uint8_t> packedBlob;
                for (const auto &orig : origOps) {
                    const auto *entry = globalOpRegistry().find(orig.type);
                    if (!entry || !entry->tilingFunc) continue;
                    OpTilingContext origCtx{orig.type, orig.inDescs, orig.outDescs, ctx.attrs};
                    auto origResult = entry->tilingFunc(origCtx);
                    if (origResult.opHandle.tilingData && origResult.opHandle.tilingDataSize > 0) {
                        const auto *src = static_cast<const uint8_t *>(origResult.opHandle.tilingData);
                        packedBlob.insert(packedBlob.end(), src, src + origResult.opHandle.tilingDataSize);
                    }
                }
                if (!packedBlob.empty()) {
                    packedHandle.assignTilingDataBytes(
                        packedBlob.data(), packedBlob.size(), alignof(std::max_align_t));
                }

                return InternalOpTilingResult{std::move(tileSizes), std::move(packedHandle)};
            },
        });

        // ── JIT: generate source, compile .so, update registry ──
        {
            // Build the original plan (unfused) to get tile edges for codegen.
            LaunchPlanner origPlanner;
            auto origPlan = origPlanner.buildLaunchPlan(g_);

            auto fusionResult = generateFusedKernel(
                g_, origPlan, group.opIds,
                static_cast<uint32_t>(externalOutputs.size()),
                tilingDataSizes,
                KernelFusionOptions{group.opts.numCores});

            // Write source to file.
            const std::string fusionDir =
                std::string(MK_BUILD_DIR) + "/fusion";
            { int _r = std::system(("mkdir -p " + fusionDir).c_str()); (void)_r; }
            const std::string srcFile = fusionDir + "/" + fusedType + ".cpp";
            const std::string tmpOFile = fusionDir + "/" + fusedType + ".tmp.o";
            const std::string oFile = fusionDir + "/" + fusedType + ".o";
            {
                std::ofstream ofs(srcFile);
                if (!ofs) {
                    throw std::runtime_error(
                        "failed to write fused kernel source: " + srcFile);
                }
                ofs << fusionResult.source;
            }

            // Compile.
            const std::string projectDir = MK_PROJECT_SOURCE_DIR;
            const std::string toolkits = ASCEND_TOOLKIT_HOME;
            const std::string machinePlatform = MACHINE_PLATFORM;
            std::string includes = "-I" + projectDir + " "
                "-I" + toolkits + "/compiler/tikcpp/tikcfw "
                "-I" + toolkits + "/acllib/include "
                "-I" + toolkits + " "
                "-I" + toolkits + "/include "
                "-I" + toolkits + "/compiler/tikcpp/tikcfw/impl "
                "-I" + toolkits + "/compiler/tikcpp/tikcfw/interface "
                "-I" + toolkits + "/" + machinePlatform + "/pkg_inc/runtime/runtime "
                "-I" + toolkits + "/" + machinePlatform + "/include "
                "-I" + toolkits + "/" + machinePlatform + "/tikcpp/tikcfw "
                "-I" + std::string(TRDPARTY_SRC_DIR) + "/catlass/include";
            std::unordered_set<std::string> addedDirs;
            for (const auto &sp : fusionResult.sourcePaths) {
                std::string dir = projectDir + "/" + sp;
                auto pos = dir.rfind('/');
                if (pos != std::string::npos) dir = dir.substr(0, pos);
                if (addedDirs.insert(dir).second) {
                    includes += " -I" + dir;
                }
            }
            const std::string flags =
                "-c -O2 -xcce -std=c++17 "
                "--cce-aicore-only "
                "-DCATLASS_ARCH=2201 "
                "-D__ENABLE_ASCENDC_PRINTF__ "
                "-DASCENDC_DUMP";
            std::string arch;
            switch (static_cast<uint32_t>(fusionResult.ioLayout.fusedOpType) & OP_TYPE_MASK) {
                case static_cast<uint32_t>(MK_KernelType::CUBE):
                    arch = "dav-c220-cube";
                    break;
                case static_cast<uint32_t>(MK_KernelType::VEC):
                    arch = "dav-c220-vec";
                    break;
                default:
                    arch = "dav-c220";
                    break;
            }
            const std::string cmd1 =
                "ccec " + flags + " " + includes + " " +
                "--cce-aicore-arch=" + arch + " " +
                "-o " + tmpOFile + " " + srcFile + " 2>&1";
            const std::string cmd2 =
                "ld.lld -m aicorelinux -Ttext=0 -static "
                "-o " + oFile + " " + tmpOFile + " 2>&1";

            const int ret1 = std::system(cmd1.c_str());
            if (ret1 != 0) {
                throw std::runtime_error(
                    "failed to compile fused kernel: " + srcFile +
                    "\ncommand: " + cmd1);
            }

            const int ret2 = std::system(cmd2.c_str());
            if (ret2 != 0) {
                throw std::runtime_error(
                    "failed to link fused kernel object: " + oFile +
                    "\ncommand: " + cmd2);
            }

            // Update registry entry with the compiled .so path and fused type.
            auto *entry = const_cast<OpRegistryEntry *>(
                globalOpRegistry().find(fusedType));
            if (entry) {
                entry->tileOpObjectName = oFile;
                entry->tileOpType = fusionResult.ioLayout.fusedOpType;
            }

            std::clog << "[mk][fusion] compiled " << fusedType
                      << " → " << oFile << "\n";

            // Store init data for all 3 HBM buffers.
            // fusedInputs layout: [...phase io..., scoreboard, rowPtr, colIdx]
            const size_t numHbm = 3;
            const size_t hbmBase = fusedInputs.size() - numHbm;
            const int sbTid = fusedInputs[hbmBase + 0];
            const int rpTid = fusedInputs[hbmBase + 1];
            const int ciTid = fusedInputs[hbmBase + 2];

            auto storeInitU32 = [&](int tid, const std::vector<uint32_t> &v, int64_t count) {
                // Update tensor shape to actual size.
                result.tensors.at(static_cast<size_t>(tid)).desc.shape = {count};
                result.tensors.at(static_cast<size_t>(tid)).desc.stride =
                    TensorDesc::defaultStride({count});
                std::vector<uint8_t> bytes(v.size() * sizeof(uint32_t));
                std::memcpy(bytes.data(), v.data(), bytes.size());
                result.tensorInitData[tid] = std::move(bytes);
            };
            auto storeInitI32 = [&](int tid, const std::vector<int32_t> &v, int64_t count) {
                result.tensors.at(static_cast<size_t>(tid)).desc.shape = {count};
                result.tensors.at(static_cast<size_t>(tid)).desc.stride =
                    TensorDesc::defaultStride({count});
                std::vector<uint8_t> bytes(v.size() * sizeof(int32_t));
                std::memcpy(bytes.data(), v.data(), bytes.size());
                result.tensorInitData[tid] = std::move(bytes);
            };

            const auto &layout = fusionResult.ioLayout;
            storeInitI32(sbTid, layout.scoreboardInit,
                static_cast<int64_t>(layout.scoreboardInit.size()));
            storeInitU32(rpTid, layout.rowPtrData,
                static_cast<int64_t>(layout.rowPtrData.size()));
            storeInitU32(ciTid, layout.colIdxData,
                std::max<int64_t>(1, static_cast<int64_t>(layout.colIdxData.size())));
        }

        // ── Create fused op node ──
        int fusedOpId = static_cast<int>(result.ops.size());
        OpNode fusedOp;
        fusedOp.id = fusedOpId;
        fusedOp.type = fusedType;
        fusedOp.name = fusedType;
        fusedOp.inputs = fusedInputs;
        fusedOp.outputs = fusedOutputs;
        result.ops.push_back(fusedOp);

        // Disable original ops by clearing their type (they won't be found in registry).
        for (int opId : group.opIds) {
            result.ops.at(static_cast<size_t>(opId)).type = "";
        }
    }

    // Remove disabled ops (empty type).
    OpGraph cleaned;
    cleaned.tensors = result.tensors;
    std::unordered_map<int, int> opIdRemap;
    for (const auto &op : result.ops) {
        if (op.type.empty()) continue;
        int newId = static_cast<int>(cleaned.ops.size());
        opIdRemap[op.id] = newId;
        OpNode remapped = op;
        remapped.id = newId;
        cleaned.ops.push_back(remapped);
    }
    return cleaned;
}

} // namespace mk
