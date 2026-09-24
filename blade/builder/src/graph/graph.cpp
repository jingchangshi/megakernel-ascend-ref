#include "graph/graph.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "logger.h"

#include "fusion/kernel_fusion.h"
#include "fusion/static_fusion_cache.h"
#include "launch_planner.h"
#include "../registry/op_registry_private.h"
#include "../registry/op_schema_private.h"

namespace mk {

namespace {

constexpr const char *kStaticFusedExecTileCountAttr = "__mk_static_fused_exec_tile_count";
constexpr const char *kStaticFusedNumCoresAttr = "__mk_static_fused_num_cores";

std::string defaultMegaKernelHome()
{
    const char *env = std::getenv("MEGA_KERNEL_HOME");
    return env ? std::string(env) : std::string{};
}

void pushUnique(std::vector<int> &values, std::unordered_set<int> &seen, int value)
{
    if (seen.insert(value).second) {
        values.push_back(value);
    }
}

} // namespace

GraphBuilder::GraphBuilder() = default;

const Shape &resolveOpInputShape(
    const OpGraph &graph, const OpNode &op, size_t inputIndex)
{
    if (inputIndex >= op.inputs.size()) {
        throw std::out_of_range("op input index out of range");
    }
    if (inputIndex < op.inputShapes.size()) {
        return op.inputShapes[inputIndex];
    }
    return graph.tensor(op.inputs[inputIndex]).desc.shape;
}

std::vector<TensorDesc> resolveOpInputDescs(
    const OpGraph &graph, const OpNode &op)
{
    std::vector<TensorDesc> descs;
    descs.reserve(op.inputs.size());
    for (size_t i = 0; i < op.inputs.size(); ++i) {
        TensorDesc desc = graph.tensor(op.inputs[i]).desc;
        const Shape &inputShape = resolveOpInputShape(graph, op, i);
        if (desc.shape != inputShape) {
            desc.shape = inputShape;
            desc.stride = TensorDesc::defaultStride(desc.shape, desc.layout);
        }
        descs.push_back(std::move(desc));
    }
    return descs;
}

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
    mk_info("opId: %d, op name: %s, schema->coarse = %d, schema->skipPreDispatch = %d, schema->inlineSync = %d", id, op.name.c_str(), (uint32_t)schema->coarse, (uint32_t)schema->skipPreDispatch, (uint32_t)schema->inlineSync);
    op.coarse = schema->coarse;
    op.skipPreDispatch = schema->skipPreDispatch;
    op.inlineSync = schema->inlineSync;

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
    const std::vector<int> &inputs, const OpAttributes &attrs,
    MemoryPool outputMemoryPool, const std::vector<Shape> &inputShapes)
{
    std::vector<TensorDesc> inputDescs;
    inputDescs.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        TensorDesc desc = g_.tensors.at(static_cast<size_t>(inputs[i])).desc;
        if (i < inputShapes.size()) {
            desc.shape = inputShapes[i];
            desc.stride = TensorDesc::defaultStride(desc.shape, desc.layout);
        }
        inputDescs.push_back(std::move(desc));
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
    op.inputShapes = inputShapes;
    op.outputs = outputIds;
    op.workspaces = workspaceIds;
    op.attrs = attrs;
    op.coarse = schema->coarse;
    op.skipPreDispatch = schema->skipPreDispatch;
    op.inlineSync = schema->inlineSync;
    mk_info("opId: %d, op name: %s, schema->coarse = %d, schema->skipPreDispatch = %d, schema->inlineSync = %d", id, op.name.c_str(), (uint32_t)schema->coarse, (uint32_t)schema->skipPreDispatch, (uint32_t)schema->inlineSync);

    g_.ops.push_back(op);
    return OpResult{id, outputIds};
}

OpResult GraphBuilder::addOpWithShapeInfer(const std::string &opType,
    const std::string &name, const std::vector<int> &inputs,
    const OpAttributes &attrs, const std::vector<Shape> &inputShapes)
{
    return addOpWithShapeInfer(
        opType, name, inputs, attrs, MemoryPool::Recyclable, inputShapes);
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

    // Build the original unfused plan once. Every static fusion group uses this
    // same tile graph to derive its internal wave packing and scoreboard.
    LaunchPlanner origPlanner;
    CompileOptions origOpts;
    origOpts.enableCache = false;
    origOpts.enableTileOpt = false;
    origOpts.mega_kernel_home = defaultMegaKernelHome();
    auto origPlan = origPlanner.buildLaunchPlan(g_, origOpts);

    StaticFusionKernelCache fusedKernelCache;

    for (const auto &group : fusionGroups_) {
        // Collect all tensor ids produced and consumed within the group.
        std::unordered_set<int> groupOpSet(group.opIds.begin(), group.opIds.end());
        std::unordered_set<int> producedByGroup;
        std::unordered_set<int> consumedByGroup;
        const int anchorOpId = group.opIds.front();
        if (anchorOpId < 0 || static_cast<size_t>(anchorOpId) >= result.ops.size()) {
            throw std::runtime_error("static fusion anchor op id is out of range");
        }
        if (result.ops.at(static_cast<size_t>(anchorOpId)).type.empty()) {
            throw std::runtime_error("static fusion anchor op was already replaced");
        }

        for (int opId : group.opIds) {
            const auto &op = g_.ops.at(static_cast<size_t>(opId));
            for (int tid : op.outputs) producedByGroup.insert(tid);
            for (int tid : op.inputs) consumedByGroup.insert(tid);
        }

        // External inputs: consumed by group but not produced by group.
        // External outputs: produced by group, consumed by non-group ops or terminal.
        std::vector<int> externalInputs;
        std::vector<int> externalOutputs;
        std::unordered_set<int> externalInputSeen;
        std::unordered_set<int> externalOutputSeen;


        for (int opId : group.opIds) {
            const auto &op = g_.ops.at(static_cast<size_t>(opId));
            for (int tid : op.inputs) {
                if (producedByGroup.count(tid) == 0) {
                    pushUnique(externalInputs, externalInputSeen, tid);
                }
            }
        }

        for (int opId : group.opIds) {
            const auto &groupOp = g_.ops.at(static_cast<size_t>(opId));
            for (int tid : groupOp.outputs) {
                bool consumedOutside = false;
                for (const auto &op : result.ops) {
                    if (groupOpSet.count(op.id) || op.type.empty()) continue;
                    for (int in : op.inputs) {
                        if (in == tid) { consumedOutside = true; break; }
                    }
                    if (consumedOutside) break;
                }
                const bool isIntermediate =
                    consumedByGroup.count(tid) && producedByGroup.count(tid);
                if (consumedOutside || !isIntermediate) {
                    pushUnique(externalOutputs, externalOutputSeen, tid);
                }
            }
        }

        // ── Collect tilingDataSizes ──
        std::vector<size_t> tilingDataSizes;
        for (int opId : group.opIds) {
            const auto &op = g_.ops.at(static_cast<size_t>(opId));
            const auto *entry = globalOpRegistry().find(op.type);
            if (!entry || !entry->tilingFunc) {
                tilingDataSizes.push_back(0);
                continue;
            }

            std::vector<TensorDesc> inDescs = resolveOpInputDescs(g_, op);
            std::vector<TensorDesc> outDescs;
            for (int tid : op.outputs) outDescs.push_back(g_.tensor(tid).desc);
            OpTilingContext ctx{op.type, inDescs, outDescs, op.attrs};
            auto tilingResult = entry->tilingFunc(ctx);

            tilingDataSizes.push_back(tilingResult.opHandle.tilingDataSize);
        }
        const uint32_t numCores = group.opts.numCores;

        // ── IO layout ──
        // Concatenate each original op's full io: [opA.inputs, opA.outputs, opA.workspaces, opB.inputs, ...]
        // Each phase's _impl sees exactly its original io layout at ioArr + offset.
        // Intermediate tensors may appear twice (as one op's output AND next op's input).
        // fusedInputs carries the full concatenated list (BufferManager fills io[] from it).
        // fusedOutputs = external outputs only (controls external tile count in planner).
        std::vector<int> fusedInputs;
        for (int opId : group.opIds) {
            const auto &op = g_.ops.at(static_cast<size_t>(opId));
            for (int tid : op.inputs) fusedInputs.push_back(tid);
            for (int tid : op.outputs) fusedInputs.push_back(tid);
            for (int tid : op.workspaces) fusedInputs.push_back(tid);
        }
        std::vector<int> fusedOutputs = externalOutputs;

        // Collect the output TensorDescs for the fused schema's inferOutputs.
        std::vector<TensorDesc> fusedOutputDescs;
        for (int tid : fusedOutputs) {
            fusedOutputDescs.push_back(result.tensor(tid).desc);
        }

        struct OrigOpInfo {
            std::string type;
            std::vector<TensorDesc> inDescs;
            std::vector<TensorDesc> outDescs;
            OpAttributes attrs;
        };
        std::vector<OrigOpInfo> origOps;
        for (int opId : group.opIds) {
            const auto &op = g_.ops.at(static_cast<size_t>(opId));
            OrigOpInfo info;
            info.type = op.type;
            info.inDescs = resolveOpInputDescs(g_, op);
            for (int tid : op.outputs) info.outDescs.push_back(g_.tensor(tid).desc);
            info.attrs = op.attrs;
            origOps.push_back(std::move(info));
        }

        auto generatedFusionResult = generateFusedKernel(
            g_, origPlan, group.opIds,
            static_cast<uint32_t>(externalOutputs.size()),
            tilingDataSizes,
            KernelFusionOptions{group.opts.numCores});
        const uint32_t fusedTileCount = generatedFusionResult.ioLayout.workerTileCount;
        if (fusedTileCount == 0) {
            throw std::runtime_error(
                "static fusion generated zero executable worker tiles for '" +
                buildBaseFusedType(g_, group.opIds) + "'");
        }

        auto artifact = fusedKernelCache.getOrCompile(
            g_, group.opIds, fusedOutputs, tilingDataSizes, numCores,
            fusedTileCount, std::move(generatedFusionResult));

        const std::string &fusedType = artifact.fusedType;

        // We create tensors for scoreboard, rowPtr, and colIdx so BufferManager
        // allocates and initializes them for each fused op instance.
        {
            auto addHbmTensor = [&](const std::string &suffix, int64_t count) -> int {
                TensorDesc desc;
                desc.shape = {count};
                desc.dtype = DType::I32;
                desc.layout = LayoutTag::RowMajor;
                desc.stride = TensorDesc::defaultStride(desc.shape);
                desc.poolHint = MemoryPool::Persistent;
                int tid = static_cast<int>(result.tensors.size());
                Tensor t;
                t.id = tid;
                t.name = fusedType + "_op" + std::to_string(anchorOpId) + suffix;
                t.desc = desc;
                result.tensors.push_back(t);
                fusedInputs.push_back(tid);
                return tid;
            };

            addHbmTensor("_scoreboard",
                static_cast<int64_t>(artifact.fusionResult.ioLayout.scoreboardInit.size()));
            addHbmTensor("_scoreboard_target",
                static_cast<int64_t>(artifact.fusionResult.ioLayout.scoreboardTargetData.size()));
            addHbmTensor("_rowPtr",
                static_cast<int64_t>(artifact.fusionResult.ioLayout.rowPtrData.size()));
            addHbmTensor("_colIdx",
                std::max<int64_t>(
                    1,
                    static_cast<int64_t>(artifact.fusionResult.ioLayout.colIdxData.size())));
        }

        // ── Dynamically register coarse schema ──
        if (!defaultOpSchemaRegistry().find(fusedType)) {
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
        }

        // ── Register tilingFunc that produces exactly fusedTileCount tiles ──
        // Split the first dim of each external output so the partition yields
        // fusedTileCount tiles per output. Since the fused op is coarse and
        // there's typically 1 external output, total tile nodes ≈ fusedTileCount.
        if (!globalOpRegistry().find(fusedType)) {
            globalOpRegistry().registerEntry(fusedType, OpRegistryEntry{
                fusedType,
                fusedType,
                artifact.objectFile,
                "",
                artifact.fusionResult.ioLayout.fusedOpType,
                false,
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
                        OpTilingContext origCtx{orig.type, orig.inDescs, orig.outDescs, orig.attrs};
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
        }

        // fusedInputs layout:
        // [...phase io..., scoreboard, scoreboardTarget, rowPtr, colIdx]
        const size_t numHbm = 4;
        const size_t hbmBase = fusedInputs.size() - numHbm;
        const int sbTid = fusedInputs[hbmBase + 0];
        const int targetTid = fusedInputs[hbmBase + 1];
        const int rpTid = fusedInputs[hbmBase + 2];
        const int ciTid = fusedInputs[hbmBase + 3];

        auto storeInitU32 = [&](int tid, const std::vector<uint32_t> &v, int64_t count) {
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


        const auto &layout = artifact.fusionResult.ioLayout;
        storeInitI32(sbTid, layout.scoreboardInit,
            static_cast<int64_t>(layout.scoreboardInit.size()));
        storeInitI32(targetTid, layout.scoreboardTargetData,
            static_cast<int64_t>(layout.scoreboardTargetData.size()));
        storeInitU32(rpTid, layout.rowPtrData,
            static_cast<int64_t>(layout.rowPtrData.size()));
        storeInitU32(ciTid, layout.colIdxData,
            std::max<int64_t>(1, static_cast<int64_t>(layout.colIdxData.size())));

        // ── Create fused op node ──
        OpNode fusedOp{};
        fusedOp.id = anchorOpId;
        fusedOp.type = fusedType;
        fusedOp.name = fusedType;
        fusedOp.inputs = fusedInputs;
        fusedOp.outputs = fusedOutputs;
        fusedOp.coarse = true;
        fusedOp.skipPreDispatch = false;
        fusedOp.attrs.items[kStaticFusedExecTileCountAttr] =
            static_cast<int64_t>(fusedTileCount);
        fusedOp.attrs.items[kStaticFusedNumCoresAttr] =
            static_cast<int64_t>(numCores);
        result.ops.at(static_cast<size_t>(anchorOpId)) = fusedOp;

        // Disable original ops by clearing their type (they won't be found in registry).
        for (int opId : group.opIds) {
            if (opId == anchorOpId) continue;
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
