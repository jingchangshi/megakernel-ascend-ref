#include "atrt/graph/graph.h"

#include <stdexcept>
#include <unordered_set>

#include "registry/op_registry_private.h"
#include "registry/op_schema_private.h"

namespace mk {

GraphBuilder::GraphBuilder() = default;

int GraphBuilder::addTensor(const std::string &name, const TensorDesc &desc) {
    if (tensorIdByName_.find(name) != tensorIdByName_.end()) {
        throw std::runtime_error("duplicate tensor name in graph builder: " + name);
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

OpResult GraphBuilder::addOp(const std::string &type, const std::string &name,
    const std::vector<int> &inputs,
    const std::vector<int> &outputs,
    const OpAttributes &attrs) {
    const auto *entry = globalOpRegistry().find(type);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + type);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + type + ")");
    }

    int id = static_cast<int>(g_.ops.size());
    OpNode op;
    op.id = id;
    op.type = type;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputs;
    op.attrs = attrs;

    g_.ops.push_back(op);
    return OpResult{id, outputs};
}

OpResult GraphBuilder::addOpWithShapeInfer(const std::string &opType, const std::string &name,
    const std::vector<int> &inputs,
    const OpAttributes &attrs,
    MemoryPool outputMemoryPool) {
    std::vector<TensorDesc> inputDescs;
    inputDescs.reserve(inputs.size());
    for (int tid : inputs) {
        inputDescs.push_back(g_.tensors.at(static_cast<size_t>(tid)).desc);
    }

    const auto *entry = globalOpRegistry().find(opType);
    if (!entry) {
        throw std::runtime_error("no type registration for op type: " + opType);
    }
    const auto *schema = defaultOpSchemaRegistry().find(entry->category);
    if (!schema) {
        throw std::runtime_error("no op schema for category: " + entry->category +
                                 " (type: " + opType + ")");
    }

    std::vector<TensorDesc> outs;
    if (!schema->inferOutputs) {
        throw std::runtime_error("schema missing inferOutputs for op type: " + opType);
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
        if (i > 0)
            oname += std::to_string(i);
        outputIds.push_back(addTensor(oname, outs[i]));
    }

    OpNode op;
    op.id = id;
    op.type = opType;
    op.name = name;
    op.inputs = inputs;
    op.outputs = outputIds;
    op.attrs = attrs;

    g_.ops.push_back(op);
    return OpResult{id, outputIds};
}

int GraphBuilder::getOutputFromOpId(int opId, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.outputs.at(idx);
}

int GraphBuilder::getInputFromOpId(int opId, size_t idx) const {
    const auto &op = g_.ops.at(static_cast<size_t>(opId));
    return op.inputs.at(idx);
}

void GraphBuilder::fuseOps(const std::vector<int> &opIds, const FusionOptions &opts) {
    if (opIds.size() < 2) {
        throw std::runtime_error("fuseOps requires at least 2 ops");
    }
    fusionGroups_.push_back({opIds, opts});
}

OpGraph GraphBuilder::buildOpGraph() {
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
        std::string fusedType = "Fused";
        for (int opId : group.opIds) {
            fusedType += "_" + result.ops.at(static_cast<size_t>(opId)).type;
        }

        // ── Compute fusedTileCount from original ops' tilingFuncs ──
        // Run each op's tilingFunc to get its inner tile count, then:
        //   fusedTileCount = min(numCores, max(innerTileCounts))
        uint32_t maxInnerTiles = 0;
        for (int opId : group.opIds) {
            const auto &op = result.ops.at(static_cast<size_t>(opId));
            const auto *entry = globalOpRegistry().find(op.type);
            if (!entry || !entry->tilingFunc) continue;

            // Build OpTilingContext from graph tensors.
            std::vector<TensorDesc> inDescs, outDescs;
            for (int tid : op.inputs) inDescs.push_back(result.tensor(tid).desc);
            for (int tid : op.outputs) outDescs.push_back(result.tensor(tid).desc);
            OpTilingContext ctx{op.type, inDescs, outDescs, op.attrs};
            auto tilingResult = entry->tilingFunc(ctx);

            // Count tiles: for each output, product of ceil(extent/tileSize) per dim.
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
        // fusedInputs = external inputs + intermediates (for io binding)
        // fusedOutputs = external outputs only (controls external tile count)
        std::vector<int> fusedInputs = externalInputs;
        for (int tid : intermediates) fusedInputs.push_back(tid);
        std::vector<int> fusedOutputs = externalOutputs;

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
        globalOpRegistry().registerEntry(fusedType, OpRegistryEntry{
            fusedType,
            "",  // libraryPath
            fusedType + "_kernel",
            "",  // sourcePath
            TileOpTypeCube,
            [fusedTileCount](const OpTilingContext &ctx) -> InternalOpTilingResult {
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
                return InternalOpTilingResult{std::move(tileSizes), OpHandle{}};
            },
        });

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
