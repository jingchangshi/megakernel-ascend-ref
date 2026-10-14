#include "memory_planner.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace mk {
#define defaultMemAlign 128
#define BLOCK_MB_SIZE (100 * 1024 * 1024)

// Compile-time switch for memory reuse. Default enabled (preserves existing
// behavior). Disable by passing -DENABLE_TENSOR_DUMP to the compiler.

#ifdef ENABLE_TENSOR_DUMP
#define MEMORY_REUSE_ENABLE 0
#else
#define MEMORY_REUSE_ENABLE 1
#endif

static inline size_t alignUp(size_t size, size_t align) {
    return (size + align - 1) & ~(align - 1);
}

// Shmem layout (see BufferManager::allocate):
//   [0, kShmemPersistentReserve)  ShmemPersistent — per-op sync/flag slots.
//       Each allreduce keeps its own slot (no flag aliasing). The PREFIX SIZE
//       is fixed so cached/MTP sessions that share one symmetric heap always
//       place the stage region at the same absolute offset; a variable
//       prefix made one graph's stage cover another graph's ready flags and
//       hang in shmem_signal_wait_until.
//   [kShmemPersistentReserve, ...) ShmemRecyclable — all stage workspaces
//       share one max-sized slot (cross-layer reuse). Coarse lifetime
//       matching cannot see op.workspaces / non-coarse allreduce.
//
// Reserve mirrors the pre-split kAllReduceSyncReserve (256x one sync tensor)
// so ~156 layer-AR syncs still fit: 2*8*16*4*256 = 256KiB.
constexpr size_t kShmemPersistentReserve =
    2 * 8 * 16 * sizeof(int32_t) * 256;

enum class CoarseNodeType : uint8_t {
    Producer,
    Consumer,
};

struct CoarseNode {
    int opId{};
    CoarseNodeType coarseNodeType;
    std::vector<CoarseNode *> pres{};
    std::vector<CoarseNode *> posts{};
    std::unordered_set<int> produceTensorIds{};
    std::unordered_set<int> consumeTensorIds{};
    explicit CoarseNode(int opId, CoarseNodeType coarseNodeType = CoarseNodeType::Producer) : opId(opId), coarseNodeType(coarseNodeType) {}
    ~CoarseNode() = default;
};
using CoarseNodePtr = std::shared_ptr<CoarseNode>;

struct MemoryBlock {
    size_t size;
    size_t offset{0};
    bool hasOffset{false};
    int activeTensorId;
    std::vector<int> tensorIds;
    explicit MemoryBlock(size_t size, int tensorId)
        : size(size), activeTensorId(tensorId), tensorIds{tensorId} {}
    void addTensorIds(const std::vector<int> &sharedTensorIds) { tensorIds.insert(tensorIds.end(), sharedTensorIds.begin(), sharedTensorIds.end()); }
};
using MemoryBlockPtr = std::shared_ptr<MemoryBlock>;

static std::unordered_map<int, int> buildOutTensor2Op(const OpGraph &g) {
    std::unordered_map<int, int> tensor2Op;
    for (const auto &op : g.ops) {
        for (auto outputId : op.outputs) {
            tensor2Op[outputId] = op.id;
        }
    }
    return tensor2Op;
}

static std::unordered_map<int, std::unordered_set<int>> buildInTensor2Op(const OpGraph &g) {
    std::unordered_map<int, std::unordered_set<int>> tensor2Ops;
    for (const auto &op : g.ops) {
        for (auto inputId : op.inputs) {
            tensor2Ops[inputId].insert(op.id);
        }
    }
    return tensor2Ops;
}

static std::unordered_map<int, int> buildTensorRefCount(const OpGraph &g) {
    std::unordered_map<int, int> tensorRefCount;
    for (const auto &op : g.ops) {
        for (auto inputId : op.inputs) {
            if (tensorRefCount.count(inputId)) {
                ++tensorRefCount[inputId];
            } else {
                tensorRefCount[inputId] = 1;
            }
        }
    }
    return tensorRefCount;
}

static void linkPreCoarseNodes(const OpGraph &g, CoarseNodePtr coarseNode, const std::unordered_map<int, CoarseNodePtr> &op2CoarseNode, const std::unordered_map<int, int> &outTensor2Op, bool sameRole) {
    std::queue<int> tensorIds;
    for (auto inputId : g.op(coarseNode->opId).inputs) {
        tensorIds.push(inputId);
    }
    std::unordered_set<int> hasVisitedNodes;
    while (!tensorIds.empty()) {
        auto tensorId = tensorIds.front();
        tensorIds.pop();
        if (!outTensor2Op.count(tensorId)) {
            continue;
        }
        auto visitingOpId = outTensor2Op.at(tensorId);
        if (hasVisitedNodes.count(visitingOpId)) {
            continue;
        }
        hasVisitedNodes.insert(visitingOpId);
        if (!op2CoarseNode.count(visitingOpId)) {
            for (auto inputId : g.op(visitingOpId).inputs) {
                tensorIds.push(inputId);
            }
            continue;
        }
        auto preCoarseNode = op2CoarseNode.at(visitingOpId);
        if (sameRole && preCoarseNode->coarseNodeType != coarseNode->coarseNodeType) {
            continue;
        }
        if (std::find(preCoarseNode->posts.begin(), preCoarseNode->posts.end(), coarseNode.get()) != preCoarseNode->posts.end()) {
            continue;
        }
        preCoarseNode->posts.push_back(coarseNode.get());
        coarseNode->pres.push_back(preCoarseNode.get());
    }
}

// todo:
//  1. op is both a producer and a consumer.
static CoarseNodePtr buildCoarseTree(const OpGraph &g, const std::vector<std::pair<int, int>> &coarseBinding, std::vector<CoarseNodePtr> *storeCoarseNodes) {
    auto root = std::make_shared<CoarseNode>(-1, CoarseNodeType::Producer);
    storeCoarseNodes->push_back(root);
    root->opId = -1;
    std::unordered_map<int, CoarseNodePtr> op2CoarseNode;
    for (const auto &item : coarseBinding) {
        CoarseNodePtr preCoarseNode = nullptr;
        if (op2CoarseNode.count(item.first)) {
            preCoarseNode = op2CoarseNode[item.first];
        } else {
            preCoarseNode = std::make_shared<CoarseNode>(item.first, CoarseNodeType::Producer);
            storeCoarseNodes->push_back(preCoarseNode);
            op2CoarseNode[item.first] = preCoarseNode;
            root->posts.push_back(preCoarseNode.get());
            preCoarseNode->pres.push_back(root.get()); // avoid detached  coarseNode.
        }
        CoarseNodePtr postCoarseNode = nullptr;
        if (op2CoarseNode.count(item.second)) {
            postCoarseNode = op2CoarseNode[item.second];
        } else {
            postCoarseNode = std::make_shared<CoarseNode>(item.second, CoarseNodeType::Consumer);
            storeCoarseNodes->push_back(postCoarseNode);
            op2CoarseNode[item.second] = postCoarseNode;
        }
        if (std::find(preCoarseNode->posts.begin(), preCoarseNode->posts.end(), postCoarseNode.get()) != preCoarseNode->posts.end()) {
            continue;
        }
        preCoarseNode->posts.push_back(postCoarseNode.get());
        postCoarseNode->pres.push_back(preCoarseNode.get());
    }
    auto outTensor2Op = buildOutTensor2Op(g);
    std::unordered_set<int> hasVisitedCoarseNodes;
    for (const auto &item : coarseBinding) {
        if (hasVisitedCoarseNodes.count(item.first)) {
            continue;
        }
        hasVisitedCoarseNodes.insert(item.first);
        auto curCoarseNode = op2CoarseNode[item.first];
        // producer coarseNode can link producer and consumer.
        linkPreCoarseNodes(g, curCoarseNode, op2CoarseNode, outTensor2Op, false);
    }
    hasVisitedCoarseNodes.clear();
    for (const auto &item : coarseBinding) {
        if (hasVisitedCoarseNodes.count(item.second)) {
            continue;
        }
        hasVisitedCoarseNodes.insert(item.second);
        auto curCoarseNode = op2CoarseNode[item.second];
        // consumer coarseNode can only link consumer.
        linkPreCoarseNodes(g, curCoarseNode, op2CoarseNode, outTensor2Op, true);
    }
    return root;
}

static void recordProducerCoarseNode(const OpGraph &g, CoarseNode *producer) {
    auto tensorRefCount = buildTensorRefCount(g);
    auto outTensor2Op = buildOutTensor2Op(g);
    auto inTensor2Op = buildInTensor2Op(g);
    std::unordered_set<int> completedOpIds;
    std::queue<int> preOpIds;
    preOpIds.push(producer->opId);
    // obtain all completed ops.
    while (!preOpIds.empty()) {
        auto curOpId = preOpIds.front();
        preOpIds.pop();
        if (completedOpIds.count(curOpId)) {
            continue;
        }
        completedOpIds.insert(curOpId);
        for (auto inputId : g.op(curOpId).inputs) {
            auto it = outTensor2Op.find(inputId);
            if (it != outTensor2Op.end()) {
                preOpIds.push(it->second);
            }
        }
    }
    for (auto completedOp : completedOpIds) {
        // inputs: update refCount
        for (auto inputId : g.op(completedOp).inputs) {
            if (g.tensor(inputId).desc.poolHint != MemoryPool::Recyclable) {
                continue;
            }
            if (!tensorRefCount.count(inputId)) {
                continue;
            }
            if (--tensorRefCount[inputId] == 0) {
                producer->produceTensorIds.insert(inputId);
            }
        }
        // Isolated outputs: no user.
        for (auto outputId : g.op(completedOp).outputs) {
            if (g.tensor(outputId).desc.poolHint != MemoryPool::Recyclable) {
                continue;
            }
            if (!inTensor2Op.count(outputId)) {
                producer->produceTensorIds.insert(outputId);
            }
        }
    }
}

static void recordConsumerCoarseNode(const OpGraph &g, CoarseNode *consumer) {
    auto tensor2Ops = buildInTensor2Op(g);
    auto judgeOutTensor = buildOutTensor2Op(g);
    std::unordered_set<int> hasVisitedOpIds;
    std::queue<int> postOpIds;
    postOpIds.push(consumer->opId);
    while (!postOpIds.empty()) {
        auto curOpId = postOpIds.front();
        postOpIds.pop();
        if (hasVisitedOpIds.count(curOpId)) {
            continue;
        }
        hasVisitedOpIds.insert(curOpId);
        for (auto outputId : g.op(curOpId).outputs) {
            if (tensor2Ops.count(outputId)) {
                for (auto opId : tensor2Ops[outputId]) {
                    postOpIds.push(opId);
                }
            }
            if (g.tensor(outputId).desc.poolHint != MemoryPool::Recyclable) {
                continue;
            }
            consumer->consumeTensorIds.insert(outputId);
        }
        // workspace
        for (auto inputId : g.op(curOpId).inputs) {
            if (judgeOutTensor.count(inputId)) {
                continue;
            }
            if (g.tensor(inputId).desc.poolHint != MemoryPool::Recyclable) {
                continue;
            }
            consumer->consumeTensorIds.insert(inputId);
        }
    }
}

static std::unordered_set<CoarseNode *> getPreProducerCoarseNodes(CoarseNode *coarseNode, bool recurse) {
    std::unordered_set<CoarseNode *> preProducerCoarseNodes;
    std::unordered_set<CoarseNode *> visited;
    std::queue<CoarseNode *> preCoarseNodes;
    for (auto preCoarseNode : coarseNode->pres) {
        preCoarseNodes.push(preCoarseNode);
    }
    while (!preCoarseNodes.empty()) {
        auto preCoarseNode = preCoarseNodes.front();
        preCoarseNodes.pop();
        if (!visited.insert(preCoarseNode).second) {
            continue;
        }
        if (preCoarseNode->coarseNodeType == CoarseNodeType::Producer) {
            if (preProducerCoarseNodes.count(preCoarseNode)) {
                continue;
            }
            preProducerCoarseNodes.insert(preCoarseNode);
            if (recurse) {
                for (auto prePreCoarseNode : preCoarseNode->pres) {
                    preCoarseNodes.push(prePreCoarseNode);
                }
            }
        } else if (preCoarseNode->coarseNodeType == CoarseNodeType::Consumer) {
            for (auto prePreCoarseNode : preCoarseNode->pres) {
                preCoarseNodes.push(prePreCoarseNode);
            }
        }
    }
    return preProducerCoarseNodes;
}

static void removeDuplicateProducerCoarseNode(CoarseNode *coarseNode, std::unordered_map<CoarseNode *, std::unordered_set<int>> *noOverlapRecords) {
    auto preProducerCoarseNodes = getPreProducerCoarseNodes(coarseNode, false);
    std::unordered_set<int> produceTensorIds = coarseNode->produceTensorIds;
    for (auto preProducerCoarseNode : preProducerCoarseNodes) {
        for (auto tensorId : preProducerCoarseNode->produceTensorIds) {
            produceTensorIds.erase(tensorId);
        }
    }
    noOverlapRecords->insert(std::make_pair(coarseNode, produceTensorIds));
}

static std::unordered_set<CoarseNode *> getPostConsumerCoarseNodes(CoarseNode *coarseNode, bool recurse) {
    std::unordered_set<CoarseNode *> postConsumerCoarseNodes;
    std::unordered_set<CoarseNode *> visited;
    std::queue<CoarseNode *> postCoarseNodes;
    for (auto postCoarseNode : coarseNode->posts) {
        postCoarseNodes.push(postCoarseNode);
    }
    while (!postCoarseNodes.empty()) {
        auto postCoarseNode = postCoarseNodes.front();
        postCoarseNodes.pop();
        if (!visited.insert(postCoarseNode).second) {
            continue;
        }
        if (postCoarseNode->coarseNodeType == CoarseNodeType::Consumer) {
            if (postConsumerCoarseNodes.count(postCoarseNode)) {
                continue;
            }
            postConsumerCoarseNodes.insert(postCoarseNode);
            if (recurse) {
                for (auto postPostCoarseNode : postCoarseNode->posts) {
                    postCoarseNodes.push(postPostCoarseNode);
                }
            }
        } else if (postCoarseNode->coarseNodeType == CoarseNodeType::Producer) {
            for (auto postPostCoarseNode : postCoarseNode->posts) {
                postCoarseNodes.push(postPostCoarseNode);
            }
        }
    }
    return postConsumerCoarseNodes;
}

static void removeDuplicateConsumerCoarseNode(CoarseNode *coarseNode, std::unordered_map<CoarseNode *, std::unordered_set<int>> *noOverlapRecords) {
    auto postConsumerCoarseNodes = getPostConsumerCoarseNodes(coarseNode, false);
    std::unordered_set<int> consumeTensorIds = coarseNode->consumeTensorIds;
    for (auto postConsumerCoarseNode : postConsumerCoarseNodes) {
        for (auto tensorId : postConsumerCoarseNode->consumeTensorIds) {
            consumeTensorIds.erase(tensorId);
        }
    }
    noOverlapRecords->insert(std::make_pair(coarseNode, consumeTensorIds));
}

// Record recyclable tensorIds to CoarseNode.
static void recordCoarseNodes(const OpGraph &g, const CoarseNodePtr &coarseNodeTree) {
    std::unordered_set<int> hasVisitedOpIds;
    std::queue<CoarseNode *> postCoarseNodes;
    postCoarseNodes.push(coarseNodeTree.get());
    // Record
    while (!postCoarseNodes.empty()) {
        auto curCoarseNode = postCoarseNodes.front();
        postCoarseNodes.pop();
        if (hasVisitedOpIds.count(curCoarseNode->opId)) {
            continue;
        }
        hasVisitedOpIds.insert(curCoarseNode->opId);
        for (auto postCoarseNode : curCoarseNode->posts) {
            postCoarseNodes.push(postCoarseNode);
        }
        if (curCoarseNode->opId == -1) {
            continue;
        }
        if (curCoarseNode->coarseNodeType == CoarseNodeType::Producer) {
            recordProducerCoarseNode(g, curCoarseNode);
        } else if (curCoarseNode->coarseNodeType == CoarseNodeType::Consumer) {
            recordConsumerCoarseNode(g, curCoarseNode);
        }
    }
    std::unordered_map<CoarseNode *, std::unordered_set<int>> noOverlapRecords;
    hasVisitedOpIds.clear();
    postCoarseNodes.push(coarseNodeTree.get());
    // Remove duplicates
    while (!postCoarseNodes.empty()) {
        auto curCoarseNode = postCoarseNodes.front();
        postCoarseNodes.pop();
        if (hasVisitedOpIds.count(curCoarseNode->opId)) {
            continue;
        }
        hasVisitedOpIds.insert(curCoarseNode->opId);
        for (auto postCoarseNode : curCoarseNode->posts) {
            postCoarseNodes.push(postCoarseNode);
        }
        if (curCoarseNode->opId == -1) {
            continue;
        }
        if (curCoarseNode->coarseNodeType == CoarseNodeType::Producer) {
            removeDuplicateProducerCoarseNode(curCoarseNode, &noOverlapRecords);
        } else if (curCoarseNode->coarseNodeType == CoarseNodeType::Consumer) {
            removeDuplicateConsumerCoarseNode(curCoarseNode, &noOverlapRecords);
        }
    }
    // Update
    for (auto &item : noOverlapRecords) {
        if (item.first->coarseNodeType == CoarseNodeType::Producer) {
            item.first->produceTensorIds = item.second;
        } else if (item.first->coarseNodeType == CoarseNodeType::Consumer) {
            item.first->consumeTensorIds = item.second;
        }
    }
}

// greedy matching to maximize the sum of removing memory blocks.
// todo: maybe need to use multiple nearest-neighbor matching.
static void greedyMatch(CoarseNode *consumerCoarseNode, const std::unordered_set<CoarseNode *> &preProducerCoarseNodes, std::unordered_map<int, MemoryBlockPtr> *tensorMemoryInfos) {
    std::set<std::pair<size_t, int>, std::greater<>> consumerMaxHeap;
    std::map<std::pair<size_t, int>, CoarseNode *, std::greater<>> producerMaxHeap;
    for (auto tensorId : consumerCoarseNode->consumeTensorIds) {
        if (!tensorMemoryInfos->count(tensorId)) {
            continue;
        }
        consumerMaxHeap.insert(std::make_pair(tensorMemoryInfos->at(tensorId)->size, tensorId));
    }
    for (auto preProducerCoarseNode : preProducerCoarseNodes) {
        for (auto tensorId : preProducerCoarseNode->produceTensorIds) {
            if (!tensorMemoryInfos->count(tensorId)) {
                continue;
            }
            producerMaxHeap[std::make_pair(tensorMemoryInfos->at(tensorId)->size, tensorId)] = preProducerCoarseNode;
        }
    }
    while (!consumerMaxHeap.empty() && !producerMaxHeap.empty()) {
        auto consumerInfo = *consumerMaxHeap.begin();
        consumerMaxHeap.erase(consumerMaxHeap.begin());
        auto producerInfo = *producerMaxHeap.begin();
        producerMaxHeap.erase(producerMaxHeap.begin());
        auto consumerBlock = tensorMemoryInfos->at(consumerInfo.second);
        auto producerBlock = tensorMemoryInfos->at(producerInfo.first.second);

        // A block can reach this consumer through more than one coarse path.
        // Once both tensors already belong to that block there is nothing to
        // merge.  Appending a block's tensorIds to itself doubles the member
        // list on every such match and makes large repeated-layer graphs spend
        // effectively unbounded time in memory planning.
        if (consumerBlock == producerBlock) {
            producerInfo.second->produceTensorIds.erase(producerInfo.first.second);
            continue;
        }

        // A merged block represents a chronological reuse chain.  Only its
        // latest occupant may release the block again; older tensor IDs are
        // historical members whose producer records can still be reachable
        // through another coarse path.  Reusing through such a stale record
        // aliases the new tensor with the block's still-live occupant.
        //
        // The consumer must still be unassigned.  A non-singleton consumer
        // block already has a reuse history, and joining two histories would
        // require proving that every pair across both blocks is ordered.
        if (producerBlock->activeTensorId != producerInfo.first.second ||
            consumerBlock->tensorIds.size() != 1) {
            continue;
        }
        MemoryBlockPtr memoryBlock{nullptr};
        if (consumerInfo.first > producerInfo.first.first) {
            consumerBlock->addTensorIds(producerBlock->tensorIds);
            memoryBlock = consumerBlock;
        } else {
            producerBlock->addTensorIds(consumerBlock->tensorIds);
            memoryBlock = producerBlock;
        }
        for (auto tensorId : memoryBlock->tensorIds) {
            tensorMemoryInfos->at(tensorId) = memoryBlock;
        }
        memoryBlock->activeTensorId = consumerInfo.second;
        // Moving tensor from producer to consumer
        producerInfo.second->produceTensorIds.erase(producerInfo.first.second);
    }
}

// todo: try to walk with different strategies.
static std::unordered_map<int, MemoryBlockPtr> walkCoarseNodes(const OpGraph &g, CoarseNodePtr coarseNodeTree) {
    std::unordered_map<int, MemoryBlockPtr> tensorMemoryInfos;
    for (const auto &t : g.tensors) {
        // Only GM Recyclable participates in coarse lifetime matching.
        // ShmemRecyclable stages are pooled separately (single shared slot).
        if (t.desc.poolHint != MemoryPool::Recyclable) {
            continue;
        }
        tensorMemoryInfos.insert(std::make_pair(t.id, std::make_shared<MemoryBlock>(t.desc.bytes(), t.id)));
    }
    std::unordered_set<int> hasVisitedOpIds;
    std::queue<CoarseNode *> postCoarseNodes;
    postCoarseNodes.push(coarseNodeTree.get());
    while (!postCoarseNodes.empty()) {
        auto curCoarseNode = postCoarseNodes.front();
        postCoarseNodes.pop();
        if (hasVisitedOpIds.count(curCoarseNode->opId)) {
            continue;
        }
        hasVisitedOpIds.insert(curCoarseNode->opId);
        for (auto postCoarseNode : curCoarseNode->posts) {
            postCoarseNodes.push(postCoarseNode);
        }
        if (curCoarseNode->coarseNodeType != CoarseNodeType::Consumer) {
            continue;
        }
        auto preProducerCoarseNodes = getPreProducerCoarseNodes(curCoarseNode, true);
        greedyMatch(curCoarseNode, preProducerCoarseNodes, &tensorMemoryInfos);
    }
    return tensorMemoryInfos;
}

static std::vector<std::pair<int, int>> filterCoarseBind(const std::vector<std::pair<int, int>> &coarseBinding) {
    std::unordered_set<int> preOpIds;
    std::vector<std::pair<int, int>> staggerCoarseBinding;
    for (const auto &item : coarseBinding) {
        if (preOpIds.count(item.first) || preOpIds.count(item.second)) {
            continue;
        }
        staggerCoarseBinding.emplace_back(item);
        preOpIds.insert(item.first);
        preOpIds.insert(item.second);
    }
    return staggerCoarseBinding;
}

// todo:
//  1. Support for overlapping dependencies.
//  2. Coarse cross-op matches may exist, based on searching the common parent node of tiles.
MemoryPlan planMemory(const OpGraph &g, const std::vector<std::pair<int, int>> &coarseBinding) {
    MemoryPlan plan;
    auto staggerCoarseBinding = filterCoarseBind(coarseBinding);
    std::vector<CoarseNodePtr> storeCoarseNodes;
    auto coarseNodeTree = buildCoarseTree(g, staggerCoarseBinding, &storeCoarseNodes);
    recordCoarseNodes(g, coarseNodeTree);
    auto tensorMemoryInfos = walkCoarseNodes(g, coarseNodeTree);
    plan.addrByTensor.resize(g.tensors.size());
    size_t curPersistent = 0;
    size_t curRecyclable = 0;
    size_t curShmemRecyclable = 0;
    size_t curShmemPersistent = 0;
#if MEMORY_REUSE_ENABLE == 0
    tensorMemoryInfos.clear();
#else
    // Diagnostic isolation without enabling Dump's output-binding/sync behavior.
    const char *disableReuse = std::getenv("MK_DISABLE_MEMORY_REUSE");
    if (disableReuse != nullptr && std::string_view(disableReuse) == "1") {
        tensorMemoryInfos.clear();
    }
#endif
    for (const auto &t : g.tensors) {
#if TENSOR_SHAPE_PRINT_ENABLE
        std::string tensorName = t.name;
        TensorDesc tensorDesc = t.desc;
        Shape tensorShape = tensorDesc.shape;
        printf("tensor:%s shape:", tensorName.c_str());
        for (auto &shapeI:tensorShape) {
            printf("%d ", shapeI);
        }
        printf("\n");
#endif
        TensorAddr addr;
        addr.bytes = t.desc.bytes();
        if (t.desc.poolHint == MemoryPool::External) {
            addr.pool = MemoryPool::External;
            plan.addrByTensor[static_cast<size_t>(t.id)] = addr;
            continue;
        }

        addr.pool = t.desc.poolHint;

        if (addr.pool == MemoryPool::Recyclable) {
            if (tensorMemoryInfos.count(t.id)) {
                if (tensorMemoryInfos[t.id]->hasOffset) {
                    addr.offset = tensorMemoryInfos[t.id]->offset;
                } else {
                    addr.offset = curRecyclable;
                    tensorMemoryInfos[t.id]->offset = curRecyclable;
                    tensorMemoryInfos[t.id]->hasOffset = true;
                    auto bytes = alignUp(tensorMemoryInfos[t.id]->size, defaultMemAlign);
                    curRecyclable += bytes;
                }
            } else {
                addr.offset = curRecyclable;
                auto bytes = alignUp(addr.bytes, defaultMemAlign);
                curRecyclable += bytes;
            }
        } else if (addr.pool == MemoryPool::ShmemRecyclable) {
            // All stages alias to one slot sized to the largest demand.
            // Absolute address = shmemBase + kShmemPersistentReserve + 0.
            addr.offset = 0;
            curShmemRecyclable = std::max(curShmemRecyclable, alignUp(addr.bytes, defaultMemAlign));
        } else if (addr.pool == MemoryPool::ShmemPersistent) {
            // sync/flag tensors must not alias: each layer keeps its own
            // generation counters and ready flags, packed into the fixed prefix.
            addr.offset = curShmemPersistent;
            auto bytes = alignUp(addr.bytes, defaultMemAlign);
            curShmemPersistent += bytes;
        } else {
            addr.offset = curPersistent;
            auto bytes = alignUp(addr.bytes, defaultMemAlign);
            curPersistent += bytes;
        }
        plan.addrByTensor[static_cast<size_t>(t.id)] = addr;
    }

    if (curShmemPersistent > kShmemPersistentReserve) {
        throw std::runtime_error(
            "ShmemPersistent sync demand exceeds kShmemPersistentReserve; "
            "increase the reserve or reduce allreduce count");
    }

    plan.poolBytesPersistent = curPersistent;
    plan.poolBytesRecyclable = curRecyclable;
    // Always report the full fixed prefix so BufferManager places the stage
    // region at a stable absolute offset across cached sessions.
    plan.poolBytesShmemPersistent =
        (curShmemPersistent > 0 || curShmemRecyclable > 0) ? kShmemPersistentReserve : 0;
    plan.poolBytesShmemRecyclable = curShmemRecyclable;
    return plan;
}
} // namespace mk
