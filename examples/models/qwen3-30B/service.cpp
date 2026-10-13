#include <cstdlib>
#include <stdexcept>
#include <sys/socket.h>
#include <netdb.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <semaphore.h>

#include <cstdint>
#include <vector>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>

#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "helper_funcs.hpp"
#include "logger.h"
#include "common.h"
#include "communication.h"
#include "qwen3_model.h"

using namespace Mega;
namespace py = pybind11;
using fp16_t = op::fp16_t;
using namespace std;

int32_t deviceId_ = 0;
aclrtStream stm_ = nullptr;
std::string libcbPath_;
std::string megaHome_;  // output directory for operator .o files

static std::unique_ptr<Qwen3Model> g_model;
static bool g_staticScheduling = false;

mk::GraphCache g_planCache(64);

// ── Model-level cache ──
// Caches fully-built Qwen3Model instances keyed by TilingCacheKey::hash().
// Only consulted when needFullBuild==true (i.e. batch size / config changed).
// On a cache hit the cached model is restored (skipping buildGraph + compilePlan
// + allocateBuffers); on a miss the freshly built model is stashed for future
// reuse. The active model (g_model) is never held in the cache simultaneously —
// it is swapped in/out on each switch, so eviction never touches the live model.
static std::unordered_map<size_t, std::unique_ptr<Qwen3Model>> g_modelCache;
static constexpr size_t MODEL_CACHE_CAPACITY = 16;



int GetAvailablePort(const char* ip)
{
    struct addrinfo hints{}, *res;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(ip, "0", &hints, &res) != 0) { // "0" 让系统分配端口
        throw std::runtime_error("getaddrinfo failed");
    }
    
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd == -1) {
        throw std::runtime_error("socket creation failed");
    }
    if (bind(fd, res->ai_addr, res->ai_addrlen) != 0) {
        throw std::runtime_error("bind failed");
    }
    
    sockaddr_storage addr;
    socklen_t len = sizeof(addr);
    getsockname(fd, (sockaddr*)&addr, &len);
    
    uint16_t port = ntohs(((sockaddr_in*)&addr)->sin_port);
    
    freeaddrinfo(res);
    close(fd);
    return port;
}

std::string GetAvailableIPPort(int rankId, int tpSize)
{
    std::string ip = "127.0.0.1";
    std::string ipPort = "tcp://" + ip + ":";
    uint32_t port;
    if (rankId == 0) {
        port = GetAvailablePort(ip.c_str());
        // rank0: 创建共享内存和semaphore，写入port后通知其他rank
        int shm_fd = shm_open("/mega_shmem_port", O_CREAT | O_RDWR, 0666);
        if (ftruncate(shm_fd, sizeof(uint32_t)) != 0) {
            throw std::runtime_error("ftruncate failed");
        }
        void* addr = mmap(NULL, sizeof(uint32_t), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error("mmap failed");
        }
        memcpy(addr, &port, sizeof(port));
        munmap(addr, sizeof(uint32_t));
        close(shm_fd);

        sem_t* sem = sem_open("/mega_shmem_sem", O_CREAT, 0666, 0);
        // 通知所有非rank0进程：需要post (tpSize-1) 次，因为每个非rank0进程都会wait一次
        for (int i = 0; i < tpSize - 1; i++) {
            sem_post(sem);
        }
        sem_close(sem);
    } else {
        // 非rank0: 等待semaphore，然后从共享内存读取port
        sem_t* sem = sem_open("/mega_shmem_sem", O_CREAT, 0666, 0);
        sem_wait(sem);
        sem_close(sem);

        int shm_fd = shm_open("/mega_shmem_port", O_RDWR, 0666);
        void* addr = mmap(NULL, sizeof(uint32_t), PROT_READ, MAP_SHARED, shm_fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error("mmap failed");
        }
        memcpy(&port, addr, sizeof(uint32_t));
        munmap(addr, sizeof(uint32_t));
        close(shm_fd);
    }
    ipPort = ipPort + std::to_string(port);
    return ipPort;
}

void megaInit(std::string libCbPath, std::string megaKernelDir,
              int32_t deviceID, int32_t tpSize, int32_t rankId)
{
    // Capture the only scheduling setting at initialization. Cache lookup and
    // model construction consume this value, never the process environment.
    const char *configured = std::getenv("SCHEDULING_MODE");
    const std::string mode = configured ? configured : "dynamic";
    if (mode != "dynamic" && mode != "static")
        throw std::invalid_argument("SCHEDULING_MODE must be dynamic or static");
    g_staticScheduling = mode == "static";
    deviceId_ = deviceID;

    // Validate callback library exists
    if (libCbPath.empty()) {
        throw std::runtime_error("libCbPath is empty.");
    }
    FILE *fp = fopen(libCbPath.c_str(), "r");
    if (!fp) {
        throw std::runtime_error("Callback library not found: " + libCbPath);
    }
    fclose(fp);
    libcbPath_ = libCbPath;

    // MEGA_KERNEL_HOME is the output directory (passed from Python).
    if (megaKernelDir.empty()) {
        throw std::runtime_error("megaKernelDir is empty. Please set MEGA_KERNEL_HOME on the Python side.");
    }
    megaHome_ = megaKernelDir;

    if (tpSize > 1) {
        uint64_t localMemSize = 1024UL * 1024UL * 1024UL;
        std::cout << "ShmemInit rankId " << rankId << " tpSize " << tpSize << std::endl;
        std::string ipPort = GetAvailableIPPort(rankId, tpSize);
        Mega::Result bgErr = ShmemInit(rankId, tpSize, localMemSize, ipPort.c_str()); // 使用动态ipport防止port冲突导致初始化失败
        MK_ERR_ASSERT(bgErr == MEGA_OK, "ShmemInit error");
        std::cout << "ShmemInit completed" << std::endl;
    } else {
        std::cout << "ShmemInit SKIPPED (single card)" << std::endl;
    }
}

std::map<std::string, uint64_t> megaForward(uint64_t streamAddress, const std::map<std::string, int>& modelArgs, int32_t aicpuDim, int32_t qSeqLens,
                  std::vector<uint64_t> layersToCapture, std::vector<uint64_t> auxHiddenStates, uint64_t hiddenStatesPtr,
                  uint64_t inputIdsPtr, uint64_t positionPtr, uint64_t sinCosPtr, std::map<std::string, int64_t> weights,
                  std::vector<uint64_t> kCache, std::vector<uint64_t> vCache, uint64_t blockTables, uint64_t slotMapping,
                  uint64_t kvSeqLen, uint64_t qSeqLen, uint64_t mask,
                  //   uint64_t faiOutput, uint64_t gateOutputPtr, uint64_t topkOutputPtr, uint64_t sortedScalesPtr,
                  //   uint64_t expandedXPtr, uint64_t expandedExpertIdxPtr, uint64_t expandedRowIdxPtr,
                  //   uint64_t groupListPtr,
                  // std::vector<int32_t> groupListHostData,
                  int32_t numBlocks, int32_t maskType, int32_t tpSize, int rankId, bool checkAccuracy, std::map<std::string, int64_t> dumpOutput)
try {
    stm_ = (aclrtStream)streamAddress;
    std::map<std::string, uint64_t> result;

    // ── Build ExternalAddrs from the per-decode-step parameters ──
    Qwen3Model::ExternalAddrs extAddrs;
    extAddrs.inputIdsPtr = inputIdsPtr;
    extAddrs.positionPtr = positionPtr;
    extAddrs.sinCosPtr = sinCosPtr;
    extAddrs.slotMapping = slotMapping;
    extAddrs.blockTables = blockTables;
    extAddrs.qSeqLen = qSeqLen;
    extAddrs.kvSeqLen = kvSeqLen;
    mk_debug("[megaForward] kvSeqLen=%p", (void*)(uintptr_t)extAddrs.kvSeqLen);
    extAddrs.mask = mask;
    extAddrs.kCache = kCache;
    extAddrs.vCache = vCache;
    extAddrs.auxHiddenStates = auxHiddenStates;
    extAddrs.debugFai = dumpOutput["faiOutput"];
    extAddrs.debugGate = dumpOutput["gateOutputPtr"];
    extAddrs.debugTopk = dumpOutput["topkOutputPtr"];
    extAddrs.debugTopkIndices = dumpOutput["lastTopkIndicesPtr"];

    // ── Tiling cache: decide whether to rebuild or reuse ──
    // newKey is hoisted out so it is usable as the model-cache lookup key in the
    // needFullBuild branch below. haveNewKey is false on the very first call
    // (no existing model to compute the key from), in which case we always build
    // and skip the cache lookup.
    bool needFullBuild = false;
    TilingCacheKey newKey;
    bool haveNewKey = false;
    if (!g_model) {
        // First call ever — must build
        needFullBuild = true;
        mk_debug("[megaForward] No existing model, performing full build");
    } else {
        // Model exists — check if the tiling config has changed
        newKey = g_model->computeTilingCacheKey();
        // Use the batch_size from user-provided modelArgs to update newKey,
        // so that if the user passes a different batch_size (e.g., bs=4 vs previous bs=1),
        // the needsRebuild check will correctly detect the change and trigger a full rebuild.
        if (modelArgs.count("batch_size") > 0) {
            newKey.batchSize = modelArgs.at("batch_size");
        }
        // Update the runtime-varying fields:
        newKey.numBlocks = numBlocks;
        newKey.maskType = maskType;
        newKey.seqLen = qSeqLens;
        newKey.numTokens = newKey.batchSize * qSeqLens;
        newKey.staticScheduling = g_staticScheduling;
        newKey.debugOutputMask = (extAddrs.debugFai ? 1 : 0) | (extAddrs.debugGate ? 2 : 0) |
                                 (extAddrs.debugTopk ? 4 : 0) | (extAddrs.debugTopkIndices ? 8 : 0);
        haveNewKey = true;

        if (g_model->needsRebuild(newKey)) {
            needFullBuild = true;
            mk_debug("[megaForward] Tiling cache key mismatch, performing full rebuild. Old key hash=%lu new key hash=%lu",
                     g_model->computeTilingCacheKey().hash(), newKey.hash());
        } else {
            mk_debug("[megaForward] Tiling cache HIT, reusing built model (key hash=%lu)", newKey.hash());
        }
    }

    if (needFullBuild) {
        // ── Model-level cache lookup (only when config changed) ──
        // Keyed by newKey.hash() — the same hash computed above for the
        // rebuild decision. On a hit we restore a previously-built model
        // (skipping buildGraph + compilePlan + allocateBuffers entirely);
        // on a miss we build fresh and stash the outgoing model for reuse.
        bool cacheHit = false;
        if (haveNewKey) {
            const size_t newKeyHash = newKey.hash();
            auto it = g_modelCache.find(newKeyHash);
            if (it != g_modelCache.end()) {
                // Cache HIT: swap the outgoing model into the cache and
                // retrieve the cached model as the new active model.
                const size_t curKeyHash = g_model->computeTilingCacheKey().hash();
                g_modelCache[curKeyHash] = std::move(g_model);
                g_model = std::move(it->second);
                g_modelCache.erase(it);
                mk_debug("[megaForward] Model cache HIT (key hash=%lu), restored cached model", newKeyHash);
                // The restored model's device buffers are still valid; only the
                // per-decode-step external tensor addresses need refreshing.
                mk::MErrorCode updateErr = g_model->updateExternalAddrs(extAddrs);
                if (updateErr != mk::MErrorCode::SUCCESS) {
                    mk_err("Qwen3Model::updateExternalAddrs() failed on model cache hit: %d",
                           static_cast<int32_t>(updateErr));
                    g_model.reset();
                    return result;
                }
                cacheHit = true;
            }
        }

        if (!cacheHit) {
            // Cache MISS: stash the outgoing model (if any) into the cache,
            // then build a brand-new model for the new config.
            if (g_model) {
                // Evict before stashing so we never discard the entry we are
                // about to insert (unordered_map::begin is arbitrary, but the
                // active model is not in the cache so eviction is always safe).
                while (g_modelCache.size() >= MODEL_CACHE_CAPACITY) {
                    const size_t evicted = g_modelCache.begin()->first;
                    g_modelCache.erase(g_modelCache.begin());
                    mk_debug("[megaForward] Model cache full, evicted entry (key hash=%lu)", evicted);
                }
                const size_t curKeyHash = g_model->computeTilingCacheKey().hash();
                g_modelCache[curKeyHash] = std::move(g_model);
                mk_debug("[megaForward] Stashed outgoing model into cache (key hash=%lu), cache size=%zu",
                         curKeyHash, g_modelCache.size());
            }
            // Full build: create model, build graph, compile plan, allocate buffers
            g_model = std::make_unique<Qwen3Model>(modelArgs, aicpuDim, qSeqLens, deviceId_, stm_, libcbPath_, megaHome_,
                                                   tpSize, rankId, numBlocks, maskType, layersToCapture, &g_planCache, g_staticScheduling);
            mk::MErrorCode buildErr = g_model->build(weights, extAddrs);
            if (buildErr != mk::MErrorCode::SUCCESS) {
                mk_err("Qwen3Model::build() failed with error: %d", static_cast<int32_t>(buildErr));
                g_model.reset();
                return result;
            }
#ifdef DEBUG_ENABLE
            g_model->DumpOpHandles(rankId);
#endif
        }
    } else {
        // Reuse: only update the per-decode-step external tensor addresses
        mk::MErrorCode updateErr = g_model->updateExternalAddrs(extAddrs);
        if (updateErr != mk::MErrorCode::SUCCESS) {
            mk_err("Qwen3Model::updateExternalAddrs() failed with error: %d", static_cast<int32_t>(updateErr));
            // Fall back to full rebuild
            g_model.reset();
            return result;
        }
    }

    Qwen3Model::ForwardArgs args;
    args.hiddenStatesPtr = hiddenStatesPtr;
    args.checkAccuracy = checkAccuracy;
    args.refreshCtx = needFullBuild;

    GetCheckResultPath(args.dumpDir, true, tpSize, rankId, 0);

    auto &dumpInfo = args.dumpInfo;
    dumpInfo.faiOutput = static_cast<uint64_t>(dumpOutput["faiOutput"]);
    dumpInfo.gateOutputPtr = static_cast<uint64_t>(dumpOutput["gateOutputPtr"]);
    dumpInfo.topkOutputPtr = static_cast<uint64_t>(dumpOutput["topkOutputPtr"]);
    dumpInfo.sortedScalesPtr = static_cast<uint64_t>(dumpOutput["sortedScalesPtr"]);
    dumpInfo.expandedXPtr = static_cast<uint64_t>(dumpOutput["expandedXPtr"]);
    dumpInfo.expandedExpertIdxPtr = static_cast<uint64_t>(dumpOutput["expandedExpertIdxPtr"]);
    dumpInfo.expandedRowIdxPtr = static_cast<uint64_t>(dumpOutput["expandedRowIdxPtr"]);
    dumpInfo.groupListPtr = static_cast<uint64_t>(dumpOutput["groupListPtr"]);

    // Per-layer tensor pointers (single int from Python, wrap in vector)
    if (dumpOutput.count("qkvOutputPtrs") > 0) {
        dumpInfo.qkvOutputPtrs = {static_cast<uint64_t>(dumpOutput["qkvOutputPtrs"])};
    }
    if (dumpOutput.count("oProjOutputPtrs") > 0) {
        dumpInfo.oProjOutputPtrs = {static_cast<uint64_t>(dumpOutput["oProjOutputPtrs"])};
    }
    if (dumpOutput.count("mlpInputPtrs") > 0) {
        dumpInfo.mlpInputPtrs = {static_cast<uint64_t>(dumpOutput["mlpInputPtrs"])};
    }
    if (dumpOutput.count("gmmUpGateOutputPtrs") > 0) {
        dumpInfo.gmmUpGateOutputPtrs = {static_cast<uint64_t>(dumpOutput["gmmUpGateOutputPtrs"])};
    }
    if (dumpOutput.count("swigluOutputPtrs") > 0) {
        dumpInfo.swigluOutputPtrs = {static_cast<uint64_t>(dumpOutput["swigluOutputPtrs"])};
    }
    if (dumpOutput.count("gmmDownOutputPtrs") > 0) {
        dumpInfo.gmmDownOutputPtrs = {static_cast<uint64_t>(dumpOutput["gmmDownOutputPtrs"])};
    }
    if (dumpOutput.count("initRoutingOutputPtrs") > 0) {
        dumpInfo.initRoutingOutputPtrs = {static_cast<uint64_t>(dumpOutput["initRoutingOutputPtrs"])};
    }
    if (dumpOutput.count("initRoutingRowIdxPtrs") > 0) {
        dumpInfo.initRoutingRowIdxPtrs = {static_cast<uint64_t>(dumpOutput["initRoutingRowIdxPtrs"])};
    }
    if (dumpOutput.count("initRoutingExpertIdxPtrs") > 0) {
        dumpInfo.initRoutingExpertIdxPtrs = {static_cast<uint64_t>(dumpOutput["initRoutingExpertIdxPtrs"])};
    }
    if (dumpOutput.count("topkIndicesPtrs") > 0) {
        dumpInfo.topkIndicesPtrs = {static_cast<uint64_t>(dumpOutput["topkIndicesPtrs"])};
    }
    if (dumpOutput.count("computeExpertTokensOutputPtrs") > 0) {
        dumpInfo.computeExpertTokensOutputPtrs = {static_cast<uint64_t>(dumpOutput["computeExpertTokensOutputPtrs"])};
    }
    // Model-level tensor pointers
    if (dumpOutput.count("finalNormOutputPtr") > 0) {
        dumpInfo.finalNormOutputPtr = static_cast<uint64_t>(dumpOutput["finalNormOutputPtr"]);
    }
    if (dumpOutput.count("lmHeadOutputPtr") > 0) {
        dumpInfo.lmHeadOutputPtr = static_cast<uint64_t>(dumpOutput["lmHeadOutputPtr"]);
    }
    // --- Newly added dump output mappings for missing operators ---
    // Model-level single instance
    if (dumpOutput.count("embedOutputPtr") > 0) {
        dumpInfo.embedOutputPtr = static_cast<uint64_t>(dumpOutput["embedOutputPtr"]);
    }
    if (dumpOutput.count("allGatherOutputPtr") > 0) {
        dumpInfo.allGatherOutputPtr = static_cast<uint64_t>(dumpOutput["allGatherOutputPtr"]);
    }
    if (dumpOutput.count("inputIdsPtr") > 0) {
        dumpInfo.inputIdsPtr = static_cast<uint64_t>(dumpOutput["inputIdsPtr"]);
    }
    // Per-layer tensor pointers (single int from Python, wrap in vector)
    if (dumpOutput.count("inputLayernormOutputPtrs") > 0) {
        dumpInfo.inputLayernormOutputPtrs = {static_cast<uint64_t>(dumpOutput["inputLayernormOutputPtrs"])};
    }
    if (dumpOutput.count("qNormOutputPtrs") > 0) {
        dumpInfo.qNormOutputPtrs = {static_cast<uint64_t>(dumpOutput["qNormOutputPtrs"])};
    }
    if (dumpOutput.count("kNormOutputPtrs") > 0) {
        dumpInfo.kNormOutputPtrs = {static_cast<uint64_t>(dumpOutput["kNormOutputPtrs"])};
    }
    if (dumpOutput.count("qRopeOutputPtrs") > 0) {
        dumpInfo.qRopeOutputPtrs = {static_cast<uint64_t>(dumpOutput["qRopeOutputPtrs"])};
    }
    if (dumpOutput.count("kRopeOutputPtrs") > 0) {
        dumpInfo.kRopeOutputPtrs = {static_cast<uint64_t>(dumpOutput["kRopeOutputPtrs"])};
    }
    if (dumpOutput.count("attnAllReduceOutputPtrs") > 0) {
        dumpInfo.attnAllReduceOutputPtrs = {static_cast<uint64_t>(dumpOutput["attnAllReduceOutputPtrs"])};
    }
    if (dumpOutput.count("postAttnAddRmsNormOutputPtrs") > 0) {
        dumpInfo.postAttnAddRmsNormOutputPtrs = {static_cast<uint64_t>(dumpOutput["postAttnAddRmsNormOutputPtrs"])};
    }
    if (dumpOutput.count("finalizeRoutingOutputPtrs") > 0) {
        dumpInfo.finalizeRoutingOutputPtrs = {static_cast<uint64_t>(dumpOutput["finalizeRoutingOutputPtrs"])};
    }
    if (dumpOutput.count("moeAllReduceOutputPtrs") > 0) {
        dumpInfo.moeAllReduceOutputPtrs = {static_cast<uint64_t>(dumpOutput["moeAllReduceOutputPtrs"])};
    }
    if (dumpOutput.count("kCacheOutPtrs") > 0) {
        dumpInfo.kCacheOutPtrs = {static_cast<uint64_t>(dumpOutput["kCacheOutPtrs"])};
    }
    if (dumpOutput.count("vCacheOutPtrs") > 0) {
        dumpInfo.vCacheOutPtrs = {static_cast<uint64_t>(dumpOutput["vCacheOutPtrs"])};
    }

    mk::MErrorCode fwdErr = g_model->forward(args);
    if (fwdErr != mk::MErrorCode::SUCCESS) {
        mk_err("Qwen3Model::forward() failed with error: %d", static_cast<int32_t>(fwdErr));
    }
    // Dump tensors to files if dumpDir is provided
    mk_info("checkAccuracy:%d", checkAccuracy);
    if (checkAccuracy) {
        g_model->dumpTensorsToFiles(args.dumpDir);
    }

    // Return output device pointers so Python can D2H from the correct buffers
    const auto& ptrs = g_model->getLastOutputPtrs();
    result["output_dev_ptr"] = ptrs.outputDevPtr;
    result["output_bytes"] = ptrs.outputBytes;
    result["fai_dev_ptr"] = ptrs.faiDevPtr;
    result["fai_bytes"] = ptrs.faiBytes;
    result["gate_dev_ptr"] = ptrs.gateDevPtr;
    result["gate_bytes"] = ptrs.gateBytes;
    result["topk_dev_ptr"] = ptrs.topkDevPtr;
    result["topk_bytes"] = ptrs.topkBytes;
    return result;
} catch (const std::exception& e) {
    mk_err("megaForward EXCEPTION: %s", e.what());
    g_model.reset();
    return {};
}

void megaFinalize()
{
    std::cout << "MK Finalize" << std::endl;
    g_model.reset();
    g_modelCache.clear();
    ShmemUninit();
}

std::string megaDumpTensorPath(bool isMk, int layerId, int tpSize, int rankId)
{
    std::string dataPath;
    GetCheckResultPath(dataPath, isMk, tpSize, rankId, layerId);
    return dataPath;
}

void megaWriteTensor(const std::string& filePath, std::string opName, std::string binName, uint64_t dataPtr,
                     size_t size)
{
    void* buffer;
    buffer = (void*)dataPtr;
    bool writeSuccess = WriteFile(filePath, opName, binName, buffer, size);
    if (!writeSuccess) {
        mk_err("Failed to write file %s", filePath.c_str());
    }
}

py::bytes megaD2H(uint64_t devPtr, size_t sizeBytes)
{
    // Copy data from device to host in C++ and return as Python bytes.
    // This is more reliable than Python-side acl.rt.memcpy which may have
    // pointer interpretation issues after 507018 errors.
    if (devPtr == 0 || sizeBytes == 0) {
        return py::bytes();
    }
    std::vector<char> hostBuf(sizeBytes, 0);
    aclError ret = aclrtMemcpy(hostBuf.data(), sizeBytes, (void*)devPtr, sizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        mk_err("megaD2H: aclrtMemcpy D2H failed, ret=%d", ret);
        return py::bytes();
    }
    return py::bytes(hostBuf.data(), sizeBytes);
}

PYBIND11_MODULE(mega_pybind, m)
{
    m.doc() = "Python binding for mega_mq functions";

    m.def("init", &megaInit, "init for megakernel mq", py::arg("lib_cb_path"),
          py::arg("mega_kernel_dir"), py::arg("deviceID"), py::arg("tp_size"), py::arg("rank_id"));

    m.def("forward", &megaForward, "forward for megakernel mq", py::arg("stream_address"), py::arg("modelArgs"), py::arg("aicpuDim"),
          py::arg("q_seq_lens"), py::arg("layers_to_capture"), py::arg("aux_hidden_states"),
          py::arg("hidden_states_ptr"), py::arg("input_ids_ptr"), py::arg("position_ptr"), py::arg("sin_cos_ptr"),
          py::arg("weights"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"), py::arg("slot_mapping"),
          py::arg("kv_seq_len"), py::arg("q_seq_len"), py::arg("mask"), //py::arg("fai_output"),
        //   py::arg("gate_output_ptr"), py::arg("topk_output_ptr"), py::arg("sorted_scales_ptr"),
        //   py::arg("expanded_x_ptr"), py::arg("expanded_expert_idx_ptr"), py::arg("expanded_row_idx_ptr"),
          //py::arg("group_list_ptr"), py::arg("group_list_host_data"),
          py::arg("num_blocks"), py::arg("mask_type"), py::arg("tp_size"), py::arg("rankId"),
          py::arg("check_accuracy"), py::arg("dumpOutput"));

    m.def("finalize", &megaFinalize, "finalize shmem");
    m.def("scheduling_mode", [] { return g_staticScheduling ? "static" : "dynamic"; });
    m.def("static_tuning_status", [] {
        py::dict status;
        if (!g_model)
            return status;
        const auto r = g_model->staticTuningResult();
        status["selected"] = r.selected;
        status["baseline_ms"] = r.baselineMs;
        status["candidate_ms"] = r.candidateMs;
        status["samples"] = r.samples;
        return status;
    });

    m.def("dumpTensorPath", &megaDumpTensorPath, "dump tensor path set for megakernel or sglang", py::arg("is_mk"),
          py::arg("layer_id"), py::arg("tp_size"), py::arg("rank_id"));

    m.def("writeTensor", &megaWriteTensor, "dump tensor for megakernel or sglang", py::arg("filePath"),
          py::arg("opName"), py::arg("binName"), py::arg("data_ptr"), py::arg("size"));

    m.def("d2h", &megaD2H, "D2H copy from device pointer, returns bytes", py::arg("dev_ptr"), py::arg("size_bytes"));
}
