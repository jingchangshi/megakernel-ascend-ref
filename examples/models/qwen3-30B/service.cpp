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

mk::GraphCache g_planCache(256);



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
#ifdef DEBUG_ENABLE
    std::cout<<"[megaForward]kvSeqLen:"<<extAddrs.kvSeqLen<<std::endl;
#endif
    extAddrs.mask = mask;
    extAddrs.kCache = kCache;
    extAddrs.vCache = vCache;

    // ── Tiling cache: decide whether to rebuild or reuse ──
    bool needFullBuild = false;
    if (!g_model) {
        // First call ever — must build
        needFullBuild = true;
#ifdef DEBUG_ENABLE
        std::cout << "[megaForward] No existing model, performing full build" << std::endl;
#endif
    } else {
        // Model exists — check if the tiling config has changed
        TilingCacheKey newKey;
        // Construct the new key from current parameters.
        // We need a temporary model args to compute the key, but the key only
        // depends on the static config that was set at construction time.
        // The key is computed from the *existing* model's config (which may
        // differ from the original if numBlocks/maskType/qSeqLens changed).
        // So we compute the new key from the model's current opsArgs_ and
        // the new runtime parameters (numBlocks, maskType, qSeqLens).
        //
        // For simplicity and correctness, we create a lightweight check:
        // if numBlocks, maskType, or qSeqLens changed, rebuild is needed.
        newKey = g_model->computeTilingCacheKey();
        // Update the runtime-varying fields:
        newKey.numBlocks = numBlocks;
        newKey.maskType = maskType;
        newKey.seqLen = qSeqLens;
        newKey.numTokens = newKey.batchSize * qSeqLens;

        if (g_model->needsRebuild(newKey)) {
            needFullBuild = true;
#ifdef DEBUG_ENABLE
            std::cout << "[megaForward] Tiling cache key mismatch, performing full rebuild" << std::endl;
            std::cout << "  old key hash=" << g_model->computeTilingCacheKey().hash()
                      << " new key hash=" << newKey.hash() << std::endl;
#endif
        } else {
#ifdef DEBUG_ENABLE
            std::cout << "[megaForward] Tiling cache HIT, reusing built model (key hash="
                      << newKey.hash() << ")" << std::endl;
#endif
        }
    }

    if (needFullBuild) {
        // Full build: create model, build graph, compile plan, allocate buffers
        g_model = std::make_unique<Qwen3Model>(modelArgs, aicpuDim, qSeqLens, deviceId_, stm_, libcbPath_, megaHome_,
                                               tpSize, rankId, numBlocks, maskType, &g_planCache);
        mk::MErrorCode buildErr = g_model->build(weights, extAddrs);
        if (buildErr != mk::MErrorCode::SUCCESS) {
            std::cerr << "Qwen3Model::build() failed with error: " << static_cast<int32_t>(buildErr) << std::endl;
            g_model.reset();
            return result;
        }
        g_model->DumpOpHandles(rankId);
    } else {
        // Reuse: only update the per-decode-step external tensor addresses
        mk::MErrorCode updateErr = g_model->updateExternalAddrs(extAddrs);
        if (updateErr != mk::MErrorCode::SUCCESS) {
            std::cerr << "Qwen3Model::updateExternalAddrs() failed with error: " << static_cast<int32_t>(updateErr) << std::endl;
            // Fall back to full rebuild
            g_model.reset();
            return result;
        }
    }

    Qwen3Model::ForwardArgs args;
    args.hiddenStatesPtr = hiddenStatesPtr;
    args.checkAccuracy = checkAccuracy;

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
        std::cerr << "Qwen3Model::forward() failed with error: " << static_cast<int32_t>(fwdErr) << std::endl;
    }
#ifdef DEBUG_ENABLE
    // Dump tensors to files if dumpDir is provided
    std::cout<<"checkAccuracy:"<<checkAccuracy<<std::endl;
#endif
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
    std::cerr << "megaForward EXCEPTION: " << e.what() << std::endl;
    g_model.reset();
    return {};
}

void megaFinalize()
{
    std::cout << "MK Finalize" << std::endl;
    g_model.reset();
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
        std::cout << "Failed to write file " << filePath << std::endl;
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
        std::cerr << "megaD2H: aclrtMemcpy D2H failed, ret=" << ret << std::endl;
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

    m.def("dumpTensorPath", &megaDumpTensorPath, "dump tensor path set for megakernel or sglang", py::arg("is_mk"),
          py::arg("layer_id"), py::arg("tp_size"), py::arg("rank_id"));

    m.def("writeTensor", &megaWriteTensor, "dump tensor for megakernel or sglang", py::arg("filePath"),
          py::arg("opName"), py::arg("binName"), py::arg("data_ptr"), py::arg("size"));

    m.def("d2h", &megaD2H, "D2H copy from device pointer, returns bytes", py::arg("dev_ptr"), py::arg("size_bytes"));
}
