#include "fusion/static_fusion_cache.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>

#include "../registry/op_registry_private.h"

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

namespace mk {

namespace {

uint64_t stableHash64(const std::string &text)
{
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : text) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string hexHash(const std::string &text)
{
    std::ostringstream oss;
    oss << std::hex << stableHash64(text);
    return oss.str();
}

bool fileExists(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    return static_cast<bool>(in);
}

std::string readTextFile(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void writeTextFile(const std::string &path, const std::string &text)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to write file: " + path);
    }
    out << text;
}

void replaceAll(std::string &text, const std::string &from, const std::string &to)
{
    if (from.empty() || from == to) {
        return;
    }
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string encodeAttrValue(const AttrValue &value)
{
    return std::visit([](const auto &v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, int64_t>) {
            return "i:" + std::to_string(v);
        } else if constexpr (std::is_same_v<T, double>) {
            std::ostringstream oss;
            oss << "d:" << v;
            return oss.str();
        } else if constexpr (std::is_same_v<T, std::string>) {
            return "s:" + v;
        } else {
            std::ostringstream oss;
            oss << "v:";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i != 0) {
                    oss << ",";
                }
                oss << v[i];
            }
            return oss.str();
        }
    }, value);
}

void appendAttrsSignature(std::ostringstream &oss, const OpAttributes &attrs)
{
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(attrs.items.size());
    for (const auto &[key, value] : attrs.items) {
        entries.emplace_back(key, encodeAttrValue(value));
    }
    std::sort(entries.begin(), entries.end());
    for (const auto &[key, value] : entries) {
        oss << "|attr:" << key << "=" << value;
    }
}

void appendTensorDescSignature(std::ostringstream &oss, const TensorDesc &desc)
{
    oss << "|shape:";
    for (int64_t d : desc.shape) {
        oss << d << ",";
    }
    oss << "|stride:";
    for (int64_t s : desc.stride) {
        oss << s << ",";
    }
    oss << "|dtype:" << static_cast<int>(desc.dtype)
        << "|layout:" << static_cast<int>(desc.layout)
        << "|pool:" << static_cast<int>(desc.poolHint);
}

std::string buildFusionSignature(
    const OpGraph &g,
    const std::vector<int> &opIds,
    const std::vector<int> &externalOutputs,
    const std::vector<size_t> &tilingDataSizes,
    uint32_t numCores,
    uint32_t fusedTileCount,
    const KernelFusionResult &fusionResult)
{
    std::ostringstream oss;
    oss << "base=" << buildBaseFusedType(g, opIds)
        << "|numCores=" << numCores
        << "|fusedTileCount=" << fusedTileCount
        << "|externalOutputCount=" << externalOutputs.size();
    oss << "|tilingDataSizes:";
    for (size_t size : tilingDataSizes) {
        oss << size << ",";
    }
    for (int opId : opIds) {
        const auto &op = g.ops.at(static_cast<size_t>(opId));
        oss << "|op:" << op.type;
        if (const auto *entry = globalOpRegistry().find(op.type)) {
            oss << "|kernel:" << entry->tileOpFunction
                << "|object:" << entry->tileOpObjectName
                << "|source:" << entry->tileOpSourcePath
                << "|tileOpType:" << entry->tileOpType;
        }
        appendAttrsSignature(oss, op.attrs);
        oss << "|inputs:";
        for (const auto &desc : resolveOpInputDescs(g, op)) {
            appendTensorDescSignature(oss, desc);
        }
        oss << "|outputs:";
        for (int tid : op.outputs) {
            appendTensorDescSignature(oss, g.tensor(tid).desc);
        }
        oss << "|workspaces:";
        for (int tid : op.workspaces) {
            appendTensorDescSignature(oss, g.tensor(tid).desc);
        }
    }
    oss << "|externalOutputs:";
    for (int tid : externalOutputs) {
        appendTensorDescSignature(oss, g.tensor(tid).desc);
    }
    const auto &layout = fusionResult.ioLayout;
    oss << "|fusedOpType=" << layout.fusedOpType
        << "|innerTotalTiles=" << layout.innerTotalTiles
        << "|workerTileCount=" << layout.workerTileCount
        << "|scoreboardSlot=" << layout.scoreboardSlot
        << "|scoreboardTargetSlot=" << layout.scoreboardTargetSlot
        << "|rowPtrSlot=" << layout.rowPtrSlot
        << "|colIdxSlot=" << layout.colIdxSlot
        << "|totalSlots=" << layout.totalSlots;
    oss << "|scoreboard:";
    for (int32_t v : layout.scoreboardInit) {
        oss << v << ",";
    }
    oss << "|scoreboardTarget:";
    for (int32_t v: layout.scoreboardTargetData) {
        oss << v << ",";
    }
    oss << "|rowPtr:";
    for (uint32_t v : layout.rowPtrData) {
        oss << v << ",";
    }
    oss << "|colIdx:";
    for (uint32_t v : layout.colIdxData) {
        oss << v << ",";
    }
    oss << "|sourcePaths:";
    for (const auto &path : fusionResult.sourcePaths) {
        std::string sourcePath = path;
        if (!sourcePath.empty() && sourcePath.front() != '/') {
            sourcePath = std::string(MK_PROJECT_SOURCE_DIR) + "/" + sourcePath;
        }
        // The generated translation unit includes operator sources by path.
        // Hash their contents as well, otherwise changing an implementation
        // can incorrectly reuse a stale fused object whose generated wrapper
        // text is unchanged.
        oss << path << "@" << hexHash(readTextFile(sourcePath)) << ";";
    }
    oss << "|objectPaths:";
    for (const auto &path : fusionResult.objectPaths) {
        oss << path << "@" << hexHash(readTextFile(path)) << ";";
    }
    oss << "|source:" << fusionResult.source;
    return oss.str();
}

StaticFusionArtifact compileOrLoadFusedKernel(
    KernelFusionResult fusionResult,
    const std::string &baseFusedType,
    const std::string &signatureHash)
{
    const std::string fusedType = baseFusedType + "_" + signatureHash;
    replaceAll(fusionResult.source, baseFusedType, fusedType);

    const std::string fusionDir = std::string(MK_BUILD_DIR) + "/fusion";
    { int _r = std::system(("mkdir -p " + fusionDir).c_str()); (void)_r; }

    const std::string srcFile = fusionDir + "/" + fusedType + ".cpp";
    const std::string tmpOFile = fusionDir + "/" + fusedType + ".tmp.o";
    const std::string oFile = fusionDir + "/" + fusedType + ".o";
    const std::string metaFile = fusionDir + "/" + fusedType + ".meta";

    const std::string projectDir = MK_PROJECT_SOURCE_DIR;
    const std::string toolkits = ASCEND_TOOLKIT_HOME;
    std::string includes = "-I" + projectDir + " "
        "-I" + toolkits + "/compiler/tikcpp/tikcfw "
        "-I" + toolkits + "/acllib/include "
        "-I" + toolkits + " "
        "-I" + toolkits + "/include "
        "-I" + toolkits + "/compiler/tikcpp/tikcfw/impl "
        "-I" + toolkits + "/compiler/tikcpp/tikcfw/interface "
        "-I" + toolkits + "/aarch64-linux/pkg_inc/runtime/runtime "
        "-I" + toolkits + "/aarch64-linux/include "
        "-I" + toolkits + "/aarch64-linux/tikcpp/tikcfw "
        "-I " + projectDir + "/blade/runtime/include "
        "-I" + std::string(TRDPARTY_SRC_DIR) + "/catlass/include";
#ifdef ENABLE_PLATFORM_A5
    includes += " -I" + std::string(TRDPARTY_SRC_DIR) + "/catlass_a5/include"
        " -I" + toolkits +
        "/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include";
#endif
    if (const char *shmemHome = std::getenv("SHMEM_HOME_PATH")) {
        const std::string shmem(shmemHome);
        includes += " -I" + shmem + "/shmem/include"
            " -I" + shmem + "/memfabric_hybrid/include/smem/device"
            " -I" + shmem + "/shmem/src/device";
    }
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
#ifdef ENABLE_PLATFORM_A5
        "-DENABLE_PLATFORM_A5 -DCATLASS_ARCH=3510 ";
#else
        "-DCATLASS_ARCH=2201 ";
#endif
        // "-D__ENABLE_ASCENDC_PRINTF__ "
        // "-DASCENDC_DUMP";
    std::string arch;
    switch (fusionResult.ioLayout.fusedOpType) {
        case MK_KernelType::CUBE:
#ifdef ENABLE_PLATFORM_A5
            arch = "dav-c310-cube";
#else
            arch = "dav-c220-cube";
#endif
            break;
        case MK_KernelType::VEC:
#ifdef ENABLE_PLATFORM_A5
            arch = "dav-c310-vec";
#else
            arch = "dav-c220-vec";
#endif
            break;
        default:
#ifdef ENABLE_PLATFORM_A5
            arch = "dav-c310";
#else
            arch = "dav-c220";
#endif
            break;
    }
    const std::string cmd1 =
        "ccec " + flags + " " + includes + " " +
        "--cce-aicore-arch=" + arch + " " +
        "-o " + tmpOFile + " " + srcFile + " 2>&1";
    std::string linkedObjects;
    for (const auto &objectPath : fusionResult.objectPaths) {
        if (!fileExists(objectPath)) {
            throw std::runtime_error(
                "missing relocatable operator object for static fusion: " + objectPath);
        }
        linkedObjects += " " + objectPath;
    }
    const std::string cmd2 =
        "ld.lld --allow-multiple-definition -m aicorelinux -Ttext=0 -static "
        "-o " + oFile + " " + tmpOFile + linkedObjects + " 2>&1";

    const std::string compileKey = hexHash(
        std::string("static-fusion-v2-extern-objects\n") +
        fusionResult.source + "\n" + flags + "\n" + includes + "\n" +
        arch + "\n" + cmd1 + "\n" + cmd2);

    if (fileExists(oFile) && readTextFile(metaFile) == compileKey) {
        if (!fileExists(srcFile) || readTextFile(srcFile) != fusionResult.source) {
            writeTextFile(srcFile, fusionResult.source);
        }
        std::clog << "[mk][fusion] cache hit " << fusedType
                  << " → " << oFile << "\n";
        return StaticFusionArtifact{fusedType, oFile, std::move(fusionResult)};
    }

    writeTextFile(srcFile, fusionResult.source);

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

    writeTextFile(metaFile, compileKey);
    std::clog << "[mk][fusion] compiled " << fusedType
              << " → " << oFile << "\n";
    return StaticFusionArtifact{fusedType, oFile, std::move(fusionResult)};
}

} // namespace

std::string buildBaseFusedType(const OpGraph &g, const std::vector<int> &opIds)
{
    std::string fusedType = "fused";
    for (int opId : opIds) {
        fusedType += "_" + g.ops.at(static_cast<size_t>(opId)).type;
    }
    return fusedType;
}

StaticFusionArtifact StaticFusionKernelCache::getOrCompile(
    const OpGraph &g,
    const std::vector<int> &opIds,
    const std::vector<int> &externalOutputs,
    const std::vector<size_t> &tilingDataSizes,
    uint32_t numCores,
    uint32_t fusedTileCount,
    KernelFusionResult fusionResult)
{
    const std::string signature = buildFusionSignature(
        g, opIds, externalOutputs, tilingDataSizes, numCores,
        fusedTileCount, fusionResult);

    auto cached = cache_.find(signature);
    if (cached != cache_.end()) {
        return cached->second;
    }

    const std::string signatureHash = hexHash(signature);
    auto artifact = compileOrLoadFusedKernel(
        std::move(fusionResult), buildBaseFusedType(g, opIds), signatureHash);
    cache_.emplace(signature, artifact);
    return artifact;
}

} // namespace mk
