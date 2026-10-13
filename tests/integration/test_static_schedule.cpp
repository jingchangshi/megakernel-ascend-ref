#include "bfloat16.h"
#include "blade.h"
#include "megakernel.h"
#include "detail/static_runtime.h"
#include "register_add_rms_norm.h"
#ifdef ENABLE_PLATFORM_A5
#include "register_matmulA5.h"
#else
#include "register_matmul.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using BF16 = op::bfloat16;
static void check(int result) {
    if (result)
        throw std::runtime_error("ACL/runtime error " + std::to_string(result));
}

static void run(bool cube, aclrtStream stream, uint32_t coreCount,
    bool versioned = false, bool weighted = false) {
    using namespace mk;
    const int64_t m = cube ? 128 : 1025, n = 6144, k = 256;
    GraphBuilder gb;
    auto a = gb.tensor("a", {m, cube ? k : n}, DType::BF16).pool(MemoryPool::Persistent);
    auto b = gb.tensor("b", {cube ? k : m, n}, DType::BF16).pool(MemoryPool::Persistent);
    auto gamma = gb.tensor("gamma", {n}, DType::BF16).pool(MemoryPool::Persistent);
#ifdef ENABLE_PLATFORM_A5
    GraphTensor intermediate = cube ? GraphTensor(ops::matmulA5(a, b))
#else
    GraphTensor intermediate = cube ? GraphTensor(ops::Matmul(a, b))
#endif
                                    : GraphTensor(ops::add_rms_norm(a, b, gamma).outputs[0]);
    auto residual = gb.tensor("residual", {m, n}, DType::BF16).pool(MemoryPool::Persistent);
    auto output = ops::add_rms_norm(intermediate, residual, gamma).outputs[0];
    if (!cube)
        output = ops::add_rms_norm(output, residual, gamma).outputs[0];
    const uint32_t blockDim = cube ? coreCount : 1;
    CompileOptions options;
    options.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME");
    options.staticScheduling = true;
    LaunchPlanner compiler;
    auto plan = compiler.buildLaunchPlan(gb.buildOpGraph(), options);
    BufferManager<> buffers(plan);
    buffers.allocate();
    buffers.bindOpHandles();
    std::vector<double> costs;
    if (weighted) {
        for (uint32_t i = 0; i < plan.ctx.totalTileCount; ++i)
            costs.push_back(plan.ctx.tiles[i].opId == UINT16_MAX ? 0 : 1 + i % 11);
    }
    auto schedule = buildStaticSchedule(plan.ctx, plan.opHandles, blockDim, 2, costs);
    unsigned virtualCount = 0;
    for (const auto &node : plan.tileGraph.nodes)
        virtualCount += node.opId == UINT16_MAX;
    std::cout << (weighted ? "weighted " : "round-robin ") << (cube ? "CUBE->VEC" : "VEC->VEC->VEC") << " nodes=" << plan.tileGraph.nodes.size()
              << " virtual=" << virtualCount << " queue_entries=" << schedule.tiles.size() << '\n';
    const uint64_t id = cube ? 0x53544102 : 0x53544101;
    std::vector<BF16> hostA(m * (cube ? k : n)), hostB((cube ? k : m) * n), hostGamma(n);
    std::vector<BF16> reference(m * n), actual(m * n), hostResidual(m * n);
    aclrtStream secondStream = nullptr;
    check(aclrtCreateStream(&secondStream));
    void *alternateOutput = nullptr;
    const size_t outputBytes = actual.size() * sizeof(BF16);
    check(aclrtMalloc(&alternateOutput, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    uint64_t revision = 1;
    auto launch = [&](aclrtStream target, bool refresh = false) {
        if (versioned) {
            mk::detail::StaticLaunchOptions options;
            options.revision = revision;
            return mk::detail::launchStatic(plan.opHandles.data(), plan.opHandles.size(), schedule,
                target, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), id, refresh, options);
        }
        return aclrtLaunchMegaStatic(plan.opHandles.data(), plan.opHandles.size(), schedule,
            target, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), id, refresh);
    };
    for (int replay = 0; replay < 20; ++replay) {
        for (size_t i = 0; i < hostA.size(); ++i)
            hostA[i] = BF16(0.5f + ((i + replay) % 17) * 0.1f);
        for (size_t i = 0; i < hostB.size(); ++i)
            hostB[i] = BF16(0.5f + ((i + 2 * replay) % 13) * 0.1f);
        for (size_t i = 0; i < hostGamma.size(); ++i)
            hostGamma[i] = BF16(1.0f + ((i + replay) % 7) * 0.03f);
        for (size_t i = 0; i < hostResidual.size(); ++i)
            hostResidual[i] = BF16(0.25f + ((i + replay) % 5) * 0.05f);
        buffers.copyToTensor("residual", hostResidual.data());
        buffers.copyToTensor("a", hostA.data());
        buffers.copyToTensor("b", hostB.data());
        buffers.copyToTensor("gamma", hostGamma.data());
        if (replay == 5) {
            // The last add_rms_norm schema has three inputs, then its Y output.
            if (plan.opHandles.back().io[3] != buffers.devicePtr(output.id()))
                throw std::runtime_error("Unexpected add_rms_norm IO layout");
            plan.opHandles.back().io[3] = alternateOutput;
            ++revision;
        }
        check(launch(stream, replay == 10));
        // Reuse the same immutable graph on another stream without a host wait.
        check(launch(secondStream));
        check(aclrtSynchronizeStream(secondStream));
        if (replay >= 5)
            check(aclrtMemcpy(actual.data(), outputBytes, alternateOutput, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        else
            buffers.copyFromTensor(actual.data(), output.id());
        buffers.copyToTensor("a", hostA.data());
        buffers.copyToTensor("b", hostB.data());
        buffers.copyToTensor("residual", hostResidual.data());
        buffers.copyToTensor("gamma", hostGamma.data());
        check(aclrtLaunchMegaWithGraphId(plan.opHandles.data(), plan.opHandles.size(), blockDim, 1,
            stream, options.mega_kernel_home + "/libprint_callback.so",
            plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, false, id));
        check(aclrtSynchronizeStream(stream));
        if (replay >= 5)
            check(aclrtMemcpy(reference.data(), outputBytes, alternateOutput, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        else
            buffers.copyFromTensor(reference.data(), output.id());
        for (size_t i = 0; i < actual.size(); ++i) {
            const float x = float(actual[i]), y = float(reference[i]);
            if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x - y) > 0.01f + 0.01f * std::abs(y))
                throw std::runtime_error("Static/dynamic mismatch at replay " + std::to_string(replay));
        }
    }
    check(mk::detail::releaseStatic(id));
    check(aclrtDestroyStream(secondStream));
    check(aclrtFree(alternateOutput));
    std::cout << "PASS: " << (cube ? "CUBE->VEC" : "VEC->VEC->VEC") << " 20 changing-input replays\n";
}

int main() {
    try {
        const int device = std::getenv("DEVICE_ID") ? std::atoi(std::getenv("DEVICE_ID")) : 14;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        int64_t coreCount = 0;
        check(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_AICORE_CORE_NUM, &coreCount));
        if (coreCount <= 0 || coreCount > 64)
            throw std::runtime_error("Unsupported resident core count");
        aclrtStream stream = nullptr;
        check(aclrtCreateStream(&stream));
        for (bool weighted : {false, true}) {
            run(false, stream, coreCount, false, weighted);
            run(true, stream, coreCount, false, weighted);
            run(false, stream, coreCount, true, weighted);
            run(true, stream, coreCount, true, weighted);
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        std::cout << "ALL STATIC SCHEDULE TESTS PASSED\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
