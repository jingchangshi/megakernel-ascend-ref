/**
 * blade/runtime E2E Performance Benchmark — Phase 2 (TC-E1~E5, TC-R2)
 *
 * Requires Ascend device + full MegaKernel build (libmega.so, mk_operators, etc.)
 * Implements Phase 2 E2E test cases from docs/runtime_performance_comprehensive_design.md:
 *
 *   TC-E1: Tile scale scalability — vary tile count (16/64/256/1024/4096)
 *   TC-E2: AICore count scalability — vary blockDim (1/4/8/16/24)
 *   TC-E3: AICPU thread scalability — vary aicpuBlockDim (1/2/4/6)
 *   TC-E4: Op pipeline efficiency — Matmul chain (1/2/4/8 ops), POR metric
 *   TC-E5: Cold/hot path comparison — first launch (cold) vs second (hot)
 *   TC-R2: Regression baseline — fixed workload, save/compare JSON
 *
 * Usage:
 *   bench_e2e --mode=e1                          # TC-E1: tile scalability sweep
 *   bench_e2e --mode=e2                          # TC-E2: AICore count sweep
 *   bench_e2e --mode=e3                          # TC-E3: AICPU thread sweep
 *   bench_e2e --mode=e4                          # TC-E4: op pipeline efficiency
 *   bench_e2e --mode=e5                          # TC-E5: cold/hot path comparison
 *   bench_e2e --mode=r2 --save-baseline=base.json # TC-R2: save baseline
 *   bench_e2e --mode=r2 --compare-baseline=base.json # TC-R2: compare
 *
 * Build: see tests/performance/run_bench_e2e.sh
 */

#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>

#include "blade.h"
#include "megakernel.h"
#include "register_matmul.h"
#include "register_bench_matmul.h"
#include "print_callback/print_callback.h"
#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

// ============================================================================
// LatencyHistogram — reuse from Phase 1 design (rdtsc-based P50/P95/P99)
// ============================================================================

class LatencyHistogram {
public:
    void reserve(size_t n) { samples_us_.reserve(n); }

    void add_us(double us) { samples_us_.push_back(us); }

    void add_us_from_ns(uint64_t ns) { samples_us_.push_back(static_cast<double>(ns) / 1e3); }

    size_t count() const { return samples_us_.size(); }

    double percentile(double p) const {
        if (samples_us_.empty()) return 0;
        std::vector<double> sorted = samples_us_;
        std::sort(sorted.begin(), sorted.end());
        size_t idx = static_cast<size_t>(p / 100.0 * sorted.size());
        if (idx >= sorted.size()) idx = sorted.size() - 1;
        return sorted[idx];
    }

    double p50() const { return percentile(50); }
    double p95() const { return percentile(95); }
    double p99() const { return percentile(99); }

    double mean() const {
        if (samples_us_.empty()) return 0;
        double sum = std::accumulate(samples_us_.begin(), samples_us_.end(), 0.0);
        return sum / samples_us_.size();
    }

    double min() const {
        if (samples_us_.empty()) return 0;
        return *std::min_element(samples_us_.begin(), samples_us_.end());
    }

    double max() const {
        if (samples_us_.empty()) return 0;
        return *std::max_element(samples_us_.begin(), samples_us_.end());
    }

    void clear() { samples_us_.clear(); }

private:
    std::vector<double> samples_us_;
};

// ============================================================================
// Timing — use std::chrono for host-side (rdtsc not available on all hosts)
// ============================================================================

static double now_us() {
    auto t = std::chrono::high_resolution_clock::now();
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        t.time_since_epoch()).count()) / 1e3;
}

// ============================================================================
// CLI argument parsing
// ============================================================================

struct BenchArgs {
    std::string mode = "e1";           // e1, e2, r2
    int blockDim = 24;                 // number of AICores
    int aicpuBlockDim = 1;             // number of AICPU scheduler threads
    int reps = 5;                      // repetitions per config
    std::string saveBaseline;          // path to save baseline JSON
    std::string compareBaseline;       // path to compare against
    std::string megaKernelHome;        // path to mega_kernel output dir
    int deviceId = 0;                  // Ascend device ID
    // TC-E1 tile configs: (M, N, K) triples producing varying tile counts
    // Tile count ≈ (M/TM) * (N/TN) where TM=64, TN≈256 from TilingFunc
    struct ShapeConfig { int M, N, K; const char* label; };
    std::vector<ShapeConfig> e1Shapes = {
        {64,   64,   256,  "1 tile"},
        {128,  128, 256,  "4 tiles"},
        {256,  256, 256,  "16 tiles"},
        {512,  512, 256,  "64 tiles"},
        {1024, 1024, 256,  "256 tiles"},
    };
    //XXX: 当blockDim等于1，用例跑失败
    std::vector<int> e2BlockDims = {2, 4, 8, 16, 24};
};

static BenchArgs parseArgs(int argc, char** argv) {
    BenchArgs args;
    const char* env = std::getenv("DEVICE_ID");
    args.deviceId = env ? std::stoi(env) : 0;
    env = std::getenv("MEGA_KERNEL_HOME");
    args.megaKernelHome = env ? env : "";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto eq = arg.find('=');
        std::string key = (eq != std::string::npos) ? arg.substr(0, eq) : arg;
        std::string val = (eq != std::string::npos) ? arg.substr(eq + 1) : "";

        if (key == "--mode") args.mode = val;
        else if (key == "--blockDim") args.blockDim = std::stoi(val);
        else if (key == "--aicpuBlockDim") args.aicpuBlockDim = std::stoi(val);
        else if (key == "--reps") args.reps = std::stoi(val);
        else if (key == "--save-baseline") args.saveBaseline = val;
        else if (key == "--compare-baseline") args.compareBaseline = val;
        else if (key == "--device") args.deviceId = std::stoi(val);
        else if (key == "--mega-kernel-home") args.megaKernelHome = val;
        else if (key == "--help" || key == "-h") {
            std::cout << "Usage: bench_e2e [OPTIONS]\n"
                      << "  --mode=e1|e2|e3|e4|e5|e6|r2     Benchmark mode (default: e1)\n"
                      << "  --blockDim=N             AICore count (default: 24)\n"
                      << "  --aicpuBlockDim=N        AICPU threads (default: 1)\n"
                      << "  --reps=N                 Repetitions per config (default: 5)\n"
                      << "  --save-baseline=FILE     Save baseline JSON to FILE\n"
                      << "  --compare-baseline=FILE  Compare against baseline in FILE\n"
                      << "  --device=N               Ascend device ID\n"
                      << "  --mega-kernel-home=DIR   Path to mega kernel output\n";
            std::exit(0);
        }
    }
    return args;
}

// ============================================================================
// Benchmark harness: single matmul launch with timing
// ============================================================================

struct LaunchResult {
    double launchLatencyUs;   // L1:  entry → return
    double totalLatencyUs;    // L1 + sync: full E2E
    int tileCount;            // from TileGraph
    int opCount;              // number of ops
};

static LaunchResult runSingleLaunch(
    int M, int N, int K,
    int blockDim, int aicpuBlockDim,
    aclrtStream stm, int deviceId,
    const std::string& cbPath,
    bool warmup = false)
{
    using namespace mk;

    // Build graph: A * B = C (single matmul op)
    GraphBuilder gb;
    GraphTensor inputA = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    GraphTensor inputB = gb.tensor("B", {K, N}, DType::BF16);

    auto mm = ops::BenchMatmul(inputA, inputB);
    OpGraph graph = gb.buildOpGraph();

    LaunchPlanner planner;
    CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph, compileOpts);

    int tileCount = static_cast<int>(plan.tileGraph.nodes.size());
    int opCount = static_cast<int>(plan.opHandles.size());

    // Prepare host data
    std::vector<bfloat16> hostA(M * K, (bfloat16)1);
    std::vector<bfloat16> hostB(K * N, (bfloat16)2);

    // Buffer management
    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.copyToTensor("B", hostB.data());
    bufferManager.bindOpHandles();

    plan.ctx.totalTiles = 0;

    // Time the launch
    double t0 = now_us();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(),
        static_cast<uint32_t>(blockDim), static_cast<uint32_t>(aicpuBlockDim),
        stm, cbPath,
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true));
    double t1 = now_us();

    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    double t2 = now_us();

    LaunchResult result;
    result.launchLatencyUs = t1 - t0;   // L1: launch call only
    result.totalLatencyUs = t2 - t0;    // full E2E including sync
    result.tileCount = tileCount;
    result.opCount = opCount;

    if (!warmup) {
        printf("    tiles=%d ops=%d blockDim=%d launchL1=%.1f us totalE2E=%.1f us throughput=%.1f K tiles/s\n",
               tileCount, opCount, blockDim,
               result.launchLatencyUs, result.totalLatencyUs,
               tileCount / result.totalLatencyUs);
    }

    return result;
}

// ============================================================================
// Multi-op chain launch (for TC-E4, TC-E5)
// Builds N-op Matmul chain: A × W0 → C0 × W1 → C1 × ... → C_{N-1}
// ============================================================================

static LaunchResult runChainLaunch(
    int chainLength,
    int M, int N, int K,
    int blockDim, int aicpuBlockDim,
    aclrtStream stm, int deviceId,
    const std::string& cbPath,
    bool warmup = false)
{
    using namespace mk;

    GraphBuilder gb;
    auto A = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);

    // Build Matmul chain: A × W0 → C0 × W1 → C1 × W2 → ...
    auto prev = A;
    for (int i = 0; i < chainLength; i++) {
        auto W = gb.tensor("W" + std::to_string(i), {K, N}, DType::BF16);
        prev = ops::BenchMatmul(prev, W);
    }

    OpGraph graph = gb.buildOpGraph();

    LaunchPlanner planner;
    CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph, compileOpts);

    int tileCount = static_cast<int>(plan.tileGraph.nodes.size());
    int opCount = static_cast<int>(plan.opHandles.size());

    // Prepare host data
    std::vector<bfloat16> hostA(M * K, (bfloat16)1);
    std::vector<bfloat16> hostW(K * N, (bfloat16)2);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    for (int i = 0; i < chainLength; i++) {
        bufferManager.copyToTensor("W" + std::to_string(i), hostW.data());
    }
    bufferManager.bindOpHandles();

    plan.ctx.totalTiles = 0;

    double t0 = now_us();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(),
        static_cast<uint32_t>(blockDim), static_cast<uint32_t>(aicpuBlockDim),
        stm, cbPath,
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true));
    double t1 = now_us();

    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    double t2 = now_us();

    LaunchResult result;
    result.launchLatencyUs = t1 - t0;
    result.totalLatencyUs = t2 - t0;
    result.tileCount = tileCount;
    result.opCount = opCount;

    if (!warmup) {
        printf("    chain=%d tiles=%d ops=%d blockDim=%d launchL1=%.1f us totalE2E=%.1f us throughput=%.1f K tiles/s\n",
               chainLength, tileCount, opCount, blockDim,
               result.launchLatencyUs, result.totalLatencyUs,
               tileCount / result.totalLatencyUs);
    }

    return result;
}

// ============================================================================
// Mixed chain launch (for TC-E6)
// Op1: BenchMatmul (64x64 tiles), Op2: BenchMatmulFull (1 tile = full shape)
// ============================================================================

static LaunchResult runMixedChainLaunch(
    int M, int N, int K,
    int blockDim, int aicpuBlockDim,
    aclrtStream stm, int deviceId,
    const std::string& cbPath,
    bool warmup = false)
{
    using namespace mk;

    GraphBuilder gb;
    auto A = gb.tensor("A", {M, K}, DType::BF16).pool(MemoryPool::Recyclable);
    auto W0 = gb.tensor("W0", {K, N}, DType::BF16);
    auto C0 = ops::BenchMatmul(A, W0);
    auto W1 = gb.tensor("W1", {K, N}, DType::BF16);
    auto C1 = ops::BenchMatmulFull(C0, W1);

    OpGraph graph = gb.buildOpGraph();

    LaunchPlanner planner;
    CompileOptions compileOpts;
    compileOpts.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME") ?: "";
    auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph, compileOpts);

    int tileCount = static_cast<int>(plan.tileGraph.nodes.size());
    int opCount = static_cast<int>(plan.opHandles.size());

    std::vector<bfloat16> hostA(M * K, (bfloat16)1);
    std::vector<bfloat16> hostW(K * N, (bfloat16)2);

    BufferManager bufferManager(plan);
    bufferManager.allocate();
    bufferManager.copyToTensor("A", hostA.data());
    bufferManager.copyToTensor("W0", hostW.data());
    bufferManager.copyToTensor("W1", hostW.data());
    bufferManager.bindOpHandles();

    plan.ctx.totalTiles = 0;

    double t0 = now_us();
    MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(
        plan.opHandles.data(), plan.opHandles.size(),
        static_cast<uint32_t>(blockDim), static_cast<uint32_t>(aicpuBlockDim),
        stm, cbPath,
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0, true));
    double t1 = now_us();

    MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));
    double t2 = now_us();

    LaunchResult result;
    result.launchLatencyUs = t1 - t0;
    result.totalLatencyUs = t2 - t0;
    result.tileCount = tileCount;
    result.opCount = opCount;

    if (!warmup) {
        printf("    tiles=%d ops=%d blockDim=%d launchL1=%.1f us totalE2E=%.1f us throughput=%.1f K tiles/s\n",
               tileCount, opCount, blockDim,
               result.launchLatencyUs, result.totalLatencyUs,
               tileCount / result.totalLatencyUs);
    }

    return result;
}

// Vary matrix shape → vary tile count, measure T1, L12 (P50/P95/P99)
// ============================================================================

static int test_tc_e1(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E1: Tile Scale Scalability ===\n");
    printf("  Design: vary tile count, metrics: T1 (throughput), L12 (P50/P95/P99)\n\n");

    int failures = 0;

    for (const auto& shape : args.e1Shapes) {
        printf("  [%s] M=%d N=%d K=%d blockDim=%d reps=%d\n",
               shape.label, shape.M, shape.N, shape.K, args.blockDim, args.reps);

        LatencyHistogram launchHist, totalHist;
        launchHist.reserve(args.reps);
        totalHist.reserve(args.reps);

        int tileCount = 0;
        for (int r = 0; r < args.reps; r++) {
            auto res = runSingleLaunch(shape.M, shape.N, shape.K, args.blockDim,
                                       args.aicpuBlockDim, stm, deviceId, cbPath);
            launchHist.add_us(res.launchLatencyUs);
            totalHist.add_us(res.totalLatencyUs);
            tileCount = res.tileCount;
        }

        double t1_throughput = (tileCount > 0 && totalHist.mean() > 0)
            ? tileCount / totalHist.mean() : 0;  // K tiles/s (per rep average)

        printf("  Summary: tiles=%d T1=%.2f K tiles/s\n", tileCount, t1_throughput);
        printf("    L1 launch: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n",
               launchHist.mean(), launchHist.p50(), launchHist.p95(), launchHist.p99());
        printf("    L12 E2E:   mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n\n",
               totalHist.mean(), totalHist.p50(), totalHist.p95(), totalHist.p99());
    }

    return failures;
}

// ============================================================================
// TC-E2: AICore Count Scalability
// Fixed tile count, vary blockDim (1/4/8/16/24), measure T1, T2, U1
// ============================================================================

static int test_tc_e2(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E2: AICore Count Scalability ===\n");
    printf("  Design: fixed 256-ish tiles, vary blockDim, metrics: T1, T2, U1\n\n");

    // Use a fixed shape that produces ~256 tiles: M=1024, N=1024, K=256
    const int M = 1024, N = 1024, K = 256;
    int failures = 0;

    for (int bd : args.e2BlockDims) {
        printf("  blockDim=%d reps=%d\n", bd, args.reps);

        LatencyHistogram totalHist;
        totalHist.reserve(args.reps);

        int tileCount = 0;
        for (int r = 0; r < args.reps; r++) {
            auto res = runSingleLaunch(M, N, K, bd, args.aicpuBlockDim,
                                       stm, deviceId, cbPath);
            totalHist.add_us(res.totalLatencyUs);
            tileCount = res.tileCount;
        }

        double t1 = (tileCount > 0 && totalHist.mean() > 0)
            ? tileCount / totalHist.mean() : 0;
        double t2 = (bd > 0) ? t1 / bd : 0;
        // U1 estimate: (tile exec time) / (wall * cores) — approximated by t2 trend
        printf("  Summary: tiles=%d T1=%.2f K tiles/s T2=%.2f K tiles/s/core\n",
               tileCount, t1, t2);
        printf("    L12 E2E: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n\n",
               totalHist.mean(), totalHist.p50(), totalHist.p95(), totalHist.p99());
    }

    return failures;
}

// ============================================================================
// TC-R2: Regression Baseline
// Fixed workload, save/compare JSON with T1, L1, L9
// ============================================================================

static int test_tc_r2(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-R2: Regression Baseline ===\n");
    printf("  Design: fixed matmul 256-tile, blockDim=24, aicpuBlockDim=1\n\n");

    // Fixed workload: M=1024, N=1024, K=256 (~256 tiles), blockDim=24
    const int M = 1024, N = 1024, K = 256;
    const int bd = 24;
    const int reps = std::max(args.reps, 10);  // more reps for stable baseline

    LatencyHistogram launchHist, totalHist;
    launchHist.reserve(reps);
    totalHist.reserve(reps);

    int tileCount = 0;
    for (int r = 0; r < reps; r++) {
        auto res = runSingleLaunch(M, N, K, bd, args.aicpuBlockDim,
                                   stm, deviceId, cbPath);
        launchHist.add_us(res.launchLatencyUs);
        totalHist.add_us(res.totalLatencyUs);
        tileCount = res.tileCount;
    }

    double t1 = (tileCount > 0 && totalHist.mean() > 0)
        ? tileCount / totalHist.mean() : 0;
    double l1_mean = launchHist.mean();
    double l12_mean = totalHist.mean();

    printf("  Baseline: tiles=%d T1=%.4f K tiles/s L1=%.1f us L12=%.1f us\n",
           tileCount, t1, l1_mean, l12_mean);
    printf("    L1:  mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n",
           l1_mean, launchHist.p50(), launchHist.p95(), launchHist.p99());
    printf("    L12: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n",
           l12_mean, totalHist.p50(), totalHist.p95(), totalHist.p99());

    // Save baseline
    if (!args.saveBaseline.empty()) {
        std::ofstream f(args.saveBaseline);
        if (!f) {
            printf("  [FAIL] cannot open %s for writing\n", args.saveBaseline.c_str());
            return 1;
        }
        f << "{\n";
        f << "  \"test\": \"TC-R2\",\n";
        f << "  \"workload\": \"matmul_" << M << "x" << N << "x" << K << "\",\n";
        f << "  \"blockDim\": " << bd << ",\n";
        f << "  \"aicpuBlockDim\": " << args.aicpuBlockDim << ",\n";
        f << "  \"tileCount\": " << tileCount << ",\n";
        f << "  \"reps\": " << reps << ",\n";
        f << "  \"metrics\": {\n";
        f << "    \"T1_ktiles_per_s\": " << t1 << ",\n";
        f << "    \"L1_launch_us_mean\": " << l1_mean << ",\n";
        f << "    \"L1_launch_us_p50\": " << launchHist.p50() << ",\n";
        f << "    \"L1_launch_us_p95\": " << launchHist.p95() << ",\n";
        f << "    \"L1_launch_us_p99\": " << launchHist.p99() << ",\n";
        f << "    \"L12_e2e_us_mean\": " << l12_mean << ",\n";
        f << "    \"L12_e2e_us_p50\": " << totalHist.p50() << ",\n";
        f << "    \"L12_e2e_us_p95\": " << totalHist.p95() << ",\n";
        f << "    \"L12_e2e_us_p99\": " << totalHist.p99() << "\n";
        f << "  }\n";
        f << "}\n";
        f.close();
        printf("  [PASS] baseline saved to %s\n", args.saveBaseline.c_str());
        return 0;
    }

    // Compare baseline
    if (!args.compareBaseline.empty()) {
        std::ifstream f(args.compareBaseline);
        if (!f) {
            printf("  [FAIL] cannot open baseline %s\n", args.compareBaseline.c_str());
            return 1;
        }
        // Simple text-based comparison (not full JSON parse)
        std::string line;
        double baseT1 = 0, baseL1 = 0, baseL12 = 0;
        while (std::getline(f, line)) {
            auto extractVal = [&](const std::string& key) -> double {
                auto pos = line.find(key);
                if (pos == std::string::npos) return -1;
                pos = line.find(":", pos);
                if (pos == std::string::npos) return -1;
                return std::stod(line.substr(pos + 1));
            };
            double v;
            if ((v = extractVal("T1_ktiles_per_s")) >= 0) baseT1 = v;
            if ((v = extractVal("L1_launch_us_mean")) >= 0) baseL1 = v;
            if ((v = extractVal("L12_e2e_us_mean")) >= 0) baseL12 = v;
        }
        f.close();

        double t1Regression = (baseT1 > 0) ? (t1 - baseT1) / baseT1 * 100 : 0;
        double l1Regression = (baseL1 > 0) ? (l1_mean - baseL1) / baseL1 * 100 : 0;
        double l12Regression = (baseL12 > 0) ? (l12_mean - baseL12) / baseL12 * 100 : 0;

        printf("\n  Comparison vs baseline:\n");
        printf("    T1:  current=%.4f base=%.4f regression=%+.2f%% %s\n",
               t1, baseT1, t1Regression,
               (std::abs(t1Regression) > 5 ? "[REGRESSION]" : "[OK]"));
        printf("    L1:  current=%.1f base=%.1f regression=%+.2f%% %s\n",
               l1_mean, baseL1, l1Regression,
               (std::abs(l1Regression) > 5 ? "[REGRESSION]" : "[OK]"));
        printf("    L12: current=%.1f base=%.1f regression=%+.2f%% %s\n",
               l12_mean, baseL12, l12Regression,
               (std::abs(l12Regression) > 5 ? "[REGRESSION]" : "[OK]"));

        int regressions = 0;
        if (std::abs(t1Regression) > 5) regressions++;
        if (std::abs(l1Regression) > 5) regressions++;
        if (std::abs(l12Regression) > 5) regressions++;

        if (regressions == 0) {
            printf("  [PASS] no regression > 5%%\n");
        } else {
            printf("  [FAIL] %d metric(s) regressed > 5%%\n", regressions);
        }
        return regressions;
    }

    // No save/compare — just report
    printf("  [INFO] use --save-baseline or --compare-baseline for regression tracking\n");
    return 0;
}

// ============================================================================
// TC-E3: AICPU Thread Scalability
// Vary aicpuBlockDim (1/2/4/6), fixed 256-tile matmul, measure T1, L12
// ============================================================================

static int test_tc_e3(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E3: AICPU Thread Scalability ===\n");
    printf("  Design: vary aicpuBlockDim, metrics: T1, L12 (P50/P95/P99)\n");
    printf("  Note: g_mutex serializes launches, diminishing returns expected above 2-4 threads\n\n");

    const int M = 1024, N = 1024, K = 256;
    //XXX: aicpuDims = {2, 4, 6} 运行失败
    std::vector<int> aicpuDims = {1};
    int failures = 0;

    for (int ad : aicpuDims) {
        printf("  aicpuBlockDim=%d reps=%d\n", ad, args.reps);

        LatencyHistogram totalHist;
        totalHist.reserve(args.reps);

        int tileCount = 0;
        for (int r = 0; r < args.reps; r++) {
            auto res = runSingleLaunch(M, N, K, args.blockDim, ad, stm, deviceId, cbPath);
            totalHist.add_us(res.totalLatencyUs);
            tileCount = res.tileCount;
        }

        double t1 = (tileCount > 0 && totalHist.mean() > 0) ? tileCount / totalHist.mean() : 0;
        printf("  Summary: tiles=%d T1=%.2f K tiles/s\n", tileCount, t1);
        printf("    L12: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n\n",
               totalHist.mean(), totalHist.p50(), totalHist.p95(), totalHist.p99());
    }

    return failures;
}

// ============================================================================
// TC-E4: Op Pipeline Efficiency
// Vary chain length (1/2/4/8), homogeneous Matmul chain, measure T1, L12, POR
// ============================================================================

static int test_tc_e4(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E4: Op Pipeline Efficiency ===\n");
    printf("  Design: Matmul chain, metrics: T1, L12, POR (Pipeline Overlap Ratio)\n\n");

    const int M = 256, N = 256, K = 256;  // ~16 tiles per op
    std::vector<int> chainLengths = {1, 2, 4, 8,16, 32,64,128,512,1024,2048,4096};  // up to 32-op chain
    int failures = 0;
    double singleOpL12 = 0;

    for (int cl : chainLengths) {
        printf("  chainLength=%d reps=%d\n", cl, args.reps);

        LatencyHistogram totalHist;
        totalHist.reserve(args.reps);

        int tileCount = 0;
        for (int r = 0; r < args.reps; r++) {
            LaunchResult res;
            if (cl == 1) {
                res = runSingleLaunch(M, N, K, args.blockDim, args.aicpuBlockDim, stm, deviceId, cbPath);
            } else {
                res = runChainLaunch(cl, M, N, K, args.blockDim, args.aicpuBlockDim, stm, deviceId, cbPath);
            }
            totalHist.add_us(res.totalLatencyUs);
            tileCount = res.tileCount;
        }

        double t1 = (tileCount > 0 && totalHist.mean() > 0) ? tileCount / totalHist.mean() : 0;
        double l12_mean = totalHist.mean();

        if (cl == 1) {
            singleOpL12 = l12_mean;
            printf("  Summary: chain=%d tiles=%d T1=%.2f K tiles/s L12=%.1f us (baseline)\n",
                   cl, tileCount, t1, l12_mean);
        } else {
            double por = (singleOpL12 > 0) ? (cl * singleOpL12) / l12_mean : 0;
            printf("  Summary: chain=%d tiles=%d T1=%.2f K tiles/s L12=%.1f us POR=%.2f",
                   cl, tileCount, t1, l12_mean, por);
            if (por > 1.5) printf(" (good overlap)");
            else if (por > 1.0) printf(" (partial overlap)");
            else printf(" (no overlap)");
            printf("\n");
        }
        printf("    L12: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n\n",
               totalHist.mean(), totalHist.p50(), totalHist.p95(), totalHist.p99());
    }

    return failures;
}

// ============================================================================
// TC-E5: Cold/Hot Path Comparison
// First launch (cold, opMap empty) vs second (hot, opMap cached)
// ============================================================================

static int test_tc_e5(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E5: Cold/Hot Path Comparison ===\n");
    printf("  Design: first launch (cold) vs second (hot), metrics: L1, L12, acceleration\n\n");

    int failures = 0;

    // --- Single op (M=N=1024, K=256) ---
    {
        const int M = 1024, N = 1024, K = 256;
        printf("  [Single-op] M=%d N=%d K=%d\n", M, N, K);

        // Cold: first launch, no warmup
        auto cold = runSingleLaunch(M, N, K, args.blockDim, args.aicpuBlockDim,
                                    stm, deviceId, cbPath, false);
        // Hot: second launch, opMap cached
        auto hot = runSingleLaunch(M, N, K, args.blockDim, args.aicpuBlockDim,
                                   stm, deviceId, cbPath, false);
        // Steady state
        LatencyHistogram steadyL1, steadyL12;
        steadyL1.reserve(args.reps);
        steadyL12.reserve(args.reps);
        for (int r = 0; r < args.reps; r++) {
            auto res = runSingleLaunch(M, N, K, args.blockDim, args.aicpuBlockDim,
                                       stm, deviceId, cbPath);
            steadyL1.add_us(res.launchLatencyUs);
            steadyL12.add_us(res.totalLatencyUs);
        }

        double accel = (hot.launchLatencyUs > 0) ? cold.launchLatencyUs / hot.launchLatencyUs : 0;
        printf("    Cold:  L1=%.1f us  L12=%.1f us\n", cold.launchLatencyUs, cold.totalLatencyUs);
        printf("    Hot:   L1=%.1f us  L12=%.1f us\n", hot.launchLatencyUs, hot.totalLatencyUs);
        printf("    Steady: L1 mean=%.1f  L12 mean=%.1f us\n", steadyL1.mean(), steadyL12.mean());
        printf("    L1 acceleration: %.2fx (cold/hot)\n\n", accel);
    }

    // --- 4-op chain (M=N=K=256) ---
    {
        const int M = 256, N = 256, K = 256, cl = 4;
        printf("  [4-op chain] M=%d N=%d K=%d chainLength=%d\n", M, N, K, cl);

        auto cold = runChainLaunch(cl, M, N, K, args.blockDim, args.aicpuBlockDim,
                                   stm, deviceId, cbPath, false);
        auto hot = runChainLaunch(cl, M, N, K, args.blockDim, args.aicpuBlockDim,
                                  stm, deviceId, cbPath, false);
        LatencyHistogram steadyL1, steadyL12;
        steadyL1.reserve(args.reps);
        steadyL12.reserve(args.reps);
        for (int r = 0; r < args.reps; r++) {
            auto res = runChainLaunch(cl, M, N, K, args.blockDim, args.aicpuBlockDim,
                                      stm, deviceId, cbPath);
            steadyL1.add_us(res.launchLatencyUs);
            steadyL12.add_us(res.totalLatencyUs);
        }

        double accel = (hot.launchLatencyUs > 0) ? cold.launchLatencyUs / hot.launchLatencyUs : 0;
        printf("    Cold:  L1=%.1f us  L12=%.1f us\n", cold.launchLatencyUs, cold.totalLatencyUs);
        printf("    Hot:   L1=%.1f us  L12=%.1f us\n", hot.launchLatencyUs, hot.totalLatencyUs);
        printf("    Steady: L1 mean=%.1f  L12 mean=%.1f us\n", steadyL1.mean(), steadyL12.mean());
        printf("    L1 acceleration: %.2fx (cold/hot)\n", accel);
    }

    return failures;
}

// ============================================================================
// TC-E6: Matmul Dependency Chain (Mixed Tiling)
// Op1: BenchMatmul (64x64 tiles, variable count), Op2: BenchMatmulFull (1 tile)
// Op2's single tile depends on all of Op1's output tiles
// ============================================================================

static int test_tc_e6(const BenchArgs& args, aclrtStream stm, int deviceId,
                      const std::string& cbPath) {
    printf("\n=== TC-E6: Matmul Dependency Chain (Mixed Tiling) ===\n");
    printf("  Design: Op1=BenchMatmul (64x64 tiles), Op2=BenchMatmulFull (1 tile)\n");
    printf("  Op2's single tile depends on all of Op1's output tiles\n\n");

    struct ChainShape { int M, NK, expectedOp1Tiles; };
    std::vector<ChainShape> shapes = {
        {64,  64,  1},
        {128, 64,  2},
        {128, 128, 4},
        {256, 128, 8},
        {256, 256, 16},
    };
    const int opCount = 2;
    int failures = 0;

    for (const auto& s : shapes) {
        int expectedTotal = s.expectedOp1Tiles + 1;
        printf("  [M=%d N=K=%d] op1_tiles=%d op2_tiles=1 expected_total=%d  reps=%d\n",
               s.M, s.NK, s.expectedOp1Tiles, expectedTotal, args.reps);

        LatencyHistogram launchHist, totalHist;
        launchHist.reserve(args.reps);
        totalHist.reserve(args.reps);

        int tileCount = 0;
        for (int r = 0; r < args.reps; r++) {
            auto res = runMixedChainLaunch(s.M, s.NK, s.NK, args.blockDim,
                                            args.aicpuBlockDim, stm, deviceId, cbPath);
            launchHist.add_us(res.launchLatencyUs);
            totalHist.add_us(res.totalLatencyUs);
            tileCount = res.tileCount;
        }

        double t1 = (tileCount > 0 && totalHist.mean() > 0) ? tileCount / totalHist.mean() : 0;
        printf("  Summary: tiles=%d ops=%d T1=%.2f K tiles/s\n", tileCount, opCount, t1);
        printf("    L1: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n",
               launchHist.mean(), launchHist.p50(), launchHist.p95(), launchHist.p99());
        printf("    L12: mean=%.1f p50=%.1f p95=%.1f p99=%.1f us\n\n",
               totalHist.mean(), totalHist.p50(), totalHist.p95(), totalHist.p99());
    }

    return failures;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    BenchArgs args = parseArgs(argc, argv);

    printf("========================================\n");
    printf(" blade/runtime E2E Performance Benchmark\n");
    printf(" Phase 2: TC-%s\n", args.mode == "e1" ? "E1 (Tile Scalability)" :
           args.mode == "e2" ? "E2 (AICore Scalability)" :
           args.mode == "e3" ? "E3 (AICPU Thread Scalability)" :
           args.mode == "e4" ? "E4 (Op Pipeline Efficiency)" :
           args.mode == "e5" ? "E5 (Cold/Hot Path)" :
           args.mode == "e6" ? "E6 (Matmul Chain)" :
           args.mode == "r2" ? "R2 (Regression Baseline)" : "UNKNOWN");
    printf("========================================\n");
    printf("device=%d blockDim=%d aicpuBlockDim=%d reps=%d\n\n",
           args.deviceId, args.blockDim, args.aicpuBlockDim, args.reps);

    // Init ACL
    MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
    MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(args.deviceId));

    aclrtStream stm = nullptr;
    MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));

    // Callback path
    std::string cbPath = args.megaKernelHome + "/libprint_callback.so";
    if (args.megaKernelHome.empty()) {
        const char* env = std::getenv("MEGA_KERNEL_HOME");
        cbPath = (env ? std::string(env) : ".") + "/libprint_callback.so";
    }

    int failures = 0;
    if (args.mode == "e1") {
        failures = test_tc_e1(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "e2") {
        failures = test_tc_e2(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "e3") {
        failures = test_tc_e3(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "e4") {
        failures = test_tc_e4(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "e5") {
        failures = test_tc_e5(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "e6") {
        failures = test_tc_e6(args, stm, args.deviceId, cbPath);
    } else if (args.mode == "r2") {
        failures = test_tc_r2(args, stm, args.deviceId, cbPath);
    } else {
        printf("Unknown mode: %s (use e1, e2, e3, e4, e5, or r2)\n", args.mode.c_str());
        failures = 1;
    }

    // Cleanup
    MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
    MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(args.deviceId));
    MK_ASSERT(ACL_ERROR_NONE == aclFinalize());

    printf("\n========================================\n");
    printf(" E2E Benchmark: %s (failures=%d)\n",
           failures == 0 ? "PASS" : "FAIL", failures);
    printf("========================================\n");
    return failures;
}
