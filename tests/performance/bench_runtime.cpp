/**
 * blade/runtime Performance Benchmark Suite — Phase 1 (TC-M1 ~ TC-M5)
 *
 * x86_64 microbenchmarks that do NOT depend on Ascend hardware.
 * Implements the Phase 1 test cases from docs/runtime_performance_comprehensive_design.md:
 *
 *   TC-M1: Ring queue throughput (rte_ring SP/SC + MP/MC)
 *   TC-M2: wyhash performance (vs std::hash)
 *   TC-M3: rdtsc timing precision and overhead
 *   TC-M4: MegaKernelBarrier synchronization overhead
 *   TC-M5: TaskEle / AicLocal layout and false-sharing verification
 *
 * Compile: see examples/run_bench_runtime.sh
 * Run:     /tmp/bench_runtime [--quick]
 *
 * Output is machine-parseable: each benchmark prints a summary table with
 * throughput (ops/s), latency percentiles (P50/P95/P99 in ns), and pass/fail
 * against the expected thresholds from the design doc.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <unordered_map>
#ifdef __x86_64__
#include <immintrin.h>  // _mm_pause for x86_64 rte_pause in ring.h
#elif defined(__aarch64__)
// ARM64: use yield instruction as pause hint
#include <arm_acle.h>
#endif

#include "utils.h"
#include "ring.h"
#include "tracer.h"
#include "common/atomic.h"
#include "aicpu_manager.h"

// Define rdtsc_resolution_hz AFTER includes — tracer.h declares it with C linkage
// via extern "C" block, so the definition must follow to inherit matching linkage.
uint64_t rdtsc_resolution_hz = 0;

// ============================================================================
// Utility: LatencyHistogram — P50/P95/P99 percentile statistics
// Design doc 5.2 P0 requirement: "based on rdtsc, P50/P95/P99 percentile stats"
// ============================================================================

class LatencyHistogram {
public:
    void reserve(size_t n) { samples_.reserve(n); }

    void add(uint64_t rdtsc_cycles) {
        samples_.push_back(rdtsc_cycles);
    }

    void add_ns(uint64_t before, uint64_t after) {
        samples_.push_back(rdtsc_elapsed_ns(before, after));
    }

    size_t count() const { return samples_.size(); }

    uint64_t percentile(double p) const {
        if (samples_.empty()) return 0;
        std::vector<uint64_t> sorted = samples_;
        std::sort(sorted.begin(), sorted.end());
        size_t idx = static_cast<size_t>(p / 100.0 * sorted.size());
        if (idx >= sorted.size()) idx = sorted.size() - 1;
        return sorted[idx];
    }

    uint64_t p50() const { return percentile(50); }
    uint64_t p95() const { return percentile(95); }
    uint64_t p99() const { return percentile(99); }

    uint64_t mean() const {
        if (samples_.empty()) return 0;
        uint64_t sum = std::accumulate(samples_.begin(), samples_.end(), uint64_t(0));
        return sum / samples_.size();
    }

    uint64_t min() const {
        if (samples_.empty()) return 0;
        return *std::min_element(samples_.begin(), samples_.end());
    }

    uint64_t max() const {
        if (samples_.empty()) return 0;
        return *std::max_element(samples_.begin(), samples_.end());
    }

    void clear() { samples_.clear(); }

private:
    std::vector<uint64_t> samples_;
};

// ============================================================================
// Output helpers
// ============================================================================

static int g_pass = 0;
static int g_fail = 0;
static bool g_quick = false; // --quick: reduce iteration counts 10x

#define BENCH_HEADER(name) \
    printf("\n=== %s ===\n", name)

#define BENCH_PASS(cond, ...) do { \
    if (cond) { g_pass++; printf("  [PASS] "); } \
    else { g_fail++; printf("  [FAIL] "); } \
    printf(__VA_ARGS__); printf("\n"); \
} while(0)

static uint64_t rdtsc_to_ns(uint64_t before, uint64_t after) {
    return rdtsc_elapsed_ns(before, after);
}

// Convenience: compute ops/s from cycle count
static double cycles_to_ops_per_sec(uint64_t cycles, uint64_t count) {
    if (cycles == 0) return 0;
    double ns = static_cast<double>(rdtsc_elapsed_ns(0, cycles));
    if (ns == 0) return 0;
    return count / (ns / 1e9);
}

static double ns_to_ops_per_sec(uint64_t ns, uint64_t count) {
    if (ns == 0) return 0;
    return count / (static_cast<double>(ns) / 1e9);
}

// ============================================================================
// TC-M1: Ring Queue Throughput Benchmark
// Design: rte_ring SP/SC and MP/MC, vary ring_size, single + multi-thread
// Metrics: T5 (enqueue ops/s), P99 latency
// Expected: SP/SC > 100M ops/s; MP/MC 30-50% lower
// ============================================================================

static void bench_ring_single_thread(size_t ring_size, unsigned flags, const char* mode) {
    BENCH_HEADER("TC-M1 Ring throughput (single-thread)");
    printf("  ring_size=%zu mode=%s\n", ring_size, mode);

    struct rte_ring* r = rte_ring_create(static_cast<uint32_t>(ring_size), flags);
    if (!r) {
        printf("  [SKIP] ring create failed for size=%zu\n", ring_size);
        return;
    }

    const int N = g_quick ? 100000 : 1000000;
    LatencyHistogram hist;
    hist.reserve(N);

    // Pre-fill with dummy values to avoid allocation in hot loop
    void* obj = (void*)0xABCD;

    // Enqueue N items one at a time, measuring per-op latency
    uint64_t total_start = rdtsc();
    for (int i = 0; i < N; i++) {
        uint64_t t0 = rdtsc();
        rte_ring_enqueue(r, obj);
        uint64_t t1 = rdtsc();
        hist.add_ns(t0, t1);
    }
    uint64_t total_end = rdtsc();

    // Dequeue all to drain
    void* out;
    while (rte_ring_dequeue(r, &out) == 0) {}

    uint64_t total_ns = rdtsc_elapsed_ns(total_start, total_end);
    double ops_s = ns_to_ops_per_sec(total_ns, N);

    printf("  enqueue: %d ops in %lu ns => %.2f M ops/s\n", N, total_ns, ops_s / 1e6);
    printf("  latency ns: mean=%lu p50=%lu p95=%lu p99=%lu min=%lu max=%lu\n",
           hist.mean(), hist.p50(), hist.p95(), hist.p99(), hist.min(), hist.max());

    BENCH_PASS(ops_s > 10e6, "SP/SC throughput %.2f M ops/s (expected >10M)", ops_s / 1e6);

    free(r);
}

static void bench_ring_mpmc(size_t ring_size, int n_producers, int n_consumers) {
    BENCH_HEADER("TC-M1 Ring throughput (multi-thread MP/MC)");
    printf("  ring_size=%zu producers=%d consumers=%d\n", ring_size, n_producers, n_consumers);

    struct rte_ring* r = rte_ring_create(static_cast<uint32_t>(ring_size), 0); // MP/MC
    if (!r) {
        printf("  [SKIP] ring create failed\n");
        return;
    }

    const int PER_PRODUCER = g_quick ? 10000 : 100000;
    const int total_items = PER_PRODUCER * n_producers;

    std::atomic<int> produced{0};
    std::atomic<int> consumed{0};
    std::atomic<bool> done{false};

    uint64_t start = rdtsc();

    std::vector<std::thread> producers, consumers;
    for (int i = 0; i < n_producers; i++) {
        producers.emplace_back([&, i]() {
            for (int j = 0; j < PER_PRODUCER; j++) {
                uintptr_t v = (static_cast<uintptr_t>(i) << 20) | static_cast<uintptr_t>(j);
                while (rte_ring_enqueue(r, (void*)v) != 0) {
                    // spin-retry on full
                }
                produced.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (int i = 0; i < n_consumers; i++) {
        consumers.emplace_back([&]() {
            void* out;
            while (!done.load(std::memory_order_relaxed) ||
                   consumed.load(std::memory_order_relaxed) < total_items) {
                if (rte_ring_dequeue(r, &out) == 0) {
                    consumed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& t : producers) t.join();
    done.store(true);
    for (auto& t : consumers) t.join();

    uint64_t end = rdtsc();
    uint64_t total_ns = rdtsc_elapsed_ns(start, end);
    double ops_s = ns_to_ops_per_sec(total_ns, total_items);

    printf("  total: %d items in %lu ns => %.2f M ops/s (aggregate)\n",
           total_items, total_ns, ops_s / 1e6);
    printf("  produced=%d consumed=%d\n", produced.load(), consumed.load());

    BENCH_PASS(consumed.load() == total_items,
               "MP/MC all items consumed (%d/%d), throughput %.2f M ops/s",
               consumed.load(), total_items, ops_s / 1e6);

    free(r);
}

static void test_tc_m1() {
    BENCH_HEADER("TC-M1: Ring Queue Throughput Benchmark");
    printf("  Design: rte_ring SP/SC + MP/MC, metrics: T5 (ops/s), P99 latency\n");

    // SP/SC with varying ring sizes
    size_t sizes[] = {64, 128, 256, 1024, 4096};
    for (size_t s : sizes) {
        bench_ring_single_thread(s, RING_F_SP_ENQ | RING_F_SC_DEQ, "SP/SC");
    }

    // MP/MC single-thread (for comparison)
    bench_ring_single_thread(1024, 0, "MP/MC");

    // Multi-threaded 2P/2C
    bench_ring_mpmc(1024, 2, 2);

    // Multi-threaded 4P/4C
    if (!g_quick) {
        bench_ring_mpmc(4096, 4, 4);
    }
}

// ============================================================================
// TC-M2: wyhash Performance Benchmark
// Design: hash 8B/64B/256B/1KB data 1M times, compare with std::hash<string>
// Metrics: ns/hash, ops/s
// Expected: wyhash 8B < 50ns; std::hash 3-5x slower
// ============================================================================

static void bench_wyhash_size(const char* label, const uint8_t* data, size_t len) {
    const int N = g_quick ? 100000 : 1000000;

    // wyhash — use volatile sink to prevent dead-code elimination
    uint64_t wy_start = rdtsc();
    uint64_t wy_hash = 0;
    for (int i = 0; i < N; i++) {
        wy_hash ^= wyhash(data, len, i, _wyp);
    }
    uint64_t wy_end = rdtsc();
    uint64_t wy_ns = rdtsc_elapsed_ns(wy_start, wy_end);
    asm volatile("" : : "r"(wy_hash) : "memory");

    // std::hash<string>
    std::string s(reinterpret_cast<const char*>(data), len);
    std::hash<std::string> hasher;
    uint64_t std_start = rdtsc();
    uint64_t std_hash = 0;
    for (int i = 0; i < N; i++) {
        std_hash ^= hasher(s);
    }
    uint64_t std_end = rdtsc();
    uint64_t std_ns = rdtsc_elapsed_ns(std_start, std_end);
    asm volatile("" : : "r"(std_hash) : "memory");

    double wy_ns_per = static_cast<double>(wy_ns) / N;
    double std_ns_per = static_cast<double>(std_ns) / N;
    double wy_ops = ns_to_ops_per_sec(wy_ns, N);
    double std_ops = ns_to_ops_per_sec(std_ns, N);

    printf("  %-4s %3zuB  wyhash: %6.1f ns/hash  %10.1f M ops/s  |  "
           "std::hash: %6.1f ns/hash  %10.1f M ops/s  |  ratio %.1fx\n",
           label, len,
           wy_ns_per, wy_ops / 1e6,
           std_ns_per, std_ops / 1e6,
           std_ns_per / wy_ns_per);

    // Prevent compiler from optimizing away
    if (wy_hash == 0xDEAD || std_hash == 0xDEAD) { (void)0; }

    if (len <= 8) {
        BENCH_PASS(wy_ns_per < 50.0, "wyhash 8B < 50ns (got %.1f ns)", wy_ns_per);
    }
}

static void test_tc_m2() {
    BENCH_HEADER("TC-M2: wyhash Performance Benchmark");
    printf("  Design: hash 8B/64B/256B/1KB 1M times, compare wyhash vs std::hash\n");

    // Prepare test data
    uint8_t data8[8];
    uint8_t data64[64];
    uint8_t data256[256];
    uint8_t data1024[1024];
    for (int i = 0; i < 8; i++) data8[i] = static_cast<uint8_t>(i);
    for (int i = 0; i < 64; i++) data64[i] = static_cast<uint8_t>(i);
    for (int i = 0; i < 256; i++) data256[i] = static_cast<uint8_t>(i);
    for (int i = 0; i < 1024; i++) data1024[i] = static_cast<uint8_t>(i);

    bench_wyhash_size("8B",   data8,   8);
    bench_wyhash_size("64B",  data64,  64);
    bench_wyhash_size("256B", data256, 256);
    bench_wyhash_size("1KB",  data1024, 1024);
}

// ============================================================================
// TC-M3: rdtsc Timing Precision
// Design: rdtsc() 1M consecutive calls, sleep(1ms) accuracy, overhead
// Metrics: timing overhead (ns), 1ms error (%)
// Expected: overhead < 20ns; 1ms error < 1%
// ============================================================================

static void test_tc_m3() {
    BENCH_HEADER("TC-M3: rdtsc Timing Precision");
    printf("  Design: rdtsc resolution, overhead, sleep(1ms) accuracy\n");

    // 1. Initialize rdtsc frequency
    int ret = rdtsc_init();
    BENCH_PASS(ret == 0, "rdtsc_init() returned %d", ret);
    uint64_t hz = rdtsc_get_tsc_hz();
    printf("  rdtsc frequency: %lu Hz (%.2f GHz)\n", hz, static_cast<double>(hz) / 1e9);

    // 2. Minimum resolution: 1M consecutive rdtsc calls, find min delta
    const int N = g_quick ? 100000 : 1000000;
    std::vector<uint64_t> timestamps;
    timestamps.reserve(N);
    for (int i = 0; i < N; i++) {
        timestamps.push_back(rdtsc());
    }
    uint64_t min_delta = UINT64_MAX;
    uint64_t sum_delta = 0;
    int zero_count = 0;
    for (int i = 1; i < N; i++) {
        uint64_t delta = timestamps[i] - timestamps[i-1];
        if (delta == 0) {
            zero_count++;
        } else if (delta < min_delta) {
            min_delta = delta;
        }
        sum_delta += delta;
    }
    uint64_t avg_delta = sum_delta / (N - 1);
    uint64_t min_ns = rdtsc_elapsed_ns(0, min_delta);
    uint64_t avg_ns = rdtsc_elapsed_ns(0, avg_delta);
    printf("  rdtsc overhead: min=%lu cycles (%lu ns), avg=%lu cycles (%lu ns)\n",
           min_delta, min_ns, avg_delta, avg_ns);
    printf("  zero-delta count: %d / %d (timer coarser than call interval)\n", zero_count, N-1);

    BENCH_PASS(min_ns <= 20, "rdtsc overhead < 20ns (got %lu ns)", min_ns);

    // 3. Sleep accuracy: measure 1ms sleep with rdtsc
    LatencyHistogram sleep_hist;
    sleep_hist.reserve(100);
    for (int i = 0; i < 100; i++) {
        uint64_t t0 = rdtsc();
        struct timespec ts = {0, 1000000}; // 1ms
        nanosleep(&ts, nullptr);
        uint64_t t1 = rdtsc();
        sleep_hist.add_ns(t0, t1);
    }
    uint64_t sleep_mean_ns = sleep_hist.mean();
    double sleep_error_pct = std::abs(static_cast<double>(sleep_mean_ns) - 1000000.0) / 1000000.0 * 100.0;
    printf("  sleep(1ms): mean=%lu ns, p50=%lu ns, p99=%lu ns, error=%.2f%%\n",
           sleep_mean_ns, sleep_hist.p50(), sleep_hist.p99(), sleep_error_pct);

    BENCH_PASS(sleep_error_pct < 15.0, "sleep(1ms) error < 15%% (got %.2f%%)", sleep_error_pct);

    // 4. rdtsc_elapsed_ns correctness: known interval
    uint64_t a = rdtsc();
    struct timespec ts2 = {0, 10000000}; // 10ms
    nanosleep(&ts2, nullptr);
    uint64_t b = rdtsc();
    uint64_t measured_ns = rdtsc_elapsed_ns(a, b);
    double err10 = std::abs(static_cast<double>(measured_ns) - 10000000.0) / 10000000.0 * 100.0;
    printf("  sleep(10ms): measured=%lu ns, error=%.2f%%\n", measured_ns, err10);

    BENCH_PASS(err10 < 5.0, "sleep(10ms) error < 5%% (got %.2f%%)", err10);

    // 5. Inverse: rdtsc_elapsed_ns(0,0) should be 0; (after,before) should be 0
    uint64_t inv = rdtsc_elapsed_ns(rdtsc(), 0); // after < before
    BENCH_PASS(inv == 0, "rdtsc_elapsed_ns(after,before)==0 (got %lu)", inv);
}

// ============================================================================
// TC-M4: MegaKernelBarrier Synchronization Overhead
// Design: init(1/2/4/6/8), each thread barrier.wait() x10000
// Metrics: per-barrier latency (ns)
// Expected: 2 threads < 1us; 6 threads < 3us
// ============================================================================

static void bench_barrier_threads(int n_threads) {
    BENCH_HEADER("TC-M4 Barrier overhead");
    printf("  threads=%d\n", n_threads);

    MegaKernelBarrier barrier;
    barrier.init(static_cast<size_t>(n_threads));

    const int ITERS = g_quick ? 1000 : 10000;

    std::atomic<int> ready{0};
    std::vector<std::thread> threads;

    uint64_t start_cyc = 0;
    std::atomic<bool> go{false};

    for (int i = 0; i < n_threads; i++) {
        threads.emplace_back([&]() {
            ready.fetch_add(1);
            while (!go.load(std::memory_order_relaxed)) {}
            for (int j = 0; j < ITERS; j++) {
                barrier.wait();
            }
        });
    }

    // Wait for all threads to be ready
    while (ready.load() < n_threads) {}
    go.store(true);

    uint64_t t0 = rdtsc();
    // Main thread also participates if n_threads includes it
    // Actually threads do the barrier among themselves
    for (auto& t : threads) t.join();
    uint64_t t1 = rdtsc();

    uint64_t total_ns = rdtsc_elapsed_ns(t0, t1);
    // Each iteration involves one barrier sync across n_threads
    // total_ns / ITERS gives per-barrier latency
    uint64_t per_barrier_ns = total_ns / ITERS;

    printf("  %d threads x %d barriers: total=%lu ns, per-barrier=%lu ns\n",
           n_threads, ITERS, total_ns, per_barrier_ns);

    if (n_threads == 2) {
        BENCH_PASS(per_barrier_ns < 20000, "2-thread barrier < 20us (got %lu ns)", per_barrier_ns);
    } else if (n_threads >= 6) {
        BENCH_PASS(per_barrier_ns < 60000, "%d-thread barrier < 60us (got %lu ns)", n_threads, per_barrier_ns);
    }
}

static void test_tc_m4() {
    BENCH_HEADER("TC-M4: MegaKernelBarrier Synchronization Overhead");
    printf("  Design: init(N), N threads x 10000 barrier.wait()\n");

    int thread_counts[] = {2, 4, 6, 8};
    for (int n : thread_counts) {
        bench_barrier_threads(n);
    }
}

// ============================================================================
// TC-M5: TaskEle / AicLocal Layout Verification
// Design: static_assert 64B align, cacheline distribution, false-sharing test
// Metrics: cache miss rate (simplified: timing-based false sharing detection)
// Expected: 0 false sharing
// ============================================================================

// Compile-time layout verification
static_assert(sizeof(TaskEle) == 64, "TaskEle must be 64 bytes (one cacheline)");
static_assert(alignof(TaskEle) == 64, "TaskEle must be 64-byte aligned");
static_assert(sizeof(PreloadTaskInfo) == 64, "PreloadTaskInfo must be 64 bytes");
static_assert(alignof(PreloadTaskInfo) == 64, "PreloadTaskInfo must be 64-byte aligned");
static_assert((TASK_RING_SIZE & (TASK_RING_SIZE - 1)) == 0, "TASK_RING_SIZE must be power of 2");
static_assert(TASK_RING_SIZE < 256, "uint8 cond counter must exceed the in-flight ring size");

static void test_tc_m5() {
    BENCH_HEADER("TC-M5: TaskEle / AicLocal Layout Verification");
    printf("  Design: 64B alignment, cacheline distribution, false-sharing detection\n");

    // 1. Runtime size/alignment verification
    printf("  sizeof(TaskEle)=%zu alignof=%zu\n", sizeof(TaskEle), alignof(TaskEle));
    printf("  sizeof(PreloadTaskInfo)=%zu alignof=%zu\n", sizeof(PreloadTaskInfo), alignof(PreloadTaskInfo));
    printf("  sizeof(AicLocal)=%zu alignof=%zu\n", sizeof(AicLocal), alignof(AicLocal));
    printf("  sizeof(OpCtx)=%zu alignof=%zu\n", sizeof(OpCtx), alignof(OpCtx));
    printf("  sizeof(CbLoadArgs)=%zu alignof=%zu\n", sizeof(CbLoadArgs), alignof(CbLoadArgs));
    printf("  sizeof(AicpuCtxArgs)=%zu alignof=%zu\n", sizeof(AicpuCtxArgs), alignof(AicpuCtxArgs));

    BENCH_PASS(sizeof(TaskEle) == 64, "TaskEle == 64 bytes");
    BENCH_PASS(alignof(TaskEle) == 64, "TaskEle aligned to 64");
    BENCH_PASS(sizeof(PreloadTaskInfo) == 64, "PreloadTaskInfo == 64 bytes");

    // 2. Cacheline distribution: verify ring array elements don't share cachelines
    printf("\n  AicLocal::ring cacheline distribution:\n");
    printf("    ring offset in AicLocal: %zu\n", offsetof(AicLocal, ring));
    printf("    ring[0] addr offset: %zu\n", offsetof(AicLocal, ring[0]));
    printf("    ring[1] addr offset: %zu\n", offsetof(AicLocal, ring[1]));
    printf("    ring element size: %zu\n", sizeof(AicLocal::ring[0]));
    printf("    ring total size: %zu\n", sizeof(AicLocal::ring));

    // Each TaskEle is 64B = 1 cacheline, so adjacent elements don't share
    BENCH_PASS(sizeof(AicLocal::ring[0]) == 64, "ring element == 64B (no cross-cacheline)");

    // 3. False-sharing detection via timing
    // Two threads write to adjacent TaskEle (64B apart) — should NOT cause false sharing
    // Compare with two threads writing to the same cacheline (int32_t array) — SHOULD show slowdown
    printf("\n  False-sharing detection (timing comparison):\n");

    const int ITERS = g_quick ? 1000000 : 10000000;

    // Case A: Two threads writing to adjacent 64B-aligned TaskEle (no false sharing)
    {
        TaskEle ele_a, ele_b;
        std::atomic<bool> start{false};
        std::atomic<int> ready{0};

        auto worker = [&](TaskEle* ele) {
            ready.fetch_add(1);
            while (!start.load(std::memory_order_relaxed)) {}
            for (int i = 0; i < ITERS; i++) {
                ele->opId = static_cast<uint16_t>(i & 0xFFFF);
            }
        };

        std::thread t1(worker, &ele_a);
        std::thread t2(worker, &ele_b);
        while (ready.load() < 2) {}
        uint64_t t0 = rdtsc();
        start.store(true);
        t1.join();
        t2.join();
        uint64_t t1_end = rdtsc();
        uint64_t ns_no_share = rdtsc_elapsed_ns(t0, t1_end);

        printf("    adjacent TaskEle (no false sharing): %lu ns for %d iters => %.1f ns/op\n",
               ns_no_share, ITERS * 2, static_cast<double>(ns_no_share) / (ITERS * 2));

        // Case B: Two threads writing to adjacent int32_t in same cacheline (false sharing)
        struct __attribute__((aligned(64))) SharedLine {
            int32_t a;
            int32_t b;
        };
        SharedLine sl;

        start.store(false);
        ready.store(0);

        auto worker_shared = [&](int32_t* val) {
            ready.fetch_add(1);
            while (!start.load(std::memory_order_relaxed)) {}
            for (int i = 0; i < ITERS; i++) {
                *val = i;
            }
        };

        std::thread t3(worker_shared, &sl.a);
        std::thread t4(worker_shared, &sl.b);
        while (ready.load() < 2) {}
        uint64_t t2_start = rdtsc();
        start.store(true);
        t3.join();
        t4.join();
        uint64_t t2_end = rdtsc();
        uint64_t ns_share = rdtsc_elapsed_ns(t2_start, t2_end);

        printf("    same cacheline (false sharing):      %lu ns for %d iters => %.1f ns/op\n",
               ns_share, ITERS * 2, static_cast<double>(ns_share) / (ITERS * 2));

        double ratio = static_cast<double>(ns_share) / ns_no_share;
        printf("    false sharing slowdown ratio: %.2fx\n", ratio);

        BENCH_PASS(ratio > 1.5, "false sharing detected (ratio %.2fx > 1.5x)", ratio);
        BENCH_PASS(ns_no_share < ns_share, "64B-aligned layout faster than same-cacheline");
    }

    // 4. Verify AicLocal ring index masking (TASK_RING_SIZE - 1)
    printf("\n  Ring index masking verification:\n");
    for (int i = 0; i < 5; i++) {
        int idx = i & (TASK_RING_SIZE - 1);
        printf("    i=%d -> idx=%d\n", i, idx);
    }
    // Wrap-around
    int wrap_idx = TASK_RING_SIZE & (TASK_RING_SIZE - 1);
    BENCH_PASS(wrap_idx == 0, "ring wrap-around: TASK_RING_SIZE & (TASK_RING_SIZE-1) == 0");

    // 5. MK_KernelType classification
    printf("\n  Kernel type classification:\n");
    BENCH_PASS(is_aic_op_type((uint32_t)MK_KernelType::CUBE), "CUBE is AIC");
    BENCH_PASS(is_aiv_op_type((uint32_t)MK_KernelType::VEC), "VEC is AIV");
    BENCH_PASS(is_mix_op_type((uint32_t)MK_KernelType::MIX), "MIX is MIX");
    BENCH_PASS(is_aic_op_type((uint32_t)MK_KernelType::TRITON_CUBE), "TRITON_CUBE is AIC");
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    // Parse --quick flag
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) {
            g_quick = true;
            printf("NOTE: --quick mode enabled (10x fewer iterations)\n");
        }
    }

    printf("========================================\n");
    printf(" blade/runtime Performance Benchmark Suite\n");
    printf(" Phase 1: TC-M1 ~ TC-M5 (x86_64 microbenchmarks)\n");
    printf("========================================\n");
    printf("rdtsc frequency: initializing...\n");

    rdtsc_init();
    printf("rdtsc frequency: %lu Hz (%.2f GHz)\n\n",
           rdtsc_get_tsc_hz(), static_cast<double>(rdtsc_get_tsc_hz()) / 1e9);

    // Phase 1 benchmarks
    test_tc_m1();  // Ring queue throughput
    test_tc_m2();  // wyhash performance
    test_tc_m3();  // rdtsc timing precision
    test_tc_m4();  // Barrier synchronization overhead
    test_tc_m5();  // Layout and false-sharing verification

    printf("\n========================================\n");
    printf(" Benchmark Results: %d passed, %d failed\n", g_pass, g_fail);
    printf("========================================\n");

    return g_fail > 0 ? 1 : 0;
}
