#pragma once

#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <iostream>
#include <fstream>

#include "fp16_t.h"
using fp16_t = op::fp16_t;
using std::to_string;
using std::string;

template <typename T>
inline void fill_random(std::vector<T> &data, float low = 0.0f, float high = 1.0f){
    // for (auto& v : data) {
    //     float r = low + (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)) * (high - low);
    //     v = static_cast<T>(r);
    // }
}

inline bool readFile(const string &filePath, void *buffer, size_t bufferSize){
    if(buffer == nullptr){
        fprintf(stderr, "Read file %s failed. Buffer is nullptr.\n", filePath.c_str());
        return false;
    }
    std::ifstream fd(filePath, std::ios::binary);
    if(!fd){
        fprintf(stderr, "Open file %s failed.\n", filePath.c_str());
        return false;
    }

    fd.seekg(0, std::ios::end);
    size_t size = fd.tellg();
    if(size == 0){
        fprintf(stderr, "File size of %s is 0.\n", filePath.c_str());
        return false;
    }
    if(size > bufferSize){
        fprintf(stderr, "File size of %s is larger than buffer size.\n", filePath.c_str());
        return false;
    }
    fd.seekg(0, std::ios::beg);
    fd.read(static_cast<char*>(buffer), size);
    return true;
}

inline void report_time_stats(const std::vector<double>& time_list,
                              int M = -1, int N = -1, int K = -1,
                              const std::string& tag = "Mega") {
    auto n = time_list.size();
    if (n == 0) {
        std::cerr << "time_list is empty!" << std::endl;
        return;
    }

    double sum  = std::accumulate(time_list.begin(), time_list.end(), 0.0);
    double avg  = sum / n;
    double minv = *std::min_element(time_list.begin(), time_list.end());
    double maxv = *std::max_element(time_list.begin(), time_list.end());

    // statistics
    std::vector<double> sorted = time_list;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double p) {
        double idx = p * (sorted.size() - 1);
        size_t lo = static_cast<size_t>(idx);
        size_t hi = std::min(lo + 1, sorted.size() - 1);
        double w = idx - lo;
        return sorted[lo] * (1.0 - w) + sorted[hi] * w;
    };

    double p50 = pct(0.50);
    double p90 = pct(0.90);
    double p99 = pct(0.99);

    // print
    std::cout << "\n=== Performance Report: " << tag << " ===\n";
    if (M > 0 && N > 0 && K > 0) {
        std::cout << "Matrix size: M=" << M << " N=" << N << " K=" << K << "\n";
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << std::left << std::setw(12) << "Iterations" << ": " << n    << "\n";
    std::cout << std::left << std::setw(12) << "Min"        << ": " << minv << " ms\n";
    std::cout << std::left << std::setw(12) << "P50"        << ": " << p50  << " ms\n";
    std::cout << std::left << std::setw(12) << "Average"    << ": " << avg  << " ms\n";
    std::cout << std::left << std::setw(12) << "P90"        << ": " << p90  << " ms\n";
    std::cout << std::left << std::setw(12) << "P99"        << ": " << p99  << " ms\n";
    std::cout << std::left << std::setw(12) << "Max"        << ": " << maxv << " ms\n";
    std::cout << "=====================================\n\n";
}

template <typename TA, typename TB, typename TC>
inline bool check_gemm_sampled(const std::vector<TA>& A,
                               const std::vector<TB>& B,
                               const std::vector<TC>& C,
                               int M, int N, int K,
                               int stride_i = 16, int stride_j = 16,
                               float rtol = 1.0f/256.0f,
                               int max_report = 10,
                               const std::string& tag = "GEMM") {
    if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("M/N/K must be > 0");
    if (stride_i <= 0 || stride_j <= 0) throw std::invalid_argument("stride_i/stride_j must be > 0");
    if (A.size() != static_cast<size_t>(M) * K)   throw std::invalid_argument("A size mismatch");
    if (B.size() != static_cast<size_t>(K) * N)   throw std::invalid_argument("B size mismatch");
    if (C.size() != static_cast<size_t>(M) * N)   throw std::invalid_argument("C size mismatch");

    // compute the row and col index
    std::vector<int> row_idx, col_idx;
    for (int i = 0; i < M; i += stride_i) row_idx.push_back(i);
    if (row_idx.back() != M - 1) row_idx.push_back(M - 1);
    for (int j = 0; j < N; j += stride_j) col_idx.push_back(j);
    if (col_idx.back() != N - 1) col_idx.push_back(N - 1);

    auto as_float = [](auto v) { return static_cast<float>(v); };

    bool ok = true;
    int reported = 0;
    long long checked = 0;

    for (int i : row_idx) {
        for (int j : col_idx) {
            float ref = 0.0f;
            // compute golden values
            for (int k = 0; k < K; ++k) {
                ref += as_float(A[static_cast<size_t>(i) * K + k]) * as_float(B[static_cast<size_t>(k) * N + j]);
            }

            size_t idxC = static_cast<size_t>(i) * N + j;
            float got = as_float(C[idxC]);
            float err = std::abs(got - ref);
            float tol = rtol * std::abs(ref);
            if (err > tol) {
                ok = false;
                if (reported < max_report) {
                    std::cout << "[" << tag << "] Mismatch at ("
                              << i << "," << j << ") idx=" << idxC
                              << "  got=" << got
                              << "  ref=" << ref
                              << "  |diff|=" << err
                              << "  tol=" << tol << "\n";
                }
                ++reported;
            }
            ++checked;
        }
    }

    std::cout << "[" << tag << "] "
              << "M=" << M << " N=" << N << " K=" << K
              << "  stride_i=" << stride_i << " stride_j=" << stride_j
              << "  checked=" << checked
              << "  errcnt=" << reported
              << "  result=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}