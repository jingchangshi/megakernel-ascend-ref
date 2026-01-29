#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <set>

#include "nlohmann/json.hpp"

struct TraceEvent {
    std::string cat;   // "aicpu_op" / "aic_op" / "aiv_op"
    std::string name;  // Prepare / FirstCB / Work / QuitLoop / "<op>_<tile>"
    double ts = 0.0;
    double dur = 0.0;
    int64_t tid = 0;
};

struct TileShapeStats {
    // 每个线程的平均值：tid -> {prepare, firstcb, work, quit}
    std::unordered_map<int64_t, std::array<double, 4>> thread_avgs;
    // 每个线程的 pq_span 平均值：tid -> pq_span_avg
    std::unordered_map<int64_t, double> thread_pq_span_avg;
    // 每个 op 的 tile dur 极值（跨所有线程，统计范围=该 tileshape 的“正式 Work 窗口并集”）
    std::unordered_map<int, std::pair<double,double>> op_tile_dur_extremes; // {opId -> {minTileDur, maxTileDur}}
    // 在每个 repeat 的 workloop 窗口内 (last_tile_ts - first_tile_ts) 的平均值
    double last_first_tile_span_avg = 0.0;
    // 在每个 repeat 的 workloop 窗口内每个op的平均持续时间
    std::unordered_map<int, double> op_durs;
    // 每个 op 的 tile dur 平均值和中位数（跨所有线程，统计范围=该 tileshape 的“正式 Work 窗口并集”）
    std::unordered_map<int, std::pair<double,double>> op_tile_dur_avg_median; // {opId -> {avgTileDur, medianTileDur}}
};

struct ShapeStats {
    std::vector<TileShapeStats> tiles;
};

class TraceAnalyzer {
public:
    TraceAnalyzer(int warmup, int repeats, const std::vector<int>& tiles_per_shape)
        : warmup_(warmup), repeats_(repeats), k_per_shape_(tiles_per_shape)
    {
        if (warmup_ < 0 || repeats_ <= 0)
            throw std::invalid_argument("warmup>=0, repeats>0");
        if (k_per_shape_.empty())
            throw std::invalid_argument("tiles_per_shape must be non-empty");
        for (auto k : k_per_shape_) {
            if (k <= 0) throw std::invalid_argument("tiles_per_shape elements must be > 0");
        }
    }

    // === JSON 读取 ===
    void loadFromFile(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open file: " + path);
        nlohmann::json j; ifs >> j;
        loadFromJson(j);
    }

    void loadFromJson(const nlohmann::json& j) {
        prepare_by_tid_.clear();
        firstcb_by_tid_.clear();
        work_by_tid_.clear();
        quitloop_by_tid_.clear();
        tiles_.clear();

        if (!j.is_array()) throw std::runtime_error("Top-level JSON must be array.");
        for (const auto& e : j) {
            if (!e.contains("cat") || !e.contains("name") || !e.contains("ts") || !e.contains("dur"))
                continue;
            TraceEvent ev;
            ev.cat  = e.value("cat", "");
            ev.name = e.value("name", "");
            ev.ts   = e.value("ts", 0.0);
            ev.dur  = e.value("dur", 0.0);
            if (e.contains("tid")) {
                if (e["tid"].is_number_integer()) ev.tid = e["tid"].get<int64_t>();
                else if (e["tid"].is_string())    ev.tid = std::stoll(e["tid"].get<std::string>());
            }

            if (ev.cat == "aicpu_op") {
                if      (ev.name == "prepare")  prepare_by_tid_[ev.tid].push_back(ev);
                else if (ev.name == "firstCB")  firstcb_by_tid_[ev.tid].push_back(ev);
                else if (ev.name == "work")     work_by_tid_[ev.tid].push_back(ev);
                else if (ev.name == "quitLoop") quitloop_by_tid_[ev.tid].push_back(ev);
            } else {
                tiles_.push_back(ev);
            }
        }

        auto by_ts = [](const TraceEvent& a, const TraceEvent& b){ return a.ts < b.ts; };
        for (auto& kv : prepare_by_tid_)  std::sort(kv.second.begin(), kv.second.end(), by_ts);
        for (auto& kv : firstcb_by_tid_)  std::sort(kv.second.begin(), kv.second.end(), by_ts);
        for (auto& kv : work_by_tid_)     std::sort(kv.second.begin(), kv.second.end(), by_ts);
        for (auto& kv : quitloop_by_tid_) std::sort(kv.second.begin(), kv.second.end(), by_ts);
        std::sort(tiles_.begin(), tiles_.end(), by_ts);
    }

    void analyze() {
        results_.clear();

        if (work_by_tid_.empty()) return;

        const int n_shapes = static_cast<int>(k_per_shape_.size());
        if (n_shapes <= 0) return;

        results_.reserve(n_shapes);

        for (int s = 0; s < n_shapes; ++s) {
            ShapeStats shape;
            const int k_this_shape = k_per_shape_[s];
            shape.tiles.resize(k_this_shape);

            for (int t = 0; t < k_this_shape; ++t) {
                TileShapeStats ts;
                const size_t base = shapeBaseIndex(s) + warmup_ + t * repeats_;

                // 每个线程一套平均值 + 每线程 pq_span
                for (const auto& kv : work_by_tid_) {
                    int64_t tid = kv.first;
                    const auto& prep  = getVec(prepare_by_tid_,  tid);
                    const auto& fcb   = getVec(firstcb_by_tid_,  tid);
                    const auto& work  = getVec(work_by_tid_,     tid);
                    const auto& quit  = getVec(quitloop_by_tid_, tid);

                    if (base + static_cast<size_t>(repeats_) > prep.size() ||
                        base + static_cast<size_t>(repeats_) > fcb.size()  ||
                        base + static_cast<size_t>(repeats_) > work.size() ||
                        base + static_cast<size_t>(repeats_) > quit.size()) {
                        continue; // 该线程数据不足，跳过
                    }

                    std::array<double, 4> arr{};
                    arr[0] = avgDur(prep, base, repeats_);
                    arr[1] = avgDur(fcb,  base, repeats_);
                    arr[2] = avgDur(work, base, repeats_);
                    arr[3] = avgDur(quit, base, repeats_);
                    ts.thread_avgs[tid] = arr;

                    double pq = spanAvgPrepareToQuit(prep, quit, base, repeats_);
                    ts.thread_pq_span_avg[tid] = pq;
                }

                // 构建该 tileshape 的正式 firstcb+work 窗口并集（所有线程）
                std::vector<std::pair<double,double>> windows;
                windows.reserve(repeats_ * work_by_tid_.size() * 2);
                // 为 last_first_span_avg 准备的每个 repeat 的 firstcb+work 窗口集合
                std::vector<std::vector<std::pair<double,double>>> rep_firstcb_work_windows(repeats_);
                for (const auto& kv : work_by_tid_) {
                    const auto& wv = kv.second;
                    if (base + static_cast<size_t>(repeats_) > wv.size()) continue;
                    for (int r = 0; r < repeats_; ++r) {
                        const auto& w = wv[base + r];
                        windows.emplace_back(w.ts, w.ts + w.dur);
                        rep_firstcb_work_windows[r].emplace_back(w.ts, w.ts + w.dur);
                    }
                }
                for (const auto& kv : firstcb_by_tid_) {
                    const auto& fv = kv.second;
                    if (base + static_cast<size_t>(repeats_) > fv.size()) continue;
                    for (int r = 0; r < repeats_; ++r) {
                        const auto& f = fv[base + r];
                        windows.emplace_back(f.ts, f.ts + f.dur);
                        rep_firstcb_work_windows[r].emplace_back(f.ts, f.ts + f.dur);
                    }
                }

                // 扫描 aic_op tiles
                // 1. 落在windows内的，按op统计min/max
                // 2. 收集落在windows内的tile
                std::unordered_map<int, std::vector<double>> tiles_in_windows_all_ops; 
                for (const auto& tile : tiles_) {
                    if (!inAnyWindow(tile.ts, windows)) continue;
                    int opId;
                    if (!parseOpId(tile.name, opId)) continue;

                    // 收集在windows里的所有tile
                    tiles_in_windows_all_ops[opId].push_back(tile.dur);

                    auto& mm = ts.op_tile_dur_extremes[opId];
                    if (mm.first == 0.0 && mm.second == 0.0) {
                        mm.first = tile.dur;
                        mm.second = tile.dur;
                    } else {
                        if (tile.dur < mm.first)  mm.first  = tile.dur;
                        if (tile.dur > mm.second) mm.second = tile.dur;
                    }
                }

                // 落在windows内的，按op统计dur平均值和中位数
                for (auto &tiles_in_windows : tiles_in_windows_all_ops) {
                    // 为收集到的在windows里的所有tile在opId内部升序排序，为中位数计算做准备
                    std::sort(tiles_in_windows.second.begin(), tiles_in_windows.second.end());

                    auto tile_count = tiles_in_windows.second.size();

                    // 求平均值
                    ts.op_tile_dur_avg_median[tiles_in_windows.first].first = std::accumulate(
                        tiles_in_windows.second.begin(), tiles_in_windows.second.end(), 0.0
                    ) / tile_count;

                    // 求中位数
                    ts.op_tile_dur_avg_median[tiles_in_windows.first].second = (
                        (tiles_in_windows.second.size() % 2 == 0) ?
                        (tiles_in_windows.second[tile_count / 2 - 1] + tiles_in_windows.second[tile_count / 2]) / 2.0 :
                        tiles_in_windows.second[tile_count / 2]
                    );
                }

                // 计算 last_first_tile_span_avg：
                // 对每个 repeat r，找出落在 rep_firstcb_work_windows[r] 的所有 tile 的最小 ts 和最大 ts，
                // 取 (max_ts - min_ts)；对可得的 r 求平均。
                double sum_span = 0.0;
                int span_cnt = 0;
                for (int r = 0; r < repeats_; ++r) {
                    const auto& rw = rep_firstcb_work_windows[r];
                    if (rw.empty()) continue;

                    double min_ts = std::numeric_limits<double>::infinity();
                    double max_ts = -std::numeric_limits<double>::infinity();
                    bool has_tile = false;

                    for (const auto& tile : tiles_) {
                        if (!inAnyWindow(tile.ts, rw)) continue;
                        has_tile = true;
                        if (tile.ts < min_ts) min_ts = tile.ts;
                        if (tile.ts > max_ts) max_ts = tile.ts;
                    }

                    if (has_tile) {
                        sum_span += (max_ts - min_ts);
                        ++span_cnt;
                    }
                }
                ts.last_first_tile_span_avg = (span_cnt > 0) ? (sum_span / static_cast<double>(span_cnt)) : 0.0;

                // 计算repeat_个区间内每个op的平均持续时间
                std::unordered_map<int, double> op_sum_durs;
                for (int r = 0; r < repeats_; ++r) {
                    const auto& rw = rep_firstcb_work_windows[r];
                    if (rw.empty()) continue;

                    std::unordered_map<int, std::pair<double,double>> ops_ts_end; // 辅助计算变量 
                                                                                 // {opId -> {minTileTs, maxTileEnd}}

                    for (const auto& tile : tiles_) {
                        if (!inAnyWindow(tile.ts, rw)) continue;

                        // 计算一个repeat区间里每个op的开始时间和结束时间
                        int opId;
                        if (!parseOpId(tile.name, opId)) continue;
                        auto& mm = ops_ts_end[opId];
                        if (mm.first == 0.0 && mm.second == 0.0) {
                            mm.first = tile.ts;
                            mm.second = tile.ts + tile.dur;
                        } else {
                            if (tile.ts < mm.first)  mm.first  = tile.ts;
                            if (tile.ts + tile.dur > mm.second) mm.second = tile.ts + tile.dur;
                        }
                    }     

                    // 计算一个repeat区间里每个op的持续时间
                    for (const auto &op_ts_end : ops_ts_end) {
                        int opId = op_ts_end.first;
                        op_sum_durs[opId] += op_ts_end.second.second - op_ts_end.second.first;
                    }                                                            
                }

                // 计算repeat_个区间内每个op的平均持续时间
                for (const auto &op_sum_dur : op_sum_durs) {
                    int opId = op_sum_dur.first;
                    ts.op_durs[opId] = op_sum_dur.second / static_cast<double>(repeats_);
                }

                shape.tiles[t] = std::move(ts);
            }

            results_.push_back(std::move(shape));
        }
    }

    void dumpToCsv(const std::string& csvPath,
                   const std::string& shapeHeader,
                   const std::vector<std::vector<uint64_t>>& shapeCombinations,
                   const std::vector<std::vector<std::vector<uint64_t>>>& executedTileShapesPerShape)
    {
        if (results_.size() != shapeCombinations.size()) {
            std::ostringstream oss;
            oss << "shapeCombinations size " << shapeCombinations.size()
                << " mismatch with analyzed shapes " << results_.size();
            throw std::runtime_error(oss.str());
        }
        if (executedTileShapesPerShape.size() != shapeCombinations.size())
            throw std::runtime_error("executedTileShapesPerShape size mismatch with shapeCombinations");

        for (size_t i = 0; i < results_.size(); ++i) {
            if (results_[i].tiles.size() != executedTileShapesPerShape[i].size())
                throw std::runtime_error("executedTileShapesPerShape size mismatch with analyzed tiles");
        }

        std::ofstream ofs(csvPath);
        if (!ofs.is_open()) throw std::runtime_error("Cannot open csv: " + csvPath);

        // 线程 id 列表（升序），用于固定列顺序
        std::vector<int64_t> tids;
        tids.reserve(work_by_tid_.size());
        for (const auto& kv : work_by_tid_) tids.push_back(kv.first);
        std::sort(tids.begin(), tids.end());

        // 动态收集全局 opId（所有 shape × tileshape 的 union），升序
        std::set<int> opIds;
        for (const auto& shape : results_) {
            for (const auto& ts : shape.tiles) {
                for (const auto& kv : ts.op_tile_dur_extremes) {
                    opIds.insert(kv.first);
                }
            }
        }

        ofs << shapeHeader;
        for (auto tid : tids) {
            ofs << ",total time(us) t" << tid
                << ",prepare(us) t" << tid
                << ",first callback(us) t" << tid
                << ",workloop(us) t" << tid
                << ",quit(us) t" << tid;
        }
        for (int opId : opIds) {
            ofs << ",time(us) op" << opId;
        }
        for (int opId : opIds) {
            ofs << ",longest tile(us) op" << opId
                << ",shortest tile(us) op" << opId;
        }
        for (int opId : opIds) {
            ofs << ",avg tile(us) op" << opId
                << ",median tile(us) op" << opId;
        }
        ofs << ",last tile - first tile(us)\n";

        for (size_t s = 0; s < results_.size(); ++s) {
            const auto& shape = shapeCombinations[s];
            for (size_t t = 0; t < results_[s].tiles.size(); ++t) {
                const auto& tileShape = executedTileShapesPerShape[s][t];
                const auto& ts = results_[s].tiles[t];

                // shape + tileshape 基本参数
                bool first = true;
                for (auto v : shape) { ofs << (first ? "" : ",") << v; first = false; }
                for (auto v : tileShape) { ofs << "," << v; }

                // 总时间 + 每线程四项均值
                for (auto tid : tids) {
                    auto it0 = ts.thread_pq_span_avg.find(tid);
                    if (it0 == ts.thread_pq_span_avg.end()) {
                        ofs << ",,"; // 无数据留空
                    } else {
                        const auto& total_time = it0->second;
                        ofs << "," << total_time;
                    }

                    auto it1 = ts.thread_avgs.find(tid);
                    if (it1 == ts.thread_avgs.end()) {
                        ofs << ",,,,"; // 无数据留空
                    } else {
                        const auto& arr = it1->second; // {prep,fcb,work,quit}
                        ofs << "," << arr[0] << "," << arr[1] << "," << arr[2] << "," << arr[3];
                    }
                }

                // 每个op的持续时间
                for (int opId : opIds) {
                    auto it = ts.op_durs.find(opId);
                    if (it == ts.op_durs.end()) {
                        ofs << ",0";
                    } else {
                        ofs << "," << it->second;
                    }
                }

                // 动态写每个 op 的 tile 极值（按 opId 升序；顺序：max, min）
                for (int opId : opIds) {
                    auto it = ts.op_tile_dur_extremes.find(opId);
                    if (it == ts.op_tile_dur_extremes.end()) {
                        ofs << ",0,0";
                    } else {
                        const auto& mm = it->second; // {min, max}
                        ofs << "," << mm.second      // 最长（max）
                            << "," << mm.first;      // 最短（min）
                    }
                }
                
                // 每个op的dur平均值和中位数
                for (int opId : opIds) {
                    auto it = ts.op_tile_dur_avg_median.find(opId);
                    if (it == ts.op_tile_dur_avg_median.end()) {
                        ofs << ",0,0";
                    } else {
                        const auto& avg_median_dur = it->second; // {avg, median}
                        ofs << "," << avg_median_dur.first       // 平均值（avg）
                            << "," << avg_median_dur.second;     // 中位数（median）
                    }
                }

                // 写 last tile - first tile
                ofs << "," << ts.last_first_tile_span_avg << "\n";
            }
        }

        ofs.close();
        std::cout << "CSV written: " << csvPath << std::endl;
    }

private:
    int warmup_;
    int repeats_;

    // ✅改：每个shape的tile数量（可变）
    std::vector<int> k_per_shape_;

    std::unordered_map<int64_t, std::vector<TraceEvent>> prepare_by_tid_;
    std::unordered_map<int64_t, std::vector<TraceEvent>> firstcb_by_tid_;
    std::unordered_map<int64_t, std::vector<TraceEvent>> work_by_tid_;
    std::unordered_map<int64_t, std::vector<TraceEvent>> quitloop_by_tid_;
    std::vector<TraceEvent> tiles_;
    std::vector<ShapeStats> results_;

    static const std::vector<TraceEvent>& getVec(const std::unordered_map<int64_t, std::vector<TraceEvent>>& mp, int64_t tid) {
        static const std::vector<TraceEvent> empty;
        auto it = mp.find(tid);
        return it == mp.end() ? empty : it->second;
    }

    // ✅改：shapeSpan / shapeBaseIndex 按前缀和计算
    size_t shapeSpan(int s) const { return static_cast<size_t>(warmup_ + k_per_shape_[s] * repeats_); }

    size_t shapeBaseIndex(int s) const {
        size_t base = 0;
        for (int i = 0; i < s; ++i) base += shapeSpan(i);
        return base;
    }

    static double avgDur(const std::vector<TraceEvent>& v, size_t base, int count) {
        if (base + static_cast<size_t>(count) > v.size()) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < count; ++i) {
            sum += v[base + i].dur;
        }
        return sum / static_cast<double>(count);
    }

    static double spanAvgPrepareToQuit(const std::vector<TraceEvent>& prep,
                                       const std::vector<TraceEvent>& quit,
                                       size_t base, int count) {
        if (base + static_cast<size_t>(count) > prep.size() || base + static_cast<size_t>(count) > quit.size()) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < count; ++i) {
            sum += (quit[base + i].ts + quit[base + i].dur) - prep[base + i].ts;
        }
        return sum / static_cast<double>(count);
    }

    // ✅保留：computeNumShapes 不再用于推断shape数量，但不删除（避免不必要改动）
    int computeNumShapes(const std::vector<TraceEvent>& prep,
                         const std::vector<TraceEvent>& fcb,
                         const std::vector<TraceEvent>& work,
                         const std::vector<TraceEvent>& quit) const {
        (void)prep; (void)fcb; (void)work; (void)quit;
        return 0;
    }

    static bool inAnyWindow(double ts, const std::vector<std::pair<double,double>>& wins) {
        for (const auto& w : wins)
            if (ts >= w.first && ts < w.second)
                return true;
        return false;
    }

    static bool parseOpId(const std::string& name, int& opIdOut) {
        auto pos = name.find('_');
        if (pos == std::string::npos) return false;
        try { opIdOut = std::stoi(name.substr(0, pos)); return true; }
        catch (...) { return false; }
    }
};
