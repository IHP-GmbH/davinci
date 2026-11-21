/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

// Drivers of the polygon distance checks: data preparation (de-duplication,
// grouping per polygon, widening and flipping to clockwise orientation, bounding
// boxes), the global grids, the threaded subject blocks and the assembly of the
// result. The per-subject pipeline is in pipeline.cpp; single pairs are decided by the
// pair rules (pair_rules.hpp) only.

#include "checks/distance_checks.hpp"

#include "checks/dedup.hpp"
#include "checks/rect_filter.hpp"
#include "bridge/box_grid.hpp"
#include <map>
#include "checks/grid.hpp"
#include "checks/lane/lane.hpp"
#include "checks/parallel.hpp"
#include "checks/pipeline.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <parallel/algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace davinci::checks {

namespace {
using namespace detail;

// ------------------------------------------------------------------ telemetry

// DAVINCI_DISTANCE_ENGINE_DEBUG=1 prints one line per phase with elapsed time and RSS;
// DAVINCI_DISTANCE_ENGINE_DEBUG_MIN_EDGES keeps small checks quiet in full-deck traces.
void process_memory_mb(double& rss, double& hwm) {
    rss = hwm = std::nan("");
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return;
    }
    char line[256];
    long rss_kb = -1, hwm_kb = -1;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            rss_kb = std::atol(line + 6);
        } else if (std::strncmp(line, "VmHWM:", 6) == 0) {
            hwm_kb = std::atol(line + 6);
        }
        if (rss_kb >= 0 && hwm_kb >= 0) {
            break;
        }
    }
    std::fclose(f);
    if (rss_kb >= 0) rss = static_cast<double>(rss_kb) / 1024.0;
    if (hwm_kb >= 0) hwm = static_cast<double>(hwm_kb) / 1024.0;
}

class Clock {
public:
    Clock() : start_(std::chrono::steady_clock::now()) {}
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }
    void restart() { start_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point start_;
};

class DebugLog {
public:
    explicit DebugLog(bool enabled) : enabled_(enabled) {}
    bool enabled() const { return enabled_; }
    // `details` is a preformatted " key=value ..." tail.
    void line(const char* phase, const Clock& since, const std::string& details = std::string()) const {
        if (!enabled_) {
            return;
        }
        double rss, hwm;
        process_memory_mb(rss, hwm);
        std::printf("[DISTANCE-ENGINE] phase=%s elapsed=%.3fs rss_mb=%.1f hwm_mb=%.1f%s\n", phase,
                    since.seconds(), rss, hwm, details.c_str());
        std::fflush(stdout);
    }

private:
    bool enabled_;
};

std::string kv(const char* key, long long v) { return std::string(" ") + key + "=" + std::to_string(v); }
std::string kvs(const char* key, const char* v) { return std::string(" ") + key + "=" + v; }
std::string kvf(const char* key, double v, const char* fmt = "%.1f") {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v);
    return std::string(" ") + key + "=" + buf;
}

// ------------------------------------------------------------------ preparation

// One layer after de-duplication and grouping: edges clockwise, CSR
// offsets per polygon, polygon bounding boxes and the polygon ids of the groups.
struct Grouped {
    RawVector<Edge> e;
    std::vector<i64> off{0};
    RawVector<BBox> bb;
    RawVector<i64> group_ids;
    i64 groups() const { return static_cast<i64>(off.size()) - 1; }
    Polys view() const { return Polys{e.data(), off.data(), bb.data(), groups()}; }
};

template <class C>
inline i64 at(const C* p, i64 i, int c) {
    return static_cast<i64>(p[4 * i + c]);
}

// Drops exact duplicate edge rows (merged semantics for the duplicate-input case:
// joined overlapping selections repeat whole polygons / edges, whose coincident copies
// would otherwise shield real violation pairs). Keeps the first occurrence, preserving
// order. With `with_ids` the polygon id is part of the row, so coincident edges of
// different property-bearing bodies stay.
template <class C, class I>
struct Deduped {
    std::vector<C> edges;
    std::vector<I> ids;
    const C* ep = nullptr;
    const I* ip = nullptr;
    i64 n = 0;
};

template <class C, class I>
void dedup_exact_edges(const C* edges, const I* ids, i64 n, bool with_ids, int threads,
                       Deduped<C, I>& out, i64& n_dup) {
    out.ep = edges;
    out.ip = ids;
    out.n = n;
    n_dup = 0;
    if (n == 0) {
        return;
    }
    auto hash = [&](i64 i) {
        std::uint64_t h = kFnvOffset;
        for (int c = 0; c < 4; ++c) {
            h = (h ^ static_cast<std::uint64_t>(static_cast<i64>(edges[4 * i + c]))) * kFnvPrime;
        }
        if (with_ids) {
            h = (h ^ static_cast<std::uint64_t>(static_cast<i64>(ids[i]))) * kFnvPrime;
        }
        return h;
    };
    auto same = [&](i64 j, i64 i) {
        if (with_ids && ids[j] != ids[i]) {
            return false;
        }
        return edges[4 * j] == edges[4 * i] && edges[4 * j + 1] == edges[4 * i + 1] &&
               edges[4 * j + 2] == edges[4 * i + 2] && edges[4 * j + 3] == edges[4 * i + 3];
    };
    std::vector<std::uint8_t> keep;
    n_dup = dedup_keep_mask(n, hash, same, threads, keep);
    if (n_dup == 0) {
        return;
    }
    const i64 m = n - n_dup;
    out.edges.resize(static_cast<std::size_t>(m) * 4);
    out.ids.resize(static_cast<std::size_t>(m));
    i64 w = 0;
    for (i64 i = 0; i < n; ++i) {
        if (!keep[static_cast<std::size_t>(i)]) {
            continue;
        }
        std::memcpy(&out.edges[static_cast<std::size_t>(w) * 4], edges + 4 * i, 4 * sizeof(C));
        out.ids[static_cast<std::size_t>(w)] = ids[i];
        ++w;
    }
    out.ep = out.edges.data();
    out.ip = out.ids.data();
    out.n = m;
}

// Whether the polygon ids never decrease (the extraction emits edges grouped per polygon).
template <class I>
bool ids_are_sorted(const I* pid, i64 n, int threads) {
    if (threads <= 1) {
        for (i64 i = 1; i < n; ++i) {
            if (pid[i] < pid[i - 1]) return false;
        }
        return true;
    }
    std::atomic<bool> ok{true};
#pragma omp parallel for num_threads(threads) schedule(static, 1)
    for (int t = 0; t < threads; ++t) {
        const i64 lo = std::max<i64>(1, n * t / threads), hi = n * (t + 1) / threads;
        for (i64 i = lo; i < hi && ok.load(std::memory_order_relaxed); ++i) {
            if (pid[i] < pid[i - 1]) {
                ok.store(false, std::memory_order_relaxed);
            }
        }
    }
    return ok.load();
}

// The row order that sorts the rows by polygon id, ties in row order (a stable argsort). When the
// id range fits 32 bits the sort is a threaded sort of 64-bit keys (id - min) << 32 | row, which
// are all distinct, so the result is the stable order whatever the thread count.
template <class I>
void stable_order_by_id(const I* pid, i64 n, int threads, RawVector<std::uint32_t>& order) {
    order.resize(static_cast<std::size_t>(n));
    I lo = pid[0], hi = pid[0];
    for (i64 i = 1; i < n; ++i) {
        if (pid[i] < lo) lo = pid[i];
        if (pid[i] > hi) hi = pid[i];
    }
    const bool fits = n < (static_cast<i64>(1) << 32) &&
                      static_cast<unsigned __int128>(static_cast<__int128>(hi) - static_cast<__int128>(lo)) <
                          (static_cast<unsigned __int128>(1) << 32);
    if (!fits) {
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::uint32_t a, std::uint32_t b) { return pid[a] < pid[b]; });
        return;
    }
    RawVector<std::uint64_t> keys(static_cast<std::size_t>(n));
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (i64 i = 0; i < n; ++i) {
        keys[static_cast<std::size_t>(i)] =
            (static_cast<std::uint64_t>(static_cast<__int128>(pid[i]) - static_cast<__int128>(lo)) << 32) |
            static_cast<std::uint64_t>(i);
    }
    if (threads > 1) {
        __gnu_parallel::sort(keys.begin(), keys.end(), __gnu_parallel::parallel_tag(static_cast<unsigned>(threads)));
    } else {
        std::sort(keys.begin(), keys.end());
    }
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (i64 k = 0; k < n; ++k) {
        order[static_cast<std::size_t>(k)] = static_cast<std::uint32_t>(keys[static_cast<std::size_t>(k)]);
    }
}

// Group offsets of an already-sorted id array: a group starts wherever the id changes.
template <class I>
void offsets_sorted(const I* pid, i64 n, int threads, std::vector<i64>& offsets) {
    // starts[t + 1]: the group starts inside chunk t (row 0 always starts one)
    std::vector<i64> starts(static_cast<std::size_t>(threads) + 1, 0);
#pragma omp parallel for num_threads(threads) schedule(static, 1) if (threads > 1)
    for (int t = 0; t < threads; ++t) {
        const i64 lo = n * t / threads, hi = n * (t + 1) / threads;
        i64 c = 0;
        for (i64 i = lo; i < hi; ++i) {
            if (i == 0 || pid[i] != pid[i - 1]) ++c;
        }
        starts[static_cast<std::size_t>(t) + 1] = c;
    }
    for (int t = 0; t < threads; ++t) starts[static_cast<std::size_t>(t) + 1] += starts[static_cast<std::size_t>(t)];
    const i64 m = starts[static_cast<std::size_t>(threads)];
    offsets.resize(static_cast<std::size_t>(m) + 1);
#pragma omp parallel for num_threads(threads) schedule(static, 1) if (threads > 1)
    for (int t = 0; t < threads; ++t) {
        const i64 lo = n * t / threads, hi = n * (t + 1) / threads;
        i64 k = starts[static_cast<std::size_t>(t)];
        for (i64 i = lo; i < hi; ++i) {
            if (i == 0 || pid[i] != pid[i - 1]) offsets[static_cast<std::size_t>(k++)] = i;
        }
    }
    offsets[static_cast<std::size_t>(m)] = n;
}

// Widens a private contiguous range of polygon groups to int64, optionally flipping them
// to clockwise orientation (and restoring its contour traversal order), and takes the
// polygon bounding boxes.
template <class C>
void widen_flip_bbox_groups(const C* src, Edge* e, BBox* bb, const i64* off, i64 g_lo, i64 g_hi,
                            bool flip) {
    for (i64 g = g_lo; g < g_hi; ++g) {
        const i64 lo = off[g];
        const i64 hi = off[g + 1];
        i64 bxlo = at(src, lo, 0);
        i64 bylo = at(src, lo, 1);
        i64 bxhi = bxlo;
        i64 byhi = bylo;
        if (flip) {
            i64 run_lo = lo;
            while (run_lo < hi) {
                i64 run_hi = run_lo;
                i64 best = run_lo;
                i64 best_x = at(src, best, 2);
                i64 best_y = at(src, best, 3);
                while (true) {
                    i64 x1 = at(src, run_hi, 0);
                    i64 y1 = at(src, run_hi, 1);
                    i64 x2 = at(src, run_hi, 2);
                    i64 y2 = at(src, run_hi, 3);
                    // Flipping makes the source endpoint the output start. On a tie, the
                    // later row is first after contour reversal.
                    if (y2 < best_y || (y2 == best_y && x2 <= best_x)) {
                        best = run_hi;
                        best_x = x2;
                        best_y = y2;
                    }
                    i64 xlo = x1 < x2 ? x1 : x2;
                    i64 xhi = x2 > x1 ? x2 : x1;
                    i64 ylo = y1 < y2 ? y1 : y2;
                    i64 yhi = y2 > y1 ? y2 : y1;
                    if (xlo < bxlo) bxlo = xlo;
                    if (xhi > bxhi) bxhi = xhi;
                    if (ylo < bylo) bylo = ylo;
                    if (yhi > byhi) byhi = yhi;
                    if (run_hi + 1 >= hi || src[4 * run_hi + 2] != src[4 * (run_hi + 1)] ||
                        src[4 * run_hi + 3] != src[4 * (run_hi + 1) + 1]) {
                        break;
                    }
                    ++run_hi;
                }
                const i64 run_end = run_hi + 1;
                i64 src_idx = best;
                for (i64 out_idx = run_lo; out_idx < run_end; ++out_idx) {
                    e[out_idx] = {at(src, src_idx, 2), at(src, src_idx, 3), at(src, src_idx, 0),
                                  at(src, src_idx, 1)};
                    --src_idx;
                    if (src_idx < run_lo) {
                        src_idx = run_end - 1;
                    }
                }
                run_lo = run_end;
            }
        } else {
            for (i64 i = lo; i < hi; ++i) {
                i64 x1 = at(src, i, 0);
                i64 y1 = at(src, i, 1);
                i64 x2 = at(src, i, 2);
                i64 y2 = at(src, i, 3);
                e[i] = {x1, y1, x2, y2};
                i64 xlo = x1 < x2 ? x1 : x2;
                i64 xhi = x2 > x1 ? x2 : x1;
                i64 ylo = y1 < y2 ? y1 : y2;
                i64 yhi = y2 > y1 ? y2 : y1;
                if (xlo < bxlo) bxlo = xlo;
                if (xhi > bxhi) bxhi = xhi;
                if (ylo < bylo) bylo = ylo;
                if (yhi > byhi) byhi = yhi;
            }
        }
        bb[g] = {bxlo, bylo, bxhi, byhi};
    }
}

// Sorts edges by polygon id (stable), computes the group offsets, widens (and flips) the
// edges and takes the polygon bounding boxes. Edge streams from the extraction are
// already grouped per polygon, so the common case skips the sort and the gather.
template <class C, class I>
void group_edges(const C* edges, const I* pid, i64 n, bool flip, int threads, Grouped& out) {
    out.e.clear();
    out.off.assign(1, 0);
    out.bb.clear();
    out.group_ids.clear();
    if (n == 0) {
        return;
    }
    const int passes = threads_for(n, static_cast<i64>(1) << 17, threads);
    const bool sorted = ids_are_sorted(pid, n, passes);
    std::vector<C> sorted_edges;
    std::vector<I> sorted_ids;
    const C* src = edges;
    const I* ids = pid;
    if (!sorted) {
        RawVector<std::uint32_t> order;
        stable_order_by_id(pid, n, passes, order);
        sorted_edges.resize(static_cast<std::size_t>(n) * 4);
        sorted_ids.resize(static_cast<std::size_t>(n));
#pragma omp parallel for num_threads(passes) schedule(static) if (passes > 1)
        for (i64 k = 0; k < n; ++k) {
            std::memcpy(&sorted_edges[static_cast<std::size_t>(k) * 4], edges + 4 * order[static_cast<std::size_t>(k)],
                        4 * sizeof(C));
            sorted_ids[static_cast<std::size_t>(k)] = pid[order[static_cast<std::size_t>(k)]];
        }
        src = sorted_edges.data();
        ids = sorted_ids.data();
    }
    offsets_sorted(ids, n, passes, out.off);
    const i64 m = static_cast<i64>(out.off.size()) - 1;
    out.e.resize(static_cast<std::size_t>(n));
    out.bb.resize(static_cast<std::size_t>(m));
    out.group_ids.resize(static_cast<std::size_t>(m));
    {
        const i64* off = out.off.data();
        i64* gid = out.group_ids.data();
#pragma omp parallel for num_threads(passes) schedule(static) if (passes > 1)
        for (i64 g = 0; g < m; ++g) {
            gid[g] = static_cast<i64>(ids[off[g]]);
        }
    }
    const int workers = threads_for(n, static_cast<i64>(1) << 16, threads);
    if (workers > 1 && m > 1) {
        // Large independent groups run on the workers; chunks of groups balance by count.
        const i64 chunk = std::max<i64>(1, m / (static_cast<i64>(workers) * 8));
        const i64 nchunk = (m + chunk - 1) / chunk;
        ErrorSink sink;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
        for (i64 ch = 0; ch < nchunk; ++ch) {
            sink.run([&] {
                widen_flip_bbox_groups(src, out.e.data(), out.bb.data(), out.off.data(), ch * chunk,
                                       std::min(m, (ch + 1) * chunk), flip);
            });
        }
        sink.rethrow();
    } else {
        widen_flip_bbox_groups(src, out.e.data(), out.bb.data(), out.off.data(), 0, m, flip);
    }
}

// Dedup + group of one side, dispatched on the width of its coordinates and ids.
// `orig_*` are what the caller passed (before de-duplication).
void prepare_side(const EdgeSpan& span, bool preserve_ids, bool flip, int threads, Grouped& out,
                  i64& n_before, i64& n_after, const DebugLog& dbg, const char* dedup_phase,
                  const char* group_phase) {
    n_before = span.n;
    Clock t;
    auto run = [&](auto ctag, auto itag) {
        using C = decltype(ctag);
        using I = decltype(itag);
        Deduped<C, I> dd;
        i64 n_dup = 0;
        dedup_exact_edges<C, I>(static_cast<const C*>(span.edges), static_cast<const I*>(span.poly_ids),
                                span.n, preserve_ids, threads, dd, n_dup);
        n_after = dd.n;
        if (dbg.enabled() && dedup_phase != nullptr) {
            dbg.line(dedup_phase, t, kv("before", n_before) + kv("after", n_after) + kv("removed", n_dup));
        }
        t.restart();
        group_edges<C, I>(dd.ep, dd.ip, dd.n, flip, threads, out);
        if (dbg.enabled() && group_phase != nullptr) {
            dbg.line(group_phase, t, kv("edges", static_cast<long long>(out.e.size())) +
                                         kv("groups", out.groups()));
        }
    };
    if (span.coords64) {
        if (span.ids64) run(std::int64_t{}, std::int64_t{});
        else run(std::int64_t{}, std::int32_t{});
    } else {
        if (span.ids64) run(std::int32_t{}, std::int64_t{});
        else run(std::int32_t{}, std::int32_t{});
    }
}


// Maps one property id per input edge to the engine's polygon groups: the property of the
// first edge (in input order) of each polygon.
template <class I>
void properties_for_group_ids_t(const I* pid, const std::int32_t* props, i64 n,
                                const RawVector<i64>& groups, std::vector<std::int32_t>& out) {
    out.clear();
    if (groups.empty()) {
        return;
    }
    // stable order by polygon id; the group property is that of the first edge of the id
    std::vector<std::uint32_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return pid[a] < pid[b]; });
    std::vector<i64> src_ids;
    std::vector<std::int32_t> src_props;
    for (i64 k = 0; k < n; ++k) {
        if (k == 0 || pid[order[k]] != pid[order[k - 1]]) {
            src_ids.push_back(static_cast<i64>(pid[order[k]]));
            src_props.push_back(props[order[k]]);
        }
    }
    out.reserve(groups.size());
    for (i64 g : groups) {
        auto it = std::lower_bound(src_ids.begin(), src_ids.end(), g);
        if (it == src_ids.end() || *it != g) {
            throw std::invalid_argument("property IDs do not cover every polygon group");
        }
        out.push_back(src_props[static_cast<std::size_t>(it - src_ids.begin())]);
    }
}

void properties_for_group_ids(const EdgeSpan& span, const RawVector<i64>& groups,
                              std::vector<std::int32_t>& out) {
    if (span.ids64) {
        properties_for_group_ids_t(static_cast<const std::int64_t*>(span.poly_ids), span.property_ids,
                                   span.n, groups, out);
    } else {
        properties_for_group_ids_t(static_cast<const std::int32_t*>(span.poly_ids), span.property_ids,
                                   span.n, groups, out);
    }
}

// ------------------------------------------------------------------ common helpers

// The pair rules' query of a check at the rule distance `d` (a whole number of dbu,
// require_distance), with or without the projection window.
PairQuery make_pair_query(const CheckOptions& o, double d, bool with_projection_window) {
    PairQuery q;
    q.first_faces = o.subject_faces;
    q.second_faces = o.partner_faces;
    q.distance = static_cast<std::int64_t>(d);
    q.metric = o.metric;
    q.angle_limit_deg = o.angle_limit_deg;
    if (with_projection_window) {
        q.min_projection = o.min_proj_dbu;
        q.max_projection = o.max_proj_dbu;
    }
    q.zero_distance = o.zero_distance;
    q.whole_edges = o.whole_edges;
    return q;
}

// The pipeline's parameters of a check whose pair rules are `rules` (kept alive by the
// caller for as long as the parameters are used).
PipelineParams make_params(const CheckOptions& o, const PairRules& rules) {
    PipelineParams pp;
    pp.return_edge_rows = o.negative || o.return_edge_ids;
    pp.rules = &rules;
    pp.d = static_cast<double>(rules.query().distance);
    pp.rule_reach = static_cast<i64>(std::llround(o.rule_dbu));
    if (o.order_frame_count < 1 || o.order_frame_count > 8) {
        throw std::invalid_argument("distance check: one to eight order frames");
    }
    pp.order_frame_count = o.order_frame_count;
    for (int k = 0; k < o.order_frame_count; ++k) {
        const int* m = o.order_frames[k];
        pp.order_frames[k] = OrderFrame{m[0], m[1], m[2], m[3]};
    }
    pp.different_polygons = o.different_polygons;
    pp.with_shielding = o.with_shielding;
    pp.near_edge_pools = o.near_edge_pools;
    pp.debug = o.debug;
    pp.team_min_candidates = o.team_min_candidates;
    pp.net_match = o.net_match;
    return pp;
}

// The net of every group of one side, `out[g] = span.polygon_nets[groups[g]]`: a group's
// id is the polygon id its edges carry (prepare_side keeps them under a net constraint).
// O(groups). Throws std::invalid_argument for an id the net array does not cover.
void nets_for_groups(const EdgeSpan& span, const RawVector<i64>& groups, std::vector<i64>& out) {
    out.resize(groups.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const i64 id = groups[g];
        if (id < 0 || id >= span.polygon_net_count) {
            throw std::invalid_argument("a net constraint needs the net of every polygon");
        }
        out[g] = span.polygon_nets[id];
    }
}

// Work of a check, in edges, for sizing the thread team of the subject blocks: the subject edges
// plus a quarter of the intruder edges (a subject's pool is the part of the intruders near it).
// A team is worth waking from this many edges per thread.
constexpr i64 kBlockGrain = 4096;

i64 block_work(const Grouped& subjects, const Grouped& intruders) {
    return static_cast<i64>(subjects.e.size()) + static_cast<i64>(intruders.e.size()) / 4;
}

// Subject block size: many more blocks than threads (64 per thread, one subject each when
// there are few), so a subject with a huge pool holds up one small block while the other
// threads take the rest (dynamic schedule).
i64 pick_block(i64 n_items, int threads) {
    if (threads <= 1) {
        return 4096;
    }
    i64 b = n_items / (static_cast<i64>(threads) * 64);
    if (b < 1) b = 1;
    if (b > 4096) b = 4096;
    return b;
}

// A contiguous range of subjects run as one unit: `team` > 1 marks a single subject big
// enough to be run by a thread team, 1 a block of ordinary subjects run by one thread.
struct SubjectSegment {
    i64 lo, hi;
    int team;
};

// A subject is run by a thread team only from this many edges, and only when it alone
// holds more than one thread's share of the check's subject edges: the team subjects run
// one after another once the blocks are done, so a medium subject is better off running
// beside the others on one thread.
constexpr i64 kTeamMinEdges = 16384;

// Cuts the subjects [0, n) into segments in subject order: ordinary subjects in blocks of
// at most `block`, and every subject big enough for a team (kTeamMinEdges, and more than
// total / threads edges) a segment of its own. With no big subject the segments are
// exactly the blocks run_blocks would make.
std::vector<SubjectSegment> plan_segments(const Polys& subj, i64 block, int threads) {
    std::vector<SubjectSegment> out;
    const i64 total = subj.n > 0 ? subj.off[subj.n] - subj.off[0] : 0;
    const i64 share = threads > 0 ? total / threads : total;
    i64 run_lo = 0;
    auto close_run = [&](i64 hi) {
        for (i64 lo = run_lo; lo < hi; lo += block) {
            out.push_back({lo, std::min(hi, lo + block), 1});
        }
    };
    for (i64 si = 0; si < subj.n; ++si) {
        const i64 edges = subj.off[si + 1] - subj.off[si];
        const bool big = threads > 1 && edges >= kTeamMinEdges && edges > share;
        const auto team = static_cast<int>(big ? team_size_for(edges, threads) : 1);
        if (team > 1) {
            close_run(si);
            out.push_back({si, si + 1, team});
            run_lo = si + 1;
        }
    }
    close_run(subj.n);
    return out;
}

// Runs every segment and leaves segment s's rows in outputs[s]: the ordinary segments
// first, in parallel on `block_threads` threads (dynamic schedule, run_one(lo, hi,
// scratch, out) per segment), then each big subject in turn on its own team
// (run_team(si, team_size, out), which uses all of `scratches`). Assembled in segment
// order the rows are the same for every thread count and schedule.
template <class RunOne, class RunTeam>
void run_segments(const std::vector<SubjectSegment>& segments, int block_threads,
                  std::vector<Scratch>& scratches, std::vector<std::vector<i64>>& outputs, RunOne run_one,
                  RunTeam run_team) {
    outputs.assign(segments.size(), {});
    std::vector<i64> ordinary;
    ordinary.reserve(segments.size());
    for (std::size_t s = 0; s < segments.size(); ++s) {
        if (segments[s].team <= 1) {
            ordinary.push_back(static_cast<i64>(s));
        }
    }
    const auto n_ordinary = static_cast<i64>(ordinary.size());
    ErrorSink sink;
    if (block_threads <= 1 || n_ordinary <= 1) {
        for (i64 k = 0; k < n_ordinary; ++k) {
            const auto s = static_cast<std::size_t>(ordinary[static_cast<std::size_t>(k)]);
            sink.run([&] { run_one(segments[s].lo, segments[s].hi, scratches[0], outputs[s]); });
        }
    } else {
#pragma omp parallel for num_threads(block_threads) schedule(dynamic, 1)
        for (i64 k = 0; k < n_ordinary; ++k) {
            const auto s = static_cast<std::size_t>(ordinary[static_cast<std::size_t>(k)]);
            sink.run([&] {
                run_one(segments[s].lo, segments[s].hi, scratches[static_cast<std::size_t>(omp_get_thread_num())],
                        outputs[s]);
            });
        }
    }
    sink.rethrow();
    for (std::size_t s = 0; s < segments.size(); ++s) {
        if (segments[s].team > 1) {
            run_team(segments[s].lo, segments[s].team, outputs[s]);
        }
    }
}

// Concatenates per-block buffers in block order into `out` (threaded copy) and frees them.
template <class T>
void concat_blocks(std::vector<std::vector<T>>& blocks, RawVector<T>& out, int threads, i64 leading = 0) {
    // `leading` values are left at the front of `out` for the caller to fill
    std::size_t total = static_cast<std::size_t>(leading);
    std::vector<std::size_t> start(blocks.size() + 1, 0);
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        start[b] = total;
        total += blocks[b].size();
    }
    start[blocks.size()] = total;
    out.resize(total);
    const i64 nb = static_cast<i64>(blocks.size());
    if (threads > 1 && total >= (static_cast<std::size_t>(1) << 18)) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
        for (i64 b = 0; b < nb; ++b) {
            if (!blocks[static_cast<std::size_t>(b)].empty()) {
                std::memcpy(out.data() + start[static_cast<std::size_t>(b)], blocks[static_cast<std::size_t>(b)].data(),
                            blocks[static_cast<std::size_t>(b)].size() * sizeof(T));
            }
            std::vector<T>().swap(blocks[static_cast<std::size_t>(b)]);
        }
    } else {
        for (i64 b = 0; b < nb; ++b) {
            if (!blocks[static_cast<std::size_t>(b)].empty()) {
                std::memcpy(out.data() + start[static_cast<std::size_t>(b)], blocks[static_cast<std::size_t>(b)].data(),
                            blocks[static_cast<std::size_t>(b)].size() * sizeof(T));
            }
            std::vector<T>().swap(blocks[static_cast<std::size_t>(b)]);
        }
    }
}

void polygon_bbox_grid(const Grouped& intr, double d_scope, int threads, Grid& grid);

struct DeviceRank {
    // The lane accepts fewer than 2^31 edges; local cell count is below 2^22.
    // Global subject-edge order already includes subject order, so no extra field.
    std::array<std::uint32_t, 3> key{};
    i64 row = 0;
};

// The subject counting pass already sorted the leading key. Workers radix-sort
// their segments while each subject's marker bytes are hot, then concatenate.
// Together these passes sort the complete delivery. Constant key bytes need no
// scatter. O(rows * key bytes); rank buffers are reused by each worker.
void sort_device_ranks(std::vector<DeviceRank>& ranks, std::vector<DeviceRank>& scratch) {
    const auto count = ranks.size();
    if (count < 2) return;
    scratch.resize(count);
    auto* source = ranks.data();
    auto* target = scratch.data();
    for (int field = 2; field >= 0; --field) {
        std::uint32_t different = 0;
        for (std::size_t row = 1; row < count; ++row) different |= source[row].key[field] ^ source[0].key[field];
        for (unsigned shift = 0; different; shift += 8, different >>= 8) {
            if (!(different & 255)) continue;
            std::array<std::size_t, 256> offsets{};
            for (std::size_t row = 0; row < count; ++row) ++offsets[(source[row].key[field] >> shift) & 255];
            std::size_t next = 0;
            for (auto& offset : offsets) { const auto size = offset; offset = next; next += size; }
            for (std::size_t row = 0; row < count; ++row)
                target[offsets[(source[row].key[field] >> shift) & 255]++] = source[row];
            std::swap(source, target);
        }
    }
    if (source != ranks.data()) ranks.swap(scratch);
}

// Group successful deliveries and order only device subjects using retained edge keys.
// CPU rows, complete hand-back and failed reads never enter the per-subject ordering.
// Return the exact number of invalid delivered rows; O(subjects + pool edges + rows).
i64 canonical_subject_rows(RawVector<i64>& values, const Grouped& grouped,
                           const PipelineParams& params, const lane::SelfAnswer& answer, int threads) {
    const i64 subjects = grouped.groups();
    const i64 rows = static_cast<i64>(values.size() / 10);
    if (answer.source_edges.size() != static_cast<std::size_t>(answer.row_count)) return answer.row_count;
    std::vector<i64> offsets(static_cast<std::size_t>(subjects) + 1, 0);
    i64 rejected = 0;
    for (i64 row = 0; row < rows; ++row) {
        const i64 subject = values[static_cast<std::size_t>(10 * row + 8)];
        if (subject < 0 || subject >= subjects ||
            (row < answer.row_count && answer.host_subjects[subject])) { ++rejected; continue; }
        ++offsets[static_cast<std::size_t>(subject) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<i64> next = offsets;
    std::vector<i64> permutation(static_cast<std::size_t>(rows));
    for (i64 row = 0; row < rows; ++row) {
        const i64 subject = values[10 * row + 8];
        if (subject >= 0 && subject < subjects &&
            !(row < answer.row_count && answer.host_subjects[subject]))
            permutation[next[subject]++] = row;
    }
    Grid grid;
    polygon_bbox_grid(grouped, params.d, threads, grid);
    RawVector<i64> ordered(values.size());
    const int workers = threads_for(rows, static_cast<i64>(1) << 14, threads);
    std::vector<std::vector<DeviceOrderRow>> scratch(static_cast<std::size_t>(workers));
    std::vector<Scratch> pools(static_cast<std::size_t>(workers));
    std::vector<std::vector<std::array<std::uint64_t, 3>>> keys(static_cast<std::size_t>(workers));
    std::vector<std::vector<DeviceRank>> ranks(static_cast<std::size_t>(workers)), rank_scratch(ranks.size());
    ErrorSink sink;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 64) reduction(+ : rejected) if (workers > 1)
    for (i64 subject = 0; subject < subjects; ++subject) {
        sink.run([&] {
            const i64 begin = offsets[subject], end = offsets[subject + 1];
            if (begin == end) return;
            if (answer.host_subjects[subject]) {
                for (i64 row = begin; row < end; ++row)
                    std::copy_n(values.data() + 10 * permutation[row], 10, ordered.data() + 10 * row);
                return;
            }
            auto& local = scratch[omp_get_thread_num()];
            local.resize(static_cast<std::size_t>(end - begin));
            for (i64 row = begin; row < end; ++row) {
                const i64 source = permutation[row];
                auto& out = local[row - begin];
                std::copy_n(values.data() + 10 * source, 10, out.begin());
                out[10] = answer.source_edges[source][0];
                out[11] = answer.source_edges[source][1];
            }
            auto& local_keys = keys[omp_get_thread_num()];
            local_keys.resize(local.size());
            rejected += key_device_subject(pools[omp_get_thread_num()], subject, grouped.view(), grid, params,
                                           local, local_keys.data());
            auto& local_ranks = ranks[omp_get_thread_num()];
            local_ranks.resize(local.size());
            for (i64 row = begin; row < end; ++row) {
                const auto& key = local_keys[row - begin];
                local_ranks[row - begin] = {{{static_cast<std::uint32_t>(key[0]), static_cast<std::uint32_t>(key[1]),
                                            static_cast<std::uint32_t>(key[2])}}, row - begin};
            }
            sort_device_ranks(local_ranks, rank_scratch[omp_get_thread_num()]);
            for (i64 row = begin; row < end; ++row)
                std::copy_n(local[local_ranks[row - begin].row].begin(), 10, ordered.data() + 10 * row);
        });
    }
    sink.rethrow();
    if (!rejected) values.swap(ordered);
    return rejected;
}

// Grid over the polygon bounding boxes of a single-layer check: ~1024 cells per axis,
// cells no smaller than the check range.
void polygon_bbox_grid(const Grouped& intr, double d_scope, int threads, Grid& grid) {
    const i64 n = intr.groups();
    if (n <= 0) {
        grid.reset_empty();
        return;
    }
    i64 gx0 = intr.bb[0].xlo, gy0 = intr.bb[0].ylo, gx1 = intr.bb[0].xhi, gy1 = intr.bb[0].yhi;
    for (i64 i = 1; i < n; ++i) {
        const BBox& b = intr.bb[static_cast<std::size_t>(i)];
        if (b.xlo < gx0) gx0 = b.xlo;
        if (b.ylo < gy0) gy0 = b.ylo;
        if (b.xhi > gx1) gx1 = b.xhi;
        if (b.yhi > gy1) gy1 = b.yhi;
    }
    require_grid_range(gx0, gy0, gx1, gy1);
    i64 span = imax(imax(gx1 - gx0, gy1 - gy0), 1);
    i64 cs = imax(imax(ceil_i64(static_cast<double>(span) / 1024.0), ceil_i64(d_scope)), 1);
    GridParams gp;
    gp.gx0 = gx0;
    gp.gy0 = gy0;
    gp.cs = cs;
    gp.nx = floordiv(gx1 - gx0, cs) + 1;
    gp.ny = floordiv(gy1 - gy0, cs) + 1;
    bbox_grid_build(intr.bb.data(), n, gp, grid, threads);
}

// The grids take ceil(d) as a 64-bit integer and the pair rules a whole number of dbu:
// reject a rule distance that is not finite, not far below 2^63, or not whole.
void require_distance(double d) {
    if (!std::isfinite(d) || std::fabs(d) > 2305843009213693952.0) {
        throw std::invalid_argument("distance checks: the rule distance must be finite and at most 2^61 dbu");
    }
    if (std::floor(d) != d) {
        throw std::invalid_argument("distance checks: the rule distance must be a whole number of dbu");
    }
}

// The facing sides of a check as two letters for the debug lines: M material, E empty.
std::string facing_word(const CheckOptions& o) {
    std::string w;
    w += o.subject_faces == FacingSide::Material ? 'M' : 'E';
    w += o.partner_faces == FacingSide::Material ? 'M' : 'E';
    return w;
}

void check_property_arguments(const CheckOptions& o, const EdgeSpan& subject, const EdgeSpan& intruder) {
    if (o.net_match != NetMatch::Any) {
        if (o.pool == POOL_INTRA) {
            throw std::invalid_argument("a net constraint needs a pool of other polygons (self or two-layer)");
        }
        if (o.different_properties) {
            throw std::invalid_argument("a net constraint and different-property visibility are exclusive");
        }
        // an empty side has nothing to carry nets (and an empty std::vector's data() is null)
        const bool two_layer = o.pool == POOL_TWO_LAYER;
        if ((subject.n > 0 && subject.polygon_nets == nullptr) ||
            (two_layer && intruder.n > 0 && intruder.polygon_nets == nullptr)) {
            throw std::invalid_argument("a net constraint needs the polygon nets of every side");
        }
    }
    if (!o.different_properties) {
        return;
    }
    if (o.pool != POOL_TWO_LAYER) {
        throw std::invalid_argument("different-property visibility requires a two-layer check");
    }
    // an empty side has nothing to carry properties (and an empty std::vector's data() is null)
    if ((subject.n > 0 && subject.property_ids == nullptr) ||
        (intruder.n > 0 && intruder.property_ids == nullptr)) {
        throw std::invalid_argument("different-property visibility requires both property arrays");
    }
}

// THE DEVICE LANE of a self-pool check (checks/lane/lane.hpp): the grouped subject edges
// go to the device, which builds its own edge grid, answers every subject polygon it can
// decide and names the ones it hands back (`answer.host_subjects`). True when the lane
// answered; false when it declined (not configured, outside its window or budget, a
// device error), and the CPU pipeline then answers every subject.
bool run_device_lane(const Grouped& sg, const PairQuery& q, const CheckOptions& o, lane::SelfAnswer& answer,
                     const DebugLog& dbg) {
    static_assert(sizeof(Edge) == sizeof(lane::EdgeRow) && sizeof(BBox) == sizeof(lane::Box),
                  "the lane reads the grouped edges and boxes in place");
    Clock t;
    lane::SelfCheck job;
    job.edges = reinterpret_cast<const lane::EdgeRow*>(sg.e.data());
    job.edge_count = static_cast<i64>(sg.e.size());
    job.offsets = sg.off.data();
    job.boxes = reinterpret_cast<const lane::Box*>(sg.bb.data());
    job.polygons = sg.groups();
    job.first_faces = static_cast<int>(q.first_faces);
    job.second_faces = static_cast<int>(q.second_faces);
    job.metric = static_cast<int>(q.metric);
    job.zero_distance = static_cast<int>(q.zero_distance);
    job.angle_limit_deg = q.angle_limit_deg;
    job.distance = q.distance;
    job.min_projection = q.min_projection;
    job.max_projection = q.max_projection;
    job.whole_edges = q.whole_edges;
    job.different_polygons = o.different_polygons;
    job.with_shielding = o.with_shielding;
    job.rule_reach = static_cast<i64>(std::llround(o.rule_dbu));
    job.budget_bytes = o.lane_budget_bytes;
    job.run_key = {o.different_polygons ? 1u : 0u, o.lane_layers[0], o.lane_layers[1]};
    std::string why;
    const bool answered = lane::run_self_check(job, answer, why);
    dbg.line("device_lane", t,
             kv("answered", answered ? 1 : 0) + kv("rows", static_cast<long long>(answer.row_count)) +
                 kv("host_subjects", answer.host_subject_count) + kv("ordered", answer.ordered_records) +
                 kvf("prepare_s", answer.prepare_s, "%.4f") + kvf("upload_s", answer.upload_s, "%.4f") +
                 kvf("grid_s", answer.grid_s, "%.4f") +
                 kv("pass0_rounds", answer.pass0_rounds) + kvf("pairs_s", answer.pairs_s, "%.4f") +
                 kvf("shields_s", answer.shields_s, "%.4f") + kvf("download_s", answer.download_s, "%.4f") +
                 (answered ? std::string() : " reason=" + why));
    return answered;
}

}  // namespace

using namespace detail;

bool distance_debug_enabled(std::int64_t edge_count) {
    const char* raw = std::getenv("DAVINCI_DISTANCE_ENGINE_DEBUG");
    if (raw == nullptr) {
        return false;
    }
    std::string v(raw);
    // strip and lower-case the switch's value
    std::size_t b = v.find_first_not_of(" \t\r\n");
    std::size_t e = v.find_last_not_of(" \t\r\n");
    v = b == std::string::npos ? std::string() : v.substr(b, e - b + 1);
    for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (v.empty() || v == "0" || v == "false" || v == "off" || v == "no") {
        return false;
    }
    long long minimum = 0;
    if (const char* m = std::getenv("DAVINCI_DISTANCE_ENGINE_DEBUG_MIN_EDGES")) {
        char* end = nullptr;
        long long parsed = std::strtoll(m, &end, 10);
        if (end != m) minimum = parsed;
    }
    if (minimum < 0) minimum = 0;
    return edge_count >= minimum;
}

namespace {
bool same_edge(const Edge& a, const Edge& b) { return rect_key(a) == rect_key(b); }
Edge marker_edge(const i64* r) { return {r[0], r[1], r[2], r[3]}; }
bridge::GridBox rect_box(const Edge& e, i64 grow = 0) {
    return {std::min(e.x1, e.x2) - grow, std::min(e.y1, e.y2) - grow,
            std::max(e.x1, e.x2) + grow, std::max(e.y1, e.y2) + grow};
}

// Filter before output assembly; all marker/owner storage is proportional to
// the markers, and the grouped subject offsets already belong to the check.
void filter_rect_rows(RawVector<i64>& rows, const Grouped& sg, unsigned modes, bool whole, bool edge_ids) {
    const i64 n = rows.size() / 10;
    auto marker = [&](i64 m) { return marker_edge(rows.data() + 10 * m); };
    auto owner = [&](i64 r) { return std::upper_bound(sg.off.begin(), sg.off.end(), r) - sg.off.begin() - 1; };
    auto row = [&](i64 m) -> i64 {
        const i64 p = edge_ids ? owner(rows[10 * m + 8]) : rows[10 * m + 8];
        const i64 lo = sg.off[p], hi = sg.off[p + 1];
        if (hi - lo != 4) return -1;
        for (i64 r = lo; r < hi; ++r) if (same_edge(marker(m), sg.e[r])) return r;
        return -1;
    };
    const auto keep = rect_keep(sg.e.size(), n, modes, whole,
        [&](i64 r) { return sg.e[r]; }, owner, [](i64) { return true; },
        [](i64) { return 0; }, marker, row, [](i64) { return 0; });
    i64 w = 0;
    for (i64 m = 0; m < n; ++m) {
        if (!keep[m]) continue;
        if (w != m) std::copy_n(rows.data() + 10 * m, 10, rows.data() + 10 * w);
        ++w;
    }
    rows.resize(10 * w);
}

struct NegativePseudo { Edge e; i64 owner; bool partner; };
// Negative output subtracts direct violation pieces and unshielded connector
// interactions, then emits each remaining subject piece with its reverse.
void negative_rows(RawVector<i64>& rows, const Grouped& sg, const Grouped& ig,
                   const PairRules& rules, const CheckOptions& o) {
    std::map<i64, std::vector<Edge>> cuts;
    std::vector<NegativePseudo> pseudo;
    const bool two = o.pool == POOL_TWO_LAYER;
    const bool anti = o.subject_faces == o.partner_faces;
    for (i64 m = 0; m < static_cast<i64>(rows.size() / 10); ++m) {
        o.cancel.checkpoint();
        const i64* r = rows.data() + 10 * m;
        const i64 i = r[8], j = r[9];
        const i64 subject_owner = std::upper_bound(sg.off.begin(), sg.off.end(), i) - sg.off.begin() - 1;
        const i64 partner_owner = std::upper_bound(ig.off.begin(), ig.off.end(), j) - ig.off.begin() - 1;
        const Edge a = marker_edge(r), b = marker_edge(r + 4);
        cuts[i].push_back(a);
        if (!two) cuts[j].push_back(b);
        const Edge connectors[2] = {
            {a.x1, a.y1, anti ? b.x2 : b.x1, anti ? b.y2 : b.y1},
            {anti ? b.x1 : b.x2, anti ? b.y1 : b.y2, a.x2, a.y2}};
        for (const auto& e : connectors) {
            if (e.x1 == e.x2 && e.y1 == e.y2) continue;
            pseudo.push_back({e, subject_owner, false});
            if (two || subject_owner != partner_owner) pseudo.push_back({e, partner_owner, two});
        }
    }
    std::vector<bridge::GridBox> pb;
    const i64 grow = std::max<i64>(static_cast<i64>(o.rule_dbu) - 1, 0);
    for (const auto& p : pseudo) pb.push_back(rect_box(p.e, grow));
    std::unique_ptr<bridge::BoxGrid> grid;
    if (bridge::box_grid_fits(pb.size())) grid = std::make_unique<bridge::BoxGrid>(std::move(pb));
    std::vector<bridge::GridBox> ib;
    if (two) for (i64 p = 0; p < ig.groups(); ++p) {
        const auto b = ig.bb[p];
        ib.push_back({b.xlo, b.ylo, b.xhi, b.yhi});
    }
    std::unique_ptr<bridge::BoxGrid> partner_grid;
    if (two && bridge::box_grid_fits(ib.size())) partner_grid = std::make_unique<bridge::BoxGrid>(std::move(ib));
    RawVector<i64> out;
    for (i64 p = 0; p < sg.groups(); ++p) {
        o.cancel.checkpoint();
        if (two && o.drop_lonely) {
            const auto b = sg.bb[p];
            const bridge::GridBox query{b.xlo - grow, b.ylo - grow, b.xhi + grow, b.yhi + grow};
            bool engaged = false;
            if (partner_grid) partner_grid->for_each_meeting(query, [&](auto) { engaged = true; return false; });
            else for (i64 q = 0; q < ig.groups(); ++q) {
                const auto v = ig.bb[q];
                engaged |= bridge::grid_boxes_meet(query, {v.xlo, v.ylo, v.xhi, v.yhi});
            }
            if (!engaged) continue;
        }
        for (i64 r = sg.off[p]; r < sg.off[p + 1]; ++r) {
            const Edge e = sg.e[r];
            const auto query = rect_box(e);
            auto visit = [&](std::size_t k) {
                const auto& ps = pseudo[k];
                if (two ? !ps.partner : o.pool == POOL_INTRA ? ps.owner != p : o.different_polygons && ps.owner == p) return true;
                Marker m;
                // A subject real edge is always the first (layer-zero) edge.
                if (rules.find_marker(e, ps.e, m)) cuts[r].push_back(m.first);
                return true;
            };
            if (grid) grid->for_each_meeting(query, visit);
            else for (std::size_t k = 0; k < pseudo.size(); ++k)
                if (bridge::grid_boxes_meet(query, rect_box(pseudo[k].e, grow))) visit(k);
            const bool x = std::abs(e.x2 - e.x1) >= std::abs(e.y2 - e.y1);
            const i64 sign = (x ? e.x2 - e.x1 : e.y2 - e.y1) < 0 ? -1 : 1;
            auto param = [&](i64 px, i64 py) { return sign * (x ? px : py); };
            struct Event { i64 at, delta, x, y; };
            std::vector<Event> events;
            const i64 start = param(e.x1, e.y1), end = param(e.x2, e.y2);
            auto found = cuts.find(r);
            if (found != cuts.end()) for (auto c : found->second) {
                i64 a = param(c.x1, c.y1), b = param(c.x2, c.y2);
                if (b < a) { std::swap(a, b); std::swap(c.x1, c.x2); std::swap(c.y1, c.y2); }
                if (a < start) { a = start; c.x1 = e.x1; c.y1 = e.y1; }
                if (b > end) { b = end; c.x2 = e.x2; c.y2 = e.y2; }
                if (a < b) { events.push_back({a, 1, c.x1, c.y1}); events.push_back({b, -1, c.x2, c.y2}); }
            }
            std::stable_sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
                return a.at < b.at || (a.at == b.at && a.delta > b.delta);
            });
            i64 last = start, lx = e.x1, ly = e.y1, depth = 0;
            auto emit = [&](i64 bx, i64 by) {
                const i64 record[10] = {lx, ly, bx, by, bx, by, lx, ly, p, p};
                out.insert(out.end(), record, record + 10);
            };
            for (const auto& ev : events) {
                if (!depth && last < ev.at) emit(ev.x, ev.y);
                depth += ev.delta;
                last = ev.at; lx = ev.x; ly = ev.y;
            }
            if (last < end || start == end) emit(e.x2, e.y2);
        }
    }
    rows = std::move(out);
}
}  // namespace

// ====================================================================== positive

// Poll at subject boundaries, using the existing worker exception sink.
void positive_check_pairs(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                          const CheckOptions& o, PositiveResult& result) {
    o.cancel.checkpoint();
    double d;
    if (op == CompareOp::Lt) {
        d = o.rule_dbu;
    } else if (op == CompareOp::Le) {
        d = o.rule_dbu + o.one_dbu;
    } else {
        throw std::invalid_argument("positive_check_pairs op must be '<' or '<='");
    }
    require_distance(d);
    check_property_arguments(o, subject, intruder);
    result = PositiveResult();

    const int T = resolve_threads(o.threads);
    const PairRules rules(make_pair_query(o, d, true));
    PipelineParams pp = make_params(o, rules);
    const DebugLog dbg(o.debug);
    Clock total;
    const lane::RunKey run_key{o.different_polygons ? 1u : 0u, o.lane_layers[0], o.lane_layers[1]};
    dbg.line("start", total,
             kvs("op", op == CompareOp::Lt ? "<" : "<=") + kvs("faces", facing_word(o).c_str()) +
                 kv("pool", o.pool) + kvf("distance_dbu", d, "%.6g") +
                 kv("subject_edges", subject.n) + kv("intruder_edges", intruder.n) +
                 kv("threads", T));

    const bool by_net = o.net_match != NetMatch::Any;
    const bool preserve_ids = o.return_source_ids || o.different_properties || by_net || o.rect_modes || o.negative;
    Grouped sg;
    i64 s_before = 0, s_after = 0;
    prepare_side(subject, preserve_ids, true, T, sg, s_before, s_after, dbg, "subject_dedup",
                 "subject_group");
    if (s_after == 0) {
        dbg.line("complete", total, kv("result_rows", 0) + kvs("reason", "empty_subject"));
        return;
    }
    std::vector<std::int32_t> subject_props, intruder_props;
    if (o.different_properties) {
        properties_for_group_ids(subject, sg.group_ids, subject_props);
    }

    Grouped ig_store;
    const Grouped* ig = &sg;
    if (o.pool == POOL_TWO_LAYER) {
        i64 i_before = 0, i_after = 0;
        prepare_side(intruder, preserve_ids, true, T, ig_store, i_before, i_after, dbg,
                     "intruder_dedup", "intruder_group");
        if (i_after == 0 && !(o.negative && !o.drop_lonely)) {
            dbg.line("complete", total, kv("result_rows", 0) + kvs("reason", "empty_intruder"));
            return;
        }
        ig = &ig_store;
        if (o.different_properties) {
            properties_for_group_ids(intruder, ig_store.group_ids, intruder_props);
        }
    }
    const Polys subj = sg.view();
    const Polys intr = ig->view();

    // the net of every group, read from its polygon id: 8 B per polygon of each side
    std::vector<i64> subject_nets, intruder_nets;
    if (by_net) {
        nets_for_groups(subject, sg.group_ids, subject_nets);
        pp.subject_nets = subject_nets.data();
        pp.intruder_nets = pp.subject_nets;
        if (o.pool == POOL_TWO_LAYER) {
            nets_for_groups(intruder, ig_store.group_ids, intruder_nets);
            pp.intruder_nets = intruder_nets.data();
        }
    }

    o.cancel.checkpoint();
    std::vector<std::vector<i64>> blocks;
    std::vector<Scratch> scratches(static_cast<std::size_t>(T));
    // the device lane's answer (a self-pool check only): its rows stay in the lane's pinned
    // buffer until they are widened into `merged` below
    lane::SelfAnswer lane_answer;
    bool lane_answered = false;
    Clock kernel;

    if (o.pool == POOL_TWO_LAYER && intr.n > 0) {
        // global intruder-edge grid + subject blocks: no per-candidate polygon rescans
        RawVector<std::int32_t> owners(ig->e.size());
        {
            const i64 g_n = ig->groups();
            const int Tg = threads_for(static_cast<i64>(ig->e.size()), static_cast<i64>(1) << 17, T);
            ErrorSink sink;
#pragma omp parallel for num_threads(Tg) schedule(static) if (Tg > 1)
            for (i64 g = 0; g < g_n; ++g) {
                sink.run([&] {
                    for (i64 j = ig->off[static_cast<std::size_t>(g)]; j < ig->off[static_cast<std::size_t>(g) + 1]; ++j)
                        owners[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(g);
                });
            }
            sink.rethrow();
        }
        Grid egrid;
        {
            const i64 ne = static_cast<i64>(ig->e.size());
            const i64* ier = reinterpret_cast<const i64*>(ig->e.data());
            GridParams gp = edge_grid_params<i64>(ier, ne, d, T);
            edge_grid_build<i64>(ier, ne, gp, egrid, T);
        }
        dbg.line("intruder_grid", kernel,
                 kv("cells", static_cast<long long>(egrid.counts.size()) - 1) +
                     kv("items", static_cast<long long>(egrid.items.size())) + kv("cell_size", egrid.g.cs) +
                     kv("nx", egrid.g.nx) + kv("ny", egrid.g.ny));
        kernel.restart();

        const int Tk = threads_for(block_work(sg, *ig), kBlockGrain, T);
        const i64 block = pick_block(subj.n, Tk);
        run_segments(
            plan_segments(subj, block, o.split_big_subjects ? Tk : 1), Tk, scratches, blocks,
            [&](i64 lo, i64 hi, Scratch& sc, std::vector<i64>& out) {
                for (i64 si = lo; si < hi; ++si) {
                    o.cancel.checkpoint();
                    subject_run_pairs_edge_grid(sc, si, subj, ig->e.data(), owners.data(), subject_props.data(),
                                                intruder_props.data(), o.different_properties, egrid, pp, out);
                }
            },
            [&](i64 si, int team, std::vector<i64>& out) {
                o.cancel.checkpoint();
                subject_run_pairs_edge_grid_team(scratches, team, si, subj, ig->e.data(), owners.data(),
                                                 subject_props.data(), intruder_props.data(),
                                                 o.different_properties, egrid, pp, out);
            });
    }
    // THE CPU PIPELINE of a self or own-polygon check, over the subjects `only` marks (every
    // subject when null), into `blocks`
    auto run_cpu_pipeline = [&](const std::uint8_t* only) {
        if (scratches.empty()) {
            scratches.resize(static_cast<std::size_t>(T));
        }
        Grid bgrid;
        if (o.pool == POOL_SELF) {
            polygon_bbox_grid(*ig, d, T, bgrid);
        } else {
            // POOL_INTRA only compares edges within each subject polygon: no inter-polygon grid
            bgrid.reset_empty();
        }
        const int Tk = threads_for(block_work(sg, *ig), kBlockGrain, T);
        const i64 block = pick_block(subj.n, Tk);
        run_segments(
            plan_segments(subj, block, o.split_big_subjects ? Tk : 1), Tk, scratches, blocks,
            [&](i64 lo, i64 hi, Scratch& sc, std::vector<i64>& out) {
                for (i64 si = lo; si < hi; ++si) {
                    o.cancel.checkpoint();
                    if (only == nullptr || only[si] != 0) {
                        subject_run_pairs(sc, si, subj, intr, bgrid, pp, o.pool, out);
                    }
                }
            },
            [&](i64 si, int team, std::vector<i64>& out) {
                o.cancel.checkpoint();
                if (only == nullptr || only[si] != 0) {
                    subject_run_pairs_team(scratches, team, si, subj, intr, bgrid, pp, o.pool, out);
                }
            });
    };
    if (o.pool != POOL_TWO_LAYER) {
        // A self-pool check may go to the device lane first (CheckOptions::lane_budget_bytes);
        // the CPU pipeline then answers only the subjects the lane handed back. The device
        // settles the one-polygon order rule in the layout's own frame, so a problem whose
        // order frame is turned or mirrored (a cell placed once in one orientation, on the
        // hierarchical pass) stays on the CPU, which orders in that frame.
        const int* frame = o.order_frames[0];
        const bool identity_frame = frame[0] == 1 && frame[1] == 0 && frame[2] == 0 && frame[3] == 1;
        lane_answered = !o.negative && !o.return_edge_ids && o.pool == POOL_SELF && o.lane_budget_bytes > 0 && !by_net && o.order_frame_count == 1 &&
                        identity_frame && static_cast<i64>(sg.e.size()) >= o.lane_min_edges &&
                        run_device_lane(sg, rules.query(), o, lane_answer, dbg);
        if (!lane_answered || lane_answer.host_subject_count > 0) {
            run_cpu_pipeline(lane_answered ? lane_answer.host_subjects.data() : nullptr);
        }
    }
    o.cancel.checkpoint();
    scratches.clear();
    scratches.shrink_to_fit();

    // THE ROWS: the lane's first (widened in parallel straight from its pinned buffer), then
    // the CPU pipeline's blocks
    RawVector<i64> merged;
    const i64 lane_values = lane_answered ? lane_answer.row_count * 10 : 0;
    concat_blocks(blocks, merged, T, lane_values);
    if (lane_values > 0) {
        const bool widened = lane_answer.widen_rows_into(merged.data(), T);
        dbg.line("device_lane_rows", kernel, kv("rows", lane_answer.row_count) + kv("widened", widened ? 1 : 0) +
                                                 kvf("widen_s", lane_answer.widen_s, "%.4f"));
        if (!widened) {
            // THE DEVICE FAILED AFTER IT ANSWERED (lost or reset while its rows were read
            // back): its rows are dropped and the CPU pipeline answers every subject, the ones
            // it already answered included, so the call's answer is the CPU's alone
            lane_answer.release();
            lane_answered = false;
            blocks.clear();
            merged = RawVector<i64>();
            run_cpu_pipeline(nullptr);
            scratches.clear();
            scratches.shrink_to_fit();
            concat_blocks(blocks, merged, T, 0);
        }
    }
    lane_answer.release();
    blocks.clear();
    blocks.shrink_to_fit();
    // Validate and order the complete delivery while its source keys still align.
    // Rectangle filtering compacts rows, including a rejected answer's CPU replacement.
    Clock merge_t;
    if (lane_answered && lane_values > 0) {
        const i64 rejected = canonical_subject_rows(merged, sg, pp, lane_answer, T);
        if (rejected) {
            lane_answered = false;
            merged = RawVector<i64>();
            run_cpu_pipeline(nullptr);
            scratches.clear();
            scratches.shrink_to_fit();
            concat_blocks(blocks, merged, T, 0);
            blocks.clear();
            blocks.shrink_to_fit();
            lane::reject_answer(lane::Op::Space, o.different_polygons ? "isolated" : "space",
                                lane_answer.row_count, rejected);
            dbg.line("device_rows_rejected", kernel, kv("result_rows", static_cast<long long>(merged.size() / 10)));
        }
    }
    if (o.negative) negative_rows(merged, sg, *ig, rules, o);
    if (o.rect_modes) filter_rect_rows(merged, sg, o.rect_modes, o.whole_edges && !o.negative,
                                      o.return_edge_ids && !o.negative);
    const i64 total_rows = static_cast<i64>(merged.size() / 10);
    dbg.line("pair_kernel", kernel, kv("subjects", subj.n) + kv("intruders", intr.n) +
                                        kv("result_rows", total_rows));
    if (total_rows == 0) {
        if (o.pool == POOL_SELF) lane::finish_run_call(lane::Op::Space, run_key, sg.e.size(), 0, total.seconds(), lane_answered, lane_answer.prediction);
        dbg.line("complete", total, kv("result_rows", 0));
        return;
    }

    // Self-polygon checks write a raw marker container: distinct edge pairs
    // at a pinch may have identical point markers and must remain distinct.
    // Other checks deliver a set, deduplicated after rectangle filtering.
    const int ncols = o.return_source_ids ? 10 : 8;
    std::vector<std::uint8_t> keep;
    i64 n_dup = 0;
    if (o.pool != POOL_INTRA) {
        const i64* m = merged.data();
        auto hash = [&](i64 i) {
            std::uint64_t h = kFnvOffset;
            for (int c = 0; c < ncols; ++c) h = (h ^ static_cast<std::uint64_t>(m[10 * i + c])) * kFnvPrime;
            return h;
        };
        auto same = [&](i64 j, i64 i) {
            for (int c = 0; c < ncols; ++c)
                if (m[10 * j + c] != m[10 * i + c]) return false;
            return true;
        };
        n_dup = dedup_keep_mask(total_rows, hash, same, T, keep);
    }
    const i64 rows = total_rows - n_dup;
    result.rows = rows;
    result.first.resize(static_cast<std::size_t>(rows) * 4);
    result.second.resize(static_cast<std::size_t>(rows) * 4);
    if (o.return_source_ids) {
        result.subject_source_ids.resize(static_cast<std::size_t>(rows));
        result.intruder_source_ids.resize(static_cast<std::size_t>(rows));
    }
    {
        // Gather the surviving rows in order: chunks of rows, the first output row of each chunk
        // from the survivor counts of the chunks before it.
        const int Tg = threads_for(total_rows, static_cast<i64>(1) << 17, T);
        std::vector<i64> base(static_cast<std::size_t>(Tg) + 1, 0);
        auto lo_of = [&](int t) { return total_rows * t / Tg; };
        if (n_dup != 0) {
#pragma omp parallel for num_threads(Tg) schedule(static, 1) if (Tg > 1)
            for (int t = 0; t < Tg; ++t) {
                i64 c = 0;
                for (i64 i = lo_of(t); i < lo_of(t + 1); ++i) c += keep[static_cast<std::size_t>(i)];
                base[static_cast<std::size_t>(t) + 1] = c;
            }
            for (int t = 0; t < Tg; ++t) base[static_cast<std::size_t>(t) + 1] += base[static_cast<std::size_t>(t)];
        } else {
            for (int t = 0; t <= Tg; ++t) base[static_cast<std::size_t>(t)] = lo_of(t);
        }
        i64* first = result.first.data();
        i64* second = result.second.data();
        const i64* gs = sg.group_ids.data();
        const i64* gi = ig->group_ids.data();
        std::int32_t* subject_ids = o.return_source_ids ? result.subject_source_ids.data() : nullptr;
        std::int32_t* intruder_ids = o.return_source_ids ? result.intruder_source_ids.data() : nullptr;
#pragma omp parallel for num_threads(Tg) schedule(static, 1) if (Tg > 1)
        for (int t = 0; t < Tg; ++t) {
            i64 w = base[static_cast<std::size_t>(t)];
            for (i64 i = lo_of(t); i < lo_of(t + 1); ++i) {
                if (n_dup != 0 && !keep[static_cast<std::size_t>(i)]) continue;
                const i64* r = merged.data() + 10 * i;
                std::memcpy(first + 4 * w, r, 4 * sizeof(i64));
                std::memcpy(second + 4 * w, r + 4, 4 * sizeof(i64));
                if (subject_ids != nullptr) {
                    subject_ids[w] = static_cast<std::int32_t>(o.return_edge_ids && !o.negative ? r[8] : gs[r[8]]);
                    intruder_ids[w] = o.negative ? subject_ids[w] :
                        static_cast<std::int32_t>(o.return_edge_ids ? r[9] : gi[r[9]]);
                }
                ++w;
            }
        }
    }
    if (o.pool == POOL_SELF) lane::finish_run_call(lane::Op::Space, run_key, sg.e.size(), result.rows,
                                                 total.seconds(), lane_answered, lane_answer.prediction);
    dbg.line("result_merge_dedup", merge_t, kv("before", total_rows) + kv("after", rows) + kv("removed", n_dup));
    dbg.line("complete", total, kv("result_rows", rows));
}

// ====================================================================== raw absence proof

bool raw_positive_check_is_empty(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                                 const CheckOptions& o) {
    double d;
    if (op == CompareOp::Lt) {
        d = o.rule_dbu;
    } else if (op == CompareOp::Le) {
        d = o.rule_dbu + o.one_dbu;
    } else {
        throw std::invalid_argument("raw_positive_check_is_empty op must be '<' or '<='");
    }
    require_distance(d);
    if (subject.coords64 || intruder.coords64) {
        throw std::invalid_argument("raw_positive_check_is_empty takes int32 edges");
    }
    const int T = resolve_threads(o.threads);
    const DebugLog dbg(o.debug);
    Clock total;
    dbg.line("raw_absence_start", total,
             kvs("faces", facing_word(o).c_str()) + kvf("distance_dbu", d, "%.6g") + kv("subject_edges", subject.n) +
                 kv("intruder_edges", intruder.n) + kv("threads", T));
    if (subject.n == 0 || intruder.n == 0) {
        return true;
    }
    const std::int32_t* se = static_cast<const std::int32_t*>(subject.edges);
    const std::int32_t* ie = static_cast<const std::int32_t*>(intruder.edges);

    Clock grid_t;
    Grid grid;
    {
        GridParams gp = edge_grid_params<std::int32_t>(ie, intruder.n, d, T);
        edge_grid_build<std::int32_t>(ie, intruder.n, gp, grid, T);
    }
    dbg.line("raw_absence_grid", grid_t, kv("cells", static_cast<long long>(grid.counts.size()) - 1) +
                                             kv("items", static_cast<long long>(grid.items.size())) +
                                             kv("cell_size", grid.g.cs));

    // no projection window: the proof is over raw edges, where a window could only drop pairs
    const PairRules rules(make_pair_query(o, d, false));
    const i64 margin = ceil_i64(d);
    const GridParams& g = grid.g;
    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();

    // Any admissible pair settles the answer, so the candidate lists need no de-duplication:
    // a repeated candidate only repeats a check.
    const i64 block_size = 32768;
    const i64 nb = (subject.n + block_size - 1) / block_size;
    std::atomic<bool> found{false};
    ErrorSink sink;
    Clock kernel;
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
    for (i64 b = 0; b < nb; ++b) {
        sink.run([&] {
            const i64 lo = b * block_size;
            const i64 hi = std::min(subject.n, lo + block_size);
            Marker marker;
            for (i64 edge_idx = lo; edge_idx < hi; ++edge_idx) {
                if (found.load(std::memory_order_relaxed)) {
                    return;
                }
                // inputs arrive counter-clockwise: reverse for the clockwise pair test
                const Edge a{se[4 * edge_idx + 2], se[4 * edge_idx + 3], se[4 * edge_idx], se[4 * edge_idx + 1]};
                i64 lox = imin(a.x1, a.x2) - margin;
                i64 loy = imin(a.y1, a.y2) - margin;
                i64 hix = imax(a.x1, a.x2) + margin;
                i64 hiy = imax(a.y1, a.y2) + margin;
                i64 cx1 = floordiv(lox - g.gx0, g.cs), cy1 = floordiv(loy - g.gy0, g.cs);
                i64 cx2 = floordiv(hix - g.gx0, g.cs), cy2 = floordiv(hiy - g.gy0, g.cs);
                if (cx1 < 0) cx1 = 0;
                if (cy1 < 0) cy1 = 0;
                if (cx2 > g.nx - 1) cx2 = g.nx - 1;
                if (cy2 > g.ny - 1) cy2 = g.ny - 1;
                for (i64 cy = cy1; cy <= cy2; ++cy) {
                    for (i64 cx = cx1; cx <= cx2; ++cx) {
                        const i64 c = cy * g.nx + cx;
                        for (i64 k = counts[c]; k < counts[c + 1]; ++k) {
                            const std::int32_t* r = ie + 4 * static_cast<i64>(items[k]);
                            const Edge e{r[2], r[3], r[0], r[1]};
                            if (edge_boxes_apart(a, e, d)) {
                                continue;
                            }
                            if (rules.find_marker(a, e, marker)) {
                                found.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                }
            }
        });
    }
    sink.rethrow();
    dbg.line("raw_absence_complete", total, kv("empty", found.load() ? 0 : 1) +
                                                kvf("kernel_s", kernel.seconds(), "%.3f"));
    return !found.load();
}

}  // namespace davinci::checks
