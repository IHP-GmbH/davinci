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


#include "checks/distance_checks_detail.hpp"

namespace davinci::checks {

namespace distance_checks_detail {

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

namespace {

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

}  // namespace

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

namespace {

// A subject is run by a thread team only from this many edges, and only when it alone
// holds more than one thread's share of the check's subject edges: the team subjects run
// one after another once the blocks are done, so a medium subject is better off running
// beside the others on one thread.
constexpr i64 kTeamMinEdges = 16384;

}  // namespace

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

}  // namespace distance_checks_detail

}  // namespace davinci::checks
