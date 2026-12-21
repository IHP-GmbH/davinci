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

// What the parts of distance_checks.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: distance_checks.cpp, distance_checks_rows.cpp, distance_checks_positive.cpp,
// distance_checks_empty.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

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

namespace distance_checks_detail {}
using namespace distance_checks_detail;

namespace distance_checks_detail {

using namespace detail;

void process_memory_mb(double& rss, double& hwm);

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

inline std::string kv(const char* key, long long v) { return std::string(" ") + key + "=" + std::to_string(v); }

inline std::string kvs(const char* key, const char* v) { return std::string(" ") + key + "=" + v; }

inline std::string kvf(const char* key, double v, const char* fmt = "%.1f") {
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

void prepare_side(const EdgeSpan& span, bool preserve_ids, bool flip, int threads, Grouped& out,
                  i64& n_before, i64& n_after, const DebugLog& dbg, const char* dedup_phase,
                  const char* group_phase);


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

inline void properties_for_group_ids(const EdgeSpan& span, const RawVector<i64>& groups,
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
inline PairQuery make_pair_query(const CheckOptions& o, double d, bool with_projection_window) {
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
inline PipelineParams make_params(const CheckOptions& o, const PairRules& rules) {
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
    pp.scanner_pair_order = (o.pool == POOL_SELF || o.pool == POOL_INTRA) && !o.negative && !o.return_edge_ids;
    return pp;
}

// The net of every group of one side, `out[g] = span.polygon_nets[groups[g]]`: a group's
// id is the polygon id its edges carry (prepare_side keeps them under a net constraint).
// O(groups). Throws std::invalid_argument for an id the net array does not cover.
inline void nets_for_groups(const EdgeSpan& span, const RawVector<i64>& groups, std::vector<i64>& out) {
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

inline i64 block_work(const Grouped& subjects, const Grouped& intruders) {
    return static_cast<i64>(subjects.e.size()) + static_cast<i64>(intruders.e.size()) / 4;
}

// Subject block size: many more blocks than threads (64 per thread, one subject each when
// there are few), so a subject with a huge pool holds up one small block while the other
// threads take the rest (dynamic schedule).
inline i64 pick_block(i64 n_items, int threads) {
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

std::vector<SubjectSegment> plan_segments(const Polys& subj, i64 block, int threads);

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

void sort_device_ranks(std::vector<DeviceRank>& ranks, std::vector<DeviceRank>& scratch);

// `pool`: POOL_SELF, or POOL_INTRA (an own-polygon check: a subject's pool is its own edges).
i64 canonical_subject_rows(RawVector<i64>& values, const Grouped& grouped,
                           const PipelineParams& params, const lane::SelfAnswer& answer, int threads, int pool);

// The kind of check a lane run key names first: 0 space, 1 isolated, 2 two-layer, 3 own-polygon.
inline std::uint64_t run_kind(const CheckOptions& o) {
    return o.pool == POOL_TWO_LAYER ? 2u : o.pool == POOL_INTRA ? 3u : (o.different_polygons ? 1u : 0u);
}

// The grids take ceil(d) as a 64-bit integer and the pair rules a whole number of dbu:
// reject a rule distance that is not finite, not far below 2^63, or not whole.
inline void require_distance(double d) {
    if (!std::isfinite(d) || std::fabs(d) > 2305843009213693952.0) {
        throw std::invalid_argument("distance checks: the rule distance must be finite and at most 2^61 dbu");
    }
    if (std::floor(d) != d) {
        throw std::invalid_argument("distance checks: the rule distance must be a whole number of dbu");
    }
}

// The facing sides of a check as two letters for the debug lines: M material, E empty.
inline std::string facing_word(const CheckOptions& o) {
    std::string w;
    w += o.subject_faces == FacingSide::Material ? 'M' : 'E';
    w += o.partner_faces == FacingSide::Material ? 'M' : 'E';
    return w;
}

void check_property_arguments(const CheckOptions& o, const EdgeSpan& subject, const EdgeSpan& intruder);

// `host_first`: the tandem's CPU half (lane::SelfCheck::host_first), 0 for none. Under a net
// constraint (o.net_match) `nets` holds the net of every subject group (lane::SelfCheck::
// subject_nets).
bool run_device_lane(const Grouped& sg, const PairQuery& q, const CheckOptions& o, lane::SelfAnswer& answer,
                     const DebugLog& dbg, i64 host_first = 0, const i64* nets = nullptr);

// THE TANDEM'S SPLIT: the subjects [0, k) whose edges are about `share` of the check's, k at
// least 1 and leaving the device at least one; 0 for no tandem. O(log subjects).
i64 tandem_subjects(const Grouped& sg, double share);

// THE DEVICE LANE of a two-layer check (lane::run_two_layer_check): the grouped subject and
// intruder edges go to the device, which answers every subject polygon it can decide; the
// subjects flagged in `host_flags` (the hollow ones; null: none) and those the device hands
// back are named in `answer.host_subjects` for the CPU pipeline. True when the lane answered.
// Under a net constraint (o.net_match) the nets of every subject and intruder group.
bool run_device_lane_two_layer(const Grouped& sg, const Grouped& ig, const PairQuery& q, const CheckOptions& o,
                               const std::uint8_t* host_flags, lane::SelfAnswer& answer, const DebugLog& dbg,
                               const i64* subject_nets = nullptr, const i64* intruder_nets = nullptr,
                               const std::int32_t* intruder_twin_owners = nullptr);

// For every intruder edge of a two-layer check, the subject polygon whose own edge it runs
// along -- collinear, the same direction (both sides are grouped clockwise, interior to the
// right), sharing a piece of positive length -- or -1 (PipelineParams::twin_edge_owner). At most
// one subject qualifies: two merged subject polygons never share a boundary piece in the same
// direction. O((Es + Ei) log Es): the subject edges indexed by their line, each intruder edge
// looked up on its line.
std::vector<std::int32_t> twin_edge_owners(const Grouped& sg, const Grouped& ig);

// The subjects of a two-layer check whose CPU pool is gathered near their edges only (the
// pipeline's hollow subjects): 1 per such subject polygon, for the device lane to leave to
// the CPU pipeline. O(subject edges).
std::vector<std::uint8_t> hollow_subjects(const Grouped& sg, const PipelineParams& pp, int threads);

// A two-layer check's rows in the CPU pipeline's order, `values` holding the device's rows
// first (answer.row_count of them, as widened) and then the CPU pipeline's (the subjects
// handed back, in subject order). The device delivers its rows in the pipeline's order (by
// subject edge, the CPU pool grid's cell, then partner edge: pipeline.cpp,
// run_pairs_on_edge_grid); each is checked (a subject edge of a subject the device kept, an
// intruder edge closer than d, the CPU pair rules' own marker of the two on all 8 coordinates)
// and held to the row before it (that order, strictly rising), and its partner edge turned into
// the partner polygon; then the two runs are merged by subject. Returns the number of device
// rows that fail a check (0: `values` is ordered; else the caller recomputes on the CPU).
// O(rows log intruder polygons).
i64 canonical_two_layer_rows(RawVector<i64>& values, const Grouped& sg, const Grouped& ig,
                             const PipelineParams& pp, const lane::SelfAnswer& answer, int threads);

}  // namespace distance_checks_detail

using namespace detail;

namespace distance_checks_detail {

inline bool same_edge(const Edge& a, const Edge& b) { return rect_key(a) == rect_key(b); }

inline Edge marker_edge(const i64* r) { return {r[0], r[1], r[2], r[3]}; }

// Filter before output assembly; all marker/owner storage is proportional to
// the markers, and the grouped subject offsets already belong to the check.
inline void filter_rect_rows(RawVector<i64>& rows, const Grouped& sg, unsigned modes, bool whole, bool edge_ids) {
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

void negative_rows(RawVector<i64>& rows, const Grouped& sg, const Grouped& ig,
                   const PairRules& rules, const CheckOptions& o);

}  // namespace distance_checks_detail

}  // namespace davinci::checks
