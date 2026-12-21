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

#include "checks/distance_checks_detail.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <vector>

namespace davinci::checks {

namespace distance_checks_detail {

// Group successful deliveries and order only device subjects using retained edge keys.
// CPU rows, complete hand-back and failed reads never enter the per-subject ordering.
// Return the exact number of invalid delivered rows; O(subjects + pool edges + rows).
i64 canonical_subject_rows(RawVector<i64>& values, const Grouped& grouped,
                           const PipelineParams& params, const lane::SelfAnswer& answer, int threads, int pool) {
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
    if (pool == POOL_INTRA) {
        grid.reset_empty();  // an own-polygon subject has no candidate polygons
    } else {
        polygon_bbox_grid(grouped, params.d, threads, grid);
    }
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
                                           local, local_keys.data(), pool);
            // a one-polygon pair leaves with KLayout's first edge first, as the CPU pipeline emits it
            // (one_polygon_order; the subjects the host answered came through that pipeline)
            const i64 lo_edge = grouped.off[static_cast<std::size_t>(subject)];
            const i64 n_edges = grouped.off[static_cast<std::size_t>(subject) + 1] - lo_edge;
            if (params.scanner_pair_order && polygon_in_scanner_order(grouped.e.data() + lo_edge, n_edges)) {
                for (auto& row : local) {
                    if (row[9] == subject && row[11] < row[10]) {
                        std::swap_ranges(row.begin(), row.begin() + 4, row.begin() + 4);
                    }
                }
            } else if (params.scanner_pair_order) {
                thread_local std::vector<i64> first, second, at;
                first.clear();
                second.clear();
                at.clear();
                const i64 base = grouped.off[static_cast<std::size_t>(subject)];
                for (std::size_t k = 0; k < local.size(); ++k) {
                    if (local[k][9] == subject) {
                        first.push_back(local[k][10] - base);
                        second.push_back(local[k][11] - base);
                        at.push_back(static_cast<i64>(k));
                    }
                }
                if (!at.empty()) {
                    thread_local std::vector<std::uint8_t> swap;
                    swap.assign(at.size(), 0);
                    one_polygon_order(grouped.e.data() + base, grouped.off[static_cast<std::size_t>(subject) + 1] - base,
                                      static_cast<i64>(params.d), first.data(), second.data(),
                                      static_cast<i64>(at.size()), swap.data());
                    for (std::size_t k = 0; k < at.size(); ++k) {
                        if (swap[k]) {
                            auto& row = local[static_cast<std::size_t>(at[k])];
                            std::swap_ranges(row.begin(), row.begin() + 4, row.begin() + 4);
                        }
                    }
                }
            }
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
                     const DebugLog& dbg, i64 host_first, const i64* nets) {
    static_assert(sizeof(Edge) == sizeof(lane::EdgeRow) && sizeof(BBox) == sizeof(lane::Box),
                  "the lane reads the grouped edges and boxes in place");
    Clock t;
    lane::SelfCheck job;
    job.host_first = host_first;
    job.net_match = o.net_match == NetMatch::Same ? 1 : (o.net_match == NetMatch::Different ? 2 : 0);
    job.subject_nets = nets;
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
    job.own_polygon = o.pool == POOL_INTRA;
    job.run_key = {run_kind(o), o.lane_layers[0], o.lane_layers[1]};
    std::string why;
    const bool answered = lane::run_self_check(job, answer, why);
    dbg.line("device_lane", t,
             kv("answered", answered ? 1 : 0) + kv("net_match", job.net_match) +
                 kv("tandem_cpu_subjects", static_cast<long long>(host_first)) +
                 kv("rows", static_cast<long long>(answer.row_count)) +
                 kv("host_subjects", answer.host_subject_count) + kv("ordered", answer.ordered_records) +
                 kvf("prepare_s", answer.prepare_s, "%.4f") + kvf("upload_s", answer.upload_s, "%.4f") +
                 kvf("grid_s", answer.grid_s, "%.4f") +
                 kv("pass0_rounds", answer.pass0_rounds) + kvf("pairs_s", answer.pairs_s, "%.4f") +
                 kvf("shields_s", answer.shields_s, "%.4f") + kvf("download_s", answer.download_s, "%.4f") +
                 (answered ? std::string() : " reason=" + why));
    return answered;
}

i64 tandem_subjects(const Grouped& sg, double share) {
    const i64 subjects = sg.groups();
    if (!(share > 0 && share < 1) || subjects < 2) return 0;
    const i64 target = static_cast<i64>(share * static_cast<double>(sg.e.size()));
    const auto at = std::lower_bound(sg.off.begin(), sg.off.begin() + subjects + 1, target);
    return std::clamp<i64>(static_cast<i64>(at - sg.off.begin()), 1, subjects - 1);
}

namespace {

// A line through the integer plane, by its reduced direction (signed: the two directions of a
// line are two keys) and its offset; and where a segment of it lies, by the dot product with
// that direction (exact in 128 bits for int64 coordinates).
struct LineKey {
    i64 ux, uy;
    __int128 c;
    bool operator==(const LineKey& o) const { return ux == o.ux && uy == o.uy && c == o.c; }
};
struct LineKeyHash {
    std::size_t operator()(const LineKey& k) const {
        std::uint64_t h = static_cast<std::uint64_t>(k.ux) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::uint64_t>(k.uy) + 0x7F4A7C159E3779B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(static_cast<unsigned __int128>(k.c)) + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(static_cast<unsigned __int128>(k.c) >> 64) + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};
struct LineSpan {
    __int128 lo, hi;
    std::int32_t owner;
};

i64 gcd_i64(i64 a, i64 b) {
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        const i64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// The line of edge e and the span of e on it; false for a point.
bool line_of(const Edge& e, LineKey& key, __int128& lo, __int128& hi) {
    const i64 dx = e.x2 - e.x1, dy = e.y2 - e.y1;
    if (dx == 0 && dy == 0) {
        return false;
    }
    const i64 g = gcd_i64(dx, dy);
    key.ux = dx / g;
    key.uy = dy / g;
    key.c = static_cast<__int128>(key.ux) * e.y1 - static_cast<__int128>(key.uy) * e.x1;
    lo = static_cast<__int128>(key.ux) * e.x1 + static_cast<__int128>(key.uy) * e.y1;
    hi = static_cast<__int128>(key.ux) * e.x2 + static_cast<__int128>(key.uy) * e.y2;
    return true;  // lo < hi: the direction is the edge's own
}

}  // namespace

std::vector<std::int32_t> twin_edge_owners(const Grouped& sg, const Grouped& ig) {
    std::vector<std::int32_t> owners(ig.e.size(), -1);
    const i64 ns = sg.groups();
    if (ns == 0 || ig.e.empty()) {
        return owners;
    }
    std::unordered_map<LineKey, std::vector<LineSpan>, LineKeyHash> lines;
    lines.reserve(sg.e.size());
    LineKey key{};
    __int128 lo = 0, hi = 0;
    for (i64 s = 0; s < ns; ++s) {
        for (i64 j = sg.off[static_cast<std::size_t>(s)]; j < sg.off[static_cast<std::size_t>(s) + 1]; ++j) {
            if (line_of(sg.e[static_cast<std::size_t>(j)], key, lo, hi)) {
                lines[key].push_back({lo, hi, static_cast<std::int32_t>(s)});
            }
        }
    }
    for (auto& entry : lines) {
        std::sort(entry.second.begin(), entry.second.end(),
                  [](const LineSpan& a, const LineSpan& b) { return a.lo < b.lo; });
    }
    for (std::size_t j = 0; j < ig.e.size(); ++j) {
        if (!line_of(ig.e[j], key, lo, hi)) {
            continue;
        }
        const auto it = lines.find(key);
        if (it == lines.end()) {
            continue;
        }
        const std::vector<LineSpan>& spans = it->second;
        // the first span starting before this edge ends; the spans of one line and direction
        // do not overlap each other (merged polygons), so one look each way settles it
        auto up = std::upper_bound(spans.begin(), spans.end(), hi,
                                   [](const __int128 value, const LineSpan& sp) { return value < sp.lo; });
        if (up == spans.begin()) {
            continue;
        }
        --up;
        if (up->hi > lo && up->lo < hi) {
            owners[j] = up->owner;
        }
    }
    return owners;
}

bool run_device_lane_two_layer(const Grouped& sg, const Grouped& ig, const PairQuery& q, const CheckOptions& o,
                               const std::uint8_t* host_flags, lane::SelfAnswer& answer, const DebugLog& dbg,
                               const i64* subject_nets, const i64* intruder_nets,
                               const std::int32_t* intruder_twin_owners) {
    Clock t;
    lane::SelfCheck job;
    job.two_layer = true;
    job.net_match = o.net_match == NetMatch::Same ? 1 : (o.net_match == NetMatch::Different ? 2 : 0);
    job.subject_nets = subject_nets;
    job.intruder_nets = intruder_nets;
    job.intruder_twin_owners = intruder_twin_owners;
    job.edges = reinterpret_cast<const lane::EdgeRow*>(sg.e.data());
    job.edge_count = static_cast<i64>(sg.e.size());
    job.offsets = sg.off.data();
    job.boxes = reinterpret_cast<const lane::Box*>(sg.bb.data());
    job.polygons = sg.groups();
    job.intruder_edges = reinterpret_cast<const lane::EdgeRow*>(ig.e.data());
    job.intruder_edge_count = static_cast<i64>(ig.e.size());
    job.intruder_offsets = ig.off.data();
    job.intruder_boxes = reinterpret_cast<const lane::Box*>(ig.bb.data());
    job.intruder_polygons = ig.groups();
    job.host_flags = host_flags;
    job.first_faces = static_cast<int>(q.first_faces);
    job.second_faces = static_cast<int>(q.second_faces);
    job.metric = static_cast<int>(q.metric);
    job.zero_distance = static_cast<int>(q.zero_distance);
    job.angle_limit_deg = q.angle_limit_deg;
    job.distance = q.distance;
    job.min_projection = q.min_projection;
    job.max_projection = q.max_projection;
    job.whole_edges = q.whole_edges;
    job.with_shielding = o.with_shielding;
    job.rule_reach = static_cast<i64>(std::llround(o.rule_dbu));
    job.budget_bytes = o.lane_budget_bytes;
    job.run_key = {run_kind(o), o.lane_layers[0], o.lane_layers[1]};
    std::string why;
    const bool answered = lane::run_two_layer_check(job, answer, why);
    dbg.line("device_lane_two_layer", t,
             kv("answered", answered ? 1 : 0) + kv("net_match", job.net_match) +
                 kv("rows", static_cast<long long>(answer.row_count)) +
                 kv("host_subjects", answer.host_subject_count) + kvf("prepare_s", answer.prepare_s, "%.4f") +
                 kvf("upload_s", answer.upload_s, "%.4f") + kvf("grid_s", answer.grid_s, "%.4f") +
                 kv("pass0_rounds", answer.pass0_rounds) + kvf("pairs_s", answer.pairs_s, "%.4f") +
                 kvf("shields_s", answer.shields_s, "%.4f") + kvf("download_s", answer.download_s, "%.4f") +
                 (answered ? std::string() : " reason=" + why));
    return answered;
}

std::vector<std::uint8_t> hollow_subjects(const Grouped& sg, const PipelineParams& pp, int threads) {
    const i64 subjects = sg.groups();
    std::vector<std::uint8_t> flags(static_cast<std::size_t>(subjects), 0);
    if (!pp.near_edge_pools) return flags;
    const i64 di = ceil_i64(pp.d);
    const int workers = threads_for(static_cast<i64>(sg.e.size()), static_cast<i64>(1) << 16, threads);
#pragma omp parallel for num_threads(workers) schedule(dynamic, 256) if (workers > 1)
    for (i64 s = 0; s < subjects; ++s) {
        const i64 lo = sg.off[static_cast<std::size_t>(s)], hi = sg.off[static_cast<std::size_t>(s) + 1];
        flags[static_cast<std::size_t>(s)] =
            subject_pool_near_edges(sg.e.data() + lo, hi - lo, sg.bb[static_cast<std::size_t>(s)], di) ? 1 : 0;
    }
    return flags;
}

i64 canonical_two_layer_rows(RawVector<i64>& values, const Grouped& sg, const Grouped& ig,
                             const PipelineParams& pp, const lane::SelfAnswer& answer, int threads) {
    const i64 subjects = sg.groups();
    const i64 rows = static_cast<i64>(values.size() / 10);
    const i64 device_rows = answer.row_count;
    if (answer.source_edges.size() != static_cast<std::size_t>(device_rows) || device_rows > rows) return device_rows;
    const i64 subject_edges = static_cast<i64>(sg.e.size());
    const i64 intruder_edges = static_cast<i64>(ig.e.size());
    // THE DEVICE ROWS CHECKED, one pass on the whole team, nothing allocated per row: a subject
    // the device kept, a subject edge of it, an intruder edge closer than d, the CPU pair rules'
    // own marker of the two on all 8 coordinates (the one-layer lane's standard,
    // key_device_subject), and the CPU order against the row before it (strictly rising subject
    // edge, pool grid cell, partner edge -- column 9 still holds the partner EDGE here)
    i64 rejected = 0;
    const int workers = threads_for(device_rows, static_cast<i64>(1) << 12, threads);
#pragma omp parallel for num_threads(workers) schedule(static) reduction(+ : rejected) if (workers > 1)
    for (i64 row = 0; row < device_rows; ++row) {
        const i64* r = values.data() + 10 * row;
        const auto& at = answer.source_edges[static_cast<std::size_t>(row)];
        const i64 subject = r[8];
        const i64 ei = at[0];
        const i64 j = r[9] - subject_edges;
        if (subject < 0 || subject >= subjects || answer.host_subjects[static_cast<std::size_t>(subject)] ||
            ei < sg.off[static_cast<std::size_t>(subject)] || ei >= sg.off[static_cast<std::size_t>(subject) + 1] ||
            j < 0 || j >= intruder_edges || at[1] < 0) {
            ++rejected;
            continue;
        }
        if (row > 0) {
            const auto& before = answer.source_edges[static_cast<std::size_t>(row) - 1];
            const i64 previous_j = r[-1];  // the row before's column 9: its partner edge
            const bool rising = before[0] < at[0] ||
                                (before[0] == at[0] && (before[1] < at[1] || (before[1] == at[1] && previous_j < r[9])));
            if (!rising) {
                ++rejected;
                continue;
            }
        }
        const Edge& a = sg.e[static_cast<std::size_t>(ei)];
        const Edge& b = ig.e[static_cast<std::size_t>(j)];
        Marker marker;
        if (edge_boxes_apart(a, b, pp.d) || !pp.rules->find_marker(a, b, marker)) {
            ++rejected;
            continue;
        }
        const i64 derived[] = {marker.first.x1, marker.first.y1, marker.first.x2, marker.first.y2,
                               marker.second.x1, marker.second.y1, marker.second.x2, marker.second.y2};
        if (!std::equal(derived, derived + 8, r)) {
            ++rejected;
        }
    }
    if (rejected) {
        return rejected;
    }
    // each partner edge turned into its polygon (after the pass above has read every one), and
    // under a net constraint the pair's two nets checked against it
    const bool by_net = pp.net_match != NetMatch::Any;
#pragma omp parallel for num_threads(workers) schedule(static) reduction(+ : rejected) if (workers > 1)
    for (i64 row = 0; row < device_rows; ++row) {
        i64& partner = values[static_cast<std::size_t>(10 * row + 9)];
        partner = static_cast<i64>(std::upper_bound(ig.off.begin(), ig.off.end(), partner - subject_edges) -
                                   ig.off.begin()) - 1;
        if (by_net && !nets_match(pp.net_match, pp.subject_nets[values[static_cast<std::size_t>(10 * row + 8)]],
                                  pp.intruder_nets[partner])) {
            ++rejected;
        }
    }
    if (rejected) {
        return rejected;
    }
    if (device_rows == rows) {
        return 0;
    }
    // THE CPU'S ROWS (the subjects handed back, in subject order, after the device's): the two
    // runs merged by subject, which never share one
    RawVector<i64> merged(values.size());
    i64 a = 0, b = device_rows, w = 0;
    while (a < device_rows || b < rows) {
        const bool take_device = b == rows || (a < device_rows && values[static_cast<std::size_t>(10 * a + 8)] <
                                                                       values[static_cast<std::size_t>(10 * b + 8)]);
        const i64 from = take_device ? a++ : b++;
        std::copy_n(values.data() + 10 * from, 10, merged.data() + 10 * w++);
    }
    values.swap(merged);
    return 0;
}

}  // namespace distance_checks_detail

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

namespace distance_checks_detail {

namespace {

bridge::GridBox rect_box(const Edge& e, i64 grow = 0) {
    return {std::min(e.x1, e.x2) - grow, std::min(e.y1, e.y2) - grow,
            std::max(e.x1, e.x2) + grow, std::max(e.y1, e.y2) + grow};
}

struct NegativePseudo { Edge e; i64 owner; bool partner; };

}  // namespace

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

}  // namespace distance_checks_detail

}  // namespace davinci::checks
