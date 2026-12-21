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

#include "bridge/distance.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "bridge/box_grid.hpp"
#include "bridge/edge_lines.hpp"
#include "bridge/rings.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;

// Below this many edges a pass runs on one thread: waking a team costs more than the
// pass (the same grain the kernels size their own passes by).
constexpr std::int64_t kParallelGrain = static_cast<std::int64_t>(1) << 15;

// The paths of a region ordered polygon by polygon, as compressed rows: the paths of
// polygon p are order[start[p] .. start[p + 1]), in path-index order.
struct PolygonPaths {
    std::vector<std::size_t> order;
    std::vector<std::size_t> start;
};

// Groups the paths of `data` by the polygon (hull) that owns them. Polygon rows count
// hulls in path order -- the row order Region::count and Region::rings use, so a
// polygon id here is a row of the layer. A set without a topology sidecar (a join's
// carrier) is read as hulls only. A ring whose owner is not a hull (a hole of a hole,
// which a merged set cannot hold) is kept as its own polygon rather than dropped, so
// no edge of the input is lost. O(paths), one counting sort.
PolygonPaths group_paths_by_polygon(const geometry::LayerPolygons& data, Cancellation cancel = {}) {
    const std::size_t n = data.paths.size();
    PolygonPaths out;
    std::vector<std::int64_t> row_of_path(n, -1);
    std::size_t polygons = 0;
    const bool topology = data.has_valid_topology() && data.owner_idx.size() == n;
    for (std::size_t i = 0; i < n; ++i) {
        if ((i & 16383) == 0) cancel.checkpoint();
        const auto owner = topology
            ? static_cast<std::size_t>(geometry::topology::normalize_owner_index(data.owner_idx[i], n, i))
            : i;
        if (owner == i) {
            row_of_path[i] = static_cast<std::int64_t>(polygons++);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if ((i & 16383) == 0) cancel.checkpoint();
        if (row_of_path[i] >= 0) {
            continue;
        }
        const auto owner = static_cast<std::size_t>(
            geometry::topology::normalize_owner_index(data.owner_idx[i], n, i));
        row_of_path[i] = row_of_path[owner] >= 0 ? row_of_path[owner]
                                                 : static_cast<std::int64_t>(polygons++);
    }
    out.start.assign(polygons + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        if ((i & 16383) == 0) cancel.checkpoint();
        out.start[static_cast<std::size_t>(row_of_path[i]) + 1] += 1;
    }
    for (std::size_t p = 0; p < polygons; ++p) {
        out.start[p + 1] += out.start[p];
    }
    std::vector<std::size_t> fill(out.start.begin(), out.start.end() - 1);
    out.order.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if ((i & 16383) == 0) cancel.checkpoint();
        out.order[fill[static_cast<std::size_t>(row_of_path[i])]++] = i;
    }
    return out;
}

// The number of edges of a closed path that have length: a repeated vertex makes a
// zero-length edge, which pairs with nothing and is not handed to the kernels.
std::int64_t live_edge_count(const Path64& path, Cancellation cancel = {}) {
    const std::size_t n = path.size();
    if (n < 2) {
        return 0;
    }
    std::int64_t live = 0;
    for (std::size_t v = 0; v < n; ++v) {
        if ((v & 16383) == 0 && cancel.stopped()) break;
        const auto& a = path[v];
        const auto& b = path[(v + 1) % n];
        live += (a.x != b.x || a.y != b.y) ? 1 : 0;
    }
    return live;
}

// Writes the live edges of `path` as rows starting at row `at` of `rows`, each with
// polygon id `polygon`. `Coord` is the row width the region was sized for.
template <class Coord>
void write_path_edges(const Path64& path, std::int32_t polygon, std::int64_t at, Coord* rows,
                      std::int32_t* ids, Cancellation cancel = {}) {
    const std::size_t n = path.size();
    if (n < 2) {
        return;
    }
    for (std::size_t v = 0; v < n; ++v) {
        if ((v & 16383) == 0 && cancel.stopped()) break;
        const auto& a = path[v];
        const auto& b = path[(v + 1) % n];
        if (a.x == b.x && a.y == b.y) {
            continue;
        }
        Coord* row = rows + 4 * at;
        row[0] = static_cast<Coord>(a.x);
        row[1] = static_cast<Coord>(a.y);
        row[2] = static_cast<Coord>(b.x);
        row[3] = static_cast<Coord>(b.y);
        ids[at] = polygon;
        ++at;
    }
}

// Whether every coordinate of the region fits int32, from its bounding box: the
// narrow rows halve the memory the kernels read, and the box is already kept by
// the set.
bool region_fits_int32(api::PolygonSet& region) {
    const auto box = region.bbox();
    if (box.is_empty()) {
        return true;
    }
    constexpr std::int64_t lo = std::numeric_limits<std::int32_t>::min();
    constexpr std::int64_t hi = std::numeric_limits<std::int32_t>::max();
    return box.min_x >= lo && box.min_y >= lo && box.max_x <= hi && box.max_y <= hi;
}

// Writes the kernels' result rows (two int64 (rows, 4) arrays, first and second edge)
// as eight columns of `Coord` into `out` (rows x 8 values), one pass in parallel.
template <class Coord>
void write_pair_columns(const checks::PositiveResult& result, Coord* out) {
    const std::int64_t rows = result.rows;
    const std::int64_t* first = result.first.data();
    const std::int64_t* second = result.second.data();
#pragma omp parallel for schedule(static) if (rows >= kParallelGrain)
    for (std::int64_t r = 0; r < rows; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[static_cast<std::int64_t>(c) * rows + r] = static_cast<Coord>(first[4 * r + c]);
            out[static_cast<std::int64_t>(c + 4) * rows + r] = static_cast<Coord>(second[4 * r + c]);
        }
    }
}

// Gives a kernel span the net of every polygon row of its region; `nets` null leaves
// the span without nets (no constraint).
void attach_polygon_nets(checks::EdgeSpan& span, const std::vector<std::int64_t>* nets) {
    if (nets == nullptr) {
        return;
    }
    span.polygon_nets = nets->data();
    span.polygon_net_count = static_cast<std::int64_t>(nets->size());
}

// Whether the point (px, py) lies in the CLOSED area of one product ring of `n`
// vertices (`x`, `y`): on an edge, or inside by the crossing rule. A keyhole's cut is
// walked twice, once each way, so its crossings cancel and the hole stays outside.
// Exact for every int64 coordinate: the products are taken in 128 bits. O(n).
bool ring_holds_point(const std::int64_t* x, const std::int64_t* y, std::int64_t n, std::int64_t px,
                      std::int64_t py) {
    using Int128 = __int128;
    bool inside = false;
    for (std::int64_t i = 0, j = n - 1; i < n; j = i++) {
        const Int128 ax = x[j], ay = y[j], bx = x[i], by = y[i];
        // the side of the point against the line a -> b, zero when on it
        const Int128 side = (bx - ax) * (Int128{py} - ay) - (by - ay) * (Int128{px} - ax);
        if (side == 0 && std::min(ax, bx) <= px && px <= std::max(ax, bx) && std::min(ay, by) <= py &&
            py <= std::max(ay, by)) {
            return true;
        }
        // a crossing of the rightward ray from the point, each edge half-open in y
        if ((ay > py) != (by > py) && ((side > 0) == (by > ay))) {
            inside = !inside;
        }
    }
    return inside;
}

// Reads `edges` into `rows` as the distance kernels take an edge collection: int32
// (x1, y1, x2, y2) rows as stored (interior to the LEFT), read as merged edges
// (merge_edges_on_lines). Throws std::length_error when the merged edges are more than
// a 32-bit body id can name. Memory: 16 B per edge for the rows, plus the merge's.
void read_merged_edge_rows(api::EdgeSet& edges, std::vector<std::int32_t>& rows) {
    constexpr auto most = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    edges_from_edge_set(edges, false, rows);  // as stored: interior to the left
    if (rows.size() / 4u > most) {
        throw std::length_error("an edge check: more edges than 32-bit body ids");
    }
    static_cast<void>(merge_edges_on_lines(rows));  // the collection read as merged edges
    // Lone point edges survive the signed line merge. PairRules measures them
    // against points and stretches directly, without a facing or angle test.
    if (rows.size() / 4u > most) {
        throw std::length_error("an edge check: more merged edges than 32-bit body ids");
    }
}

// Writes the kernels' result into `out` at the run's width (`wide_output`).
void write_result_columns(const checks::PositiveResult& result, bool wide_output, PairColumns& out) {
    out.allocate(result.rows, wide_output);
    if (wide_output) {
        write_pair_columns(result, static_cast<std::int64_t*>(out.data()));
    } else {
        write_pair_columns(result, static_cast<std::int32_t*>(out.data()));
    }
}

// The most edges one body of nearby_edge_bodies holds.
constexpr std::int64_t kMaxEdgesPerBody = 32;

// Gives the edges of `rows` ((x1, y1, x2, y2) int32 rows) body ids for a check in
// which a body is only a unit of work -- a two-layer check without shielding, where no
// pair depends on which edges share a body. The kernels gather one partner pool per
// body (the partner edges within `reach` of the body's box), so a body per edge costs
// a box, an offset and a group id per edge (48 B) and a pool gather per edge; one body
// for many edges far apart would gather partners no member is near.
// Walking the rows in order, an edge joins the current body while the body holds fewer
// than kMaxEdgesPerBody edges and the joined box's larger side stays within twice the
// largest member's own larger side plus 2 * reach; otherwise it opens a new body. So a
// body's box, grown by reach, is at most about three times as wide as its largest
// member's grown box: its pool is a bounded multiple of the pools its members would
// gather alone. Edges of one polygon (to_edges writes them one after the other) and
// abutting neighbours share a body. Ids are non-decreasing in row order. O(n), no
// memory beyond `bodies` (4 B per edge).
void nearby_edge_bodies(const std::vector<std::int32_t>& rows, std::int64_t reach,
                        std::vector<std::int32_t>& bodies) {
    const std::size_t n = rows.size() / 4u;
    bodies.resize(n);
    std::int32_t body = -1;
    std::int64_t members = 0;
    std::int64_t lox = 0, loy = 0, hix = 0, hiy = 0, largest = 0;
    for (std::size_t e = 0; e < n; ++e) {
        const std::int64_t x1 = rows[4 * e], y1 = rows[4 * e + 1];
        const std::int64_t x2 = rows[4 * e + 2], y2 = rows[4 * e + 3];
        const std::int64_t elox = std::min(x1, x2), ehix = std::max(x1, x2);
        const std::int64_t eloy = std::min(y1, y2), ehiy = std::max(y1, y2);
        const std::int64_t own = std::max(ehix - elox, ehiy - eloy);
        bool joins = body >= 0 && members < kMaxEdgesPerBody;
        if (joins) {
            const std::int64_t side = std::max(std::max(hix, ehix) - std::min(lox, elox),
                                               std::max(hiy, ehiy) - std::min(loy, eloy));
            joins = side <= 2 * std::max(largest, own) + 2 * reach;
        }
        if (joins) {
            lox = std::min(lox, elox);
            loy = std::min(loy, eloy);
            hix = std::max(hix, ehix);
            hiy = std::max(hiy, ehiy);
            largest = std::max(largest, own);
            ++members;
        } else {
            ++body;
            lox = elox;
            loy = eloy;
            hix = ehix;
            hiy = ehiy;
            largest = own;
            members = 1;
        }
        bodies[e] = body;
    }
}

}  // namespace

std::vector<std::int64_t> polygon_labels_from_rings(api::PolygonSet& region, const std::int64_t* x,
                                                   const std::int64_t* y, const std::int64_t* sizes,
                                                   std::size_t ring_count, std::uint64_t vertex_count,
                                                   const std::int64_t* ring_labels) {
    // where each ring starts, and its box (an empty ring a point box no query hits)
    std::vector<std::uint64_t> first(ring_count + 1, 0);
    std::vector<GridBox> boxes(ring_count);
    for (std::size_t r = 0; r < ring_count; ++r) {
        if (sizes[r] < 0 || static_cast<std::uint64_t>(sizes[r]) > vertex_count - first[r]) {
            throw std::invalid_argument("polygon labels: ring sizes that do not tile the stream");
        }
        first[r + 1] = first[r] + static_cast<std::uint64_t>(sizes[r]);
        GridBox b{0, 0, 0, 0};
        for (std::uint64_t v = first[r]; v < first[r + 1]; ++v) {
            if (v == first[r]) {
                b = {x[v], y[v], x[v], y[v]};
                continue;
            }
            b.x0 = std::min(b.x0, x[v]);
            b.y0 = std::min(b.y0, y[v]);
            b.x1 = std::max(b.x1, x[v]);
            b.y1 = std::max(b.y1, y[v]);
        }
        boxes[r] = b;
    }
    if (first[ring_count] != vertex_count) {
        throw std::invalid_argument("polygon labels: ring sizes that do not tile the stream");
    }
    if (!box_grid_fits(ring_count)) {
        throw std::overflow_error("polygon labels: more rings than one box index holds");
    }
    const BoxGrid index(std::move(boxes));

    const geometry::LayerPolygons& data = region.get_data();
    const PolygonPaths grouped = group_paths_by_polygon(data);
    const auto polygons = static_cast<std::int64_t>(grouped.start.size() - 1);
    std::vector<std::int64_t> labels(static_cast<std::size_t>(polygons), 0);
    std::atomic<bool> missed{false};
#pragma omp parallel for schedule(dynamic, 64) if (polygons >= kParallelGrain / 8)
    for (std::int64_t p = 0; p < polygons; ++p) {
        const auto row = static_cast<std::size_t>(p);
        bool found = false;
        // any vertex of the polygon, hull or hole, lies on the boundary it was merged from
        for (std::size_t k = grouped.start[row]; k < grouped.start[row + 1] && !found; ++k) {
            for (const auto& vertex : data.paths[grouped.order[k]]) {
                const GridBox probe{vertex.x, vertex.y, vertex.x, vertex.y};
                index.for_each_meeting(probe, [&](std::uint32_t r) {
                    const std::uint64_t at = first[r];
                    if (!ring_holds_point(x + at, y + at, sizes[r], vertex.x, vertex.y)) {
                        return true;
                    }
                    labels[row] = ring_labels[r];
                    found = true;
                    return false;
                });
                if (found) {
                    break;
                }
            }
        }
        if (!found) {
            missed.store(true, std::memory_order_relaxed);
        }
    }
    if (missed.load()) {
        throw std::range_error("polygon labels: a merged polygon none of whose vertices lies on its rings");
    }
    return labels;
}

checks::EdgeSpan KernelEdges::span() const {
    checks::EdgeSpan s;
    s.n = count;
    s.coords64 = wide;
    s.ids64 = false;
    s.edges = wide ? static_cast<const void*>(wide_rows.data())
                   : static_cast<const void*>(narrow_rows.data());
    s.poly_ids = polygon_ids.data();
    s.property_ids = nullptr;
    return s;
}

// Poll edge collection without throwing out of a parallel loop.
void collect_kernel_edges(api::PolygonSet& region, KernelEdges& out, Cancellation cancel) {
    cancel.checkpoint();
    const geometry::LayerPolygons& data = region.get_data();
    const PolygonPaths grouped = group_paths_by_polygon(data, cancel);
    const std::size_t n_paths = grouped.order.size();
    if (grouped.start.size() - 1 > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::length_error("distance bridge: more polygons than an int32 polygon id can name");
    }

    // pass 1: live edges per path, in polygon order, then their first row by prefix sum
    std::vector<std::int64_t> first_row(n_paths + 1, 0);
    const auto paths = static_cast<std::int64_t>(n_paths);
#pragma omp parallel for schedule(dynamic, 256) if (paths >= kParallelGrain / 8)
    for (std::int64_t k = 0; k < paths; ++k) {
        if (cancel.stopped()) continue;
        first_row[static_cast<std::size_t>(k) + 1] =
            live_edge_count(data.paths[grouped.order[static_cast<std::size_t>(k)]], cancel);
    }
    cancel.checkpoint();
    for (std::size_t k = 0; k < n_paths; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        first_row[k + 1] += first_row[k];
    }
    out.count = first_row[n_paths];
    out.wide = !region_fits_int32(region);
    cancel.checkpoint();
    out.polygon_ids.resize(static_cast<std::size_t>(out.count));
    out.narrow_rows.clear();
    out.wide_rows.clear();
    if (out.wide) {
        out.wide_rows.resize(static_cast<std::size_t>(out.count) * 4u);
    } else {
        out.narrow_rows.resize(static_cast<std::size_t>(out.count) * 4u);
    }

    // pass 2: the rows, each path at the place pass 1 gave it
    const std::size_t polygons = grouped.start.size() - 1;
    const auto n_polygons = static_cast<std::int64_t>(polygons);
#pragma omp parallel for schedule(dynamic, 64) if (out.count >= kParallelGrain)
    for (std::int64_t p = 0; p < n_polygons; ++p) {
        if (cancel.stopped()) continue;
        const auto row = static_cast<std::size_t>(p);
        for (std::size_t k = grouped.start[row]; k < grouped.start[row + 1]; ++k) {
            const Path64& path = data.paths[grouped.order[k]];
            const auto id = static_cast<std::int32_t>(p);
            if (out.wide) {
                write_path_edges(path, id, first_row[k], out.wide_rows.data(), out.polygon_ids.data(), cancel);
            } else {
                write_path_edges(path, id, first_row[k], out.narrow_rows.data(), out.polygon_ids.data(), cancel);
            }
        }
    }
    cancel.checkpoint();
}

void collect_kernel_edges(api::EdgeSet& edges, KernelEdges& out) {
    out = KernelEdges{};
    read_merged_edge_rows(edges, out.narrow_rows);
    out.count = static_cast<std::int64_t>(out.narrow_rows.size() / 4u);
    out.polygon_ids.resize(out.count);
    std::iota(out.polygon_ids.begin(), out.polygon_ids.end(), 0);
}

// Propagate cancellation through edge collection and subject processing.
void region_distance_pairs(api::PolygonSet& subject, api::PolygonSet* intruder,
                           checks::CompareOp op, const checks::CheckOptions& options,
                           bool wide_output, PairColumns& out,
                           const std::vector<std::int64_t>* subject_nets,
                           const std::vector<std::int64_t>* intruder_nets) {
    region_distance_pairs(subject, intruder, op, options, wide_output, out,
                          subject_nets, intruder_nets, nullptr);
}

void region_distance_pairs(api::PolygonSet& subject, api::PolygonSet* intruder,
                           checks::CompareOp op, const checks::CheckOptions& options,
                           bool wide_output, PairColumns& out,
                           const std::vector<std::int64_t>* subject_nets,
                           const std::vector<std::int64_t>* intruder_nets,
                           std::vector<std::int64_t>* marker_nets) {
    if (marker_nets && (!subject_nets || options.negative || options.return_edge_ids))
        throw std::invalid_argument("copied marker nets need polygon labels and positive output");
    checks::PositiveResult result;
    {
        // THE EDGES LIVE ONLY FOR THE KERNEL CALL: they are released before the
        // columns are allocated, so the peak holds one of the two, not both.
        KernelEdges subject_edges;
        KernelEdges intruder_edges;
        collect_kernel_edges(subject, subject_edges, options.cancel);
        checks::EdgeSpan subject_span = subject_edges.span();
        attach_polygon_nets(subject_span, subject_nets);
        checks::EdgeSpan intruder_span = subject_span;
        if (intruder != nullptr) {
            collect_kernel_edges(*intruder, intruder_edges, options.cancel);
            intruder_span = intruder_edges.span();
            attach_polygon_nets(intruder_span, intruder_nets);
        }
        checks::CheckOptions run = options;
        run.return_source_ids = run.return_source_ids || marker_nets;
        run.lane_layers = {subject.identity_id(), intruder ? intruder->identity_id() : subject.identity_id()};
        run.debug = run.debug || checks::distance_debug_enabled(subject_span.n + intruder_span.n);
        checks::positive_check_pairs(op, subject_span, intruder_span, run, result);
    }
    if (marker_nets) {
        const auto rows = result.rows;
        marker_nets->resize(rows);
        std::vector<std::int64_t> repeat(rows + 1, 0);
        bool valid = true;
        // The scanner has already deduplicated geometric pairs with their owners.
        // Copying properties distinguishes the two subjects of a symmetric pair.
        options.cancel.checkpoint();
#pragma omp parallel for schedule(static) reduction(&& : valid)
        for (std::int64_t r = 0; r < rows; ++r) {
            const auto a = result.subject_source_ids[r], b = result.intruder_source_ids[r];
            if (a < 0 || static_cast<std::size_t>(a) >= subject_nets->size()) {
                valid = false; continue;
            }
            (*marker_nets)[r] = (*subject_nets)[a];
            if (!intruder && options.pool == checks::POOL_SELF) {
                if (b < 0 || static_cast<std::size_t>(b) >= subject_nets->size()) {
                    valid = false; continue;
                }
                repeat[r + 1] = (*subject_nets)[a] != (*subject_nets)[b];
            }
        }
        if (!valid) throw std::invalid_argument("marker has no polygon net");
        std::partial_sum(repeat.begin(), repeat.end(), repeat.begin());
        result.rows += repeat.back();
        result.first.resize(4 * result.rows);
        result.second.resize(4 * result.rows);
        marker_nets->resize(result.rows);
#pragma omp parallel for schedule(static)
        for (std::int64_t r = 0; r < rows; ++r) {
            if (repeat[r + 1] == repeat[r]) continue;
            const auto dst = rows + repeat[r];
            for (int c = 0; c < 4; ++c) {
                result.first[4 * dst + c] = result.first[4 * r + c];
                result.second[4 * dst + c] = result.second[4 * r + c];
            }
            (*marker_nets)[dst] = (*subject_nets)[result.intruder_source_ids[r]];
        }
        options.cancel.checkpoint();
    }
    out.allocate(result.rows, wide_output);
    if (wide_output) {
        write_pair_columns(result, static_cast<std::int64_t*>(out.data()));
    } else {
        write_pair_columns(result, static_cast<std::int32_t*>(out.data()));
    }
}

void edge_set_distance_pairs(api::EdgeSet& edges, checks::CompareOp op,
                             const checks::CheckOptions& options, bool wide_output,
                             PairColumns& out) {
    if (options.pool != checks::POOL_SELF || options.with_shielding) {
        throw std::invalid_argument("an edge receiver's check pairs its edges over the pool "
                                    "'self', without shielding");
    }
    checks::PositiveResult result;
    {
        std::vector<std::int32_t> rows;
        read_merged_edge_rows(edges, rows);
        const std::int64_t n = static_cast<std::int64_t>(rows.size() / 4u);
        std::vector<std::int32_t> bodies(static_cast<std::size_t>(n));
        std::iota(bodies.begin(), bodies.end(), 0);
        checks::EdgeSpan span;
        span.edges = rows.data();
        span.poly_ids = bodies.data();
        span.n = n;
        checks::CheckOptions run = options;
        run.debug = run.debug || checks::distance_debug_enabled(n);
        checks::positive_check_pairs(op, span, span, run, result);
    }
    write_result_columns(result, wide_output, out);
}

void edge_sets_two_layer_pairs(api::EdgeSet& subject, api::EdgeSet& partner, checks::CompareOp op,
                               const checks::CheckOptions& options, bool wide_output, PairColumns& out) {
    if (options.pool != checks::POOL_TWO_LAYER || options.with_shielding || options.different_properties ||
        options.return_source_ids) {
        throw std::invalid_argument("a two-layer edge check pairs the two collections over the pool "
                                    "'two_layer', without shielding, properties or source ids");
    }
    checks::PositiveResult result;
    {
        // THE EDGES LIVE ONLY FOR THE KERNEL CALL, as in region_distance_pairs.
        const auto reach = static_cast<std::int64_t>(std::ceil(options.rule_dbu + options.one_dbu));
        std::vector<std::int32_t> subject_rows, partner_rows;
        std::vector<std::int32_t> subject_bodies, partner_bodies;
        read_merged_edge_rows(subject, subject_rows);
        if (subject_rows.empty()) {
            out.allocate(0, wide_output);
            return;
        }
        read_merged_edge_rows(partner, partner_rows);
        nearby_edge_bodies(subject_rows, reach, subject_bodies);
        nearby_edge_bodies(partner_rows, reach, partner_bodies);
        checks::EdgeSpan subject_span;
        subject_span.edges = subject_rows.data();
        subject_span.poly_ids = subject_bodies.data();
        subject_span.n = static_cast<std::int64_t>(subject_bodies.size());
        checks::EdgeSpan partner_span;
        partner_span.edges = partner_rows.data();
        partner_span.poly_ids = partner_bodies.data();
        partner_span.n = static_cast<std::int64_t>(partner_bodies.size());
        checks::CheckOptions run = options;
        run.debug = run.debug || checks::distance_debug_enabled(subject_span.n + partner_span.n);
        checks::positive_check_pairs(op, subject_span, partner_span, run, result);
    }
    write_result_columns(result, wide_output, out);
}

PairColumns::~PairColumns() { std::free(block_); }

void PairColumns::allocate(std::int64_t rows, bool wide) {
    const size_t row_bytes = 8 * (wide ? sizeof(std::int64_t) : sizeof(std::int32_t));
    if (rows < 0 || static_cast<uint64_t>(rows) > PTRDIFF_MAX / row_bytes)
        throw std::overflow_error("edge-pair table is too large");
    void* block = rows ? std::malloc(static_cast<size_t>(rows) * row_bytes) : nullptr;
    if (rows && !block) throw std::bad_alloc();
    std::free(block_);
    block_ = block;
    rows_ = rows;
    wide_ = wide;
}

void* PairColumns::release() {
    void* out = block_;
    block_ = nullptr;
    return out;
}

}  // namespace davinci::bridge
