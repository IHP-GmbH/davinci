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

#include "port/p4/distance.hpp"
#include "api/polygon_set.hpp"
#include "hier/index.hpp"
#include "checks/parallel.hpp"
#include "bridge/region_probe.hpp"
#include "bridge/rings.hpp"
#include "geometry/topology.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <numeric>
#include <cmath>
#include <map>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace davinci::port::p4 {
namespace {
// placement-walk frames deep_edge_rows visited, since load (scaling tests)
std::atomic<std::int64_t>& projection_frames() { static std::atomic<std::int64_t> frames{0}; return frames; }
}
std::int64_t projection_frame_count() { return projection_frames().load(); }
// A directed edge is not a polygon: reflection swaps its endpoints even when
// its length and signed area are zero. Reuse the placement algebra directly,
// counting before allocating, with one independent contiguous range per row.
std::vector<std::int64_t> deep_edge_rows(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& x1, const std::vector<std::int64_t>& y1,
    const std::vector<std::int64_t>& x2, const std::vector<std::int64_t>& y2,
    const std::vector<std::int64_t>& owners, const std::vector<std::int64_t>& cells,
    const std::vector<double>& angles, const std::vector<double>& magnifications,
    const std::vector<std::int64_t>& mirrors, const std::vector<std::int64_t>& multiplicity,
    std::uint64_t budget, bool placements_only) {
    using I = std::int64_t;
    const auto n = x1.size(), variants = cells.size();
    if (y1.size() != n || x2.size() != n || y2.size() != n || owners.size() != n ||
        angles.size() != variants || magnifications.size() != variants || mirrors.size() != variants ||
        plan.n_cells < 0 || multiplicity.size() != static_cast<std::size_t>(plan.n_cells))
        throw std::invalid_argument("edge projection: unequal columns");
    if (plan.top < 0 || plan.top >= plan.n_cells)
        throw std::invalid_argument("edge projection: invalid top");
    std::vector<int> codes(variants);
    for (std::size_t v = 0; v < variants; ++v) {
        if (!std::isfinite(angles[v]) || magnifications[v] != 1 || std::fmod(angles[v], 90) != 0)
            codes[v] = -1;
        else codes[v] = static_cast<int>(std::fmod(std::fmod(angles[v]/90, 4) + 4, 4)) + (mirrors[v] ? 4 : 0);
    }
    struct Parent { I cell; hier::Placement place; };
    std::vector<std::vector<Parent>> parents(plan.n_cells);
    const auto add = [&](I parent, I child, I variant, hier::Placement place) {
        if (parent < 0 || parent >= plan.n_cells || child < 0 || child >= plan.n_cells ||
            variant < 0 || static_cast<std::size_t>(variant) >= variants)
            throw std::invalid_argument("edge projection: invalid placement");
        place.code = codes[variant];
        parents[child].push_back({parent, place});
    };
    for (I k = 0; k < plan.n_single; ++k) {
        hier::Placement p; p.dx = plan.s_dx[k]; p.dy = plan.s_dy[k];
        add(plan.s_parent[k], plan.s_ref_cell[k], plan.s_ref_ct[k], p);
    }
    for (I k = 0; k < plan.n_array; ++k) {
        hier::Placement p; p.dx = plan.a_x[k]; p.dy = plan.a_y[k];
        p.cols = plan.a_cols[k]; p.rows = plan.a_rows[k];
        p.cx = plan.a_csx[k]; p.cy = plan.a_csy[k]; p.rx = plan.a_rsx[k]; p.ry = plan.a_rsy[k];
        add(plan.a_parent[k], plan.a_ref_cell[k], plan.a_ref_ct[k], p);
    }
    std::vector<std::uint64_t> offsets(n+1, 0);
    for (std::size_t r = 0; r < n; ++r) {
        const I v = owners[r];
        if (v < 0 || static_cast<std::size_t>(v) >= variants || codes[v] != 0 ||
            cells[v] < 0 || cells[v] >= plan.n_cells || multiplicity[cells[v]] < 0)
            throw std::invalid_argument("edge projection: invalid stored frame");
        const auto count = static_cast<std::uint64_t>(multiplicity[cells[v]]);
        if (count > budget/(4*sizeof(I)) || offsets[r] > budget/(4*sizeof(I)) - count)
            throw std::length_error("edge projection exceeds the projection budget");
        offsets[r+1] = offsets[r] + count;
    }
    // Validate only ancestors of source rows: a bend on an unrelated branch
    // must not refuse an otherwise orthogonal operand.
    std::vector<unsigned char> seen(plan.n_cells, 0);
    std::vector<I> todo;
    for (I v : owners) todo.push_back(cells[v]);
    while (!todo.empty()) {
        const I cell = todo.back(); todo.pop_back();
        if (seen[cell]) continue;
        seen[cell] = 1;
        for (const auto& p : parents[cell]) {
            if (p.place.code < 0) throw std::invalid_argument("edge projection: nonorthogonal placement");
            todo.push_back(p.cell);
        }
    }
    // EACH CELL'S IMAGES ONCE (1.2.0's expand_marker_points: the placement
    // transforms per cell, then every row gathers its cell's): one walk to the
    // top per distinct owner cell -- the same depth-first order the per-row
    // walk took, so the rows' images keep their order -- then one pass over the
    // rows applying their cell's transforms. The per-row walk repeated a
    // cell's whole climb for every row it holds.
    std::vector<I> distinct;
    distinct.reserve(n);
    for (std::size_t r = 0; r < n; ++r) distinct.push_back(cells[owners[r]]);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<std::vector<hier::Trans>> images(distinct.size());
    checks::detail::ErrorSink errors;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t c = 0; c < distinct.size(); ++c) errors.run([&] {
        struct Frame { I cell; hier::Trans transform; };
        std::vector<Frame> stack{{distinct[c], {}}};
        auto& mine = images[c];
        mine.reserve(static_cast<std::size_t>(multiplicity[distinct[c]]));
        I visited = 0;
        while (!stack.empty()) {
            const auto f = stack.back(); stack.pop_back();
            ++visited;
            if (f.cell == plan.top) {
                if (static_cast<I>(mine.size()) == multiplicity[distinct[c]])
                    throw std::invalid_argument("edge projection: inconsistent multiplicity");
                mine.push_back(f.transform);
            } else if (multiplicity[f.cell]) for (const auto& p : parents[f.cell]) {
                for (I member = 0; member < p.place.members(); ++member)
                    stack.push_back({p.cell, hier::compose(p.place.member(member), f.transform)});
            }
        }
        if (static_cast<I>(mine.size()) != multiplicity[distinct[c]])
            throw std::invalid_argument("edge projection: inconsistent multiplicity");
        projection_frames().fetch_add(visited, std::memory_order_relaxed);
    });
    errors.rethrow();
    std::vector<I> out(4*offsets.back());
#pragma omp parallel for schedule(static)
    for (std::size_t r = 0; r < n; ++r) {
        const auto c = static_cast<std::size_t>(
            std::lower_bound(distinct.begin(), distinct.end(), cells[owners[r]]) - distinct.begin());
        auto at = offsets[r];
        for (const auto& t : images[c]) {
            if (placements_only) {
                out[4*at] = static_cast<I>(r); out[4*at+1] = t.code; out[4*at+2] = t.dx; out[4*at+3] = t.dy;
            } else {
                I ax, ay, bx, by;
                t.apply(x1[r], y1[r], ax, ay); t.apply(x2[r], y2[r], bx, by);
                if (t.mirrors()) { std::swap(ax, bx); std::swap(ay, by); }
                out[4*at] = ax; out[4*at+1] = ay; out[4*at+2] = bx; out[4*at+3] = by;
            }
            ++at;
        }
    }
    return out;
}
// A local label is global only together with its frame's placed transform.
// Restrict reused labels to rows owned by that frame: the preserved deep
// reader uses the whole row lift path, and differs for ancestor-owned nets.
std::vector<std::int64_t> local_net_scope(const std::vector<std::int64_t>& owners,
    const std::vector<std::int64_t>& cells, const std::vector<std::int64_t>& labels) {
    using I = std::int64_t;
    if (owners.size() != labels.size()) return {};
    I first = std::numeric_limits<I>::max(), last = -1, largest = -1;
    bool valid = true;
    std::vector<std::pair<I, I>> labelled_cells(labels.size());
#pragma omp parallel for schedule(static) reduction(min : first) reduction(max : last, largest) reduction(&& : valid)
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const I v = owners[r];
        if (v < 0 || static_cast<std::size_t>(v) >= cells.size() || cells[v] < 0 || labels[r] < 0) {
            valid = false; continue;
        }
        first = std::min(first, cells[v]); last = std::max(last, cells[v]);
        largest = std::max(largest, labels[r]);
        labelled_cells[r] = {labels[r], cells[v]};
    }
    if (!valid || largest == std::numeric_limits<I>::max()) return {};
    std::sort(labelled_cells.begin(), labelled_cells.end());
    for (std::size_t r = 1; r < labelled_cells.size(); ++r)
        if (labelled_cells[r-1].first == labelled_cells[r].first &&
            labelled_cells[r-1].second != labelled_cells[r].second) return {};
    // -2 selects each row's proved label owner instead of one common cell.
    return {last >= 0 && first != last ? -2 : last, largest + 1};
}
bool row_net_frames(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& owners, const std::vector<std::int64_t>& cells,
    const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& frames,
    const std::vector<std::int64_t>& multiplicity, std::vector<std::int64_t>& out) {
    using I = std::int64_t;
    out.clear();
    if (plan.n_cells <= 0 || owners.size() != labels.size() ||
        multiplicity.size() != static_cast<std::size_t>(plan.n_cells)) return false;
    // A single parent entry with one member is the only admitted climb.
    // Multiple parents, repeated placements and arrays below the net frame
    // require the resolution-dependent identity used by the deep oracle.
    std::vector<I> parent(plan.n_cells, -1);
    const auto add = [&](I child, I cell, bool single) {
        if (child < 0 || child >= plan.n_cells || cell < 0 || cell >= plan.n_cells) return false;
        parent[child] = parent[child] == -1 && single ? cell : -2;
        return true;
    };
    for (I k = 0; k < plan.n_single; ++k)
        if (!add(plan.s_ref_cell[k], plan.s_parent[k], true)) return false;
    for (I k = 0; k < plan.n_array; ++k)
        if (!add(plan.a_ref_cell[k], plan.a_parent[k], plan.a_cols[k] == 1 && plan.a_rows[k] == 1))
            return false;
    std::vector<I> owner(frames.size(), -1);
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const I v = owners[r], label = labels[r];
        if (v < 0 || static_cast<std::size_t>(v) >= cells.size() || label < 0 ||
            static_cast<std::size_t>(label) >= frames.size()) return false;
        const I cell = cells[v], frame = frames[label];
        if (cell < 0 || cell >= plan.n_cells || frame < 0 || frame >= plan.n_cells) return false;
        if (multiplicity[frame] == 1) continue;
        if (owner[label] >= 0 && owner[label] != cell) return false;
        owner[label] = cell;
    }
    std::vector<unsigned char> valid(frames.size(), 1);
    out = frames;
#pragma omp parallel for schedule(static)
    for (std::size_t label = 0; label < frames.size(); ++label) {
        if (owner[label] < 0) continue;
        I cell = owner[label], steps = 0;
        while (cell != frames[label] && cell >= 0 && steps++ < plan.n_cells) cell = parent[cell];
        if (cell != frames[label]) valid[label] = 0;
        else out[label] = owner[label];
    }
    if (std::find(valid.begin(), valid.end(), 0) == valid.end()) return true;
    out.clear();
    return false;
}
NetRings local_net_rings(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& owners,
    const std::vector<std::int64_t>& cells, const std::vector<double>& angles,
    const std::vector<double>& magnifications, const std::vector<std::int64_t>& mirrors,
    const std::vector<std::int64_t>& multiplicity, const std::vector<std::int64_t>& labels,
    const std::vector<std::int64_t>& frames, std::uint64_t budget, bool narrow,
    std::int64_t scope_cell, std::int64_t label_stride) {
    using I = std::int64_t;
    using Key = std::array<I, 3>;
    const auto n = sizes.size();
    if (owners.size() != n || labels.size() != n || x.size() != y.size())
        throw std::invalid_argument("net projection: unequal columns");
    const auto frame_of = [&](I r) {
        return label_stride > 0 ? (scope_cell == -2 ? cells[owners[r]] : scope_cell) : frames[labels[r]];
    };
    std::vector<I> starts(n+1, 0);
    std::uint64_t vertices = 0, rows = 0;
    for (std::size_t r = 0; r < n; ++r) {
        const auto v = owners[r], label = labels[r];
        if (v < 0 || static_cast<std::size_t>(v) >= cells.size() || label < 0 ||
            (label_stride > 0 ? label >= label_stride : static_cast<std::size_t>(label) >= frames.size()))
            throw std::invalid_argument("net projection: missing row identity");
        const auto cell = cells[v], frame = frame_of(r);
        if (cell < 0 || static_cast<std::size_t>(cell) >= multiplicity.size() || frame < 0 ||
            static_cast<std::size_t>(frame) >= multiplicity.size() ||
            (multiplicity[frame] != 1 && frame != cell) ||
            (label_stride > 0 && scope_cell != -2 && cell != scope_cell))
            throw std::invalid_argument("net projection: unsupported resolution frame");
        if (sizes[r] < 0 || static_cast<std::uint64_t>(sizes[r]) > x.size() - starts[r] || multiplicity[cell] < 0)
            throw std::invalid_argument("net projection: invalid ring sizes or multiplicity");
        starts[r+1] = starts[r] + sizes[r];
        // Include placement keys, offsets, output columns and the binding's
        // returned copies in the transient bound, before allocating any copy.
        const __uint128_t nr = static_cast<std::uint64_t>(multiplicity[cell]);
        const __uint128_t nv = nr * sizes[r];
        if ((vertices + nv)*32 + (rows + nr)*128 + (2*n+1)*sizeof(I) > budget)
            throw std::length_error("net projection exceeds the projection budget");
        vertices += static_cast<std::uint64_t>(nv); rows += static_cast<std::uint64_t>(nr);
    }
    if (static_cast<std::size_t>(starts.back()) != x.size())
        throw std::invalid_argument("net projection: unused vertices");
    std::vector<I> zero(n, 0);
    const auto placed = deep_edge_rows(plan, zero, zero, zero, zero, owners, cells,
        angles, magnifications, mirrors, multiplicity, budget, true);
    std::map<I, std::vector<Key>> paths;
    for (std::size_t k = 0; k < placed.size(); k += 4) {
        const I r = placed[k], frame = frame_of(r);
        if (multiplicity[frame] != 1)
            paths[frame].push_back({placed[k+1], placed[k+2], placed[k+3]});
    }
    for (auto& [cell, keys] : paths) {
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }
    NetRings out;
    out.x.resize(vertices); out.y.resize(vertices); out.sizes.resize(rows); out.labels.resize(rows);
    std::vector<std::uint64_t> offsets(rows+1, 0);
    for (std::size_t k = 0; k < rows; ++k) offsets[k+1] = offsets[k] + sizes[placed[4*k]];
    checks::detail::ErrorSink errors;
#pragma omp parallel for schedule(static)
    for (std::size_t k = 0; k < rows; ++k) errors.run([&] {
        const I r = placed[4*k], label = labels[r], frame = frame_of(r);
        const hier::Trans tf{static_cast<int>(placed[4*k+1]), placed[4*k+2], placed[4*k+3]};
        I rank = 0;
        if (multiplicity[frame] != 1) {
            const auto& keys = paths.at(frame);
            rank = std::lower_bound(keys.begin(), keys.end(), Key{tf.code, tf.dx, tf.dy}) - keys.begin();
        }
        const __int128 stride = label_stride > 0 ? label_stride : frames.size();
        const __int128 global = static_cast<__int128>(rank)*stride + label;
        if (global > std::numeric_limits<I>::max()) throw std::overflow_error("net projection: label overflow");
        out.labels[k] = static_cast<I>(global); out.sizes[k] = sizes[r];
        for (I j = 0; j < sizes[r]; ++j) {
            const I src = starts[r] + (tf.mirrors() ? sizes[r]-1-j : j);
            I ax, ay; tf.apply(x[src], y[src], ax, ay);
            if (narrow && (ax < INT32_MIN || ax > INT32_MAX || ay < INT32_MIN || ay > INT32_MAX))
                throw std::overflow_error("net projection: coordinate outside int32");
            out.x[offsets[k]+j] = ax; out.y[offsets[k]+j] = ay;
        }
    });
    errors.rethrow();
    return out;
}
namespace {
std::atomic<std::int64_t> net_merges{0};       // merge-engine calls merge_net_rings made, since load
}
std::int64_t net_merge_calls() { return net_merges.load(); }
// EVERY NET MERGED BY ONE MERGE (1.2.0 merged the whole stream once, keyed by
// net). Different nets keep their boundaries even where their projected
// images abut or overlap, as the deep carry-key merge does: so the nets are
// packed apart along Y first -- each net's box shifted to start at its band,
// bands a gap apart. ALONG Y because the merge sweeps in y: a scanline then
// crosses one net's edges, as each net's own merge did, rather than every net's
// -- packing along x made every scanline cross every net, and nets drawn alike
// stacked their horizontal edges on one scanline, the sweep's slow case. The bands are spaced (one running sum; refused past 2^60) -- an integer shift,
// exact both ways; nets in separate bands cannot touch, and one merge of all
// of them answers each net as its own merge does. Each hull path is returned
// to its net by the band of its first point (a hole follows its owner), the
// paths are put in net order (owner / parent indices remapped) and shifted back.
std::unique_ptr<api::PolygonSet> merge_net_rings(std::uint32_t key,
    const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& labels,
    std::vector<std::int64_t>& polygon_labels) {
    using I = std::int64_t;
    if (x.size() != y.size() || sizes.size() != labels.size())
        throw std::invalid_argument("net merge: unequal columns");
    std::vector<std::size_t> starts(sizes.size()+1, 0);
    for (std::size_t r = 0; r < sizes.size(); ++r) {
        if (sizes[r] < 0 || static_cast<std::uint64_t>(sizes[r]) > x.size()-starts[r])
            throw std::invalid_argument("net merge: invalid ring sizes");
        starts[r+1] = starts[r] + sizes[r];
    }
    if (starts.back() != x.size()) throw std::invalid_argument("net merge: unused vertices");
    // the rows in net order (one stable sort), the nets and their first rows
    std::vector<std::size_t> order(sizes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return labels[a] < labels[b]; });
    std::vector<I> nets;
    std::vector<std::size_t> first;
    for (std::size_t i = 0; i < order.size(); ++i)
        if (i == 0 || labels[order[i]] != labels[order[i-1]]) { nets.push_back(labels[order[i]]); first.push_back(i); }
    first.push_back(order.size());
    const std::size_t count = nets.size();
    std::vector<I> lo(count, std::numeric_limits<I>::max()), hi(count, std::numeric_limits<I>::min()), band(count+1, 0);
#pragma omp parallel for schedule(static)
    for (std::size_t g = 0; g < count; ++g)
        for (std::size_t i = first[g]; i < first[g+1]; ++i)
            for (std::size_t k = starts[order[i]]; k < starts[order[i]+1]; ++k) {
                lo[g] = std::min(lo[g], y[k]); hi[g] = std::max(hi[g], y[k]);
            }
    constexpr I gap = 16, limit = I{1} << 60;
    for (std::size_t g = 0; g < count; ++g) {
        if (lo[g] > hi[g]) { lo[g] = hi[g] = 0; }            // a net of empty rings
        const __int128 next = __int128(band[g]) + (__int128(hi[g]) - lo[g]) + gap;
        if (next > limit) throw std::overflow_error("net merge: packed nets exceed 2^60");
        band[g+1] = static_cast<I>(next);
    }
    std::vector<I> px(x.size()), py(y.size()), ps(sizes.size());
    std::vector<std::size_t> to(order.size() + 1, 0);
    for (std::size_t i = 0; i < order.size(); ++i) to[i+1] = to[i] + sizes[order[i]];
#pragma omp parallel for schedule(static)
    for (std::size_t g = 0; g < count; ++g)
        for (std::size_t i = first[g]; i < first[g+1]; ++i) {
            const auto r = order[i];
            ps[i] = sizes[r];
            for (std::size_t k = 0; k < static_cast<std::size_t>(sizes[r]); ++k) {
                px[to[i]+k] = x[starts[r]+k];
                py[to[i]+k] = y[starts[r]+k] - lo[g] + band[g];
            }
        }
    net_merges.fetch_add(1, std::memory_order_relaxed);
    auto merged = bridge::polygon_set_from_rings(key, px.data(), py.data(), ps.data(), ps.size(), true);
    const auto& data = merged->get_data();
    const std::size_t n = data.paths.size();
    if (data.owner_idx.size() != n || data.parent_idx.size() != n)
        throw std::invalid_argument("net merge: missing topology");
    if (n > static_cast<std::size_t>(INT32_MAX)) throw std::overflow_error("net merge: too many contours");
    // each path's net: a hull's by the band of its first point, a hole's by its owner
    const auto net_at = [&](I at) {
        return static_cast<std::size_t>(std::upper_bound(band.begin(), band.end() - 1, at) - band.begin() - 1);
    };
    std::vector<std::size_t> net_of(n, 0);
    for (std::size_t p = 0; p < n; ++p) {
        const auto owner = static_cast<std::size_t>(geometry::topology::normalize_owner_index(data.owner_idx[p], n, p));
        const auto hull = data.paths[owner].empty() ? p : owner;
        net_of[p] = data.paths[hull].empty() ? 0 : net_at(data.paths[hull].front().y);
    }
    std::vector<std::size_t> path_order(n);
    std::iota(path_order.begin(), path_order.end(), std::size_t{0});
    std::stable_sort(path_order.begin(), path_order.end(), [&](std::size_t a, std::size_t b) { return net_of[a] < net_of[b]; });
    std::vector<std::int32_t> where(n);
    for (std::size_t i = 0; i < n; ++i) where[path_order[i]] = static_cast<std::int32_t>(i);
    geometry::LayerPolygons out;
    out.layer_key = key;
    out.topology_valid = true;
    out.merge_normalized = false;
    out.paths.resize(n); out.owner_idx.resize(n); out.parent_idx.resize(n);
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        const auto p = path_order[i];
        const auto shift = band[net_of[p]] - lo[net_of[p]];
        out.paths[i] = data.paths[p];
        for (auto& point : out.paths[i]) point.y -= shift;
        out.owner_idx[i] = data.owner_idx[p] < 0 ? -1 : where[static_cast<std::size_t>(data.owner_idx[p])];
        out.parent_idx[i] = data.parent_idx[p] < 0 ? -1 : where[static_cast<std::size_t>(data.parent_idx[p])];
    }
    polygon_labels.clear();
    for (std::size_t i = 0; i < n; ++i)
        if (out.owner_idx[i] == static_cast<std::int32_t>(i)) polygon_labels.push_back(nets[net_of[path_order[i]]]);
    return std::make_unique<api::PolygonSet>(std::move(out));
}
namespace {
using I = std::int64_t;
using Wide = __int128_t;
using Edge = std::array<I, 4>;
struct Part { Edge e; I row; };
std::vector<Part> parts(const checks::PositiveResult& r, bool both, bool partner_subject) {
    std::vector<Part> out;
    out.reserve(r.rows * (both ? 2 : 1));
    for (I i = 0; i < r.rows; ++i) {
        const I* a = r.first.data() + 4 * i;
        out.push_back({{a[0], a[1], a[2], a[3]}, r.subject_source_ids[i]});
    }
    if (both) for (I i = 0; i < r.rows; ++i) {
        const I* b = r.second.data() + 4 * i;
        out.push_back({{b[0], b[1], b[2], b[3]},
                       partner_subject ? r.intruder_source_ids[i] : -1});
    }
    return out;
}
std::vector<I> subtract(const std::vector<Part>& keep, const std::vector<Part>& cuts) {
    std::map<I, std::vector<Edge>> by_row;
    for (const auto& p : cuts) if (p.row >= 0) by_row[p.row].push_back(p.e);
    std::vector<std::vector<I>> answers(keep.size());
#pragma omp parallel for schedule(static)
    for (std::size_t k = 0; k < keep.size(); ++k) {
        const auto& p = keep[k];
        const auto& e = p.e;
        const bool x = std::abs(e[2] - e[0]) >= std::abs(e[3] - e[1]);
        const I sign = (x ? e[2] - e[0] : e[3] - e[1]) < 0 ? -1 : 1;
        auto at = [&](I px, I py) { return sign * (x ? px : py); };
        const I begin = at(e[0], e[1]), end = at(e[2], e[3]);
        // Interval cuts remove positive-length spans. A point marker has no
        // such span, so the preserved subtraction keeps every copy of it.
        if (begin == end) {
            answers[k].insert(answers[k].end(), e.begin(), e.end());
            continue;
        }
        struct Event { I at, delta, x, y; };
        std::vector<Event> events;
        auto found = by_row.find(p.row);
        if (found != by_row.end()) for (auto c : found->second) {
            I a = at(c[0], c[1]), b = at(c[2], c[3]);
            if (b < a) { std::swap(a, b); std::swap(c[0], c[2]); std::swap(c[1], c[3]); }
            if (a < begin) { a = begin; c[0] = e[0]; c[1] = e[1]; }
            if (b > end) { b = end; c[2] = e[2]; c[3] = e[3]; }
            if (a < b) { events.push_back({a, 1, c[0], c[1]}); events.push_back({b, -1, c[2], c[3]}); }
        }
        std::stable_sort(events.begin(), events.end(), [](auto a, auto b) {
            return a.at < b.at || (a.at == b.at && a.delta > b.delta);
        });
        I last = begin, px = e[0], py = e[1], depth = 0;
        auto emit = [&](I qx, I qy) { answers[k].insert(answers[k].end(), {px, py, qx, qy}); };
        for (const auto& ev : events) {
            if (!depth && last < ev.at) emit(ev.x, ev.y);
            depth += ev.delta; last = ev.at; px = ev.x; py = ev.y;
        }
        if (last < end) emit(e[2], e[3]);
    }
    std::vector<I> out;
    for (const auto& a : answers) out.insert(out.end(), a.begin(), a.end());
    return out;
}
Wide cross(I dx, I dy, I px, I py) { return Wide(dx) * py - Wide(dy) * px; }
int sign(Wide n) { return (n > 0) - (n < 0); }
bool contains(const Edge& e, I px, I py) {
    const I dx = e[2] - e[0], dy = e[3] - e[1];
    const Wide len = Wide(dx) * dx + Wide(dy) * dy;
    if (!len) return e[0] == px && e[1] == py;
    const Wide dot = Wide(px - e[0]) * dx + Wide(py - e[1]) * dy;
    const Wide c = cross(dx, dy, px - e[0], py - e[1]);
    return dot >= 0 && dot <= len && 4 * c * c < len;
}
bool intersects(const Edge& a, const Edge& b) {
    if (a[0] == a[2] && a[1] == a[3]) return contains(b, a[0], a[1]);
    if (b[0] == b[2] && b[1] == b[3]) return contains(a, b[0], b[1]);
    if (std::min(a[0], a[2]) > std::max(b[0], b[2]) ||
        std::min(b[0], b[2]) > std::max(a[0], a[2]) ||
        std::min(a[1], a[3]) > std::max(b[1], b[3]) ||
        std::min(b[1], b[3]) > std::max(a[1], a[3])) return false;
    auto crossed = [](const Edge& e, const Edge& f) {
        const int a = sign(cross(e[2] - e[0], e[3] - e[1], f[0] - e[0], f[1] - e[1]));
        const int b = sign(cross(e[2] - e[0], e[3] - e[1], f[2] - e[0], f[3] - e[1]));
        return !a || !b || a != b;
    };
    return crossed(a, b) && crossed(b, a);
}
bool point_near(I px, I py, const Edge& e, I rule) {
    const I dx = e[2] - e[0], dy = e[3] - e[1];
    const I ux = px - e[0], uy = py - e[1];
    const Wide len = Wide(dx) * dx + Wide(dy) * dy;
    if (!len) return true;
    const Wide dot = Wide(ux) * dx + Wide(uy) * dy;
    const Wide t = Wide(rule) * rule - rule;
    if (dot < 0) return Wide(ux) * ux + Wide(uy) * uy <= t;
    if (dot > len) return Wide(px - e[2]) * (px - e[2]) + Wide(py - e[3]) * (py - e[3]) <= t;
    const Wide c = cross(dx, dy, ux, uy), r = 2 * Wide(rule) - 1;
    return 4 * c * c < r * r * len;
}
bool near(const Edge& a, const Edge& b, I rule) {
    if (rule <= 0) return false;
    if (rule >= (I(1) << 30)) return true;
    return intersects(a, b) || point_near(a[0], a[1], b, rule) ||
        point_near(a[2], a[3], b, rule) || point_near(b[0], b[1], a, rule) ||
        point_near(b[2], b[3], a, rule);
}
}
namespace {
std::vector<I> expression_streams(const bridge::KernelEdges& a, const bridge::KernelEdges& b, bool partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges, bool copy_props,
    const std::vector<I>& subject_nets, const std::vector<I>& partner_nets) {
    auto run = [&](I d, bool negative, bool lonely) {
        checks::PositiveResult out;
        options.rule_dbu = d;
        options.negative = negative;
        options.drop_lonely = lonely;
        options.return_source_ids = true;
        options.return_edge_ids = !negative;
        auto mine = a.span(), theirs = partner ? b.span() : mine;
        mine.polygon_nets = subject_nets.data(); mine.polygon_net_count = subject_nets.size();
        theirs.polygon_nets = partner ? partner_nets.data() : subject_nets.data();
        theirs.polygon_net_count = partner ? partner_nets.size() : subject_nets.size();
        checks::positive_check_pairs(checks::CompareOp::Lt, mine, theirs, options, out);
        return out;
    };
    auto upper = run(below, false, true);
    auto keep = parts(upper, both_edges, !partner);
    if (copy_props && !partner && options.pool == checks::POOL_SELF) {
        // The pair reader sees the same symmetric marker once per net. Its
        // row identity survives copying, so both copies subtract the same cuts.
        for (I r = 0; r < upper.rows; ++r) {
            const auto first = upper.subject_source_ids[r], second = upper.intruder_source_ids[r];
            const auto mine = a.polygon_ids[first], theirs = a.polygon_ids[second];
            if (mine < 0 || theirs < 0 || static_cast<std::size_t>(std::max(mine, theirs)) >= subject_nets.size())
                throw std::invalid_argument("expression marker has no polygon net");
            if (subject_nets[mine] == subject_nets[theirs]) continue;
            const I* e = upper.first.data() + 4*r;
            keep.push_back({{e[0], e[1], e[2], e[3]}, first});
            if (both_edges) {
                e = upper.second.data() + 4*r;
                keep.push_back({{e[0], e[1], e[2], e[3]}, second});
            }
        }
    }
    auto lower = run(start, mode_or, !mode_or);
    auto cut = parts(lower, !mode_or, !partner);
    if (!mode_or) return subtract(keep, cut);
    keep.insert(keep.end(), cut.begin(), cut.end());
    std::vector<I> out;
    for (const auto& p : keep) out.insert(out.end(), p.e.begin(), p.e.end());
    return out;
}
}
std::vector<I> expression(api::PolygonSet& subject, api::PolygonSet* partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges, bool copy_props,
    const std::vector<I>& subject_nets, const std::vector<I>& partner_nets) {
    bridge::KernelEdges a, b;
    bridge::collect_kernel_edges(subject, a);
    if (partner) bridge::collect_kernel_edges(*partner, b);
    return expression_streams(a, b, partner != nullptr, options, below, start, mode_or,
                               both_edges, copy_props, subject_nets, partner_nets);
}
std::vector<I> edge_expression(api::EdgeSet& subject, api::EdgeSet* partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges) {
    bridge::KernelEdges a, b;
    bridge::collect_kernel_edges(subject, a);
    if (partner) bridge::collect_kernel_edges(*partner, b);
    options.pool = partner ? checks::POOL_TWO_LAYER : checks::POOL_SELF;
    options.with_shielding = false;
    return expression_streams(a, b, partner != nullptr, options, below, start, mode_or,
                               both_edges, false, {}, {});
}
std::vector<I> distance_rows(const I* columns, I n, I lo, I hi, bool negate) {
    for (I k = 0; k < 8 * n; ++k) if (columns[k] < -(I(1) << 29) || columns[k] > (I(1) << 29))
        throw std::overflow_error("edge-pair distance coordinates exceed the proven bound");
    std::vector<unsigned char> keep(n);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) {
        const Edge a{columns[i], columns[n+i], columns[2*n+i], columns[3*n+i]};
        const Edge b{columns[4*n+i], columns[5*n+i], columns[6*n+i], columns[7*n+i]};
        const bool hit = !near(a, b, lo) && (hi < 0 || near(a, b, hi));
        keep[i] = hit != negate;
    }
    std::vector<I> out;
    for (I i = 0; i < n; ++i) if (keep[i]) out.push_back(i);
    return out;
}
std::vector<I> edge_windows_rows(const I* rows, I n, I reach) {
    std::vector<I> out(4*n);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) {
        const I* e = rows + 4*i;
        out[4*i] = std::min(e[0], e[2]) - reach;
        out[4*i+1] = std::min(e[1], e[3]) - reach;
        out[4*i+2] = std::max(e[0], e[2]) + reach;
        out[4*i+3] = std::max(e[1], e[3]) + reach;
    }
    return out;
}
std::vector<I> edge_windows(api::PolygonSet& region, I reach, I sloped_reach) {
    bridge::KernelEdges edges;
    bridge::collect_kernel_edges(region, edges);
    std::vector<I> out(4*edges.count);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < edges.count; ++i) {
        I e[4];
        for (int c = 0; c < 4; ++c) e[c] = edges.wide ? edges.wide_rows[4*i+c] : edges.narrow_rows[4*i+c];
        const I grow = e[0] == e[2] || e[1] == e[3] ? reach : sloped_reach;
        out[4*i] = std::min(e[0], e[2]) - grow;
        out[4*i+1] = std::min(e[1], e[3]) - grow;
        out[4*i+2] = std::max(e[0], e[2]) + grow;
        out[4*i+3] = std::max(e[1], e[3]) + grow;
    }
    return out;
}
std::vector<I> ring_boxes(const I* x, const I* y, const I* sizes, I n) {
    std::vector<I> offsets(n+1, 0), out(4*n, 0);
    for (I i = 0; i < n; ++i) {
        if (sizes[i] < 0) throw std::invalid_argument("negative ring size");
        offsets[i+1] = offsets[i] + sizes[i];
    }
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) if (sizes[i]) {
        const auto bx = std::minmax_element(x+offsets[i], x+offsets[i+1]);
        const auto by = std::minmax_element(y+offsets[i], y+offsets[i+1]);
        out[4*i] = *bx.first; out[4*i+1] = *by.first;
        out[4*i+2] = *bx.second; out[4*i+3] = *by.second;
    }
    return out;
}
std::unique_ptr<api::PolygonSet> grown_boxes(api::PolygonSet& region, I reach) {
    const auto& data = region.get_data();
    bridge::PolygonGroups groups;
    std::vector<bridge::GridBox> boxes;
    if (data.has_valid_topology()) {
        if (!bridge::group_polygons(data, groups, boxes))
            throw std::invalid_argument("distance windows need valid polygon owners");
    } else {
        boxes.reserve(data.paths.size());
        for (const auto& path : data.paths) boxes.push_back(bridge::box_of_path(path));
    }
    geometry::LayerPolygons result;
    result.layer_key = data.layer_key;
    const I n = boxes.size();
    result.paths.resize(n, Clipper2Lib::Path64(4));
    result.parent_idx.assign(n, -1);
    result.owner_idx.resize(n);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) {
        auto b = boxes[i];
        if (!groups.start.empty()) for (auto k = groups.first(i); k < groups.last(i); ++k) {
            const auto p = bridge::box_of_path(data.paths[groups.path(k)]);
            b.x0 = std::min(b.x0, p.x0); b.y0 = std::min(b.y0, p.y0);
            b.x1 = std::max(b.x1, p.x1); b.y1 = std::max(b.y1, p.y1);
        }
        const I x0 = b.x0 - reach, y0 = b.y0 - reach, x1 = b.x1 + reach, y1 = b.y1 + reach;
        result.paths[i] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        result.owner_idx[i] = static_cast<std::int32_t>(i);
    }
    return std::make_unique<api::PolygonSet>(std::move(result));
}
std::vector<unsigned char> symmetry(I n, bool flag) {
    return std::vector<unsigned char>(n, flag);
}
bool top_net_labels(const std::vector<I>& labels, const std::vector<I>& frames, I top) {
    bool valid = true;
#pragma omp parallel for schedule(static) reduction(&& : valid)
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const auto label = labels[r];
        valid = valid && label >= 0 && static_cast<std::size_t>(label) < frames.size() && frames[label] == top;
    }
    return valid;
}
bool singleton_net_labels(const std::vector<I>& labels, const std::vector<I>& frames,
    const std::vector<I>& multiplicity) {
    bool valid = true;
#pragma omp parallel for schedule(static) reduction(&& : valid)
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const I label = labels[r];
        if (label < 0 || static_cast<std::size_t>(label) >= frames.size()) { valid = false; continue; }
        const I cell = frames[label];
        valid = valid && cell >= 0 && static_cast<std::size_t>(cell) < multiplicity.size() &&
            multiplicity[cell] == 1;
    }
    return valid;
}
}
