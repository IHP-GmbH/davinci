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

#include "port/p4/distance_detail.hpp"

namespace davinci::port::p4 {

namespace distance_detail {

namespace {

// placement-walk frames deep_edge_rows visited, since load (scaling tests)
std::atomic<std::int64_t>& projection_frames() { static std::atomic<std::int64_t> frames{0}; return frames; }

}  // namespace

}  // namespace distance_detail

std::int64_t projection_frame_count() { return projection_frames().load(); }

// A directed edge is not a polygon: reflection swaps its endpoints even when
// its length and signed area are zero. Reuse the placement algebra directly,
// counting before allocating, with one independent contiguous range per row.
std::vector<std::int64_t> deep_edge_rows(const ProjectionPlan& plan,
    p5::ColumnView x1, p5::ColumnView y1,
    p5::ColumnView x2, p5::ColumnView y2,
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
std::vector<std::int64_t> local_net_scope(BothOperands owners,
    const std::vector<std::int64_t>& cells, BothOperands labels) {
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

bool row_net_frames(const ProjectionPlan& plan,
    BothOperands owners, const std::vector<std::int64_t>& cells,
    BothOperands labels, const std::vector<std::int64_t>& frames,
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

NetRings local_net_rings(const ProjectionPlan& plan,
    p5::ColumnView x, p5::ColumnView y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& owners,
    const std::vector<std::int64_t>& cells, const std::vector<double>& angles,
    const std::vector<double>& magnifications, const std::vector<std::int64_t>& mirrors,
    const std::vector<std::int64_t>& multiplicity, const std::vector<std::int64_t>& labels,
    const std::vector<std::int64_t>& frames, std::uint64_t budget, bool narrow,
    std::int64_t scope_cell, std::int64_t label_stride, bool compact_output) {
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
    const bool keep_int32 = narrow && compact_output;
    if (keep_int32) {
        out.x32.resize(vertices);
        out.y32.resize(vertices);
    } else {
        out.x.resize(vertices);
        out.y.resize(vertices);
    }
    out.sizes.resize(rows);
    out.labels.resize(rows);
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
            const auto dest = offsets[k] + j;
            if (keep_int32) {
                out.x32[dest] = static_cast<std::int32_t>(ax);
                out.y32[dest] = static_cast<std::int32_t>(ay);
            } else {
                out.x[dest] = ax;
                out.y[dest] = ay;
            }
        }
    });
    errors.rethrow();
    return out;
}

}  // namespace davinci::port::p4
