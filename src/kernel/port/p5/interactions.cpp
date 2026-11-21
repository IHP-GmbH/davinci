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
#include "port/p5/interactions.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <tuple>
#include "bridge/rings.hpp"
#include "bridge/exact.hpp"
#include "bridge/box_grid.hpp"
#include <map>
#include "api/polygon_set.hpp"
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <omp.h>
#include "port/p5/transforms.hpp"
#include "port/p2/operations.hpp"
#include "hier/regular_frames.hpp"
#include <limits>
namespace davinci::port::p5 {
namespace {
// In the retained walk, a single content frame reached through a chain
// has only the local tier: no ancestor rows to push and no sibling sites
// to promote. Its placements' linear parts never enter the pair table.
bool local_only_chain(const hier::ResolvePlan<int64_t>& plan, const hier::RegularSelection& selected,
    ColumnView owner, ColumnView cell_of, const std::vector<double>& angle,
    const std::vector<double>& mag, ColumnView mirror, int64_t halo, ColumnView side) {
    if (owner.empty() || !selected.arrays.empty()) return false;
    const auto content = cell_of[owner.front()];
    for (auto v : owner)
        if (cell_of[v] != content || angle[v] != 0.0 || mag[v] != 1.0 || mirror[v]) return false;
    std::vector<uint8_t> child_count(plan.n_cells, 0);
    for (auto s : selected.singles) {
        const auto parent = plan.s_parent[s], v = plan.s_ref_ct[s];
        if (parent < 0 || parent >= plan.n_cells || child_count[parent]) return false;
        child_count[parent] = 1;
        if (!std::isfinite(angle[v]) || !std::isfinite(mag[v]) || mag[v] <= 0.0) return false;
        // A halo is still measured in a local stored frame. Preserve the
        // existing scaled-halo refusal, including the side-map entry at zero.
        if ((halo || !side.empty()) && mag[v] != 1.0) return false;
    }
    return true;
}
void normalize_frames(InteractionMap& out, const int64_t* cells, int64_t halo, ColumnView side) {
    if (out.refused) return;
    if (halo && !out.refused) {
        // The reference local halo join is directed when it has no side
        // column. Inverting the reversed proof produces -0.0; its distinct
        // table compares floating bits, so both identity proofs survive.
        // Side-aware joins emit one direction, subject before partner.
        InteractionMap frames;
        frames.ptr.push_back(0);
        for (size_t p = 0; p < out.first.size(); ++p) {
            const auto a = out.first[p], b = out.second[p];
            for (auto j = out.ptr[p]; j < out.ptr[p + 1]; ++j) {
                const bool local = cells[a] == cells[b] && out.angle[j] == 0.0 &&
                    !out.mirror[j] && out.dx[j] == 0 && out.dy[j] == 0;
                const auto append = [&](double angle) {
                    frames.angle.push_back(angle); frames.mirror.push_back(out.mirror[j]);
                    frames.dx.push_back(out.dx[j]); frames.dy.push_back(out.dy[j]);
                };
                if (local && side.empty()) append(-0.0);
                append(local && !side.empty() && side[a] != side[b] && side[a] == 1 ? -0.0 : out.angle[j]);
            }
            frames.ptr.push_back(frames.angle.size());
        }
        out.ptr.swap(frames.ptr); out.angle.swap(frames.angle); out.mirror.swap(frames.mirror);
        out.dx.swap(frames.dx); out.dy.swap(frames.dy);
    }
    // The pair table orders each pair's realisations by floating bits,
    // mirror and displacement, rather than by the index's orientation code.
    InteractionMap ordered;
    for (size_t p = 0; p < out.first.size(); ++p) {
        Column order(out.ptr[p + 1] - out.ptr[p]);
        std::iota(order.begin(), order.end(), out.ptr[p]);
        const auto key = [&](int64_t j) {
            return std::tuple{std::bit_cast<int64_t>(out.angle[j]), out.mirror[j], out.dx[j], out.dy[j]};
        };
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return key(a) < key(b); });
        for (auto j : order) {
            ordered.angle.push_back(out.angle[j]); ordered.mirror.push_back(out.mirror[j]);
            ordered.dx.push_back(out.dx[j]); ordered.dy.push_back(out.dy[j]);
        }
    }
    out.angle.swap(ordered.angle); out.mirror.swap(ordered.mirror);
    out.dx.swap(ordered.dx); out.dy.swap(ordered.dy);
}
}  // namespace
InteractionMap interaction_map(const hier::HierarchyView& h, const hier::RowsView& rows,
    int64_t top, int64_t halo, int threads, hier::SharedPlacements placements, ColumnView side) {
    if (!side.empty() && side.size() != static_cast<size_t>(rows.n))
        throw std::invalid_argument("interaction map: side column length differs from rows");
    for (auto value : side) if (value != 0 && value != 1)
        throw std::invalid_argument("interaction map: side values must be zero or one");
    Column wide_side;  // halo_map_details reads int64 memory: an int32 side column is widened here only
    auto map = hier::halo_map_details(h, rows, top, halo, threads, std::move(placements), halo == 0, true, side.empty() ? nullptr : side.wide_data(wide_side));
    InteractionMap out; out.refused = map.refused;
    if (out.refused) return out;
    for (auto [p, q] : map.pairs) { out.first.push_back(p); out.second.push_back(q); }
    out.ptr.push_back(0); size_t at = 0;
    for (auto [p, q] : map.pairs) {
        while (at < map.frames.size() && map.frames[at][0] == p && map.frames[at][1] == q) {
            const auto& frame = map.frames[at++];
            out.angle.push_back((frame[2] % 4)*90); out.mirror.push_back(frame[2] >= 4);
            out.dx.push_back(frame[3]); out.dy.push_back(frame[4]);
        }
        out.ptr.push_back(out.angle.size());
    }
    for (const auto& row : map.lattice_details) {
        out.lp.push_back(row[0]); out.lq.push_back(row[1]); out.la.push_back(row[2]);
        out.lc.push_back(row[3]); out.lr.push_back(row[4]); out.lcell.push_back(row[5]);
    }
    normalize_frames(out, rows.cell, halo, side);
    return out;
}
InteractionMap retained_interaction_map(const hier::ResolvePlan<int64_t>& plan,
    const hier::RowsView& input, ColumnView owner, ColumnView cell_of,
    const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, int64_t halo, int threads, ColumnView side,
    bool original_array_ids) {
    if (plan.n_cells < 0 || input.n < 0 || owner.size() != static_cast<size_t>(input.n) ||
        cell_of.size() != angle.size() || angle.size() != mag.size() || mag.size() != mirror.size())
        throw std::invalid_argument("interaction map: invalid plan columns");
    std::vector<uint8_t> mirrors(mirror.begin(), mirror.end());
    Column wide_owner, wide_cell_of;  // retained_regular_plan reads int64 memory: int32 columns are widened here only
    const auto selection = hier::retained_regular_plan(plan, owner.wide_data(wide_owner), input.n, nullptr, 0,
        cell_of.wide_data(wide_cell_of), cell_of.size(), angle.data(), mag.data(), mirrors.data());
    if (!selection.regular) {
        if (!local_only_chain(plan, selection, owner, cell_of, angle, mag, mirror, halo, side)) {
            auto out = general_interaction_map(plan, input, owner, cell_of,
                original_array_ids ? angle : selection.angles,
                original_array_ids ? mag : selection.magnifications, mirror, halo, threads, side);
            if (!original_array_ids) for (auto& a : out.la) if (a >= 0)
                a = std::lower_bound(selection.arrays.begin(), selection.arrays.end(), a) - selection.arrays.begin();
            return out;
        }
        auto cells = gather(cell_of, owner);
        auto rows = input; rows.cell = cells.data();
        hier::HierarchyView local;
        local.cell_count = plan.n_cells; local.tops = {plan.top};
        return interaction_map(local, rows, plan.top, halo, threads, nullptr, side);
    }
    // All conversion and gathering is column-wide in the compiled call.
    // Keep the reader's cell numbering; only placement records are pruned.
    auto cells = gather(cell_of, owner);
    Column scode, acode;
    const auto codes = [&](ColumnView ids, const int64_t* variant, Column& out) {
        out.reserve(ids.size());
        for (auto k : ids) {
            const auto v = variant[k];
            out.push_back(selection.quarter[v] + 4*selection.mirrors[v]);
        }
    };
    codes(selection.singles, plan.s_ref_ct, scode);
    codes(selection.arrays, plan.a_ref_ct, acode);
    // Each pointer is borrowed only for this call, from owned gathered
    // columns. The existing index retains its symbolic lattice search.
    std::vector<Column> columns;
    columns.reserve(14);
    const auto column = [&](const int64_t* source, const Column& ids) {
        columns.push_back(hier::retained_column(source, ids));
        return columns.back().data();
    };
    hier::HierarchyView h;
    h.cell_count = plan.n_cells; h.tops = {plan.top};
    h.n_sref = selection.singles.size();
    h.s_parent = column(plan.s_parent, selection.singles);
    h.s_child = column(plan.s_ref_cell, selection.singles);
    h.s_x = column(plan.s_dx, selection.singles);
    h.s_y = column(plan.s_dy, selection.singles); h.s_code = scode.data();
    h.n_aref = selection.arrays.size();
    h.a_parent = column(plan.a_parent, selection.arrays);
    h.a_child = column(plan.a_ref_cell, selection.arrays);
    h.a_x = column(plan.a_x, selection.arrays);
    h.a_y = column(plan.a_y, selection.arrays);
    h.a_cols = column(plan.a_cols, selection.arrays);
    h.a_rows = column(plan.a_rows, selection.arrays);
    h.a_cx = column(plan.a_csx, selection.arrays);
    h.a_cy = column(plan.a_csy, selection.arrays);
    h.a_rx = column(plan.a_rsx, selection.arrays);
    h.a_ry = column(plan.a_rsy, selection.arrays); h.a_code = acode.data();
    auto rows = input; rows.cell = cells.data();
    auto out = interaction_map(h, rows, plan.top, halo, threads, nullptr, side);
    // Exact maps historically use the full plan, halo maps its retained
    // plan. Preserve the array numbering of the corresponding oracle.
    if (original_array_ids) for (auto& a : out.la) if (a >= 0) a = selection.arrays.at(a);
    return out;
}
Column raise_groups(ColumnView top_cell, ColumnView group_of,
    ColumnView first, ColumnView second, ColumnView cells,
    ColumnView idom, ColumnView depth) {
    if (first.size() != second.size() || first.size() != cells.size()) throw std::invalid_argument("lattice: column lengths differ");
    Column gid(top_cell.size()); std::iota(gid.begin(), gid.end(), 0);
    Column values = top_cell.widened();  // a working copy, written below
    for (size_t i = 0; i < first.size(); ++i) {
        if (first[i] < 0 || second[i] < 0 || static_cast<uint64_t>(first[i]) >= group_of.size() || static_cast<uint64_t>(second[i]) >= group_of.size())
            throw std::invalid_argument("lattice: polygon index outside range");
        gid.push_back(group_of[first[i]]); values.push_back(cells[i]);
        gid.push_back(group_of[second[i]]); values.push_back(cells[i]);
    }
    return combine_dominators(gid, values, top_cell.size(), idom, depth);
}
namespace {
// Counted unions may normalize each source before the coverage sweep. If
// a crossing is fractional that normalization can snap it differently from
// a single arrangement of the original source edges. Keep that form with
// its reference until the general rational arrangement is available.
bool integral_crossings(const Rings& rings) {
    for (size_t i = 0; i < rings.x.size(); ++i)
        if (rings.x[i] < Clipper2Lib::MIN_COORD || rings.x[i] > Clipper2Lib::MAX_COORD ||
            rings.y[i] < Clipper2Lib::MIN_COORD || rings.y[i] > Clipper2Lib::MAX_COORD) return false;
    struct Segment { int64_t ax, ay, bx, by; };
    std::vector<Segment> edges;
    const auto starts = ring_starts(rings.sizes);
    for (size_t r = 0; r < rings.sizes.size(); ++r)
        for (auto j = starts[r]; j < starts[r + 1]; ++j) {
            const auto k = j + 1 == starts[r + 1] ? starts[r] : j + 1;
            edges.push_back({rings.x[j], rings.y[j], rings.x[k], rings.y[k]});
        }
    std::vector<bridge::GridBox> boxes;
    boxes.reserve(edges.size());
    for (const auto& e : edges)
        boxes.push_back({std::min(e.ax, e.bx), std::min(e.ay, e.by),
                         std::max(e.ax, e.bx), std::max(e.ay, e.by)});
    std::unique_ptr<bridge::BoxGrid> grid;
    if (bridge::box_grid_fits(boxes.size())) grid = std::make_unique<bridge::BoxGrid>(std::move(boxes));
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto visit = [&](size_t j) {
            if (j <= i) return true;
            const auto& a = edges[i]; const auto& b = edges[j];
            if (std::max(a.ax, a.bx) < std::min(b.ax, b.bx) ||
                std::max(b.ax, b.bx) < std::min(a.ax, a.bx) ||
                std::max(a.ay, a.by) < std::min(b.ay, b.by) ||
                std::max(b.ay, b.by) < std::min(a.ay, a.by)) return true;
            const __int128 dx = __int128(a.bx) - a.ax, dy = __int128(a.by) - a.ay;
            const __int128 ex = __int128(b.bx) - b.ax, ey = __int128(b.by) - b.ay;
            const __int128 qx = __int128(b.ax) - a.ax, qy = __int128(b.ay) - a.ay;
            // Clipper's supported coordinate span also bounds these cross products.
            __int128 denominator = dx * ey - dy * ex;
            if (!denominator) return true;
            __int128 numerator = qx * ey - qy * ex, other = qx * dy - qy * dx;
            if (denominator < 0) { denominator = -denominator; numerator = -numerator; other = -other; }
            if (numerator < 0 || numerator > denominator || other < 0 || other > denominator) return true;
            auto first = denominator, second = numerator;
            while (second) { const auto rest = first % second; first = second; second = rest; }
            const auto divisor = denominator / first;
            if (dx % divisor || dy % divisor) return false;
            return true;
        };
        if (grid) {
            if (!grid->for_each_meeting(grid->box(i), visit)) return false;
        } else {
            for (size_t j = i + 1; j < edges.size(); ++j) if (!visit(j)) return false;
        }
    }
    return true;
}

template <class W>
int64_t carried_area(const int64_t* x, const int64_t* y, size_t count) {
    if (!count) return 0;
    const auto xmin = *std::min_element(x, x + count);
    const auto ymin = *std::min_element(y, y + count);
    uint64_t sum = 0;
    for (size_t j = 0; j < count; ++j) {
        const auto k = (j + 1) % count;
        // As in shoelace2: bbox subtraction at the run width, products
        // and reduction at int64. Unsigned operations make wrapping defined.
        const auto ax = transform::widen(transform::wrap<W>(uint64_t(x[j]) - uint64_t(xmin)));
        const auto ay = transform::widen(transform::wrap<W>(uint64_t(y[j]) - uint64_t(ymin)));
        const auto bx = transform::widen(transform::wrap<W>(uint64_t(x[k]) - uint64_t(xmin)));
        const auto by = transform::widen(transform::wrap<W>(uint64_t(y[k]) - uint64_t(ymin)));
        sum += ax*by - bx*ay;
    }
    return transform::wrap<int64_t>(sum);
}
// THE REFERENCE'S SINGLETON CARRY, FOR EVERY SINGLETON AT ONCE: a group of
// one ring is its own answer -- copied through, wound clockwise -- unless a
// coordinate passes 2^60, the ring crosses itself (ONE exact_source_coverage
// over all of them: a crossing ring comes back replaced by its pieces), or a
// ring of non-zero area walks one axial line both ways (one sort of the
// axial edges by (ring, axis, line)). carry[r] says which; area[r] is the
// ring's carried area at the run width. 1.2.0: flat_union's lone groups,
// copied through without the kernel (compute/union.py _split_groups).
std::vector<uint8_t> carried_singletons(const Rings& rings, bool narrow, Column& area) {
    const size_t n = rings.sizes.size();
    std::vector<uint8_t> carry(n, 1);
    area.assign(n, 0);
    if (!n) return carry;
    const auto starts = ring_starts(rings.sizes);
    constexpr int64_t limit = int64_t{1} << 60;
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n; ++r) {
        const auto* x = rings.x.data() + starts[r];
        const auto* y = rings.y.data() + starts[r];
        const auto count = static_cast<size_t>(rings.sizes[r]);
        for (size_t j = 0; j < count; ++j)
            if (x[j] < -limit || x[j] > limit || y[j] < -limit || y[j] > limit) carry[r] = 0;
        area[r] = narrow ? carried_area<int32_t>(x, y, count) : carried_area<int64_t>(x, y, count);
    }
    // self crossings: one coverage pass over the singletons within range
    Column ids;
    for (size_t r = 0; r < n; ++r) if (carry[r]) ids.push_back(static_cast<int64_t>(r));
    if (!ids.empty()) {
        const auto within = take_rings(rings.x, rings.y, rings.sizes, starts, ids, 0);
        Column px, py, psizes, source;
        if (bridge::exact_source_coverage(within.x.data(), within.y.data(), within.sizes.data(),
                                          within.sizes.size(), px, py, psizes, source)) {
            Column rows(ids.size(), 0);
            const auto out_starts = ring_starts(psizes);
            const auto in_starts = ring_starts(within.sizes);
            for (size_t i = 0; i < source.size(); ++i) {
                const auto s = static_cast<size_t>(source[i]);
                ++rows[s];
                const bool same = psizes[i] == within.sizes[s] &&
                    std::equal(px.begin() + out_starts[i], px.begin() + out_starts[i + 1], within.x.begin() + in_starts[s]) &&
                    std::equal(py.begin() + out_starts[i], py.begin() + out_starts[i + 1], within.y.begin() + in_starts[s]);
                if (!same) carry[static_cast<size_t>(ids[s])] = 0;
            }
            for (size_t s = 0; s < rows.size(); ++s) if (rows[s] != 1) carry[static_cast<size_t>(ids[s])] = 0;
        }
    }
    // an axial line walked both ways by a ring of non-zero area
    struct Axial { int64_t ring; uint8_t vertical; int64_t line; uint8_t bit; };
    std::vector<Axial> axial;
    for (size_t r = 0; r < n; ++r) {
        if (!carry[r] || !area[r]) continue;
        for (auto j = starts[r]; j < starts[r + 1]; ++j) {
            const auto k = j + 1 == starts[r + 1] ? starts[r] : j + 1;
            const auto ax = rings.x[j], ay = rings.y[j], bx = rings.x[k], by = rings.y[k];
            if (ay == by && ax != bx) axial.push_back({int64_t(r), 0, ay, uint8_t(bx > ax ? 1 : 2)});
            if (ax == bx && ay != by) axial.push_back({int64_t(r), 1, ax, uint8_t(by > ay ? 1 : 2)});
        }
    }
    std::sort(axial.begin(), axial.end(), [](const Axial& a, const Axial& b) {
        return std::tie(a.ring, a.vertical, a.line) < std::tie(b.ring, b.vertical, b.line);
    });
    for (size_t i = 0; i < axial.size();) {
        size_t j = i;
        uint8_t bits = 0;
        while (j < axial.size() && axial[j].ring == axial[i].ring && axial[j].vertical == axial[i].vertical &&
               axial[j].line == axial[i].line) bits |= axial[j++].bit;
        if (bits == 3) carry[static_cast<size_t>(axial[i].ring)] = 0;
        i = j;
    }
    return carry;
}
// The reference union traces split boundary segments; its collinear cut
// vertices remain in the result stream. The geometry union removes those
// vertices, so restore source vertices on the exported axial boundaries.
void restore_boundary_vertices(const Rings& source, bridge::RingStream& rows) {
    std::map<int64_t, Column> horizontal, vertical;
    for (size_t j = 0; j < source.x.size(); ++j) {
        horizontal[source.y[j]].push_back(source.x[j]);
        vertical[source.x[j]].push_back(source.y[j]);
    }
    for (auto* lines : {&horizontal, &vertical}) for (auto& [line, points] : *lines) {
        std::sort(points.begin(), points.end());
        points.erase(std::unique(points.begin(), points.end()), points.end());
    }
    auto starts = ring_starts(rows.sizes);
    bridge::RingStream out;
    for (size_t r = 0; r < rows.sizes.size(); ++r) {
        const auto begin = out.x.size();
        for (auto j = starts[r]; j < starts[r + 1]; ++j) {
            const auto k = j + 1 == starts[r + 1] ? starts[r] : j + 1;
            const auto ax = rows.x[j], ay = rows.y[j], bx = rows.x[k], by = rows.y[k];
            out.x.push_back(ax); out.y.push_back(ay);
            const bool flat = ay == by;
            if ((!flat && ax != bx) || (ax == bx && ay == by)) continue;
            const auto& lines = flat ? horizontal : vertical;
            const auto found = lines.find(flat ? ay : ax);
            if (found == lines.end()) continue;
            const auto a = flat ? ax : ay, b = flat ? bx : by;
            const auto& points = found->second;
            auto lo = std::upper_bound(points.begin(), points.end(), std::min(a, b));
            auto hi = std::lower_bound(points.begin(), points.end(), std::max(a, b));
            const auto emit = [&](int64_t point) {
                out.x.push_back(flat ? point : ax); out.y.push_back(flat ? ay : point);
            };
            if (a < b) for (; lo != hi; ++lo) emit(*lo);
            else while (hi != lo) emit(*--hi);
        }
        out.sizes.push_back(out.x.size() - begin);
    }
    rows = std::move(out);
}
// The group's region of coverage >= overlap; null when a source crosses
// itself at a fractional point (resolving it would snap that crossing once
// before the sweep, so the caller keeps its reference form). Count source
// coverage in ONE sweep (port::p2::coverage_at_least): an ordinary source is
// swept as drawn -- no per-source merge first, which snapped fractional
// crossings and made every sloped group refuse.
std::unique_ptr<api::PolygonSet> covered(const Rings& rings, int64_t overlap) {
    if (overlap == 1) return bridge::polygon_set_from_rings(0, rings.x.data(), rings.y.data(), rings.sizes.data(), rings.sizes.size(), true);
    if (static_cast<uint64_t>(overlap) > rings.sizes.size()) return std::make_unique<api::PolygonSet>(0);
    bool resolved = false;
    auto region = p2::coverage_at_least(0, rings.x.data(), rings.y.data(), rings.sizes.data(),
                                        rings.sizes.size(), overlap, resolved);
    if (resolved && !integral_crossings(rings)) return nullptr;
    return region;
}
}
// ONE UNION FOR EVERY GROUP THAT NEEDS ONE (1.2.0: one grouped flat_union per
// hierarchy level, hier/merge.py _resolve_level 182-226). The groups resolve
// in different frames, so their rings are packed apart along Y first -- group
// k's box moved to start at band[k], bands a gap apart -- an integer shift
// each, exact both ways; groups in separate bands cannot touch, so one union
// (or one counted coverage sweep) of all of them answers each group as its
// own union does. ALONG Y, NOT X: the union sweeps in y, so a scanline then
// crosses one group's edges only, as each group's own union did; packed along
// x every scanline crossed every group, and groups drawn alike (cells at the
// same local coordinates) stacked their horizontal edges on one scanline --
// the sweep's slow case. Each output ring is returned to its group by the band
// its first vertex lies in and shifted back. `group_of_ring` names each source
// ring's group (rings ordered by group). Null when the counted sweep refuses
// (as covered) or the packed bands would pass +-2^60.
namespace {
std::atomic<int64_t> union_calls{0};
struct Packed { bridge::RingStream rings; Column group; };
std::unique_ptr<Packed> packed_union(Rings rings, ColumnView group_of_ring, int64_t overlap) {
    const size_t n = rings.sizes.size();
    auto out = std::make_unique<Packed>();
    if (!n) return out;
    const auto starts = ring_starts(rings.sizes);
    // per group (rings are ordered by group): its box's y extent
    Column first_ring{0};
    for (size_t r = 1; r < n; ++r) if (group_of_ring[r] != group_of_ring[r - 1]) first_ring.push_back(int64_t(r));
    first_ring.push_back(int64_t(n));
    const size_t groups = first_ring.size() - 1;
    Column lo(groups), hi(groups), band(groups + 1, 0);
#pragma omp parallel for schedule(static)
    for (size_t k = 0; k < groups; ++k) {
        const auto a = starts[first_ring[k]], b = starts[first_ring[k + 1]];
        lo[k] = *std::min_element(rings.y.begin() + a, rings.y.begin() + b);
        hi[k] = *std::max_element(rings.y.begin() + a, rings.y.begin() + b);
    }
    constexpr int64_t gap = 16, limit = int64_t{1} << 60;
    for (size_t k = 0; k < groups; ++k) {
        const __int128 next = __int128(band[k]) + (__int128(hi[k]) - lo[k]) + gap;
        if (next > limit) return nullptr;
        band[k + 1] = static_cast<int64_t>(next);
    }
    for (size_t k = 0; k < groups; ++k) {
        const auto shift = band[k] - lo[k];
#pragma omp parallel for schedule(static)
        for (int64_t j = starts[first_ring[k]]; j < starts[first_ring[k + 1]]; ++j) rings.y[j] += shift;
    }
    union_calls.fetch_add(1, std::memory_order_relaxed);
    auto region = covered(rings, overlap);
    if (!region) return nullptr;
    bridge::rings_from_polygon_set(*region, out->rings);
    restore_boundary_vertices(rings, out->rings);
    const auto out_starts = ring_starts(out->rings.sizes);
    out->group.resize(out->rings.sizes.size());
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < out->rings.sizes.size(); ++r) {
        if (out_starts[r] == out_starts[r + 1]) { out->group[r] = group_of_ring.front(); continue; }
        const auto at = out->rings.y[out_starts[r]];
        const auto k = static_cast<size_t>(std::upper_bound(band.begin(), band.end() - 1, at) - band.begin() - 1);
        out->group[r] = group_of_ring[first_ring[k]];
        const auto shift = band[k] - lo[k];
        for (auto j = out_starts[r]; j < out_starts[r + 1]; ++j) out->rings.y[j] -= shift;
    }
    return out;
}
}
int64_t group_union_calls() { return union_calls.load(); }
GroupGeometry merge_groups(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView pid, ColumnView group_of, ColumnView top_cell,
    ColumnView ident, ColumnView selected, bool has_selection,
    int64_t overlap, int threads, bool narrow) {
    if (sizes.size() != pid.size() || overlap < 1 || threads < 0) throw std::invalid_argument("merge interaction groups: invalid count or columns");
    const auto starts = ring_starts(sizes);
    if (x.size() != y.size() || starts.back() != static_cast<int64_t>(x.size()))
        throw std::invalid_argument("rings: sizes do not tile vertices");
    auto labels = gather(group_of, pid); Column ptr, members; group_csr(labels, top_cell.size(), ptr, members);
    std::vector<uint8_t> take(top_cell.size(), has_selection ? 0 : 1);
    for (auto g : selected) {
        if (g < 0 || static_cast<uint64_t>(g) >= take.size()) throw std::out_of_range("select names absent interaction groups");
        take[g] = 1;
    }
    auto variant = gather(ident, top_cell);
    // 1. singletons: carried through, every one at once
    Column lone_ids, lone_group;
    for (size_t g = 0; g < take.size(); ++g)
        if (take[g] && ptr[g + 1] - ptr[g] == 1) { lone_ids.push_back(members[ptr[g]]); lone_group.push_back(int64_t(g)); }
    const auto lone = take_rings(x, y, sizes, starts, lone_ids, threads);
    Column area;
    const auto carry = carried_singletons(lone, narrow, area);
    // 2. every other taken group's rings (and the singletons not carried), by group
    Column union_ids, union_group;
    size_t next_lone = 0;
    for (size_t g = 0; g < take.size(); ++g) {
        if (!take[g] || ptr[g] == ptr[g + 1]) continue;
        if (ptr[g + 1] - ptr[g] == 1 && carry[next_lone++]) continue;
        for (auto m = ptr[g]; m < ptr[g + 1]; ++m) { union_ids.push_back(members[m]); union_group.push_back(int64_t(g)); }
    }
    const auto packed = packed_union(take_rings(x, y, sizes, starts, union_ids, threads), union_group, overlap);
    GroupGeometry out;
    if (!packed) { out.refused = true; return out; }
    // 3. the answer in group order: a carried singleton's ring, or its group's union rings
    const auto lone_starts = ring_starts(lone.sizes);
    std::vector<int64_t> order(packed->group.size());
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return packed->group[a] < packed->group[b]; });
    const auto packed_starts = ring_starts(packed->rings.sizes);
    size_t at = 0, lone_at = 0;
    for (size_t g = 0; g < take.size(); ++g) {
        if (!take[g] || ptr[g] == ptr[g + 1]) continue;
        if (ptr[g + 1] - ptr[g] == 1 && carry[lone_at++]) {
            const auto i = lone_at - 1;
            if (overlap > 1) continue;                     // one ring never covers twice
            const auto a = lone_starts[i], b = lone_starts[i + 1];
            const auto begin = out.rings.x.size();
            out.rings.x.insert(out.rings.x.end(), lone.x.begin() + a, lone.x.begin() + b);
            out.rings.y.insert(out.rings.y.end(), lone.y.begin() + a, lone.y.begin() + b);
            if (area[i] > 0 && b > a) {                    // wound clockwise, first vertex kept
                std::reverse(out.rings.x.begin() + begin + 1, out.rings.x.end());
                std::reverse(out.rings.y.begin() + begin + 1, out.rings.y.end());
            }
            out.rings.sizes.push_back(b - a);
            out.group.push_back(int64_t(g));
            out.variant.push_back(variant[g]);
            continue;
        }
        for (; at < order.size() && packed->group[order[at]] == int64_t(g); ++at) {
            const auto r = static_cast<size_t>(order[at]);
            out.rings.x.insert(out.rings.x.end(), packed->rings.x.begin() + packed_starts[r], packed->rings.x.begin() + packed_starts[r + 1]);
            out.rings.y.insert(out.rings.y.end(), packed->rings.y.begin() + packed_starts[r], packed->rings.y.begin() + packed_starts[r + 1]);
            out.rings.sizes.push_back(packed->rings.sizes[r]);
            out.group.push_back(int64_t(g));
            out.variant.push_back(variant[g]);
        }
    }
    return out;
}
namespace {
struct Linear { double angle_degrees = 0, magnification = 1; bool mirror = false; };
struct Entries { double a = 1, b = 0, c = 0, d = 1; };
template <class W>
struct Placed {
    Linear linear;
    Entries entries;
    bool orthogonal = true;
    int8_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    W dx = 0, dy = 0;
};
template <class W>
Placed<W> placed(const Linear& part, W dx = 0, W dy = 0) {
    Placed<W> out;
    out.linear = part; out.dx = dx; out.dy = dy;
    out.orthogonal = transform::orthogonal(part);
    if (out.orthogonal) transform::settle_orthogonal(out);
    else { const auto e = transform::entries(part); out.entries = {e[0], e[1], e[2], e[3]}; }
    return out;
}
template <class W>
Placed<W> composed(const Placed<W>& base, const Placed<W>& then) {
    auto out = placed<W>(transform::compose(base.linear, then.linear));
    transform::apply(then, base.dx, base.dy, out.dx, out.dy);
    return out;
}
template <class W>
GroupLift lift_group_rows(const hier::ResolvePlan<int64_t>& plan,
    ColumnView x, ColumnView y, ColumnView sizes, ColumnView variant,
    ColumnView cell_of, const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, ColumnView group_of, ColumnView top_cell,
    ColumnView selected, bool has_selection, int threads) {
    using Transform = Placed<W>;
    struct Copy { int64_t pid, group, cell; Transform transform; };
    const auto nc = static_cast<size_t>(plan.n_cells);
    if (plan.n_cells < 0 || sizes.size() != variant.size() || sizes.size() != group_of.size() ||
        angle.size() != mag.size() || angle.size() != mirror.size() || angle.size() != cell_of.size())
        throw std::invalid_argument("merge interaction groups: invalid lift columns");
    auto starts = ring_starts(sizes);
    if (static_cast<uint64_t>(starts.back()) != x.size() || x.size() != y.size())
        throw std::invalid_argument("merge interaction groups: invalid vertex stream");
    std::vector<uint8_t> take(top_cell.size(), has_selection ? 0 : 1);
    for (auto g : selected) {
        if (g < 0 || static_cast<uint64_t>(g) >= take.size()) throw std::out_of_range("select names absent interaction groups");
        take[g] = 1;
    }
    for (auto c : top_cell) if (c < 0 || static_cast<uint64_t>(c) >= nc)
        throw std::invalid_argument("merge interaction groups: invalid resolution cell");
    std::vector<Transform> variants;
    variants.reserve(angle.size());
    for (size_t v = 0; v < angle.size(); ++v) {
        if (cell_of[v] < 0 || static_cast<uint64_t>(cell_of[v]) >= nc)
            throw std::invalid_argument("merge interaction groups: invalid variant cell");
        variants.push_back(placed<W>({angle[v], mag[v], mirror[v] != 0}, W{0}, W{0}));
    }
    // The reference's member order is group CSR, then identity members,
    // then rounds of incoming singles and column-fast lattice sites.
    Column ptr, members;
    group_csr(group_of, top_cell.size(), ptr, members);
    std::vector<Copy> arrived, cur;
    for (auto pid : members) {
        auto g = group_of[pid];
        if (!take[g]) continue;
        auto v = variant[pid];
        if (v < 0 || static_cast<uint64_t>(v) >= cell_of.size())
            throw std::invalid_argument("merge interaction groups: invalid row variant");
        Copy copy{pid, g, cell_of[v], Transform{}};
        (copy.cell == top_cell[g] ? arrived : cur).push_back(copy);
    }
    // Index placements once; a lattice remains symbolic until a member
    // actually climbs through it, exactly as the retained lift does.
    std::vector<Column> singles(nc), arrays(nc);
    for (int64_t s = 0; s < plan.n_single; ++s) singles.at(plan.s_ref_cell[s]).push_back(s);
    for (int64_t a = 0; a < plan.n_array; ++a) arrays.at(plan.a_ref_cell[a]).push_back(a);
    int64_t max_level = 0;
    for (size_t c = 0; c < nc; ++c) max_level = std::max(max_level, plan.level[c]);
    bool done = false;
    for (int64_t round = 0; round < max_level + 2; ++round) {
        if (std::all_of(cur.begin(), cur.end(), [&](const Copy& r) { return r.cell == top_cell[r.group]; })) {
            done = true;
            break;
        }
        std::vector<Copy> next;
        for (const auto& r : cur) if (r.cell == top_cell[r.group]) next.push_back(r);
        for (const auto& r : cur) {
            if (r.cell == top_cell[r.group]) continue;
            if (singles.at(r.cell).empty() && arrays.at(r.cell).empty())
                throw std::runtime_error("hier merge: a group member is not reachable from the level its group resolves at -- the group's top level and the hierarchy disagree");
            auto place = [&](int64_t parent, int64_t v, W dx, W dy) {
                auto step = variants.at(v);
                step.dx = dx; step.dy = dy;
                next.push_back({r.pid, r.group, parent, composed(r.transform, step)});
            };
            for (auto s : singles[r.cell]) place(plan.s_parent[s], plan.s_ref_ct[s], static_cast<W>(plan.s_dx[s]), static_cast<W>(plan.s_dy[s]));
            for (auto a : arrays[r.cell]) {
                const int64_t cols = plan.a_cols[a], rows = plan.a_rows[a];
                if (cols < 0 || rows < 0 || (cols && rows > std::numeric_limits<int64_t>::max()/cols))
                    throw std::invalid_argument("merge interaction groups: invalid array dimensions");
                for (int64_t k = 0; k < cols*rows; ++k) {
                    auto offset = [&](const int64_t* origin, const int64_t* cs, const int64_t* rs) {
                        return static_cast<W>(static_cast<uint64_t>(origin[a]) +
                            static_cast<uint64_t>(k % cols)*static_cast<uint64_t>(cs[a]) +
                            static_cast<uint64_t>(k / cols)*static_cast<uint64_t>(rs[a]));
                    };
                    place(plan.a_parent[a], plan.a_ref_ct[a], offset(plan.a_x, plan.a_csx, plan.a_rsx), offset(plan.a_y, plan.a_csy, plan.a_rsy));
                }
            }
        }
        cur.swap(next);
    }
    if (!done) throw std::runtime_error("hier merge: placement chain did not terminate");
    arrived.insert(arrived.end(), cur.begin(), cur.end());
    GroupLift out;
    Column offsets{0};
    for (const auto& r : arrived) {
        out.pid.push_back(r.pid); out.rings.sizes.push_back(sizes[r.pid]);
        offsets.push_back(offsets.back() + sizes[r.pid]);
    }
    out.rings.x.resize(offsets.back()); out.rings.y.resize(offsets.back());
    const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static)
    for (size_t k = 0; k < arrived.size(); ++k) {
        const auto& r = arrived[k];
        for (int64_t j = 0; j < sizes[r.pid]; ++j) {
            const auto src = starts[r.pid] + j, dst = offsets[k] + j;
            W ox, oy;
            transform::apply(r.transform, static_cast<W>(x[src]), static_cast<W>(y[src]), ox, oy);
            out.rings.x[dst] = ox; out.rings.y[dst] = oy;
        }
    }
    return out;
}
}  // namespace
GroupLift lift_groups(const hier::ResolvePlan<int64_t>& plan,
    ColumnView x, ColumnView y, ColumnView sizes, ColumnView variant,
    ColumnView cell_of, const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, ColumnView group_of, ColumnView top_cell,
    ColumnView selected, bool has_selection, bool narrow, int threads) {
    if (threads < 0) throw std::invalid_argument("merge interaction groups: negative thread count");
    if (narrow) return lift_group_rows<int32_t>(plan, x, y, sizes, variant, cell_of, angle, mag, mirror, group_of, top_cell, selected, has_selection, threads);
    return lift_group_rows<int64_t>(plan, x, y, sizes, variant, cell_of, angle, mag, mirror, group_of, top_cell, selected, has_selection, threads);
}
}  // namespace davinci::port::p5
