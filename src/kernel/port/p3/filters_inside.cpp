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
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include "port/p3/filters_detail.hpp"

namespace davinci::port::p3 {

namespace filters_detail {

namespace {
// The preserved containment predicate: classify vertices and doubled edge
// midpoints, reject proper crossings, exterior abutments and enclosed holes.
// RingStream supplies clockwise keyholes; retraced cuts are not walls.
struct RingPoint { I x, y; };
I product_sum(I ax, I ay, I bx, I by, bool subtract) {
    I first, second, result;
    if (__builtin_mul_overflow(ax, bx, &first) ||
        __builtin_mul_overflow(ay, by, &second) ||
        (subtract ? __builtin_sub_overflow(first, second, &result)
                  : __builtin_add_overflow(first, second, &result)))
        throw std::overflow_error("relation: integer product exceeds int128");
    return result;
}
I orient(RingPoint a, RingPoint b, RingPoint p) {
    return product_sum(b.x - a.x, b.y - a.y, p.y - a.y, p.x - a.x, true);
}
RingPoint point(const Rows& rows, size_t k, I scale = 1) {
    return {I(rows.rings.x[k]) * scale, I(rows.rings.y[k]) * scale};
}
int locate(const Rows& rows, size_t row, RingPoint p, I scale = 1) {
    bool parity = false;
    const auto first = rows.off[row], end = rows.off[row + 1];
    for (size_t k = first; k < end; ++k) {
        const auto a = point(rows, k, scale), b = point(rows, k + 1 == end ? first : k + 1, scale);
        const I cross = orient(a, b, p);
        if (!cross && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
                      std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y)) return 0;
        if ((a.y > p.y) != (b.y > p.y))
            parity ^= (b.y > a.y) == (cross > 0);
    }
    return parity ? 1 : -1;
}

}  // namespace
// `cut`: b's ring br's cut flags (cuts(b, br)), one per vertex -- given by a
// caller that tests many rows against one ring, so they are built once.
bool contained(const Rows& a, size_t ar, const Rows& b, size_t br, const uint8_t* cut) {
    const auto af = a.off[ar], ae = a.off[ar + 1], bf = b.off[br], be = b.off[br + 1];
    if (af == ae || bf == be) return false;
    for (size_t k = af; k < ae; ++k) {
        const auto p = point(a, k), q = point(a, k + 1 == ae ? af : k + 1);
        if (locate(b, br, p) < 0 || locate(b, br, {p.x + q.x, p.y + q.y}, 2) < 0) return false;
        bool same = false, anti = false;
        for (size_t j = bf; j < be; ++j) {
            if (cut[j - bf]) continue;
            const auto u = point(b, j), v = point(b, j + 1 == be ? bf : j + 1);
            const I o1 = orient(p, q, u), o2 = orient(p, q, v), o3 = orient(u, v, p), o4 = orient(u, v, q);
            if (((o1 < 0 && o2 > 0) || (o1 > 0 && o2 < 0)) &&
                ((o3 < 0 && o4 > 0) || (o3 > 0 && o4 < 0))) return false;
            if (o1 || o2 || o3 || o4) continue;
            const bool span = p.x != q.x
                ? std::max(std::min(p.x, q.x), std::min(u.x, v.x)) < std::min(std::max(p.x, q.x), std::max(u.x, v.x))
                : std::max(std::min(p.y, q.y), std::min(u.y, v.y)) < std::min(std::max(p.y, q.y), std::max(u.y, v.y));
            const I dot = product_sum(q.x - p.x, q.y - p.y, v.x - u.x, v.y - u.y, false);
            same |= span && dot > 0;
            anti |= span && dot < 0;
        }
        if (anti && !same && a.area2(ar) > 0) return false;
    }
    for (size_t j = bf; j < be; ++j) {
        const size_t prev = j == bf ? be - 1 : j - 1;
        if ((!cut[j - bf] || !cut[prev - bf]) && locate(a, ar, point(b, j)) > 0) return false;
    }
    return true;
}

namespace {

// The rows (ring order, ascending) of a keyhole ring stream whose outline has
// a sloped edge. A keyhole cut is not outline: it is the one sloped edge its
// ring walks both ways, so a sloped edge whose reverse is an edge of the same
// ring does not count. Whole-column steps: one pass marks the sloped edges,
// one sort of their (ring, from, to) keys, one binary search per sloped edge
// for its reverse, one compaction. Memory: 40 B per sloped edge.
std::vector<int64_t> sloped_outline_rows(const Rows& rows) {
    using Key = std::array<int64_t, 5>;
    std::vector<Key> forward;
    const size_t n = rows.rings.sizes.size();
    for (size_t r = 0; r < n; ++r) {
        const auto first = rows.off[r], end = rows.off[r + 1];
        for (size_t k = first; k < end; ++k) {
            const size_t to = k + 1 == end ? first : k + 1;
            if (rows.rings.x[to] != rows.rings.x[k] && rows.rings.y[to] != rows.rings.y[k])
                forward.push_back({int64_t(r), rows.rings.x[k], rows.rings.y[k],
                                   rows.rings.x[to], rows.rings.y[to]});
        }
    }
    std::vector<Key> sorted = forward;
    std::sort(sorted.begin(), sorted.end());
    std::vector<int64_t> out;
    for (const auto& e : forward) {
        const Key reverse{e[0], e[3], e[4], e[1], e[2]};
        if (!std::binary_search(sorted.begin(), sorted.end(), reverse)) out.push_back(e[0]);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// The rows of `all` (ascending, 0..count-1) that are not in `drop` (ascending).
std::vector<int64_t> complement_rows(size_t count, const std::vector<int64_t>& drop) {
    std::vector<int64_t> out;
    out.reserve(count - std::min(count, drop.size()));
    size_t d = 0;
    for (size_t r = 0; r < count; ++r) {
        while (d < drop.size() && drop[d] < int64_t(r)) ++d;
        if (d < drop.size() && drop[d] == int64_t(r)) continue;
        out.push_back(int64_t(r));
    }
    return out;
}

}  // namespace

// `covering`, `outside` and `overlapping` of two MERGED operands as ONE
// whole-layer call of the geometry core's relation, mapped back to the
// receiver's rows (hull order, ascending), into `out`; false when the form is
// not taken here (an unmerged side) and the caller keeps the per-row form.
// The 1.2.0 algorithm (python/davinci/_cppfilters.py at 7e98fa4d):
// `_cpp_cover` 1732-1785 (`Region.covering`, one call), and the
// `sharing_area` fallback of `outside` / `overlapping` (`Region.sharing_area`
// in `_kernel.pyx`: the geometry core's outside / not_outside), with
// `Region.rows_of` (`bridge::subset_rows`) for the row positions.
bool relation_whole_layer(api::PolygonSet& primary, api::PolygonSet& secondary, const std::string& mode,
                          int64_t lo, int64_t hi, bool negate, std::vector<int64_t>& out) {
    auto merged = [](api::PolygonSet& s) {
        return s.get_data().paths.empty() || (s.is_merge_normalized() && !s.is_merge_sticky_raw());
    };
    if (!merged(primary) || !merged(secondary)) return false;
    std::unique_ptr<api::PolygonSet> picked;
    if (mode == "covering")
        picked = negate ? primary.not_covering(secondary, lo, hi) : primary.covering(secondary, lo, hi);
    else if (mode == "outside")
        picked = negate ? primary.not_outside(secondary) : primary.outside(secondary);
    else if (mode == "overlapping")
        picked = negate ? primary.not_overlapping(secondary, lo, hi) : primary.overlapping(secondary, lo, hi);
    else
        return false;
    out = bridge::subset_rows(primary, *picked);
    if (std::any_of(out.begin(), out.end(), [](int64_t r) { return r < 0; })) return false;
    std::sort(out.begin(), out.end());
    return true;
}

// `inside` (keep_inside) / `not_inside` of a MERGED RECTILINEAR receiver by the
// area test, into `out` (receiver rows, hull order, ascending); false when the
// form is not taken here and the caller keeps the pair predicate.
//
// The 1.2.0 algorithm (`_cppfilters.py` at 7e98fa4d: `_cpp_region_inside`
// 2098-2195, `_inside_rows_by_area` 318-365, `_with_exact_near_rows` 367-398,
// `_sloped_polygon_rows` 69-112), step for step:
//  1. a receiver polygon P lies in the closure of the merged argument A iff
//     P - A has no area; P is part of the merged receiver R, so P - A is
//     P & (R - A): one exact boolean and the whole-layer area test
//     (`bridge::rows_sharing_area`) replace a point location per pair;
//  2. only the CANDIDATES (rows sharing area with A) can be inside, so the
//     boolean runs over them alone; when that area test declines, the
//     boolean runs over the whole receiver, and when the area test declines
//     again the geometry core's outside / not_outside relation answers;
//  3. a crossing of a sloped edge can round off the grid, so sloped argument
//     polygons are split off: the receiver polygons touching one (`near`)
//     are answered by the exact point predicate against the argument
//     polygons they touch -- never against the whole argument.
// Work: the booleans and the area tests are bounded by what interacts; the
// exact predicate runs on the near rows' candidate pairs only (counted in
// `inside_exact_pairs`).
bool inside_by_area(api::PolygonSet& receiver, api::PolygonSet& argument, bool keep_inside,
                    std::vector<int64_t>& out, const AreaLane& lane) {
    // 1.2.0 took this form for a merged rectilinear receiver only; the rest
    // kept the exact predicate over box-pair candidates.
    if (!receiver.is_merge_normalized() || receiver.is_merge_sticky_raw()) return false;
    if (!argument.get_data().paths.empty() &&
        (!argument.is_merge_normalized() || argument.is_merge_sticky_raw())) return false;
    const size_t count = bridge::polygon_count(receiver);
    out.clear();
    if (count == 0) return true;
    if (bridge::polygon_count(*receiver.non_rectilinear()) != 0) return false;
    // 3. split the sloped argument polygons off
    const Rows whole_rows(argument);
    const auto sloped = sloped_outline_rows(whole_rows);
    api::PolygonSet* rectilinear = &argument;
    std::unique_ptr<api::PolygonSet> rectilinear_part, near;
    if (!sloped.empty()) {
        const auto kept = complement_rows(whole_rows.rings.sizes.size(), sloped);
        rectilinear_part = bridge::select_polygons(argument, kept.data(), kept.size());
        rectilinear = rectilinear_part.get();
        auto sloped_part = bridge::select_polygons(argument, sloped.data(), sloped.size());
        near = receiver.interacting(*sloped_part, 1, std::numeric_limits<int64_t>::max());
    }
    // 1-2. the area test over the candidates, else over the whole receiver; the candidates
    // from the device lane where it takes the pair (the same rows: the join proposes the
    // polygons sharing a point, the area test decides them, bridge/rings.hpp)
    std::vector<int64_t> rows, candidates;
    bool decided = false;
    const bool on_device = lane.min_rings > 0 &&
                           bridge::rows_sharing_area_on_device(receiver, *rectilinear, false, lane.budget,
                                                               lane.min_rings, lane.min_join_rings, 0, candidates);
    if (on_device || bridge::rows_sharing_area(receiver, *rectilinear, false, candidates)) {
        std::vector<int64_t> inside;
        decided = true;
        if (!candidates.empty()) {
            auto chosen = bridge::select_polygons(receiver, candidates.data(), candidates.size());
            auto outside = bridge::boolean_exact(*chosen, *rectilinear, 2);
            std::vector<int64_t> found;
            decided = bridge::rows_sharing_area(*chosen, *outside, true, found);
            for (auto f : found) inside.push_back(candidates.at(size_t(f)));
        }
        if (decided) rows = keep_inside ? inside : complement_rows(count, inside);
    }
    if (!decided) {
        auto outside = bridge::boolean_exact(receiver, *rectilinear, 2);
        if (!bridge::rows_sharing_area(receiver, *outside, keep_inside, rows)) {
            auto selection = keep_inside ? receiver.outside(*outside) : receiver.not_outside(*outside);
            rows = bridge::subset_rows(receiver, *selection);
            if (std::any_of(rows.begin(), rows.end(), [](int64_t r) { return r < 0; })) return false;
            std::sort(rows.begin(), rows.end());
        }
    }
    if (!near || bridge::polygon_count(*near) == 0) {
        out = std::move(rows);
        return true;
    }
    // 3. the near rows' answers replaced by the exact predicate against the
    // argument polygons they touch
    auto near_rows = bridge::subset_rows(receiver, *near);
    if (std::any_of(near_rows.begin(), near_rows.end(), [](int64_t r) { return r < 0; })) return false;
    auto touching = argument.interacting(*near, 1, std::numeric_limits<int64_t>::max());
    const Rows near_stream(*near), touching_stream(*touching);
    const auto query = filtering::polygon_relation_candidates(near->get_data(), touching->get_data());
    // one parallel pass over the near rows' candidate pairs (keep_rows
    // carries a thrown overflow out of the parallel region)
    const auto inside_near = keep_rows(near_rows.size(), [&](size_t r) {
        for (int32_t j : query.rows.at(r)) {
            inside_exact_pairs.fetch_add(1, std::memory_order_relaxed);
            if (contained(near_stream, r, touching_stream, size_t(j))) return true;
        }
        return false;
    });
    std::vector<uint8_t> near_in(near_rows.size(), 0);
    for (auto r : inside_near) near_in[size_t(r)] = 1;
    std::vector<int64_t> replaced = near_rows;
    std::sort(replaced.begin(), replaced.end());
    std::set_difference(rows.begin(), rows.end(), replaced.begin(), replaced.end(), std::back_inserter(out));
    for (size_t r = 0; r < near_rows.size(); ++r)
        if (bool(near_in[r]) == keep_inside) out.push_back(near_rows[r]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

}  // namespace filters_detail
int64_t inside_exact_pair_count() { return inside_exact_pairs.load(); }
int64_t inside_cut_flag_build_count() { return inside_cut_flag_builds.load(); }
int64_t inside_area_answer_count() { return inside_area_answers.load(); }
int64_t relation_whole_answer_count() { return relation_whole_answers.load(); }

}  // namespace davinci::port::p3
