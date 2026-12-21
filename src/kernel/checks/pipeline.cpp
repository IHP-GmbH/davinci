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

#include "checks/pipeline.hpp"

#include "checks/distance_checks.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace davinci::checks::detail {

namespace {

// Local pools at or below this size are scanned directly; a grid only pays off for
// larger pools (a contact subject has 4 edges and a few dozen local metal edges).
constexpr i64 kPoolGridMin = 64;

// Grows a stamp or buffer array to at least n entries (new entries -1, never stamped).
inline void ensure_stamp(std::vector<i64>& v, i64 n) {
    if (static_cast<i64>(v.size()) < n) {
        v.resize(static_cast<std::size_t>(n), -1);
    }
}

// An edge array as the grids read it: rows of four int64 coordinates.
inline const i64* rows(const Edge* e) { return reinterpret_cast<const i64*>(e); }

// Intruder polygons with strict Chebyshev bbox distance < d from the subject bbox, via
// the uniform grid, into sc.cand. Scratch is proportional to the cells touched by the
// subject (a small open-addressed set), not to the polygon count; cells and items are
// walked in grid order, so the candidate order is deterministic.
void find_candidates_local(Scratch& sc, const BBox& s, const BBox* ibb, const Grid& grid, double d,
                           i64 skip_poly) {
    sc.cand.clear();
    const GridParams& g = grid.g;
    i64 di = ceil_i64(d);
    i64 cx1 = floordiv(s.xlo - di - g.gx0, g.cs);
    i64 cy1 = floordiv(s.ylo - di - g.gy0, g.cs);
    i64 cx2 = floordiv(s.xhi + di - g.gx0, g.cs);
    i64 cy2 = floordiv(s.yhi + di - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;

    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();
    i64 total = 0;
    for (i64 cy = cy1; cy <= cy2; ++cy)
        for (i64 cx = cx1; cx <= cx2; ++cx) {
            i64 cell = cy * g.nx + cx;
            total += counts[cell + 1] - counts[cell];
        }
    if (total == 0) {
        return;
    }

    // Keep load <= 0.5. Polygon ids are non-negative, so -1 is an empty slot.
    std::size_t hash_cap = 1;
    while (hash_cap < static_cast<std::size_t>(2 * total)) hash_cap *= 2;
    if (sc.hash_keys.size() < hash_cap) {
        sc.hash_keys.resize(hash_cap, -1);
    }
    std::int32_t* keys = sc.hash_keys.data();
    const std::size_t mask = hash_cap - 1;
    sc.hash_used.clear();
    for (i64 cy = cy1; cy <= cy2; ++cy) {
        for (i64 cx = cx1; cx <= cx2; ++cx) {
            i64 cell = cy * g.nx + cx;
            for (i64 k = counts[cell]; k < counts[cell + 1]; ++k) {
                std::int32_t oi = items[k];
                if (oi == skip_poly) {
                    continue;
                }
                std::size_t slot =
                    static_cast<std::size_t>((static_cast<i64>(oi) * static_cast<i64>(2654435761LL)) &
                                             static_cast<i64>(mask));
                while (keys[slot] != -1 && keys[slot] != oi) {
                    slot = (slot + 1) & mask;
                }
                if (keys[slot] == oi) {
                    continue;
                }
                keys[slot] = oi;
                sc.hash_used.push_back(slot);

                const BBox& b = ibb[oi];
                i64 dx1 = b.xlo - s.xhi;
                i64 dx2 = s.xlo - b.xhi;
                i64 dx = dx1 > dx2 ? dx1 : dx2;
                if (dx < 0) dx = 0;
                i64 dy1 = b.ylo - s.yhi;
                i64 dy2 = s.ylo - b.yhi;
                i64 dy = dy1 > dy2 ? dy1 : dy2;
                if (dy < 0) dy = 0;
                i64 cheb = dx > dy ? dx : dy;
                if (static_cast<double>(cheb) < d) {
                    sc.cand.push_back(oi);
                }
            }
        }
    }
    for (std::size_t slot : sc.hash_used) {
        keys[slot] = -1;
    }
}

// Whether the edge's bounding box misses the region [rlox, rhix] x [rloy, rhiy].
inline bool outside_region(const Edge& e, i64 rlox, i64 rloy, i64 rhix, i64 rhiy) {
    return (e.x1 < e.x2 ? e.x1 : e.x2) > rhix || (e.x2 > e.x1 ? e.x2 : e.x1) < rlox ||
           (e.y1 < e.y2 ? e.y1 : e.y2) > rhiy || (e.y2 > e.y1 ? e.y2 : e.y1) < rloy;
}

// ------------------------------------------------------------------ the positive pair pipeline
//
// One subject polygon's "< d" pairs: pass 0 asks the pair rules about every candidate
// pair between the subject's edges and its local pool, the shielding pass drops the
// markers a real edge (the subject's own or the pool's) hides, and the survivors are
// written as 10-column rows (first edge, second edge, subject group, partner group).
//
// Pairs are counted once: an intra pair through its lower subject edge (the mirror is
// skipped through `pool_owner`), and in a self pool an unordered polygon pair through its
// lower-index polygon (the higher-index polygon's edges then act as shields only).
// `pool_tags` holds candidate polygon index + 1, 0 for the subject's own edges.

// The local pool of one subject, and the grids over it, as the pipeline reads them.
struct SubjectPool {
    const Edge* subject_edges = nullptr;
    i64 subject_count = 0;
    const Edge* pool_edges = nullptr;
    const i64* pool_tags = nullptr;
    const i64* pool_owner = nullptr;  // subject-edge index of a pool edge that IS one, else -1
    i64 pool_count = 0;
    i64 own_tag = 0;
    i64 subject_index = 0;
    bool self_pool = false;
    const Grid* pool_grid = nullptr;     // null: the pool is scanned directly (small pools)
    const Grid* subject_grid = nullptr;  // null: the subject edges are scanned directly
    // NetMatch::Different in a self pool: the pool holds every polygon near the subject,
    // `pool_nets[tag - 1]` is a pool polygon's net, and a pair is judged in two runs (see
    // pair_is_shielded). Otherwise false and unused.
    bool two_runs = false;
    i64 subject_net = 0;
    const i64* pool_nets = nullptr;
    // what the leading-part order reads (see "which part leads"): the subject's neighbours
    // whole (null: none -- the pool is complete or there is no other polygon), the rule
    // distance in whole dbu, and the frames the order is decided in (PipelineParams)
    const Neighbours* neighbours = nullptr;
    i64 rule_reach = 0;
    const OrderFrame* order_frames = nullptr;
    int order_frame_count = 0;
};

// The bounding box of a marker's two edges: every connecting edge a shield must cross
// lies inside it.
inline BBox marker_box(const Marker& m) {
    const Edge& f = m.first;
    const Edge& s = m.second;
    return {imin(imin(f.x1, f.x2), imin(s.x1, s.x2)), imin(imin(f.y1, f.y2), imin(s.y1, s.y2)),
            imax(imax(f.x1, f.x2), imax(s.x1, s.x2)), imax(imax(f.y1, f.y2), imax(s.y1, s.y2))};
}

// Whether the edge's bounding box misses `box` -- such an edge cannot shield a marker
// whose box it is (the pair rules' contract, shields_marker).
inline bool edge_misses_box(const Edge& e, const BBox& box) {
    return imin(e.x1, e.x2) > box.xhi || imax(e.x1, e.x2) < box.xlo || imin(e.y1, e.y2) > box.yhi ||
           imax(e.y1, e.y2) < box.ylo;
}

// ------------------------------------------------------------------ which part leads
//
// THE ORDER OF A MARKER'S PARTS. Shielding names a marker's connectors from the order of its
// two parts, and where a shield meets both connectors at one grid point the verdict differs
// between the two orders (pair_rules.hpp, shielding_of). The marker's own order -- the subject
// edge first -- is an accident of polygon and edge numbering, so such a verdict is settled
// the way KLayout 0.30.9's answers settle it, measured on random scenes and twin layouts:
//   - two edges of ONE polygon: the order depends on the SCAN SET, the subject's own edges
//     plus every neighbour edge that touches the subject's box grown by d (a neighbour: a
//     polygon whose box comes within Chebyshev distance < d of the subject's box). Up to
//     kScanSetInOrder edges, the earlier edge in the polygon's order leads: the outer
//     contour before the holes, the holes by edge count and then by their lowest (then
//     leftmost) vertex, each contour from its lowest (then leftmost) vertex with the
//     material on its right (19,936 of 19,936 pairs, all in scan sets below 100 edges).
//     Above it, the edge whose bounding box starts further right leads (61,231 of
//     61,231 pairs with unequal lefts in scan sets above 100 edges); equal lefts follow no
//     simple rule there (24,027 of 50,504 the polygon's order) and keep the polygon's order.
//     Both orders are read in the layout's TOP frame (PipelineParams::order_frames): a
//     plate of 12,000 sloped holes reports 487,891 pairs rotated by 180 degrees and 488,103
//     as drawn. An answer placed in several orientations is settled when they all agree,
//     and refused (thrown) when they do not;
//   - edges of TWO polygons: each polygon is asked once with its own part leading, and the
//     marker is dropped only when some shield hides it in the one order AND some shield
//     (maybe another) hides it in the other (pair_is_shielded);
//   - a two-layer check: the given order, the subject layer's part leading.
// It is asked only on an order-dependent verdict -- about 1 marker in 4,000 -- so the
// lookups it needs, a contour walk and the scan-set count, are cached per thread and
// subject.

// Scan sets of at most this many edges keep the polygon's order (see above).
constexpr i64 kScanSetInOrder = 100;

// The point (x, y) in the order frame.
inline void framed(const OrderFrame& f, i64 x, i64 y, i64& fx, i64& fy) {
    fx = f.a * x + f.b * y;
    fy = f.c * x + f.d * y;
}

// Whether the vertex (ax, ay) lies before (bx, by) in the order frame: lower there, or as
// low and further left.
inline bool lower_then_left(const OrderFrame& f, i64 ax, i64 ay, i64 bx, i64 by) {
    i64 fax, fay, fbx, fby;
    framed(f, ax, ay, fax, fay);
    framed(f, bx, by, fbx, fby);
    return fay < fby || (fay == fby && fax < fbx);
}

// The left side of edge e's bounding box in the order frame.
inline i64 framed_left(const OrderFrame& f, const Edge& e) {
    return imin(f.a * e.x1 + f.b * e.y1, f.a * e.x2 + f.b * e.y2);
}

// Whether edge k ends where edge k + 1 starts: two neighbours of one contour.
inline bool chained(const Edge* e, i64 k) { return e[k].x2 == e[k + 1].x1 && e[k].y2 == e[k + 1].y1; }

// The contour holding edge i of a polygon's edges e[0, n): the run of chained edges around
// it; its start vertex in the order frame `f` and the edge it starts with there (the edge
// leaving that vertex, or with a mirroring frame -- where the contour runs backwards -- the
// edge arriving at it); and its sense, read where it is frame-free: at the lowest (then
// leftmost) vertex of the edges' own frame an outer contour (material on the right, y up)
// turns right, a hole left. A zero turn (only a degenerate spike can make one there)
// counts as outer. O(contour length).
ContourPlace contour_of(const Edge* e, i64 n, i64 i, const OrderFrame& f) {
    ContourPlace c;
    c.lo = i;
    while (c.lo > 0 && chained(e, c.lo - 1)) {
        --c.lo;
    }
    c.hi = i + 1;
    while (c.hi < n && chained(e, c.hi - 1)) {
        ++c.hi;
    }
    const OrderFrame own;
    i64 extreme = c.lo, start = c.lo;
    for (i64 k = c.lo + 1; k < c.hi; ++k) {
        if (lower_then_left(own, e[k].x1, e[k].y1, e[extreme].x1, e[extreme].y1)) {
            extreme = k;
        }
        if (lower_then_left(f, e[k].x1, e[k].y1, e[start].x1, e[start].y1)) {
            start = k;
        }
    }
    const Edge& in = e[extreme == c.lo ? c.hi - 1 : extreme - 1];
    const Edge& out = e[extreme];
    const __int128 turn = static_cast<__int128>(in.x2 - in.x1) * (out.y2 - out.y1) -
                          static_cast<__int128>(in.y2 - in.y1) * (out.x2 - out.x1);
    c.hole = turn > 0;
    c.sx = e[start].x1;
    c.sy = e[start].y1;
    c.forward = !f.mirrors();
    c.first = c.forward ? start : (start == c.lo ? c.hi - 1 : start - 1);
    return c;
}

// Edge k's place along its contour c in the order frame: 0 for the edge the contour
// starts with there.
inline i64 place_along(const ContourPlace& c, i64 k) {
    const i64 size = c.hi - c.lo;
    return c.forward ? (k - c.first + size) % size : (c.first - k + size) % size;
}

// Whether the segment e meets the closed box [lox, hix] x [loy, hiy], its own bounding box
// touching the box (precondition): an axis-parallel edge then does; a sloped one unless all
// four corners lie strictly on one side of its line. O(1), exact (128-bit products).
bool sloped_edge_meets_box(const Edge& e, i64 lox, i64 loy, i64 hix, i64 hiy) {
    if (e.x1 == e.x2 || e.y1 == e.y2) {
        return true;
    }
    const i64 dx = e.x2 - e.x1, dy = e.y2 - e.y1;
    int below = 0, above = 0;
    const i64 xs[2] = {lox, hix}, ys[2] = {loy, hiy};
    for (const i64 x : xs) {
        for (const i64 y : ys) {
            const __int128 side = static_cast<__int128>(dx) * (y - e.y1) - static_cast<__int128>(dy) * (x - e.x1);
            below += side < 0;
            above += side > 0;
        }
    }
    return below < 4 && above < 4;
}

// Whether neighbour edge e counts toward the scan set of a subject whose box grown by the
// rule distance is [lox, hix] x [loy, hiy]: not a point, and touching that box.
inline bool counts_in_scan_set(const Edge& e, i64 lox, i64 loy, i64 hix, i64 hiy) {
    if (e.x1 == e.x2 && e.y1 == e.y2) {
        return false;
    }
    if (imin(e.x1, e.x2) > hix || imax(e.x1, e.x2) < lox || imin(e.y1, e.y2) > hiy || imax(e.y1, e.y2) < loy) {
        return false;
    }
    return sloped_edge_meets_box(e, lox, loy, hix, hiy);
}

// Whether polygon box b is a neighbour of a subject with box s: Chebyshev distance < reach.
inline bool is_neighbour_box(const BBox& b, const BBox& s, i64 reach) {
    return imax(b.xlo - s.xhi, s.xlo - b.xhi) < reach && imax(b.ylo - s.yhi, s.ylo - b.yhi) < reach;
}

// The size of the subject's scan set (see above), counted only as far as
// kScanSetInOrder + 1: beyond that the exact value changes nothing. The subject's edges
// first; then the neighbour edges from the pool when it holds every neighbour edge near
// the subject's box, or else (a hollow subject's pool) from the neighbours' polygons
// themselves, each polygon visited once through the first grid cell it shares with the
// subject's grown box. O(subject edges + pool edges), or O(cells + neighbour edges) for a
// hollow subject; asked once per subject that has an order-dependent verdict.
i64 scan_set_size(const SubjectPool& sp) {
    constexpr i64 cap = kScanSetInOrder + 1;
    i64 count = 0;
    BBox s{0, 0, 0, 0};
    for (i64 k = 0; k < sp.subject_count; ++k) {
        const Edge& e = sp.subject_edges[k];
        if (k == 0) {
            s = {imin(e.x1, e.x2), imin(e.y1, e.y2), imax(e.x1, e.x2), imax(e.y1, e.y2)};
        } else {
            s = {imin(s.xlo, imin(e.x1, e.x2)), imin(s.ylo, imin(e.y1, e.y2)), imax(s.xhi, imax(e.x1, e.x2)),
                 imax(s.yhi, imax(e.y1, e.y2))};
        }
        count += !(e.x1 == e.x2 && e.y1 == e.y2);
    }
    if (count >= cap || sp.subject_count == 0) {
        return count;
    }
    const i64 r = sp.rule_reach;
    const i64 lox = s.xlo - r, loy = s.ylo - r, hix = s.xhi + r, hiy = s.yhi + r;
    const Neighbours* nb = sp.neighbours;
    if (nb == nullptr || !nb->pool_is_partial || nb->bbox_grid == nullptr) {
        for (i64 j = 0; j < sp.pool_count && count < cap; ++j) {
            const i64 tag = sp.pool_tags[j];
            if (tag == 0 || (nb != nullptr && !is_neighbour_box(nb->layer->bb[tag - 1], s, r))) {
                continue;
            }
            count += counts_in_scan_set(sp.pool_edges[j], lox, loy, hix, hiy);
        }
        return count;
    }
    const Grid& grid = *nb->bbox_grid;
    const GridParams& g = grid.g;
    i64 cx1 = floordiv(lox - g.gx0, g.cs), cy1 = floordiv(loy - g.gy0, g.cs);
    i64 cx2 = floordiv(hix - g.gx0, g.cs), cy2 = floordiv(hiy - g.gy0, g.cs);
    cx1 = imax(cx1, 0);
    cy1 = imax(cy1, 0);
    cx2 = imin(cx2, g.nx - 1);
    cy2 = imin(cy2, g.ny - 1);
    for (i64 cy = cy1; cy <= cy2 && count < cap; ++cy) {
        for (i64 cx = cx1; cx <= cx2 && count < cap; ++cx) {
            const i64 cell = cy * g.nx + cx;
            for (i64 k = grid.counts[cell]; k < grid.counts[cell + 1] && count < cap; ++k) {
                const i64 oi = grid.items[k];
                const BBox& b = nb->layer->bb[oi];
                if (oi == nb->subject || !is_neighbour_box(b, s, r)) {
                    continue;
                }
                i64 bx1, by1, bx2, by2;
                bbox_cells(b, g, bx1, by1, bx2, by2);
                if (imax(bx1, cx1) != cx || imax(by1, cy1) != cy) {
                    continue;  // counted in the first cell the two share
                }
                for (i64 j = nb->layer->off[oi]; j < nb->layer->off[oi + 1] && count < cap; ++j) {
                    count += counts_in_scan_set(nb->layer->e[j], lox, loy, hix, hiy);
                }
            }
        }
    }
    return count;
}

// The contour of subject edge i read in order frame `f`: from the cache when `cache` is
// given and holds it (else walked, and cached when `cache` is given). The cache serves the
// first order frame only.
ContourPlace subject_contour(const SubjectPool& sp, i64 i, const OrderFrame& f, LeadCache* cache) {
    if (cache == nullptr) {
        return contour_of(sp.subject_edges, sp.subject_count, i, f);
    }
    for (int k = 0; k < cache->contours_known; ++k) {
        if (cache->contours[k].lo <= i && i < cache->contours[k].hi) {
            return cache->contours[k];
        }
    }
    const int slot = cache->next_slot;
    cache->contours[slot] = contour_of(sp.subject_edges, sp.subject_count, i, f);
    cache->next_slot = 1 - slot;
    cache->contours_known = cache->contours_known < 2 ? cache->contours_known + 1 : 2;
    return cache->contours[slot];
}

// Whether polygon edge i comes before edge j in the polygon's order above (both of the
// subject), read in order frame `f`. O(1) on cached contours, else O(contour length).
bool earlier_in_polygon(const SubjectPool& sp, i64 i, i64 j, const OrderFrame& f, LeadCache* cache) {
    const ContourPlace a = subject_contour(sp, i, f, cache);
    const ContourPlace b = subject_contour(sp, j, f, cache);
    if (a.lo != b.lo) {
        if (a.hole != b.hole) {
            return !a.hole;  // the outer contour first
        }
        const i64 size_a = a.hi - a.lo, size_b = b.hi - b.lo;
        if (size_a != size_b) {
            return size_a < size_b;
        }
        return lower_then_left(f, a.sx, a.sy, b.sx, b.sy);
    }
    return place_along(a, i) < place_along(a, j);
}

// Whether subject edge i leads subject edge j (one polygon) in the order above, read in
// order frame `f`: by the polygon's order in a scan set of at most kScanSetInOrder edges,
// else the edge whose box starts further right, the polygon's order on a tie. `scan_set`
// is the subject's scan-set size.
bool subject_edge_leads(const SubjectPool& sp, i64 i, i64 j, i64 scan_set, const OrderFrame& f,
                        LeadCache* cache) {
    if (scan_set > kScanSetInOrder) {
        const i64 left_i = framed_left(f, sp.subject_edges[i]);
        const i64 left_j = framed_left(f, sp.subject_edges[j]);
        if (left_i != left_j) {
            return left_i > left_j;
        }
    }
    return earlier_in_polygon(sp, i, j, f, cache);
}

// Whether an order-dependent verdict (AsGiven or Swapped) on a pair of ONE polygon, or of a
// two-layer check, hides the marker of `p`, settled as above. For one polygon the order is
// read in every order frame; throws std::runtime_error when they disagree (the answer is
// placed in orientations that need different verdicts). O(frames) on cached lookups, else
// a contour walk per frame and one scan-set count per subject (cached).
bool order_dependent_hides(const SubjectPool& sp, const Pair& p, Shielding verdict, LeadCache& cache) {
    if (!sp.self_pool) {
        return verdict == Shielding::AsGiven;  // two layers: the subject layer's part leads
    }
    if (cache.scan_set < 0) {
        cache.scan_set = scan_set_size(sp);
    }
    const i64 j = sp.pool_owner[p.lj];
    const bool subject_part_leads =
        subject_edge_leads(sp, p.ei, j, cache.scan_set, sp.order_frames[0], &cache);
    for (int k = 1; k < sp.order_frame_count; ++k) {
        if (subject_edge_leads(sp, p.ei, j, cache.scan_set, sp.order_frames[k], nullptr) != subject_part_leads) {
            throw std::runtime_error("distance check: a shield verdict differs between the orientations of "
                                     "the placements");
        }
    }
    return (verdict == Shielding::AsGiven) == subject_part_leads;
}

// ------------------------------------------------------------------ the first edge of a one-polygon pair
//
// KLAYOUT 0.30.9'S PICK (decision 349, the owner: first_edges / second_edges stay, one edge of a one-layer pair
// to each, by KLayout's own rule). Of a pair of two edges of ONE polygon KLayout keeps as first the object its
// box scanner reports first (dbRegionCheckUtils.cc, Edge2EdgeCheckBase::add: no swap within a layer), and
// first_edges / second_edges hand the pair out in that order (dbAsIfFlatEdgePairs.cc, dbDeepEdgePairs.cc).
// A single-polygon check (width, notch: run_single_polygon_check) enters the polygon's edges in its stored
// order -- the outer contour, then the holes by edge count and then by their points, each contour from its
// lowest (then leftmost) vertex, the outer one clockwise and a hole counter-clockwise: the order the kernel
// holds them in -- and scans them (db::box_scanner::do_process): up to 100 objects every overlapping pair
// (i, j) with i before j, i first; above, a sweep -- the boxes sorted by bottom and taken in bands, each band
// sorted by left, a pair reported once with the later one in the band's order first. The sweep is replayed
// below with the same sorts and partitions on the same sequence, so it gives the same order. Deep mode does
// all of it per cell, on the polygon in the cell's own frame (measured on 0.30.9: a cell placed in the eight
// orientations gives the cell frame's pick in each): the frame the kernel is handed. A pair of TWO polygons
// keeps the kernel's order (the polygon met first, first). A space check's one-polygon pairs take the same
// single-polygon rule (KLayout's own scan set there also holds the neighbours' edges; the owner, 15 Dec:
// "for space, it should randomly pick one and give the other").

namespace {

// The rank of every edge of one polygon in KLayout's stored order (above). The contours are the runs of
// chained edges; a contour is a hole when it turns left at its lowest (then leftmost) start vertex; the outer
// contours keep their order and come first, the holes follow by edge count and then by their vertices from
// that start vertex (lower, then further left). O(n log n) for many holes, O(n) else.
void klayout_edge_ranks(const Edge* e, i64 n, std::vector<i64>& rank) {
    struct Contour {
        i64 lo, hi, start;
        bool hole;
    };
    thread_local std::vector<Contour> contours;
    contours.clear();
    for (i64 lo = 0; lo < n;) {
        i64 hi = lo + 1;
        while (hi < n && chained(e, hi - 1)) {
            ++hi;
        }
        i64 start = lo;
        for (i64 k = lo + 1; k < hi; ++k) {
            if (e[k].y1 < e[start].y1 || (e[k].y1 == e[start].y1 && e[k].x1 < e[start].x1)) {
                start = k;
            }
        }
        const Edge& in = e[start == lo ? hi - 1 : start - 1];
        const Edge& out = e[start];
        const __int128 turn = static_cast<__int128>(in.x2 - in.x1) * (out.y2 - out.y1) -
                              static_cast<__int128>(in.y2 - in.y1) * (out.x2 - out.x1);
        contours.push_back({lo, hi, start, turn > 0});
        lo = hi;
    }
    std::stable_sort(contours.begin(), contours.end(), [e](const Contour& a, const Contour& b) {
        if (a.hole != b.hole) {
            return !a.hole;
        }
        if (!a.hole) {
            return false;
        }
        const i64 na = a.hi - a.lo, nb = b.hi - b.lo;
        if (na != nb) {
            return na < nb;
        }
        for (i64 k = 0; k < na; ++k) {
            const Edge& ea = e[a.lo + (a.start - a.lo + k) % na];
            const Edge& eb = e[b.lo + (b.start - b.lo + k) % nb];
            if (ea.y1 != eb.y1) {
                return ea.y1 < eb.y1;
            }
            if (ea.x1 != eb.x1) {
                return ea.x1 < eb.x1;
            }
        }
        return false;
    });
    rank.assign(static_cast<std::size_t>(n), 0);
    i64 r = 0;
    for (const Contour& c : contours) {
        const i64 m = c.hi - c.lo;
        for (i64 k = 0; k < m; ++k) {
            rank[static_cast<std::size_t>(c.lo + (c.start - c.lo + k) % m)] = r++;
        }
    }
}

// KLayout's sweep (db::box_scanner::do_process above its brute-force threshold, fill factor 2) over the edges
// e[0, n) entered in the order `order` (insertion position -> edge), with the enlargement `enl`: for every wanted
// pair k (edges a[k], b[k]), first[k] = the edge reported first, -1 if the scanner never tests the pair.
//
// WHICH ONE IS FIRST, WITHOUT THE PAIR LOOP. The scanner reports a pair once, the first time it is tested; the
// later object of the two by the bottom sort enters in some band, and the other is still in that band then (two
// boxes that overlap with `enl` cannot leave it before); in that band's sweep by left the one sorted later is
// processed as the new object while the other is still in the window, so the pair is tested there, the
// later-sorted one first. Replaying the bands (the sort by bottom, each band's partition and sort by left, every
// window partition of its sweep -- they set the next band's input order, and so how its ties sort) then gives
// every wanted pair's order from its band's positions alone: O(n log n) plus the windows, not every candidate
// pair as the scanner pays.
void sweep_first(const Edge* e, const std::vector<i64>& order, i64 enl, const i64* a, const i64* b, i64 count,
                 std::vector<i64>& first) {
    const std::size_t n = order.size();
    thread_local std::vector<BBox> bb;
    thread_local std::vector<std::size_t> pp, ins, adj_off, adj;
    thread_local std::vector<i64> entered, pos;
    thread_local std::vector<i64> deciding;
    bb.resize(n);
    ins.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        const Edge& g = e[order[k]];
        bb[k] = {imin(g.x1, g.x2), imin(g.y1, g.y2), imax(g.x1, g.x2), imax(g.y1, g.y2)};
        ins[static_cast<std::size_t>(order[k])] = k;
    }
    // the wanted pairs of every object (insertion positions), CSR
    adj_off.assign(n + 1, 0);
    for (i64 k = 0; k < count; ++k) {
        ++adj_off[ins[static_cast<std::size_t>(a[k])] + 1];
        ++adj_off[ins[static_cast<std::size_t>(b[k])] + 1];
    }
    for (std::size_t k = 0; k < n; ++k) {
        adj_off[k + 1] += adj_off[k];
    }
    adj.resize(adj_off[n]);
    {
        std::vector<std::size_t> fill(adj_off.begin(), adj_off.end() - 1);
        for (i64 k = 0; k < count; ++k) {
            adj[fill[ins[static_cast<std::size_t>(a[k])]]++] = static_cast<std::size_t>(k);
            adj[fill[ins[static_cast<std::size_t>(b[k])]]++] = static_cast<std::size_t>(k);
        }
    }
    first.assign(static_cast<std::size_t>(count), -1);
    entered.assign(n, -1);
    pos.resize(n);
    deciding.clear();
    pp.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        pp[k] = k;
    }
    const auto overlap = [&](std::size_t i, std::size_t j) {
        const BBox& b1 = bb[i];
        const BBox& b2 = bb[j];
        return b1.xlo < b2.xhi + enl && b2.xlo < b1.xhi + enl && b1.ylo < b2.yhi + enl && b2.ylo < b1.yhi + enl;
    };
    std::sort(pp.begin(), pp.end(), [&](std::size_t x, std::size_t y) { return bb[x].ylo < bb[y].ylo; });
    i64 y = bb[pp.front()].ylo;
    auto current = pp.begin();
    auto future = pp.begin();
    i64 band = 0;
    while (future != pp.end()) {
        const i64 below = y + 1 - enl;
        current = std::partition(current, future, [&](std::size_t k) { return bb[k].yhi < below; });
        const auto min_band = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(double(future - current) * 2.0));
        i64 yy = y;
        do {
            yy = bb[*future].ylo;
            do {
                const std::size_t obj = *future;
                entered[obj] = band;
                for (std::size_t q = adj_off[obj]; q < adj_off[obj + 1]; ++q) {
                    const std::size_t k = adj[q];
                    const std::size_t other = ins[static_cast<std::size_t>(a[k])] == obj ? ins[static_cast<std::size_t>(b[k])]
                                                                                          : ins[static_cast<std::size_t>(a[k])];
                    if (other == obj || entered[other] >= 0) {
                        deciding.push_back(static_cast<i64>(k));
                    }
                }
                ++future;
            } while (future != pp.end() && bb[*future].ylo == yy);
        } while (future != pp.end() && future - current < min_band);
        std::sort(current, future, [&](std::size_t x, std::size_t z) { return bb[x].xlo < bb[z].xlo; });
        if (!deciding.empty()) {
            for (auto t = current; t != future; ++t) {
                pos[*t] = t - pp.begin();
            }
            for (const i64 k : deciding) {
                const std::size_t ia = ins[static_cast<std::size_t>(a[k])], ib = ins[static_cast<std::size_t>(b[k])];
                if (ia != ib && overlap(ia, ib)) {
                    first[static_cast<std::size_t>(k)] = pos[ia] > pos[ib] ? a[k] : b[k];
                }
            }
            deciding.clear();
        }
        // the band's sweep by left: only its window partitions, which order the next band's input
        auto c = current;
        auto f = current;
        i64 x = bb[*c].xlo;
        while (f != future) {
            const i64 left_of = x + 1 - enl;
            c = std::partition(c, f, [&](std::size_t k) { return bb[k].xhi < left_of; });
            const auto min_box = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(double(f - c) * 2.0));
            i64 xx = x;
            do {
                xx = bb[*f].xlo;
                do {
                    ++f;
                } while (f != future && bb[*f].xlo == xx);
            } while (f != future && f - c < min_box);
            x = xx;
        }
        y = yy;
        ++band;
    }
    // a giant polygon's buffers are not kept for the thread's lifetime (a few tens of bytes an edge)
    if (n > (static_cast<std::size_t>(1) << 20)) {
        std::vector<BBox>().swap(bb);
        std::vector<std::size_t>().swap(pp);
        std::vector<std::size_t>().swap(ins);
        std::vector<std::size_t>().swap(adj_off);
        std::vector<std::size_t>().swap(adj);
        std::vector<i64>().swap(entered);
        std::vector<i64>().swap(pos);
        std::vector<i64>().swap(deciding);
    }
}

}  // namespace


// Pass 0 for the subject edges [edge_lo, edge_hi): every pool edge that passes the
// candidate filters and that the pair rules report, appended to `pairs` in subject-edge
// order, pool candidates in grid order. `lookup` supplies this thread's stamp arrays
// (sized to the pool) and stamp counter; the pool and its grid are only read, so threads
// may run disjoint edge ranges of one subject at once. Cost: one grid query per subject
// edge, one pair-rules question per candidate within the box distance d.
void admissible_pairs(const SubjectPool& sp, const PipelineParams& pp, i64 edge_lo, i64 edge_hi,
                      Scratch& lookup, std::vector<Pair>& pairs) {
    const PairRules& rules = *pp.rules;
    const double d = pp.d;
    const i64 di = ceil_i64(d);
    Marker marker;
    for (i64 ei = edge_lo; ei < edge_hi; ++ei) {
        const Edge& a = sp.subject_edges[ei];
        i64 nc = sp.pool_count;
        if (sp.pool_grid != nullptr) {
            const i64 stamp_val = ++lookup.stamp_val;
            nc = edge_grid_query(a.x1, a.y1, a.x2, a.y2, di, *sp.pool_grid, lookup.lstamp.data(), stamp_val,
                                 lookup.lbuf.data());
        }
        for (i64 c = 0; c < nc; ++c) {
            const i64 lj = sp.pool_grid != nullptr ? lookup.lbuf[c] : c;
            if (sp.pool_owner[lj] == ei) {
                continue;
            }
            const bool same_poly = sp.pool_tags[lj] == sp.own_tag;
            if (same_poly && (pp.different_polygons || pp.net_match == NetMatch::Different)) {
                continue;  // a pair of one polygon is a pair of one net
            }
            if (sp.self_pool && same_poly && 0 <= sp.pool_owner[lj] && sp.pool_owner[lj] < ei) {
                continue;  // the intra pair, counted through its lower edge
            }
            if (sp.self_pool && !same_poly && sp.pool_tags[lj] - 1 < sp.subject_index) {
                continue;  // the polygon pair, counted through its lower polygon
            }
            if (sp.two_runs && sp.pool_nets[sp.pool_tags[lj] - 1] == sp.subject_net) {
                continue;  // a polygon of the subject's own net: a shield only, never a partner
            }
            const Edge& b = sp.pool_edges[lj];
            if (edge_boxes_apart(a, b, d)) {
                continue;
            }
            if (rules.find_marker(a, b, marker)) {
                pairs.push_back({marker, ei, lj});
            }
        }
    }
}

// Whether a real edge -- one of the subject's (other than the pair's own two) or one of
// the pool's -- hides the marker of `p` (the pair rules' shields_marker). Reads the pool
// and the grids only; `lookup` supplies this thread's stamps (sized to the subject and
// to the pool).
//
// TWO RUNS UNDER A DIFFERENT-NET CONSTRAINT (sp.two_runs). A pair of polygons P (the
// subject) and Q of two nets is asked from both sides: once with P as the subject, whose
// view holds P and the polygons of every net but P's, and once with Q as the subject,
// whose view holds Q and the polygons of every net but Q's. The pair is dropped only
// when a shield stands in BOTH views -- so a shield of Q's own net, which P's view holds
// and Q's does not, hides nothing (KLayout 0.30.9 reports such a pair; measured on a
// twin layout). A shield of a third net, or P and Q themselves, is in both views.
//
// A shield whose verdict depends on the order of the marker's parts (shielding_of) is settled
// as "which part leads" above says. For a pair of TWO polygons the two orders ARE the two
// runs: the subject's part leads in the subject's run (its view) and the partner's part in
// the partner's, so the pair is dropped only when some shield of the subject's view hides
// it with the subject's part first AND some shield of the partner's view hides it with the
// partner's part first -- one shield may do both, or two shields one each. Without a net
// constraint both views hold every shield.
bool pair_is_shielded(const SubjectPool& sp, const Pair& p, Scratch& lookup) {
    const BBox box = marker_box(p.m);
    const i64 partner_tag = sp.pool_tags[p.lj];
    const bool two_polygons = sp.self_pool && partner_tag != 0;
    const i64 partner_net = sp.two_runs ? sp.pool_nets[partner_tag - 1] : 0;
    bool hidden_subject_first = false;  // in the subject's run (view)
    bool hidden_partner_first = false;  // in the partner's run (view)
    // Offers one edge of the polygon `tag` (0: the subject) as a shield; true once the
    // marker is hidden in every run that reports it.
    auto settled_by = [&](i64 tag, const Edge& e) {
        if (edge_misses_box(e, box)) {
            return false;
        }
        const Shielding verdict = shielding_of(p.m, e);
        if (verdict == Shielding::None) {
            return false;
        }
        if (!two_polygons) {
            // one polygon, or two layers: one run, one order
            return verdict == Shielding::Always || order_dependent_hides(sp, p, verdict, lookup.lead);
        }
        const bool hides_subject_first = verdict == Shielding::Always || verdict == Shielding::AsGiven;
        const bool hides_partner_first = verdict == Shielding::Always || verdict == Shielding::Swapped;
        bool in_subject_view = true, in_partner_view = true;
        if (sp.two_runs) {
            const i64 net = tag == 0 ? sp.subject_net : sp.pool_nets[tag - 1];
            in_subject_view = tag == 0 || net != sp.subject_net;
            in_partner_view = tag == partner_tag || net != partner_net;
        }
        hidden_subject_first = hidden_subject_first || (hides_subject_first && in_subject_view);
        hidden_partner_first = hidden_partner_first || (hides_partner_first && in_partner_view);
        return hidden_subject_first && hidden_partner_first;
    };
    i64 nq = sp.subject_count;
    if (sp.subject_grid != nullptr) {
        const i64 stamp_val = ++lookup.stamp_val;
        nq = edge_grid_query(box.xlo, box.ylo, box.xhi, box.yhi, 0, *sp.subject_grid, lookup.sstamp.data(),
                             stamp_val, lookup.sbuf.data());
    }
    for (i64 c = 0; c < nq; ++c) {
        const i64 qi = sp.subject_grid != nullptr ? lookup.sbuf[c] : c;
        if (qi == p.ei || sp.pool_owner[p.lj] == qi) {
            continue;
        }
        if (settled_by(0, sp.subject_edges[qi])) {
            return true;
        }
    }
    nq = sp.pool_count;
    if (sp.pool_grid != nullptr) {
        const i64 stamp_val = ++lookup.stamp_val;
        nq = edge_grid_query(box.xlo, box.ylo, box.xhi, box.yhi, 0, *sp.pool_grid, lookup.lstamp.data(),
                             stamp_val, lookup.lbuf.data());
    }
    for (i64 c = 0; c < nq; ++c) {
        const i64 lj = sp.pool_grid != nullptr ? lookup.lbuf[c] : c;
        if (lj == p.lj || (sp.self_pool && sp.pool_owner[lj] >= 0)) {
            continue;  // the pair's own edge, or a subject edge already tried above
        }
        if (settled_by(sp.pool_tags[lj], sp.pool_edges[lj])) {
            return true;
        }
    }
    return false;
}

// A subject with at least this many edges is split across a thread team (pass 0 by
// subject-edge ranges, shielding by pair ranges); fewer, and one thread runs it whole.
constexpr i64 kTeamEdgesPerThread = 1024;

// Subjects with at least this many edges print their phase times with the debug lines.
constexpr i64 kTimedSubjectEdges = 4096;

// A team runs pass 0 only when the estimated candidate visits reach
// PipelineParams::team_min_candidates (default 2^23): below it the team's per-thread
// stamp arrays (2 x 8 bytes per pool edge per thread, written once) cost more than the
// split saves. Measured on edukit 203/0 width 0.55 (162,328 edges): pass 0 0.07-0.11 s on
// one thread, 0.02-0.04 s on twelve, the stamps 0.03 s.

// Pairs below this count are shielded by scanning the subject's edges directly: a grid
// over a 162,328-edge subject took 0.025 s to build for 4 pairs (edukit 203/0 width).
constexpr i64 kShieldGridMinPairs = 64;

// Subject edges probed to estimate pass 0's candidate visits.
constexpr i64 kWorkProbes = 512;

// The candidate visits pass 0 will make, estimated from `kWorkProbes` subject edges spread
// over the whole range: the probes' mean candidate count times the subject edge count.
// Uses team[0]'s stamps (already sized to the pool). O(kWorkProbes) grid queries.
i64 estimated_pass0_visits(const SubjectPool& sp, const PipelineParams& pp, Scratch& lookup) {
    const i64 ns = sp.subject_count;
    if (sp.pool_grid == nullptr) {
        return ns * sp.pool_count;
    }
    const i64 di = ceil_i64(pp.d);
    const i64 probes = std::min(ns, kWorkProbes);
    i64 seen = 0;
    for (i64 k = 0; k < probes; ++k) {
        const Edge& a = sp.subject_edges[ns * k / probes];
        const i64 stamp_val = ++lookup.stamp_val;
        seen += edge_grid_query(a.x1, a.y1, a.x2, a.y2, di, *sp.pool_grid, lookup.lstamp.data(), stamp_val,
                                lookup.lbuf.data());
    }
    return probes > 0 ? seen * ns / probes : 0;
}

// Runs `body(lo, hi, lookup)` over [0, n) in `chunks` contiguous ranges on the team
// `team[0 .. threads)`, each range on one thread with that thread's scratch as its
// lookup state. Ranges are written to by index only, so the outcome does not depend on
// which thread ran which range. The first exception is rethrown after the region.
template <class Body>
void run_team_ranges(Scratch* team, int threads, i64 n, i64 chunks, Body body) {
    ErrorSink sink;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (i64 c = 0; c < chunks; ++c) {
        sink.run([&] { body(c, n * c / chunks, n * (c + 1) / chunks, team[omp_get_thread_num()]); });
    }
    sink.rethrow();
}

// The pipeline over one subject's pool, by a team of `threads` scratches (team[0] owns
// the grids and the pairs; the others lend only their stamps). With one thread it is a
// plain serial run. The rows appended to `out10` are the same, in the same order, for
// every team size: pass 0's per-range pair lists are joined in range order, and the
// shielding verdict of a pair depends on that pair alone. `neighbours` (self pools; null
// otherwise) is where the leading-part order counts the subject's scan set.
void poly_pipeline_pairs(Scratch* team, int threads, const Edge* se, i64 ns, const Edge* le, const i64* ltags,
                         const i64* lown, i64 nl, i64 own_tag, i64 subj_idx, i64 source_first, const PipelineParams& pp,
                         bool self_pool, const Neighbours* neighbours, std::vector<i64>& out10) {
    Scratch& sc = team[0];
    const double d = pp.d;
    // phase times of a big subject, printed with the checks' debug lines
    const bool timed = pp.debug && ns >= kTimedSubjectEdges;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t_start = Clock::now();
    double t_grid = 0.0, t_pass0 = 0.0, t_shield_grid = 0.0, t_shield = 0.0;
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    Clock::time_point t_mark = t_start;
    SubjectPool sp;
    sp.subject_edges = se;
    sp.subject_count = ns;
    sp.pool_edges = le;
    sp.pool_tags = ltags;
    sp.pool_owner = lown;
    sp.pool_count = nl;
    sp.own_tag = own_tag;
    sp.subject_index = subj_idx;
    sp.self_pool = self_pool;
    sp.two_runs = self_pool && pp.net_match == NetMatch::Different;
    sp.subject_net = pp.subject_nets != nullptr ? pp.subject_nets[subj_idx] : 0;
    sp.pool_nets = pp.intruder_nets;
    sp.neighbours = neighbours;
    sp.rule_reach = pp.rule_reach;
    sp.order_frames = pp.order_frames;
    sp.order_frame_count = pp.order_frame_count;
    for (int t = 0; t < threads; ++t) {
        team[t].lead = LeadCache{};  // the leading-part lookups belong to one subject
    }

    // a grid over the pool only for large pools; small pools are scanned directly
    if (nl > kPoolGridMin) {
        GridParams gp = edge_grid_params<i64>(rows(le), nl, d, threads);
        edge_grid_build<i64>(rows(le), nl, gp, sc.lgrid, threads);
        sp.pool_grid = &sc.lgrid;
        ensure_stamp(sc.lbuf, nl);
        ensure_stamp(sc.lstamp, nl);
    }
    // EACH PHASE SIZES ITS OWN TEAM. Pass 0 takes the team only where its estimated candidate
    // visits pay for the team's stamps (16 bytes per pool edge per thread): a subject with
    // many edges but few candidates per edge runs pass 0 alone. Shielding takes it by its
    // own work, the pair count, below -- one straight edge facing 16,500 small intruder
    // edges is a light pass 0 and a heavy shielding pass (measured: 0.46 s for one thread).
    int pass0_threads = threads;
    if (threads > 1 && pp.team_min_candidates > 0 &&
        estimated_pass0_visits(sp, pp, sc) < pp.team_min_candidates) {
        pass0_threads = 1;
    }
    int stamped = 1;  // team[0 .. stamped) hold pool stamps sized to this pool
    auto stamp_pool = [&](int upto) {
        if (sp.pool_grid == nullptr) {
            return;
        }
        for (; stamped < upto; ++stamped) {
            ensure_stamp(team[stamped].lbuf, nl);
            ensure_stamp(team[stamped].lstamp, nl);
        }
    };
    stamp_pool(pass0_threads);
    if (timed) {
        t_grid = since(t_mark);
        t_mark = Clock::now();
    }

    // ---- pass 0
    auto& pairs = sc.pairs;
    pairs.clear();
    if (pass0_threads <= 1) {
        admissible_pairs(sp, pp, 0, ns, sc, pairs);
    } else {
        const i64 chunks = std::min<i64>(ns, static_cast<i64>(pass0_threads) * 16);
        std::vector<std::vector<Pair>> found(static_cast<std::size_t>(chunks));
        run_team_ranges(team, pass0_threads, ns, chunks, [&](i64 c, i64 lo, i64 hi, Scratch& lookup) {
            admissible_pairs(sp, pp, lo, hi, lookup, found[static_cast<std::size_t>(c)]);
        });
        for (auto& part : found) {
            pairs.insert(pairs.end(), part.begin(), part.end());
            std::vector<Pair>().swap(part);
        }
    }
    const i64 n_eps = static_cast<i64>(pairs.size());
    if (timed) {
        t_pass0 = since(t_mark);
        t_mark = Clock::now();
    }

    // ---- shielding by real edges (the subject's own + the pool's)
    auto& discarded = sc.discarded;
    discarded.assign(static_cast<std::size_t>(n_eps), 0);
    if (pp.with_shielding && n_eps > 0) {
        const bool shield_team = threads > 1 && n_eps >= kTeamEdgesPerThread;
        if (shield_team) {
            stamp_pool(threads);  // the shield test queries the pool grid too
        }
        // a grid over the subject's edges only when there are enough pairs to query it;
        // a few pairs scan the edges directly (the same verdicts: a shield is any hit)
        if (ns > kPoolGridMin && n_eps >= kShieldGridMinPairs) {
            GridParams gp = edge_grid_params<i64>(rows(se), ns, d, threads);
            edge_grid_build<i64>(rows(se), ns, gp, sc.sgrid, threads);
            sp.subject_grid = &sc.sgrid;
            for (int t = 0; t < (shield_team ? threads : 1); ++t) {
                ensure_stamp(team[t].sbuf, ns);
                ensure_stamp(team[t].sstamp, ns);
            }
        }
        if (timed) {
            t_shield_grid = since(t_mark);
            t_mark = Clock::now();
        }
        if (!shield_team) {
            for (i64 n = 0; n < n_eps; ++n) {
                discarded[static_cast<std::size_t>(n)] = pair_is_shielded(sp, pairs[n], sc) ? 1 : 0;
            }
        } else {
            const i64 chunks = std::min<i64>(n_eps, static_cast<i64>(threads) * 16);
            run_team_ranges(team, threads, n_eps, chunks, [&](i64, i64 lo, i64 hi, Scratch& lookup) {
                for (i64 n = lo; n < hi; ++n) {
                    discarded[static_cast<std::size_t>(n)] = pair_is_shielded(sp, pairs[n], lookup) ? 1 : 0;
                }
            });
        }
    }

    if (timed) {
        t_shield = since(t_mark);
    }

    // a one-polygon pair leaves with KLayout's first edge first (one_polygon_order)
    thread_local std::vector<std::uint8_t> swapped;
    swapped.clear();
    // the common polygon (one contour, at most 100 edges) is held in the scanner's order: its pair's first edge is
    // its lower edge, no lookup needed
    const bool pick = pp.scanner_pair_order && self_pool && n_eps > 0;
    const bool in_order = pick && polygon_in_scanner_order(se, ns);
    if (pick && !in_order) {
        thread_local std::vector<i64> first, second, at;
        first.clear();
        second.clear();
        at.clear();
        for (i64 n = 0; n < n_eps; ++n) {
            if (!discarded[static_cast<std::size_t>(n)] && ltags[pairs[n].lj] == 0 && lown[pairs[n].lj] >= 0) {
                first.push_back(pairs[n].ei);
                second.push_back(lown[pairs[n].lj]);
                at.push_back(n);
            }
        }
        if (!at.empty()) {
            thread_local std::vector<std::uint8_t> swap;
            swap.assign(at.size(), 0);
            one_polygon_order(se, ns, static_cast<i64>(pp.d), first.data(), second.data(),
                              static_cast<i64>(at.size()), swap.data());
            swapped.assign(static_cast<std::size_t>(n_eps), 0);
            for (std::size_t k = 0; k < at.size(); ++k) {
                swapped[static_cast<std::size_t>(at[k])] = swap[k];
            }
        }
    }
    i64 kept = 0;
    for (i64 n = 0; n < n_eps; ++n) {
        if (discarded[static_cast<std::size_t>(n)]) {
            continue;
        }
        const Pair& p = pairs[n];
        const i64 partner_tag = ltags[p.lj];
        const bool own = pick && partner_tag == 0 && lown[p.lj] >= 0;
        const bool swap = own && (in_order ? lown[p.lj] < p.ei : (!swapped.empty() && swapped[static_cast<std::size_t>(n)]));
        const Edge& f = swap ? p.m.second : p.m.first;
        const Edge& s = swap ? p.m.first : p.m.second;
        const i64 row[10] = {f.x1, f.y1, f.x2, f.y2, s.x1, s.y1, s.x2, s.y2,
                             subj_idx, partner_tag == 0 ? subj_idx : partner_tag - 1};
        if (pp.return_edge_rows) {
            const i64 source[2] = {source_first + p.ei, sc.lrow[p.lj]};
            out10.insert(out10.end(), row, row + 8);
            out10.insert(out10.end(), source, source + 2);
        } else {
            out10.insert(out10.end(), row, row + 10);
        }
        ++kept;
    }
    if (timed) {
        std::printf("[DISTANCE-ENGINE] phase=big_subject elapsed=%.3fs subject=%lld edges=%lld pool=%lld "
                    "team=%d pass0_team=%d pool_grid_s=%.3f pass0_s=%.3f pairs=%lld shield_grid_s=%.3f "
                    "shield_s=%.3f kept=%lld\n",
                    since(t_start), static_cast<long long>(subj_idx), static_cast<long long>(ns),
                    static_cast<long long>(nl), threads, pass0_threads, t_grid, t_pass0,
                    static_cast<long long>(n_eps),
                    t_shield_grid, t_shield, static_cast<long long>(kept));
        std::fflush(stdout);
    }
}

// ------------------------------------------------------------------ hollow subjects
//
// A ring, a frame, a plate with a few edges: its bounding box is far larger than the
// strip within d of its edges, and a pool gathered over the whole box -- every polygon
// inside a die-spanning seal-ring frame -- is mostly edges that can neither pair with a
// subject edge (that needs Chebyshev distance < d to one) nor shield one of its pairs
// (a shield crosses a connecting edge, which lies within d of a subject edge). For such
// a subject the pool is gathered near its edges only. The answer is unchanged: only
// edges and polygons that can take part in no pair are left out.

// Whether the subject's box grown by d is more than 8x the area of its edges' boxes
// grown by d -- the strip a pool can come from. Doubles: the areas only rank.
bool subject_is_hollow(const Edge* se, i64 ns, const BBox& sb, i64 di) {
    const double box_area = (static_cast<double>(sb.xhi - sb.xlo) + 2.0 * di) *
                            (static_cast<double>(sb.yhi - sb.ylo) + 2.0 * di);
    double strip_area = 0.0;
    for (i64 i = 0; i < ns; ++i) {
        const Edge& e = se[i];
        strip_area += (static_cast<double>(e.x2 > e.x1 ? e.x2 - e.x1 : e.x1 - e.x2) + 2.0 * di) *
                      (static_cast<double>(e.y2 > e.y1 ? e.y2 - e.y1 : e.y1 - e.y2) + 2.0 * di);
        if (8.0 * strip_area >= box_area) {
            return false;
        }
    }
    return true;
}

// Whether any cell of `grid` met by the box [lox, hix] x [loy, hiy] holds an item: a
// superset test of "an item lies within the box" (the cells are at least d wide).
bool any_item_in_box(const Grid& grid, i64 lox, i64 loy, i64 hix, i64 hiy) {
    const GridParams& g = grid.g;
    i64 cx1 = floordiv(lox - g.gx0, g.cs), cy1 = floordiv(loy - g.gy0, g.cs);
    i64 cx2 = floordiv(hix - g.gx0, g.cs), cy2 = floordiv(hiy - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;
    const i64* counts = grid.counts.data();
    for (i64 cy = cy1; cy <= cy2; ++cy) {
        for (i64 cx = cx1; cx <= cx2; ++cx) {
            const i64 cell = cy * g.nx + cx;
            if (counts[cell + 1] > counts[cell]) {
                return true;
            }
        }
    }
    return false;
}

// The candidate polygons of a hollow subject: the polygons registered in a grid cell met
// by some subject edge's box grown by d, and -- as for every subject -- at Chebyshev
// distance < d from the subject's box. A subset of find_candidates_local's answer that
// leaves out only polygons farther than d from every subject edge. Candidates are
// de-duplicated with the scratch's hash set; the order is subject-edge order, then cell
// order, then item order -- deterministic.
void find_candidates_near_edges(Scratch& sc, const Edge* se, i64 ns, const BBox& s, const BBox* ibb,
                                const Grid& grid, double d, i64 skip_poly) {
    sc.cand.clear();
    const GridParams& g = grid.g;
    const i64 di = ceil_i64(d);
    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();
    sc.hash_used.clear();
    std::size_t hash_cap = 64;
    if (sc.hash_keys.size() < hash_cap) {
        sc.hash_keys.resize(hash_cap, -1);
    }
    std::size_t live = 0;
    auto insert = [&](std::int32_t oi) -> bool {
        // keep the load at most 1/2: rehash into a table twice the size when needed
        if (2 * (live + 1) > hash_cap) {
            std::vector<std::int32_t> held;
            held.reserve(live);
            for (std::size_t slot : sc.hash_used) {
                held.push_back(sc.hash_keys[slot]);
                sc.hash_keys[slot] = -1;
            }
            sc.hash_used.clear();
            while (2 * (live + 1) > hash_cap) hash_cap *= 2;
            if (sc.hash_keys.size() < hash_cap) {
                sc.hash_keys.resize(hash_cap, -1);
            }
            const std::size_t mask = hash_cap - 1;
            for (std::int32_t key : held) {
                std::size_t slot = static_cast<std::size_t>((static_cast<i64>(key) * 2654435761LL) &
                                                            static_cast<i64>(mask));
                while (sc.hash_keys[slot] != -1) slot = (slot + 1) & mask;
                sc.hash_keys[slot] = key;
                sc.hash_used.push_back(slot);
            }
        }
        const std::size_t mask = hash_cap - 1;
        std::size_t slot = static_cast<std::size_t>((static_cast<i64>(oi) * 2654435761LL) & static_cast<i64>(mask));
        while (sc.hash_keys[slot] != -1 && sc.hash_keys[slot] != oi) slot = (slot + 1) & mask;
        if (sc.hash_keys[slot] == oi) {
            return false;
        }
        sc.hash_keys[slot] = oi;
        sc.hash_used.push_back(slot);
        ++live;
        return true;
    };
    for (i64 i = 0; i < ns; ++i) {
        const Edge& e = se[i];
        i64 cx1 = floordiv(imin(e.x1, e.x2) - di - g.gx0, g.cs), cy1 = floordiv(imin(e.y1, e.y2) - di - g.gy0, g.cs);
        i64 cx2 = floordiv(imax(e.x1, e.x2) + di - g.gx0, g.cs), cy2 = floordiv(imax(e.y1, e.y2) + di - g.gy0, g.cs);
        if (cx1 < 0) cx1 = 0;
        if (cy1 < 0) cy1 = 0;
        if (cx2 > g.nx - 1) cx2 = g.nx - 1;
        if (cy2 > g.ny - 1) cy2 = g.ny - 1;
        for (i64 cy = cy1; cy <= cy2; ++cy) {
            for (i64 cx = cx1; cx <= cx2; ++cx) {
                const i64 cell = cy * g.nx + cx;
                for (i64 k = counts[cell]; k < counts[cell + 1]; ++k) {
                    const std::int32_t oi = items[k];
                    if (oi == skip_poly || !insert(oi)) {
                        continue;
                    }
                    const BBox& b = ibb[oi];
                    const i64 dx = imax(imax(b.xlo - s.xhi, s.xlo - b.xhi), 0);
                    const i64 dy = imax(imax(b.ylo - s.yhi, s.ylo - b.yhi), 0);
                    if (static_cast<double>(imax(dx, dy)) < d) {
                        sc.cand.push_back(oi);
                    }
                }
            }
        }
    }
    for (std::size_t slot : sc.hash_used) {
        sc.hash_keys[slot] = -1;
    }
    sc.hash_used.clear();
}

// Gathers the subject's local pool into the scratch: its own edges for the self and
// intra pools, then the edges of the candidate polygons (sc.cand) whose box meets the
// subject's box grown by d. With `near_subject` (a hollow subject; a subject-edge grid
// is then in sc.sgrid) a candidate edge must also lie in a grid cell near some subject
// edge -- a superset test of "within d of a subject edge", so nothing that can pair or
// shield is left out. Source rows and optional ordering ranks are tracked independently.
template <bool Track = false>
void build_local_pool(Scratch& sc, const Edge* se, i64 ns, const BBox& sb, const Polys& intr, int pool,
                      double d, bool near_subject, i64 source_first, bool source_rows) {
    i64 rlox = 0, rloy = 0, rhix = 0, rhiy = 0;
    const i64 di_scope = ceil_i64(d);
    if (pool != POOL_INTRA) {
        // Only edges whose bbox meets the subject bbox grown by d can pair with a subject
        // edge (Chebyshev bound) or shield one of its pairs (pair bboxes lie inside that
        // region), so far edges of big neighbours do not bloat the pool.
        rlox = sb.xlo - di_scope;
        rloy = sb.ylo - di_scope;
        rhix = sb.xhi + di_scope;
        rhiy = sb.yhi + di_scope;
    }
    sc.ledges.clear();
    sc.ltags.clear();
    sc.lown.clear();
    sc.lrow.clear();
    if constexpr (Track) sc.gcand.clear();
    if (pool != POOL_TWO_LAYER) {
        for (i64 i = 0; i < ns; ++i) {
            sc.ledges.push_back(se[i]);
            sc.ltags.push_back(0);
            sc.lown.push_back(i);
            if (source_rows) sc.lrow.push_back(source_first + i);
            if constexpr (Track) sc.gcand.push_back(source_first + i);
        }
    }
    for (std::int32_t oi : sc.cand) {
        for (i64 j = intr.off[oi]; j < intr.off[oi + 1]; ++j) {
            const Edge& e = intr.e[j];
            if (outside_region(e, rlox, rloy, rhix, rhiy)) {
                continue;
            }
            if (near_subject &&
                !any_item_in_box(sc.sgrid, imin(e.x1, e.x2) - di_scope, imin(e.y1, e.y2) - di_scope,
                                 imax(e.x1, e.x2) + di_scope, imax(e.y1, e.y2) + di_scope)) {
                continue;
            }
            sc.ledges.push_back(e);
            sc.ltags.push_back(static_cast<i64>(oi) + 1);
            sc.lown.push_back(-1);
            if (source_rows) sc.lrow.push_back(j);
            if constexpr (Track) sc.gcand.push_back(j);
        }
    }
}

// Builds a grid over the subject's own edges into sc.sgrid (cells at least d wide), for
// the near-subject pool tests of a hollow subject.
void build_subject_grid(Scratch& sc, const Edge* se, i64 ns, double d) {
    GridParams gp = edge_grid_params<i64>(rows(se), ns, d, 1);
    edge_grid_build<i64>(rows(se), ns, gp, sc.sgrid, 1);
}

// Keeps, in order, the candidate polygons whose net `nets[c]` matches the subject's net
// `mine` under `match`: the others are not in the subject's pool. O(candidates).
void keep_net_matched(std::vector<std::int32_t>& cand, i64 mine, const i64* nets, NetMatch match) {
    std::size_t kept = 0;
    for (const std::int32_t c : cand) {
        if (nets_match(match, mine, nets[c])) {
            cand[kept++] = c;
        }
    }
    cand.resize(kept);
}

// Gather the CPU pool, optionally retaining original edge indices for delivered-row keys.
// No edge pairs are visited; O(candidate polygons + their edges + subject grid).
template <bool Track = false>
bool prepare_subject_pool(Scratch& sc, i64 si, const Polys& subj, const Polys& intr,
                          const Grid& bbox_grid, const PipelineParams& pp, int pool) {
    const Edge* se = subj.e + subj.off[si];
    const i64 ns = subj.off[si + 1] - subj.off[si];
    const BBox sb = subj.bb[si];
    sc.cand.clear();
    bool hollow = false;
    if (pool != POOL_INTRA) {
        const i64 skip = pool == POOL_SELF ? si : -1;
        hollow = pp.near_edge_pools && ns > 0 && subject_is_hollow(se, ns, sb, ceil_i64(pp.d));
        if (hollow) {
            find_candidates_near_edges(sc, se, ns, sb, intr.bb, bbox_grid, pp.d, skip);
            build_subject_grid(sc, se, ns, pp.d);
        } else {
            find_candidates_local(sc, sb, intr.bb, bbox_grid, pp.d, skip);
        }
        if (pp.net_match == NetMatch::Same) {
            // one view: the subject's net alone. (Under Different every polygon near the
            // subject stays in the pool: a polygon of the subject's own net is not its
            // partner but can shield the pair in the partner's view -- pair_is_shielded.)
            keep_net_matched(sc.cand, pp.subject_nets[si], pp.intruder_nets, pp.net_match);
        }
        if (pool == POOL_TWO_LAYER && sc.cand.empty()) {
            return false;
        }
    }
    build_local_pool<Track>(sc, se, ns, sb, intr, pool, pp.d, hollow, subj.off[si], pp.return_edge_rows);
    return hollow;
}

// Gathers the pool of subject `si` against a polygon-bbox grid (self and intra pools)
// into team[0] and runs the pair pipeline on the team. A hollow subject's pool is
// gathered near its edges only (see subject_is_hollow).
void run_pairs_on_bbox_grid(Scratch* team, int threads, i64 si, const Polys& subj, const Polys& intr,
                            const Grid& bbox_grid, const PipelineParams& pp, int pool, std::vector<i64>& out10) {
    Scratch& sc = team[0];
    const Edge* se = subj.e + subj.off[si];
    const i64 ns = subj.off[si + 1] - subj.off[si];

    const bool hollow = prepare_subject_pool(sc, si, subj, intr, bbox_grid, pp, pool);
    if (pool == POOL_TWO_LAYER && sc.cand.empty()) return;
    Neighbours neighbours;
    if (pool == POOL_SELF) {
        neighbours = Neighbours{&intr, &bbox_grid, si, hollow};
    }
    poly_pipeline_pairs(team, threads, se, ns, sc.ledges.data(), sc.ltags.data(), sc.lown.data(),
                        static_cast<i64>(sc.ledges.size()), 0, si, subj.off[si], pp, pool != POOL_TWO_LAYER,
                        pool == POOL_SELF ? &neighbours : nullptr, out10);
}

// Appends to `cand` the items of every grid cell met by the box [lox, hix] x [loy, hiy].
void gather_cell_items(const Grid& grid, i64 lox, i64 loy, i64 hix, i64 hiy, std::vector<i64>& cand) {
    const GridParams& g = grid.g;
    i64 cx1 = floordiv(lox - g.gx0, g.cs), cy1 = floordiv(loy - g.gy0, g.cs);
    i64 cx2 = floordiv(hix - g.gx0, g.cs), cy2 = floordiv(hiy - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;
    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();
    for (i64 cy = cy1; cy <= cy2; ++cy) {
        for (i64 cx = cx1; cx <= cx2; ++cx) {
            const i64 c = cy * g.nx + cx;
            for (i64 k = counts[c]; k < counts[c + 1]; ++k) {
                cand.push_back(items[k]);
            }
        }
    }
}

// Gathers the pool of subject `si` from the global intruder-edge grid (two-layer checks)
// into team[0] and runs the pair pipeline on the team. The cells read are those of the
// subject's box grown by d -- or, for a hollow subject, those of each subject edge's box
// grown by d, which hold every intruder edge that can pair with or shield the subject.
// An edge registers in every cell its box meets, so the gathered items are de-duplicated
// by sorting; the pool is then in intruder-edge order, whatever the cells.
void run_pairs_on_edge_grid(Scratch* team, int threads, i64 si, const Polys& subj, const Edge* ie,
                            const std::int32_t* edge_owners, const std::int32_t* subject_group_props,
                            const std::int32_t* intruder_group_props, bool different_properties,
                            const Grid& edge_grid, const PipelineParams& pp, std::vector<i64>& out10) {
    Scratch& sc = team[0];
    const Edge* se = subj.e + subj.off[si];
    const i64 ns = subj.off[si + 1] - subj.off[si];
    const BBox sb = subj.bb[si];
    const std::int32_t subject_property = different_properties ? subject_group_props[si] : 0;
    const i64 subject_net = pp.subject_nets == nullptr ? 0 : pp.subject_nets[si];
    const i64 di_scope = ceil_i64(pp.d);
    const i64 rlox = sb.xlo - di_scope;
    const i64 rloy = sb.ylo - di_scope;
    const i64 rhix = sb.xhi + di_scope;
    const i64 rhiy = sb.yhi + di_scope;

    auto& cand = sc.gcand;
    cand.clear();
    const bool hollow = pp.near_edge_pools && ns > 0 && subject_is_hollow(se, ns, sb, di_scope);
    if (hollow) {
        for (i64 i = 0; i < ns; ++i) {
            const Edge& e = se[i];
            gather_cell_items(edge_grid, imin(e.x1, e.x2) - di_scope, imin(e.y1, e.y2) - di_scope,
                              imax(e.x1, e.x2) + di_scope, imax(e.y1, e.y2) + di_scope, cand);
        }
    } else {
        gather_cell_items(edge_grid, rlox, rloy, rhix, rhiy, cand);
    }
    if (cand.empty()) {
        return;
    }
    std::sort(cand.begin(), cand.end());

    sc.ledges.clear();
    sc.ltags.clear();
    sc.lrow.clear();
    i64 prev = -1;
    for (const i64 j : cand) {
        if (j == prev) {
            continue;
        }
        prev = j;
        const i64 owner = edge_owners[j];
        if (different_properties && intruder_group_props[owner] == subject_property) {
            continue;
        }
        if (pp.twin_edge_owner != nullptr && pp.twin_edge_owner[j] == si) {
            continue;  // the subject's own boundary on the other layer: neither a partner nor a shield
        }
        if (!nets_match(pp.net_match, subject_net, pp.intruder_nets == nullptr ? 0 : pp.intruder_nets[owner])) {
            continue;  // outside the subject's net constraint: neither a partner nor a shield
        }
        const Edge& e = ie[j];
        if (outside_region(e, rlox, rloy, rhix, rhiy)) {
            continue;
        }
        sc.ledges.push_back(e);
        sc.ltags.push_back(owner + 1);
        if (pp.return_edge_rows) sc.lrow.push_back(j);
    }
    if (sc.ledges.empty()) {
        return;
    }
    sc.lown.assign(sc.ledges.size(), -1);

    poly_pipeline_pairs(team, threads, se, ns, sc.ledges.data(), sc.ltags.data(), sc.lown.data(),
                        static_cast<i64>(sc.ledges.size()), 0, si, subj.off[si], pp, false, nullptr, out10);
}

}  // namespace

bool polygon_in_scanner_order(const Edge* e, i64 n) {
    if (n <= 0 || n > kScanSetInOrder) {
        return false;
    }
    for (i64 k = 0; k + 1 < n; ++k) {
        if (!chained(e, k)) {
            return false;
        }
    }
    if (e[n - 1].x2 != e[0].x1 || e[n - 1].y2 != e[0].y1) {
        return false;
    }
    for (i64 k = 1; k < n; ++k) {
        if (e[k].y1 < e[0].y1 || (e[k].y1 == e[0].y1 && e[k].x1 < e[0].x1)) {
            return false;
        }
    }
    return true;
}

void one_polygon_order(const Edge* e, i64 n, i64 enl, const i64* a, const i64* b, i64 count, std::uint8_t* swap) {
    if (count <= 0) {
        return;
    }
    thread_local std::vector<i64> rank, order, first;
    klayout_edge_ranks(e, n, rank);
    if (n <= kScanSetInOrder) {
        for (i64 k = 0; k < count; ++k) {
            swap[k] = rank[static_cast<std::size_t>(b[k])] < rank[static_cast<std::size_t>(a[k])] ? 1 : 0;
        }
        return;
    }
    order.resize(static_cast<std::size_t>(n));
    for (i64 k = 0; k < n; ++k) {
        order[static_cast<std::size_t>(rank[static_cast<std::size_t>(k)])] = k;
    }
    sweep_first(e, order, enl, a, b, count, first);
    for (i64 k = 0; k < count; ++k) {
        const i64 f = first[static_cast<std::size_t>(k)];
        // a pair the scanner never tests (its boxes apart by the enlargement) keeps the polygon's order
        swap[k] = f >= 0 ? (f == b[k] ? 1 : 0)
                         : (rank[static_cast<std::size_t>(b[k])] < rank[static_cast<std::size_t>(a[k])] ? 1 : 0);
    }
}


// Validate only delivered pairs and derive their CPU visit key, without querying a pair
// grid or enumerating admissible pairs. CPU visits subject edges in order, then cells in
// row-major order, then ascending pool indices. A stamped edge is first seen in the
// lower-left intersection cell of its bbox and the grown subject edge bbox. Pool setup
// keeps only candidate polygon ranks and aggregate bounds (including hollow subjects);
// shielding only deletes rows. Cost: O(candidate edges + delivered rows), no pool gathering.
i64 key_device_subject(Scratch& sc, i64 si, const Polys& polys, const Grid& bbox_grid,
                         const PipelineParams& pp, const std::vector<DeviceOrderRow>& delivered,
                         std::array<std::uint64_t, 3>* keys, int pool) {
    const Edge* se = polys.e + polys.off[si];
    const i64 ns = polys.off[si + 1] - polys.off[si];
    const BBox sb = polys.bb[si];
    const i64 margin = ceil_i64(pp.d);
    // an own-polygon pool is the subject's edges alone (prepare_subject_pool): no candidates
    const bool hollow = pool != POOL_INTRA && pp.near_edge_pools && subject_is_hollow(se, ns, sb, margin);
    if (pool == POOL_INTRA) {
        sc.cand.clear();
    } else if (hollow) {
        find_candidates_near_edges(sc, se, ns, sb, polys.bb, bbox_grid, pp.d, si);
        build_subject_grid(sc, se, ns, pp.d);
    } else find_candidates_local(sc, sb, polys.bb, bbox_grid, pp.d, si);
    if (pool != POOL_INTRA && pp.net_match == NetMatch::Same) {
        // the subject's pool holds its own net's polygons alone (prepare_subject_pool)
        keep_net_matched(sc.cand, pp.subject_nets[si], pp.intruder_nets, pp.net_match);
    }
    // Candidate order determines pool order. Gaps left by filtered edges do not
    // change the ordering, so full polygon offsets replace a gathered edge lookup.
    std::size_t capacity = 16;
    while (capacity < 2 * (sc.cand.size() + 1)) capacity *= 2;
    sc.lbuf.assign(capacity, -1);
    sc.lstamp.resize(capacity);
    const auto mask = capacity - 1;
    auto slot_for = [&](i64 owner) {
        auto slot = (static_cast<std::uint64_t>(owner) * 11400714819323198485ULL) & mask;
        while (sc.lbuf[slot] != -1 && sc.lbuf[slot] != owner) slot = (slot + 1) & mask;
        return slot;
    };
    sc.lbuf[slot_for(si)] = si;
    sc.lstamp[slot_for(si)] = 0;
    i64 upper_count = ns;
    for (const auto owner : sc.cand) {
        const auto slot = slot_for(owner);
        sc.lbuf[slot] = owner;
        sc.lstamp[slot] = upper_count;
        upper_count += polys.off[owner + 1] - polys.off[owner];
    }
    auto in_pool = [&](const Edge& e) {
        return !outside_region(e, sb.xlo - margin, sb.ylo - margin, sb.xhi + margin, sb.yhi + margin) &&
            (!hollow || any_item_in_box(sc.sgrid, imin(e.x1, e.x2) - margin, imin(e.y1, e.y2) - margin,
                                        imax(e.x1, e.x2) + margin, imax(e.y1, e.y2) + margin));
    };
    GridParams grid;
    i64 pool_count = upper_count;
    if (upper_count > kPoolGridMin) {
        // Only bounds and count are needed for the CPU's local grid. No edge
        // records, owner tags, pool indices or per-edge hash table are allocated.
        BBox bounds = sb;
        pool_count = ns;
        for (const auto owner : sc.cand) for (i64 j = polys.off[owner]; j < polys.off[owner + 1]; ++j) {
            const auto& e = polys.e[j];
            if (!in_pool(e)) continue;
            ++pool_count;
            bounds.xlo = imin(bounds.xlo, imin(e.x1, e.x2));
            bounds.ylo = imin(bounds.ylo, imin(e.y1, e.y2));
            bounds.xhi = imax(bounds.xhi, imax(e.x1, e.x2));
            bounds.yhi = imax(bounds.yhi, imax(e.y1, e.y2));
        }
        grid.gx0 = bounds.xlo; grid.gy0 = bounds.ylo;
        grid.cs = std::max<i64>(1, margin);
        const i64 max_cells = std::min(kMaxGridCells, 4 * pool_count + 64);
        do {
            grid.nx = floordiv(bounds.xhi - bounds.xlo, grid.cs) + 1;
            grid.ny = floordiv(bounds.yhi - bounds.ylo, grid.cs) + 1;
            if (static_cast<__int128>(grid.nx) * grid.ny <= max_cells) break;
            grid.cs *= 2;
        } while (true);
    }
    const bool gridded = pool_count > kPoolGridMin;
    i64 rejected = 0;
    for (std::size_t row = 0; row < delivered.size(); ++row) {
        const auto& value = delivered[row];
        const i64 ei = value[10], partner = value[11];
        const i64 other = value[9];
        const auto slot = slot_for(other);
        if (ei < polys.off[si] || ei >= polys.off[si + 1] || other < 0 || other >= polys.n ||
            sc.lbuf[slot] != other ||
            partner < polys.off[other] || partner >= polys.off[other + 1]) {
            ++rejected;
            continue;
        }
        const i64 lj = sc.lstamp[slot] + partner - polys.off[other];
        const Edge& a = polys.e[ei];
        const Edge& b = polys.e[partner];
        // The edge-box test below proves b belongs to the grown subject region
        // and (for hollow subjects) shares a subject-grid cell. Rechecking that
        // pool predicate here would repeat work for every delivered marker.
        Marker marker;
        // under a net constraint the pair's polygons are ones it admits: under "different" never
        // one polygon (one net), nor two of one net
        const bool net_refused = pp.net_match != NetMatch::Any &&
                                 (other == si ? pp.net_match == NetMatch::Different
                                              : !nets_match(pp.net_match, pp.subject_nets[si], pp.intruder_nets[other]));
        if (value[8] != si || value[9] != other || other < si ||
            (other == si && (partner <= ei || pp.different_polygons)) || net_refused ||
            edge_boxes_apart(a, b, pp.d) || !pp.rules->find_marker(a, b, marker)) {
            ++rejected;
            continue;
        }
        const Edge& f = marker.first;
        const Edge& t = marker.second;
        const i64 expected[] = {f.x1, f.y1, f.x2, f.y2, t.x1, t.y1, t.x2, t.y2};
        if (!std::equal(expected, expected + 8, value.begin())) {
            ++rejected;
            continue;
        }
        i64 cell = 0;
        if (gridded) {
            const i64 x = std::max(imin(a.x1, a.x2) - margin, imin(b.x1, b.x2));
            const i64 y = std::max(imin(a.y1, a.y2) - margin, imin(b.y1, b.y2));
            const i64 cx = std::max<i64>(0, floordiv(x - grid.gx0, grid.cs));
            const i64 cy = std::max<i64>(0, floordiv(y - grid.gy0, grid.cs));
            cell = cy * grid.nx + cx;
        }
        keys[row] = {static_cast<std::uint64_t>(ei), static_cast<std::uint64_t>(cell),
                     static_cast<std::uint64_t>(lj)};
    }
    return rejected;
}

void subject_run_pairs(Scratch& sc, i64 si, const Polys& subj, const Polys& intr, const Grid& bbox_grid,
                       const PipelineParams& pp, int pool, std::vector<i64>& out10) {
    run_pairs_on_bbox_grid(&sc, 1, si, subj, intr, bbox_grid, pp, pool, out10);
}

void subject_run_pairs_team(std::vector<Scratch>& team, int threads, i64 si, const Polys& subj,
                            const Polys& intr, const Grid& bbox_grid, const PipelineParams& pp, int pool,
                            std::vector<i64>& out10) {
    run_pairs_on_bbox_grid(team.data(), threads, si, subj, intr, bbox_grid, pp, pool, out10);
}

void subject_run_pairs_edge_grid(Scratch& sc, i64 si, const Polys& subj, const Edge* ie,
                                 const std::int32_t* edge_owners, const std::int32_t* subject_group_props,
                                 const std::int32_t* intruder_group_props, bool different_properties,
                                 const Grid& edge_grid, const PipelineParams& pp,
                                 std::vector<i64>& out10) {
    run_pairs_on_edge_grid(&sc, 1, si, subj, ie, edge_owners, subject_group_props, intruder_group_props,
                           different_properties, edge_grid, pp, out10);
}

void subject_run_pairs_edge_grid_team(std::vector<Scratch>& team, int threads, i64 si, const Polys& subj,
                                      const Edge* ie, const std::int32_t* edge_owners,
                                      const std::int32_t* subject_group_props,
                                      const std::int32_t* intruder_group_props, bool different_properties,
                                      const Grid& edge_grid, const PipelineParams& pp,
                                      std::vector<i64>& out10) {
    run_pairs_on_edge_grid(team.data(), threads, si, subj, ie, edge_owners, subject_group_props,
                           intruder_group_props, different_properties, edge_grid, pp, out10);
}

i64 team_size_for(i64 subject_edges, int threads) {
    return threads_for(subject_edges, kTeamEdgesPerThread, threads);
}

bool subject_pool_near_edges(const Edge* se, i64 ns, const BBox& sb, i64 di) {
    return ns > 0 && subject_is_hollow(se, ns, sb, di);
}

}  // namespace davinci::checks::detail
