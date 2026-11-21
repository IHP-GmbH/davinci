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
#pragma once

// PER-COMPONENT UNION AREA AND BOUNDARY LENGTH OF MANHATTAN RINGS, without
// building the union's polygons.
//
// The antenna check needs, per net, the area of the union of its copies on a
// layer and the length of that union's boundary -- two integers, never the
// polygons. For rings whose every edge is horizontal or vertical both are
// exact integer sweeps:
//
//   * a sweep along x over the VERTICAL edges keeps, per elementary y
//     interval, the winding number of every ring met so far (each ring made
//     positive first, as the merge does); between two event abscissas the
//     covered length (winding above zero) times the step is area, and twice
//     the number of maximal covered runs times the step is the length of the
//     union's HORIZONTAL boundary (each run has a bottom and a top edge there);
//   * the same sweep along y over the HORIZONTAL edges gives the VERTICAL
//     boundary's length, and the area once more, which must agree.
//
// The winding numbers live in a segment tree with lazy additions that keeps,
// per node, its minimum, the length at that minimum and the runs above it --
// all unchanged by adding a constant to a whole node, which is what makes the
// lazy addition exact. Covered = winding above zero, read at the root once the
// minimum is zero (or the whole range when it is above zero); a negative
// winding is refused and the caller merges instead. So is, before any sweep,
// every ring that crosses itself (the merge's own predicate): the merge fills
// such a ring by itself, so a figure eight's -1 lobe that another ring covers
// is covered there, where the summed winding would read 0.
//
// Every component's two sweeps are independent tasks, run in parallel, the
// largest first; a large component's sweep is cut into BANDS across it (up to
// one per thread), each band swept alone: the areas add up, and a covered run
// crossing a seam -- both bands' intervals at the seam covered over some
// stretch of the sweep -- had an end counted on each side of the seam, which
// is taken back. Memory per running band: 24 B per edge reaching into it,
// 8 B per distinct coordinate, and 42 B per elementary interval for the tree,
// plus 16 B per change of its seam intervals' coverage; nothing is kept
// between calls.

#include <cstddef>
#include <cstdint>
#include <utility>

namespace davinci::connectivity {

/// The rings of one layer with the component of each, read in place.
struct ComponentRings {
    const int64_t* x = nullptr;      ///< `vertices` x coordinates
    const int64_t* y = nullptr;      ///< `vertices` y coordinates
    const int64_t* sizes = nullptr;  ///< `rings` vertex counts, adding up to `vertices`
    const int64_t* comp = nullptr;   ///< `rings` components, each in [0, components)
    size_t rings = 0;
    uint64_t vertices = 0;
    size_t components = 0;
    /// A component of more vertices than this is swept in bands (0: the
    /// default, 2^18); a test lowers it to band small scenes.
    uint64_t band_vertices = 0;
    /// The components are swept in batches of whole components, in component
    /// order, each of at most this many vertices (a larger component alone);
    /// only one batch's tasks and answers are held at a time. 0: one batch.
    /// The caller sizes it (1.2.0's `_totals_batches` rule); the answer does
    /// not depend on it.
    uint64_t batch_vertices = 0;
    /// The coordinates of an int32 layout, read in place instead of `x` / `y`
    /// when set: the binding hands the columns over without widening them
    /// (a whole layer's int64 copy was 16 B per vertex at once).
    const int32_t* x32 = nullptr;
    const int32_t* y32 = nullptr;
    /// One flag a ring when set: only the rings flagged non-zero are read,
    /// checked and swept -- the others are not there (1.2.0's split sweeps
    /// its Manhattan copies M and its near copies S over the same stream).
    const uint8_t* take = nullptr;
};

/// Vertex `i`'s coordinates, from whichever columns the rings carry.
inline int64_t ring_x(const ComponentRings& in, uint64_t i) {
    return in.x32 != nullptr ? static_cast<int64_t>(in.x32[i]) : in.x[i];
}
inline int64_t ring_y(const ComponentRings& in, uint64_t i) {
    return in.y32 != nullptr ? static_cast<int64_t>(in.y32[i]) : in.y[i];
}

/// Why component_totals did not answer.
enum class TotalsRefusal : int32_t {
    None = 0,           ///< answered
    SlopedEdge = 1,     ///< an edge neither horizontal nor vertical
    NegativeWinding = 2,///< some point winds below zero
    Disagreement = 3,   ///< the two sweeps' areas differ (not expected; a guard)
    SelfCrossing = 4,   ///< a ring crosses itself (the merge fills it by itself)
};

/// Area (square dbu) and, when `perimeter`, boundary length (dbu) of the
/// union of each component's rings, ADDED into `area[c]` and `boundary[c]`
/// (`components` entries each; `boundary` untouched when `perimeter` is
/// false). Rings of zero area add nothing. `threads` is the OpenMP team size,
/// 0 for the runtime's default.
/// Refusals: nothing is added and the refusal is returned (the caller then
/// answers the whole layer another way, so no component mixes two ways; the
/// overflow throws below may leave a partial sum). Throws std::invalid_argument on sizes that do not add up
/// to `vertices`, a negative size or a component out of range, and
/// std::overflow_error on a coordinate beyond +-2^60.
/// Complexity: per component O(E log E) for its E edges, per axis.
TotalsRefusal component_totals(const ComponentRings& rings, bool perimeter, int threads,
                               int64_t* area, int64_t* boundary);

/// 1.2.0's SPLIT of a layer's copies for the totals (python/davinci/hier/
/// component_merge.py `sloped_copies` / `copies_near_sloped` at 7e98fa4d):
/// `sloped[r]` = 1 where ring r (of in.take's rings, or all) has an edge
/// neither horizontal nor vertical, its closing edge included; `near[r]` = 1
/// where r is not sloped and its box grown by one dbu meets (touching counts)
/// the box of a sloped ring OF THE SAME COMPONENT. A component's totals are
/// then |M| - |S| + |B u S| (M the Manhattan rings, B the sloped, S the near):
/// the sweep answers M and S, the merge only B u S. Parallel over the rings;
/// one index of the sloped rings' boxes (bridge::BoxGrid, or a scan past its
/// limit). Memory: 40 B per sloped ring and 16 B per ring, transient.
void component_ring_split(const ComponentRings& in, int threads, uint8_t* sloped, uint8_t* near);

/// The merged share of 1.2.0's split (B u S): the rings `in.take` flags (or
/// all), grouped by component, each component merged and measured exactly as
/// port::p5::net_geometry_of measures a net (the merge's rings' areas, each
/// merged path's reference perimeter), in batches of whole components of at
/// most `in.batch_vertices` vertices (0: one batch) -- 1.2.0's
/// _merged_component_batches. ADDED into area[c] / boundary[c] (boundary
/// untouched when !perimeter) once every batch answered. The rings are read in
/// place (int32 columns too); a component's rings are copied for its merge
/// alone. A component of more than `in.batch_vertices` (non-zero) vertices
/// whose every taken edge is horizontal or vertical is totalled STRIP BY STRIP
/// instead -- 1.2.0's _add_oversized_totals / _stripwise_totals
/// (python/davinci/hier/component_merge.py:462-583 at 7e98fa4d): cut at its
/// copies' lowest y every `batch_vertices` vertices, each strip the merge of
/// the copies reaching it ANDed with the strip's box, one strip at a time; the
/// areas add up exactly and the boundary's cut-line stretches cancel by signed
/// coverage, so the totals equal the whole merge's. A component holding a
/// sloped edge is merged whole (no cut crosses a sloped edge). Throws on bad
/// columns and on a total past int64.
void merged_totals(const ComponentRings& in, bool perimeter, int threads, int64_t* area, int64_t* boundary);

/// {batches merged, the most vertices one batch held} since the last reset;
/// `reset` zeroes both. For tests.
std::pair<uint64_t, uint64_t> merged_totals_batches(bool reset);

/// Into out[0..2]: {components merged_totals totalled by strips, strips
/// merged, the most vertices one strip held} since the last reset; `reset`
/// zeroes them. For tests.
void merged_totals_strips(bool reset, uint64_t* out);

/// {batches swept, the most vertices one batch held} since the last reset;
/// `reset` zeroes both. For tests: a batching test counts the batches.
std::pair<uint64_t, uint64_t> component_totals_batches(bool reset);

/// component_totals with the refusal as its integer code (the binding's form).
inline int32_t component_totals_code(const ComponentRings& rings, bool perimeter, int threads,
                                     int64_t* area, int64_t* boundary) {
    return static_cast<int32_t>(component_totals(rings, perimeter, threads, area, boundary));
}

}  // namespace davinci::connectivity
