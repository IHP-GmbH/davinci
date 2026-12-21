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

// RECTANGLE PIECES SORTED AGAINST A MERGED SET BEFORE ANY CLIP.
//
// `A & B` and `A - B` where A is many small rectangles (contacts, vias,
// fillers) and B a few large polygons: most rectangles lie wholly inside one
// polygon of B or wholly outside all of them, and for those the answer is the
// rectangle itself or nothing -- no clip needed. Only a rectangle that a
// boundary of B crosses must go through the exact boolean. Measured on an
// IHP design (Lumos), `cont_sq & pactiv` was 1,972,855 contacts against 1,594
// polygons: one Clipper2 call per contact, 31 s and +1.9 GB.
//
// The test is exact, in integers. B is merged, so every point of its
// boundary has material on one side and empty space on the other. If no edge
// of B passes through the OPEN rectangle, its interior is connected and
// boundary-free, so it lies wholly in B's interior or wholly outside B, and
// one interior point -- the centre, in doubled coordinates so it stays on
// the integer grid -- tells which. Closed rectangle inside closed B then
// follows, so `rect & B` is the rectangle and `rect - B` empty; outside, the
// other way round. A boundary that only touches the rectangle (along an edge
// of it, at a corner) does not enter the open rectangle and decides nothing
// by itself. Anything else is left to the exact boolean, which is always
// right, so a missed decision costs time, never an answer.

#pragma once

#include <cstdint>
#include <vector>

#include "geometry/types.hpp"

namespace davinci::bridge {

// What the sort decided for one path of A.
enum class PieceVerdict : uint8_t {
    Open = 0,     // not a lone rectangle, or a boundary of B crosses it
    Inside = 1,   // the closed rectangle lies inside the closed region of B
    Outside = 2,  // the rectangle's interior meets no material of B
};

// One verdict per PATH of `a` (Open for holes and for polygons that are not
// a lone positive axis-aligned rectangle). `a` and `b` must carry a valid
// topology sidecar (merged sets as the booleans read them); otherwise every
// verdict is Open. Work: an index of B's polygon boxes, and of the edges of
// each polygon with more than 64 of them, then per rectangle the B polygons
// whose box meets it and, per such polygon, the edges near the rectangle and
// on its centre's shortest axis ray out of that polygon's box
// (PolygonProbe::locate_centre). Memory: 2 B per path of A (the verdict,
// and a has-holes flag while sorting); the indexes, 32 B per B polygon and
// 40 B per edge of a big B polygon, plus their grid stamps (4 B each, at
// most 64 per box) and 4 B per grid cell (about one per box). Nothing per
// pair and no copy of either operand. Runs in parallel over A's paths.
// Above a box grid's limit (box_grid.hpp: more polygons in B, or more edges
// in one of them, than 67,108,863) every verdict is Open.
std::vector<uint8_t> sort_rectangle_pieces(const geometry::LayerPolygons& a,
                                           const geometry::LayerPolygons& b);

// FOR TESTS AND A/B RUNS ONLY: true makes the rectangle sorts read a
// rectangle's centre along the rightward ray, as they did before the
// shortest ray; the verdicts are the same either way (a centre no edge comes
// near has one parity on every ray). Returns the setting in force before.
bool set_rightward_centre_ray(bool rightward);

// THE SAME TEST INSIDE ONE SET OF RAW ROWS, for their merge: a lone positive
// rectangle wholly inside another row adds nothing to the union, so it need
// not be unioned.
//
// WHY THE DROP IS EXACT. The merge sums the rows' winding numbers (non-zero
// rule) after orienting each ring positive by its signed area; a dropped
// rectangle sits where another row already winds +1, and with no negative
// winding the sum stays non-zero with or without it. Every simple ring and
// every keyhole ring (which touches itself along its cut but never crosses
// itself) winds 0 or +1. A ring that CROSSES ITSELF (a bowtie) can wind -1
// in its smaller lobe; the merge resolves such a ring by itself first
// wherever it winds against another row of its task over a common area
// (exact.cpp, resolve_rings_wound_against_their_task), so each row counts
// by its own interior there. A rectangle dropped inside the lobe adds
// nothing to the lobe, which stays material on its own; one dropped inside
// a +1 row over the lobe leaves that row in the task, and the row resolves
// the bowtie.
//
// Measured on an IHP design (Lumos): GFil.d's `join` of
// activ, gatpoly, cont, psd, nSD:block and SalBlock is 1,994,873 rows,
// nearly all contacts sitting inside an activ or gatpoly row, and their
// merge -- 163 polygons -- took 18.7 s.
//
// One flag per path of `rows` (every path its own row: a set WITHOUT a
// topology sidecar; with one, nothing is flagged): 1 for a rectangle that
// lies inside a row ranked above it -- larger area, or equal area and a
// lower index -- so along any chain of containments the top row stays, and
// of two equal rectangles one stays. Work: an index of the rows' boxes and
// of the edges of each row with more than 64 of them, then per rectangle the
// rows whose box holds its box. Memory: 1 B (flag) + 8 B (area) + 32 B (box)
// + 8 B (an index slot) per row and the grid's stamps (4 B each), 40 B per
// edge of a row of many edges; all transient. Parallel over the rows.
// Above a box grid's limit (box_grid.hpp: more rows, or more edges in one
// row, than 67,108,863) nothing is flagged. With `holder`, each flagged row's
// entry names the row it was found inside (that row may be flagged too: the
// chain ends at a row that is not), -1 elsewhere; 4 B per row more.
std::vector<uint8_t> rectangles_inside_other_rows(const geometry::LayerPolygons& rows,
                                                  std::vector<int32_t>* holder = nullptr);

// PIECES OF A THAT MEET NOTHING OF B, for `A | B`: a polygon of a merged A
// whose closed box shares no point with the closed box of any polygon of B
// touches no material of B, not even at a corner, so the union holds it
// exactly as it stands -- no clip needed, and no cluster, task or answer
// part made for it. Without this sort every polygon of A was a cluster of
// its own in the exact union; measured on an IHP design (Arlet6502), a join
// of 2,053,531 merged contacts with 11,486 merged GatPoly polygons took
// 49.5 s and +2.7 GB, nearly all of it for the contacts no GatPoly polygon
// comes near.
//
// One verdict per PATH of `a`: Outside for a hull without holes whose box
// meets no box of a polygon of `b` (every hull when `b` is empty); Open for
// everything else -- holes, holed hulls, a piece near B -- which the exact
// boolean answers as before, so a missed decision costs time, never an
// answer. `a` and `b` must carry a valid topology sidecar (merged sets as
// the booleans read them); otherwise every verdict is Open, and so above a
// box grid's limit (box_grid.hpp). Work: a box grid over B's polygons, then
// one grid query per path of A, in parallel. Memory: 2 B per path of A (the
// verdict and a has-holes flag), the grid -- 32 B per B polygon box, its
// stamps (4 B each, at most 64 per box) and 4 B per grid cell; nothing per
// pair and no copy of either operand.
std::vector<uint8_t> pieces_apart(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b);

// WHICH POLYGONS OF A SHARE AREA WITH B, for `A.not_outside(B)` and
// `A.outside(B)`: one flag per PATH of `a`, set on a hull whose polygon
// (the hull less its holes) and B's material overlap in a region of
// non-zero area. A touch along an edge or at a point shares no area.
//
// THE RULE IS THE REFERENCE TOOL'S (KLayout 0.30.9), which decides these
// commands on a sweep after moving the edges onto the integer grid, so a
// sliver of overlap under a dbu^2 is outside and a zero-width spike of B
// inside a polygon of A is not. A RECTILINEAR polygon of A (every edge
// axis-parallel, holes allowed, at most 256 edges) -- every polygon of a
// contact, via or Manhattan metal layer -- is decided that way: B is merged,
// so an edge of B passing through the OPEN polygon has B's material on one
// side of it, inside the polygon, and the two share area. Where one does,
// B's edges near the polygon are moved as the reference moves them (each
// crossing with an edge of A rounded to the nearest grid point, ties down,
// and every B edge whose unit pixel path holds such a point bent through
// it) and the moved pieces decide. With nothing of B inside, each polygon of
// B near it holds the open polygon wholly or not at all, and one point
// inside it says which (read just beside it where an edge of B that the
// moves took off the polygon still runs through it). A polygon that touches
// itself at a vertex (two boxes meeting at a corner merge into one such
// ring) is read from the unit cells around that vertex, so an edge of B
// leaving the vertex into an empty quadrant does not enter it, and its
// inside -- pieces joined at points -- gets a probe point beside every edge,
// so each piece is read. Any other
// polygon of A -- with a sloped edge, or
// more edges -- is decided by one intersection with the paths of B near it
// (crossings rounded to the nearest grid point): the hull of every polygon
// of B whose box meets its box, and of their holes those whose box meets it
// (a hole apart from A's box changes no point of it).
//
// Measured on a GF180 caravel (caravel_180014fb, deep, 12 CPUs): the
// general relation it replaces answered `main_contact.not_outside(comp)` --
// 8.2 million merged contacts, every one inside the box of one comp polygon
// of 7,251 edges -- in 456-465 s and 5,336-5,435 CPU-s, since each contact
// tested its centre against every ring of each comp polygon whose box met
// its own, holes included; this answers the same rows in 3.4-4.0 s and
// 18-20 CPU-s.
//
// Answers false, leaving `shares` untouched, when it decides nothing: `a`
// or `b` without a valid topology sidecar, or B past a box grid's limit
// (box_grid.hpp); the caller then runs the general relation. Work: a box
// grid over B's polygons and an edge index per polygon of B with more than
// 64 edges, then per rectilinear polygon of A the B polygons whose box
// meets it grown by a unit, the k edges of each near it (each tested
// against the polygon's edges: O(k x its edges)) and those on one inner
// point's shortest axis ray; where an edge enters, the moves add the hot
// points and vertices in each such edge's x extent. In parallel over A's
// paths; per thread a reused scratch of about 80 B per B edge near the
// polygon being decided (the edge, its two ends, its bend flag, its pulls
// and hot points) and about 80 B per edge of that polygon (the edge, its
// sorted vertex, a probe point). Memory: 1 B per path of A (the flags) and
// 8 B per hole of A (its owner, to find a hull's holes); B's grouping -- 4 B
// per path and 4 B per polygon -- and grid -- 32 B per polygon box, its
// stamps and 4 B per cell; 40 B per edge of a B polygon of more than 64
// edges. Nothing per pair and no copy of either operand.
//
// `only_flagged` (the device lane's candidates, bridge::rows_sharing_area_on_device): `shares`
// comes in holding one flag per path of A, and only the polygons whose hull is flagged are
// decided -- each by the very test above, B read whole -- every other path leaving with 0. A
// polygon of A that shares no point with any polygon of B is never answered "shares" by this
// test (every way it answers so names a point of the open polygon in a polygon of B: an edge of
// B entering it, a probe point inside it held by B, a rectilinear B polygon wholly inside it, or
// an intersection that -- with no crossing to round -- is exact), so leaving such a polygon
// unflagged changes no answer. False, `shares` untouched, when the flags are not one per path.
bool polygons_sharing_area(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b,
                           std::vector<uint8_t>& shares, bool only_flagged = false);

// THE SAME RULE PER PAIR OF RINGS, for meet relations asked ring by ring: for
// pair k, receiver ring pair_a[k] of the stream (ax, ay, a_sizes) against
// partner ring pair_b[k] of (bx, by, b_sizes), out[k] = 1 when the two share
// area under the reference's grid rule, 0 when they do not, 2 when this
// test does not decide (the receiver has a sloped edge or more than 256
// edges, or a ring is degenerate: a zero-length partner edge near the
// receiver, or fewer than three vertices) and the caller keeps its own answer. A
// ring may repeat its first vertex at the end and wind either way; a
// keyholed ring (a hole joined to its hull by a cut line) is read as the
// polygon it outlines. The partner ring alone is the partner: what other
// partner rows near the receiver would move is not read, so this matches
// polygons_sharing_area wherever the partner's rows are apart by more than
// a unit near the receiver. Throws std::invalid_argument on a negative
// size and std::out_of_range on a pair naming no ring. Work per pair:
// O(partner ring x receiver edges), in parallel over pairs; memory, a
// per-thread scratch (polygons_sharing_area's) and the two ring starts,
// 8 B per ring.
void ring_pairs_sharing_area(const int64_t* ax, const int64_t* ay, const int64_t* a_sizes, size_t a_rings,
                             const int64_t* bx, const int64_t* by, const int64_t* b_sizes, size_t b_rings,
                             const int64_t* pair_a, const int64_t* pair_b, size_t pairs, uint8_t* out);

}  // namespace davinci::bridge
