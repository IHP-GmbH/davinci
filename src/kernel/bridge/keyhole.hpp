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

// A POLYGON WITH MANY HOLES AS ONE KEYHOLE RING, in O(V log V) for V vertices.
//
// The product's ring stream carries a polygon as ONE ring, each hole joined
// to the contour by a horizontal cut from the hole's leftmost vertex to the
// nearest contour edge on its left, holes taken left to right
// (bridge/rings.cpp, rings_from_polygon_set). Done hole by hole, every cut
// scans the whole contour and every join copies it, so a polygon with h holes
// costs O(h x contour): measured on one polygon holding a grid of square
// holes, 2,500 holes 0.19 s and 10,000 holes 3.2 s -- sixteen times the time
// for four times the holes.
//
// Here the same cuts are found for all holes at once by one sweep over y
// (the nearest edge or vertex on each hole's leftward ray), and the contour is
// a linked list, so a join touches only the hole's own vertices. The rings are
// read where they lie, never copied; what this adds, per vertex of the
// polygon: 4 B ring id, 4 B link, 4 B in the row-sorted vertex index, 8 B in
// the two edge event lists, 8 B for an edge's place in the sweep (one ordered
// set node, ~40 B, only while the edge crosses the sweep line); per hole: two
// to four extra contour vertices (20 B each), one cut record (~70 B) and up to
// 12 B in the per-edge cut counts and the joined-vertex set.

#pragma once

#include <vector>

#include <clipper2/clipper.h>

namespace davinci::bridge {

// The keyhole ring of the polygon `hull` with `holes` (each at least three
// vertices; the hull counter-clockwise, the holes clockwise, as a merged set
// holds them), into `contour`, counter-clockwise. The cuts are those the
// hole-by-hole stitch makes -- each hole, in order of its leftmost vertex,
// joined to the nearest edge on its left among the hull and the holes before
// it -- so the ring is the same one (up to where its walk starts) wherever no
// two rings touch at the point a cut lands. A cut meeting a sloped edge off
// the grid keeps the edge whole where it can: it stops at the first grid point
// before the crossing and turns to the nearer end of the edge, both ways, when
// that edge takes no other cut, that end no other join, and the thin triangle
// between the edge and the turn holds no grid point inside it or on the edge
// (so nothing can cross it; bridge/row_crossing.hpp, corner_route_is_clear).
// The hole-by-hole stitch below kSweptHoles makes the same turn, tested
// against the polygon's own vertices (bridge/rings.cpp). Where no turn is
// clear, the cut runs straight from the hole's vertex to an end of that edge
// when the triangle it closes with the ray and the edge holds no other vertex
// or turn point (direct_route_is_clear): nothing can cross it either.
// The area is then exact. Otherwise the cut lands at the exact crossing,
// rounded once to the grid (bridge/row_crossing.hpp): within half a dbu of the
// edge, however many cuts the edge takes -- which moves the polygon's area by
// up to half a dbu times the edge's length (measured: 216 dbu^2 for one cut on
// a 1,304 dbu edge).
//
// Returns false, with `contour` unspecified, where the rings are not the
// clean nested set the sweep assumes (the linked contour does not join up as
// expected); the caller then stitches hole by hole. Throws
// std::runtime_error when a hole has nothing to its left -- it is not inside
// the hull. `rounded`, when given, is set to whether any landing was rounded
// (a crossing strictly between two grid points); false means every cut ends
// exactly on the contour, so the ring merged again is the polygon exactly.
//
// `deferred`, when given, takes the holes whose cut would be rounded instead
// of rounding it: such a hole is left unjoined, and so are the holes the
// sweep joined to it (their rays met it first), so each one comes back as ONE
// closed cycle -- the hole, with the holes joined to it spliced in by their
// cuts, oriented as the holes are and visiting a point twice where a cut
// meets it -- in the order of the holes' leftmost vertices. `contour` then
// holds the rest, and `rounded` stays false; the caller joins the cycles
// into it by cuts that end on contour vertices (bridge/rings.cpp,
// join_holes_by_vertices). The contour and the cycles together hold every
// vertex and every cut the sweep made, once.
bool keyhole_contour(const Clipper2Lib::Path64& hull,
                     const std::vector<const Clipper2Lib::Path64*>& holes,
                     Clipper2Lib::Path64& contour, bool* rounded = nullptr,
                     std::vector<Clipper2Lib::Path64>* deferred = nullptr);

// Whether every hole's leftward ray, from its leftmost vertex, meets the hull
// -- an edge crossed at or left of the vertex, or a hull vertex on the ray --
// which is what the stitch needs to join it. One sweep over the hull's edges:
// O((hull + holes) log hull).
bool every_hole_sees_hull(const Clipper2Lib::Path64& hull,
                          const std::vector<const Clipper2Lib::Path64*>& holes);

}  // namespace davinci::bridge
