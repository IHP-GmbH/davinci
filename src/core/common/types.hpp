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

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// Foundation types. Deliberately free of any third-party geometry library:
// Ring/Rings replace what used to be Clipper2Lib::Path64/Paths64, so no header
// here pulls a polygon engine into the reader.
//
// ARITHMETIC CONTRACT (the R numbers the rest of the code cites):
//   R1  every coordinate is an integer, always
//   R2  int64 is the widest stored value; a product that can pass int64 is
//       formed exactly at the one site that needs it (__int128 in the lift
//       walk and in the geometry core's exact predicates), never stored wide
//   R4  round to the nearest integer (ties away from zero), exactly once:
//       no rounded intermediate feeds further arithmetic
//   R5  an ANGLE (or a direction derived from one) may be floating point --
//       the only exception -- but any coordinate produced from one must
//       still be an integer, rounded to nearest exactly once (R4)
//   R7  predicates (orientation and cross / dot signs, point-in-polygon,
//       intersection tests, area and distance comparisons) are exact
//       integer tests; a float may only feed an offset or a direction
//   R9  every x/y carrier follows the run's DYNAMIC width: GDS => int32 by
//       format; OASIS => int32 unless the data forces int64. No fixed
//       64-bit x/y storage or arithmetic where a width-native form exists.
//       (Point/BBox below are pre-R9 carriers on the migration list.)

namespace davinci::common {

struct Point {
    int64_t x = 0;
    int64_t y = 0;

    friend bool operator==(const Point& a, const Point& b) noexcept {
        return a.x == b.x && a.y == b.y;
    }
    friend bool operator!=(const Point& a, const Point& b) noexcept {
        return !(a == b);
    }
};

// A closed contour, and a set of them. These are the integer polygon carriers
// the readers hand around.
using Ring = std::vector<Point>;
using Rings = std::vector<Ring>;

struct BBox {
    int64_t min_x = std::numeric_limits<int64_t>::max();
    int64_t min_y = std::numeric_limits<int64_t>::max();
    int64_t max_x = std::numeric_limits<int64_t>::min();
    int64_t max_y = std::numeric_limits<int64_t>::min();

    void update(int64_t x, int64_t y);
    void merge(const BBox& other);

    [[nodiscard]] bool is_empty() const;
};

// A placement transform.
//
// offset_x/offset_y are COORDINATES and are therefore integer (R1). The
// previous definition carried them as double, which meant every placed
// coordinate in the deep path passed through floating point before being
// rounded -- exactly what R1 exists to prevent.
//
// magnification and the rotation (m_cos/m_sin) stay floating point under R5:
// a rotation is an angle, and a magnification is a scalar applied once per
// placement rather than a per-element quantity. Coordinates produced by
// applying this transform must be rounded to nearest exactly once (R4).
struct Transform {
    int64_t offset_x = 0;
    int64_t offset_y = 0;
    double magnification = 1.0;
    double m_cos = 1.0;
    double m_sin = 0.0;
    bool x_reflection = false;

    static Transform identity() { return {}; }
};

// Exact integer orientation of a closed ring.
//
// This REPLACES Clipper2Lib::IsPositive rather than copying it: Clipper2
// computes the area in double ("Area(poly) >= 0"), and R7 forbids a predicate
// from depending on a float. The shoelace below is accumulated in int64 on
// differences from the ring's first vertex (R3c), so it is exact and its sign
// is decided by integer comparison alone.
//
// Convention, per the read specification: an OUTER contour is CLOCKWISE and a
// HOLE is COUNTER-CLOCKWISE, matching KLayout. Note this is the opposite of
// Clipper2's IsPositive, which makes outer contours counter-clockwise.
// In Cartesian coordinates a clockwise ring has NEGATIVE signed area.
[[nodiscard]] bool is_clockwise(const Ring& ring) noexcept;

// Twice the signed area, exact. Rebased on ring[0] so each term is a product
// of local differences rather than of absolute coordinates (R3c), which keeps
// the accumulation inside int64 without needing 128-bit arithmetic (R2).
[[nodiscard]] int64_t signed_area_2x(const Ring& ring) noexcept;

// True only when every vertex lies on one line. Unlike zero signed area,
// this does not discard self-crossing polygons whose lobes cancel.
[[nodiscard]] bool is_collinear(const Ring& ring) noexcept;

// Drop consecutive duplicate points, and optionally a closing point equal to
// the first.
//
// COPIED FROM CLIPPER2 (clipper.core.h, StripDuplicates) in behaviour: same
// "remove adjacent equal points, then optionally unclose" semantics, so ring
// output matches what the previous pipeline produced. Reimplemented here on
// our own Point type so no Clipper2 header is needed.
void strip_duplicates(Ring& ring, bool is_closed_path);

} // namespace davinci::common
