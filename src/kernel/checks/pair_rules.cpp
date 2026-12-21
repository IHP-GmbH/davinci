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

// THE PAIR RULES OF THE DISTANCE CHECKS (the implementation of checks/pair_rules.hpp).
//
// The design in short (the rules each step implements are those of the distance
// specification, s.2-s.6, and every one is pinned by stored KLayout 0.30.9 answers in
// testing/unit/test_pair_rules_klayout.py and the commands' own tests): every edge is put in FACING orientation (its partner then lies on its right), and
// the one question asked twice per pair is "which part of edge g lies in front of edge e
// and closer than d?" -- the NEAR PART N(g|e) of the distance specification (s.4). It is
// answered in e's own frame, where a point p has the two exact integer coordinates
//     ALONG(p)  = (p - e.start) . u        and     ACROSS(p) = (p - e.start) x u,
// u = e.end - e.start, both scaled by |u| (ACROSS > 0 is in front). Each metric is a
// convex region in that frame, so the near part is one parameter interval of g.
//
// Numbers: decisions are exact (int128 products, 256-bit where a product of two
// int128 values must be compared); a parameter bound is kept as an exact fraction
// whenever it is rational, and as long double only when it is irrational (where no exact
// tie with anything else can exist). Constructed coordinates are rounded once.

#include "checks/pair_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>

namespace davinci::checks {

namespace {

using i64 = std::int64_t;
using i128 = __int128;
using u128 = unsigned __int128;
using real = long double;

// ------------------------------------------------------------------ exact arithmetic

// A 256-bit unsigned value as two 128-bit halves (value = high * 2^128 + low).
struct Wide {
    u128 high;
    u128 low;
};

// The full 256-bit product of two unsigned 128-bit values, by 64-bit limbs. O(1).
Wide multiply_wide(u128 a, u128 b) {
    const u128 mask = (static_cast<u128>(1) << 64) - 1;
    const u128 a_lo = a & mask, a_hi = a >> 64;
    const u128 b_lo = b & mask, b_hi = b >> 64;
    const u128 lo_lo = a_lo * b_lo;
    const u128 lo_hi = a_lo * b_hi;
    const u128 hi_lo = a_hi * b_lo;
    const u128 hi_hi = a_hi * b_hi;
    // the middle column: the two cross products and the carry out of the low limb
    const u128 middle = (lo_lo >> 64) + (lo_hi & mask) + (hi_lo & mask);
    Wide out;
    out.low = (lo_lo & mask) | (middle << 64);
    out.high = hi_hi + (lo_hi >> 64) + (hi_lo >> 64) + (middle >> 64);
    return out;
}

// -1, 0 or 1 as the 256-bit value x is below, equal to or above y.
int compare_wide(const Wide& x, const Wide& y) {
    if (x.high != y.high) {
        return x.high < y.high ? -1 : 1;
    }
    if (x.low != y.low) {
        return x.low < y.low ? -1 : 1;
    }
    return 0;
}

// The sign of an int128 as -1, 0 or 1.
int sign_of(i128 v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }

// |v| as an unsigned 128-bit value (exact also for the most negative int128).
u128 magnitude(i128 v) { return v < 0 ? static_cast<u128>(0) - static_cast<u128>(v) : static_cast<u128>(v); }

// The sign of a*b - c*e, exactly, for any int128 operands. O(1).
int compare_products(i128 a, i128 b, i128 c, i128 e) {
    const int left = sign_of(a) * sign_of(b);
    const int right = sign_of(c) * sign_of(e);
    if (left != right) {
        return left < right ? -1 : 1;
    }
    if (left == 0) {
        return 0;
    }
    const u128 limit = static_cast<u128>(1) << 63;
    const u128 ma = magnitude(a), mb = magnitude(b), mc = magnitude(c), me = magnitude(e);
    if (ma < limit && mb < limit && mc < limit && me < limit) {
        // the common case: both products fit 126 bits, no 256-bit multiply needed
        const u128 p = ma * mb, q = mc * me;
        const int by_size = p < q ? -1 : (p > q ? 1 : 0);
        return left > 0 ? by_size : -by_size;
    }
    const int by_magnitude =
        compare_wide(multiply_wide(magnitude(a), magnitude(b)), multiply_wide(magnitude(c), magnitude(e)));
    return left > 0 ? by_magnitude : -by_magnitude;
}

// floor(sqrt(n)) for n >= 0, exact: a long double estimate corrected by integer steps.
u128 integer_sqrt(u128 n) {
    u128 root = static_cast<u128>(std::sqrt(static_cast<real>(n)));
    while (root > 0 && root * root > n) {
        --root;
    }
    while ((root + 1) * (root + 1) <= n) {
        ++root;
    }
    return root;
}

// numerator / denominator rounded to the nearest integer, an exact half going away from
// zero. Precondition: denominator > 0, |2 * numerator| fits int128.
i128 round_ratio(i128 numerator, i128 denominator) {
    if (numerator >= 0) {
        return (2 * numerator + denominator) / (2 * denominator);
    }
    return -((-2 * numerator + denominator) / (2 * denominator));
}

// Whether |v| stays below 2^62: products of two such values fit int128 with room for a sum.
bool fits_62_bits(i128 v) {
    const i128 limit = static_cast<i128>(1) << 62;
    return v < limit && v > -limit;
}

// ------------------------------------------------------------------ points and segments

struct Point {
    i64 x, y;
};

bool same_point(const Point& p, const Point& q) { return p.x == q.x && p.y == q.y; }

// A directed segment from `start` to `end`.
struct Segment {
    Point start, end;
};

// The vector from p to q. Its components are int64: the seam bounds coordinates to 2^61
// (pair_rules.hpp, NUMBERS), so a difference stays below 2^62; every product of two is
// formed in int128 from int64 factors (one 64 x 64 -> 128 multiply), exact.
struct Vector {
    i64 x, y;
};

Vector vector_between(const Point& p, const Point& q) { return {q.x - p.x, q.y - p.y}; }

Vector direction_of(const Segment& s) { return vector_between(s.start, s.end); }

i128 dot(const Vector& v, const Vector& w) {
    return static_cast<i128>(v.x) * w.x + static_cast<i128>(v.y) * w.y;
}

// The cross product v x w = v.x w.y - v.y w.x. With w = u (an edge's direction), a point
// whose offset v gives a POSITIVE cross(v, u) lies to the RIGHT of the edge.
i128 cross(const Vector& v, const Vector& w) {
    return static_cast<i128>(v.x) * w.y - static_cast<i128>(v.y) * w.x;
}

// The seam's edge in facing orientation: its own direction when it faces its material,
// reversed when it faces its empty side -- the partner then lies on its right (spec s.2).
Segment in_facing_orientation(const Edge& edge, FacingSide faces) {
    const Point p{edge.x1, edge.y1};
    const Point q{edge.x2, edge.y2};
    return faces == FacingSide::Material ? Segment{p, q} : Segment{q, p};
}

// A part found in facing orientation, written back in its source edge's direction (s.5.4).
Edge in_source_direction(const Segment& part, FacingSide faces) {
    if (faces == FacingSide::Material) {
        return {part.start.x, part.start.y, part.end.x, part.end.y};
    }
    return {part.end.x, part.end.y, part.start.x, part.start.y};
}

// ------------------------------------------------------------------ parameters along an edge

// A position s along a segment (0 at its start, 1 at its end): an exact fraction
// numerator / denominator (denominator > 0) when rational, else only its long double value.
struct Parameter {
    real value = 0;
    i128 numerator = 0;
    i128 denominator = 1;
    bool exact = true;
};

Parameter exact_parameter(i128 numerator, i128 denominator) {
    if (denominator < 0) {
        numerator = -numerator;
        denominator = -denominator;
    }
    Parameter p;
    p.numerator = numerator;
    p.denominator = denominator;
    p.value = static_cast<real>(numerator) / static_cast<real>(denominator);
    p.exact = true;
    return p;
}

Parameter approximate_parameter(real value) {
    Parameter p;
    p.value = value;
    p.exact = false;
    return p;
}

// -1, 0 or 1 as p lies before, at or after q. Exact when both are fractions whose terms
// keep the cross products in range; otherwise by value (an irrational bound has no exact
// tie with anything, so the value decides correctly up to long double precision).
int compare_parameters(const Parameter& p, const Parameter& q) {
    if (p.exact && q.exact) {
        return compare_products(p.numerator, q.denominator, q.numerator, p.denominator);
    }
    return p.value < q.value ? -1 : (p.value > q.value ? 1 : 0);
}

// An interval of parameters [low, high] on one segment. Which ends are closed matters only
// for the zero-distance part, where one closed point is a valid answer.
struct Interval {
    Parameter low, high;
    bool low_closed = true;
    bool high_closed = true;
};

Interval whole_segment() { return {exact_parameter(0, 1), exact_parameter(1, 1), true, true}; }

// Whether the interval holds a piece of positive length.
bool has_length(const Interval& iv) { return compare_parameters(iv.low, iv.high) < 0; }

// Whether the interval holds at least one point (a single point only between closed ends).
bool holds_a_point(const Interval& iv) {
    const int order = compare_parameters(iv.low, iv.high);
    return order < 0 || (order == 0 && iv.low_closed && iv.high_closed);
}

// The point of `segment` at parameter s, rounded to the grid per coordinate: the offset
// from the segment's start is rounded to nearest, an exact half away from zero -- that
// is, away from the start (spec s.5.1, s.5.2). Exact for a fraction.
Point point_at(const Segment& segment, const Parameter& s) {
    const Vector dir = direction_of(segment);
    if (s.exact) {
        if (s.numerator == 0) {
            return segment.start;
        }
        if (s.numerator == s.denominator) {
            return segment.end;
        }
        return {segment.start.x + static_cast<i64>(round_ratio(s.numerator * dir.x, s.denominator)),
                segment.start.y + static_cast<i64>(round_ratio(s.numerator * dir.y, s.denominator))};
    }
    return {segment.start.x + static_cast<i64>(std::llround(s.value * static_cast<real>(dir.x))),
            segment.start.y + static_cast<i64>(std::llround(s.value * static_cast<real>(dir.y)))};
}

// ------------------------------------------------------------------ the frame of an edge

// What the near part needs of the reference edge e: its start, direction and squared
// length, |u| itself when it is a whole number (then every "d |u|" threshold is exact),
// and the rule distance d.
struct ReferenceFrame {
    Point start;
    Vector u;
    i128 length_squared;
    i128 exact_length;  // |u| when |u|^2 is a perfect square, else -1
    real length;        // |u| as long double
    i64 d;
};

ReferenceFrame frame_of(const Segment& e, i64 d) {
    ReferenceFrame f;
    f.start = e.start;
    f.u = direction_of(e);
    f.length_squared = dot(f.u, f.u);
    if (f.u.x == 0 || f.u.y == 0) {
        // an axis-parallel edge (most of a layout): its length is exact without a square root
        f.exact_length = f.u.x == 0 ? (f.u.y < 0 ? -f.u.y : f.u.y) : (f.u.x < 0 ? -f.u.x : f.u.x);
        f.length = static_cast<real>(f.exact_length);
    } else {
        const u128 root = integer_sqrt(static_cast<u128>(f.length_squared));
        f.exact_length = root * root == static_cast<u128>(f.length_squared) ? static_cast<i128>(root) : -1;
        f.length = std::sqrt(static_cast<real>(f.length_squared));
    }
    f.d = d;
    return f;
}

// A threshold `base + k d |u|` (k in -1, 0, 1) of the along / across coordinates.
struct Threshold {
    i128 base;
    int k;
};

// The sign of value - threshold, exact. d |u| is irrational unless |u| is whole, so the
// comparison squares both sides when needed (the 256-bit product compare).
int compare_to_threshold(i128 value, const Threshold& t, const ReferenceFrame& f) {
    const i128 x = value - t.base;
    if (t.k == 0 || f.d == 0) {
        return sign_of(x);
    }
    // sign of x - k d |u|
    if (t.k > 0 && x <= 0) {
        return -1;
    }
    if (t.k < 0 && x >= 0) {
        return 1;
    }
    const i128 d_squared = static_cast<i128>(f.d) * f.d;
    const int by_squares = compare_products(x, x, d_squared, f.length_squared);  // |x| against d |u|
    return t.k > 0 ? by_squares : -by_squares;
}

// The parameter where `start_value + s * slope` (slope != 0) reaches the threshold.
Parameter crossing_of_threshold(i128 start_value, i128 slope, const Threshold& t, const ReferenceFrame& f) {
    if (t.k == 0 || f.d == 0) {
        return exact_parameter(t.base - start_value, slope);
    }
    if (f.exact_length >= 0) {
        return exact_parameter(t.base + t.k * static_cast<i128>(f.d) * f.exact_length - start_value, slope);
    }
    const real threshold = static_cast<real>(t.base) + t.k * static_cast<real>(f.d) * f.length;
    return approximate_parameter((threshold - static_cast<real>(start_value)) / static_cast<real>(slope));
}

// Narrows `iv` to the parameters where `start_value + s * slope` lies on the allowed side of
// threshold `t`: below it when `keep_below`, else above it; `closed` says whether the
// threshold itself is allowed. Returns false when nothing of the interval can remain.
bool clip_by_threshold(Interval& iv, i128 start_value, i128 slope, const Threshold& t, bool keep_below, bool closed,
                       const ReferenceFrame& f) {
    if (slope == 0) {
        const int side = compare_to_threshold(start_value, t, f);
        return keep_below ? (side < 0 || (closed && side == 0)) : (side > 0 || (closed && side == 0));
    }
    const Parameter s = crossing_of_threshold(start_value, slope, t, f);
    // with a rising value, "below" keeps the parameters before s; with a falling one, after s
    const bool keeps_before = (slope > 0) == keep_below;
    if (keeps_before) {
        const int order = compare_parameters(s, iv.high);
        if (order < 0 || (order == 0 && !closed)) {
            iv.high = s;
            iv.high_closed = closed;
        }
    } else {
        const int order = compare_parameters(s, iv.low);
        if (order > 0 || (order == 0 && !closed)) {
            iv.low = s;
            iv.low_closed = closed;
        }
    }
    return true;
}

// The along / across coordinates of a segment's start, and how fast they change along it.
struct LinearCoordinates {
    i128 along_start, along_slope;
    i128 across_start, across_slope;
};

LinearCoordinates coordinates_in(const ReferenceFrame& f, const Segment& g) {
    const Vector offset = vector_between(f.start, g.start);
    const Vector dir = direction_of(g);
    return {dot(offset, f.u), dot(dir, f.u), cross(offset, f.u), cross(dir, f.u)};
}

// Narrows `iv` to the closed slab 0 <= along <= |u|^2 (the edge's own extent).
bool clip_to_extent(Interval& iv, const LinearCoordinates& c, const ReferenceFrame& f) {
    return clip_by_threshold(iv, c.along_start, c.along_slope, {0, 0}, false, true, f) &&
           clip_by_threshold(iv, c.along_start, c.along_slope, {f.length_squared, 0}, true, true, f);
}

// Narrows `iv` to the open band |across| < d |u| (closer than d to the edge's line).
bool clip_to_band(Interval& iv, const LinearCoordinates& c, const ReferenceFrame& f) {
    return clip_by_threshold(iv, c.across_start, c.across_slope, {0, -1}, false, false, f) &&
           clip_by_threshold(iv, c.across_start, c.across_slope, {0, 1}, true, false, f);
}

// Narrows `iv` to e's front side, its line included: across >= 0.
bool clip_to_front(Interval& iv, const LinearCoordinates& c, const ReferenceFrame& f) {
    return clip_by_threshold(iv, c.across_start, c.across_slope, {0, 0}, false, true, f);
}

// Narrows `iv` to the open range -d|u| < along < |u|^2 + d|u| (the square metric's reach
// past both ends).
bool clip_to_extended_extent(Interval& iv, const LinearCoordinates& c, const ReferenceFrame& f) {
    return clip_by_threshold(iv, c.along_start, c.along_slope, {0, -1}, false, false, f) &&
           clip_by_threshold(iv, c.along_start, c.along_slope, {f.length_squared, 1}, true, false, f);
}

// Whether a point at along coordinate `along` ON e's line is closer than d to e: within
// e's extent for the projection metric (closed), within d of it for the other two (open).
bool along_within(i128 along, Metric metric, const ReferenceFrame& f) {
    if (metric == Metric::Projection) {
        return along >= 0 && along <= f.length_squared;
    }
    return compare_to_threshold(along, {0, -1}, f) > 0 && compare_to_threshold(along, {f.length_squared, 1}, f) < 0;
}

// Whether the point p is closer than d to e under `metric` (any side): the test for a front
// piece that rounds away to a single grid point.
bool point_within(const Point& p, Metric metric, const ReferenceFrame& f) {
    const Vector offset = vector_between(f.start, p);
    const i128 along = dot(offset, f.u);
    const i128 across = cross(offset, f.u);
    const bool in_band =
        compare_to_threshold(across, {0, -1}, f) > 0 && compare_to_threshold(across, {0, 1}, f) < 0;
    if (metric != Metric::Euclidean) {
        return in_band && along_within(along, metric, f);
    }
    if (along >= 0 && along <= f.length_squared) {
        return in_band;
    }
    if (along < 0) {
        return dot(offset, offset) < static_cast<i128>(f.d) * f.d;
    }
    const Vector beyond{offset.x - f.u.x, offset.y - f.u.y};
    return dot(beyond, beyond) < static_cast<i128>(f.d) * f.d;
}

// The parameters of segment g strictly inside the disk of radius d around `center`, as an
// open interval clipped to [0, 1]; false when there are none. Solves |g(s) - center|^2 <
// d^2, i.e. A s^2 + 2 B s + C < 0; its roots are exact fractions when the discriminant
// B^2 - A C is a perfect square.
bool inside_disk(const Segment& g, const Point& center, i64 d, Interval& out, bool carrier_only = true) {
    const Vector dir = direction_of(g);
    const Vector offset = vector_between(center, g.start);
    const i128 a = dot(dir, dir);
    const i128 b = dot(dir, offset);
    const i128 c = dot(offset, offset) - static_cast<i128>(d) * d;
    if (a == 0) {
        return false;
    }
    Parameter low, high;
    if (fits_62_bits(a) && fits_62_bits(b) && fits_62_bits(c)) {
        const i128 discriminant = b * b - a * c;
        if (discriminant < 0 || (carrier_only && discriminant == 0)) {
            return false;  // the line misses the open disk or only touches its rim
        }
        const u128 root = integer_sqrt(static_cast<u128>(discriminant));
        if (root * root == static_cast<u128>(discriminant)) {
            low = exact_parameter(-b - static_cast<i128>(root), a);
            high = exact_parameter(-b + static_cast<i128>(root), a);
        } else {
            const real r = std::sqrt(static_cast<real>(discriminant));
            low = approximate_parameter((-static_cast<real>(b) - r) / static_cast<real>(a));
            high = approximate_parameter((-static_cast<real>(b) + r) / static_cast<real>(a));
        }
    } else {
        const real ra = static_cast<real>(a), rb = static_cast<real>(b), rc = static_cast<real>(c);
        const real discriminant = rb * rb - ra * rc;
        if (discriminant < 0 || (carrier_only && discriminant == 0)) {
            return false;
        }
        const real r = std::sqrt(discriminant);
        low = approximate_parameter((-rb - r) / ra);
        high = approximate_parameter((-rb + r) / ra);
    }
    if (!carrier_only) {
        out = whole_segment();
        out.low = low; out.high = high;
        out.low_closed = out.high_closed = false;
        return true;
    }
    out = whole_segment();
    if (compare_parameters(low, out.low) > 0) {
        out.low = low;
        out.low_closed = false;
    }
    if (compare_parameters(high, out.high) < 0) {
        out.high = high;
        out.high_closed = false;
    }
    return has_length(out);
}

// The parameters of segment g closer than d to the reference edge under `metric`. g is the
// front piece the caller kept, its cut end a GRID point that may lie a fraction of a dbu
// behind e's line, so the side matters here too (MEASURED on KLayout 0.30.9; the square
// box's front side is pinned by test_pair_rules_klayout.py's random seed 13 scene 18 and
// test_cpproute_distance's sep-square):
// the square box and the projection slab are taken on the FRONT side only (closed at e's
// line) -- the part then starts where g itself crosses the line, measured from that grid
// point; the euclidean region is the slab (on the front side only when e faces its empty
// side) plus the two WHOLE end disks, which reach behind the line (a grid point inside a
// disk is kept). One interval: every region is convex. False when it has no length.
bool within_distance(const ReferenceFrame& f, const Segment& g, Metric metric, const Segment& e, FacingSide e_faces,
                     Interval& out) {
    const LinearCoordinates c = coordinates_in(f, g);
    if (metric == Metric::Square) {
        out = whole_segment();
        return clip_to_extended_extent(out, c, f) && clip_to_band(out, c, f) && clip_to_front(out, c, f) &&
               has_length(out);
    }
    // the projection metric's region: alongside the edge, in front and closer than d to its
    // line. The euclidean slab is taken on the front side only when e faces its empty side
    // (test_cpproute_distance's separation and separation-keyword need the re-clip; its
    // enclosing, enclosed and enclosed-transparent need the grid point kept)
    const bool front_only = metric == Metric::Projection || e_faces == FacingSide::Empty;
    Interval alongside = whole_segment();
    const bool has_alongside = clip_to_extent(alongside, c, f) && clip_to_band(alongside, c, f) &&
                               (!front_only || clip_to_front(alongside, c, f)) && has_length(alongside);
    if (metric == Metric::Projection) {
        out = alongside;
        return has_alongside;
    }
    // Euclidean: the stadium is the alongside slab plus the two end disks; their union is
    // convex, so the answer is the hull of the pieces that are not empty
    bool found = has_alongside;
    out = alongside;
    for (const Point& end : {e.start, e.end}) {
        Interval disk;
        if (!inside_disk(g, end, f.d, disk)) {
            continue;
        }
        if (!found) {
            out = disk;
            found = true;
            continue;
        }
        if (compare_parameters(disk.low, out.low) < 0) {
            out.low = disk.low;
            out.low_closed = disk.low_closed;
        }
        if (compare_parameters(disk.high, out.high) > 0) {
            out.high = disk.high;
            out.high_closed = disk.high_closed;
        }
    }
    if (found) {
        // The endpoint composition takes the minimum/maximum over the full
        // end-disk line roots, then clips once to the carrier. A disk beyond
        // the carrier can still decide a rounded endpoint of the alongside
        // interval after the initial crossing was rounded to the grid.
        for (const Point& end : {e.start, e.end}) {
            Interval disk;
            if (!inside_disk(g, end, f.d, disk, false)) continue;
            if (compare_parameters(disk.low, out.low) < 0) out.low = disk.low;
            if (compare_parameters(disk.high, out.high) > 0) out.high = disk.high;
        }
        const auto whole = whole_segment();
        if (compare_parameters(out.low, whole.low) < 0) out.low = whole.low;
        if (compare_parameters(out.high, whole.high) > 0) out.high = whole.high;
    }
    return found;
}

// ------------------------------------------------------------------ the near part

// Whether the zero-distance mode lets points of g lying ON e's line count as facing e
// (spec s.3.3), for the ordered pair (e, g) in facing orientation. `start_across` and
// `end_across` are the across coordinates of g's endpoints.
bool line_points_count(ZeroDistance mode, const Segment& e, const Segment& g, const ReferenceFrame& f,
                       i128 start_across, i128 end_across) {
    if (mode == ZeroDistance::Always) {
        return true;
    }
    if (mode == ZeroDistance::Never) {
        return false;
    }
    const i128 along_start = dot(vector_between(f.start, g.start), f.u);
    const i128 along_end = dot(vector_between(f.start, g.end), f.u);
    if (start_across == 0 && end_across == 0) {
        // collinear: how much of g's extent along the line lies over e's
        const i128 lo = along_start < along_end ? along_start : along_end;
        const i128 hi = along_start < along_end ? along_end : along_start;
        const i128 overlap_lo = lo > 0 ? lo : 0;
        const i128 overlap_hi = hi < f.length_squared ? hi : f.length_squared;
        if (mode == ZeroDistance::Overlapping) {
            return overlap_lo < overlap_hi;
        }
        return overlap_lo <= overlap_hi;  // Collinear and Touching: a shared point suffices
    }
    if (mode != ZeroDistance::Touching || (start_across != 0 && end_across != 0)) {
        return false;
    }
    // exactly one endpoint on the line: it must lie on e, and the two must not be
    // consecutive edges of one contour meeting at that point
    const i128 along_on_line = start_across == 0 ? along_start : along_end;
    if (along_on_line < 0 || along_on_line > f.length_squared) {
        return false;
    }
    return !same_point(e.start, g.end) && !same_point(e.end, g.start);
}

// The part of g that lies ON e's line and within d of e, when the zero-distance mode lets
// such points count: an interval along the line for collinear g, the one on-line endpoint
// otherwise. False when there is none.
bool zero_distance_part(const ReferenceFrame& f, const Segment& g, Metric metric, i128 start_across,
                        i128 end_across, Interval& out) {
    out = whole_segment();
    const LinearCoordinates c = coordinates_in(f, g);
    if (start_across != 0 || end_across != 0) {
        const bool at_start = start_across == 0;
        out.low = at_start ? exact_parameter(0, 1) : exact_parameter(1, 1);
        out.high = out.low;
        return along_within(at_start ? c.along_start : c.along_start + c.along_slope, metric, f);
    }
    if (metric == Metric::Projection) {
        // collinear under the projection metric: the common piece, of positive length only
        return clip_to_extent(out, c, f) && has_length(out);
    }
    return clip_to_extended_extent(out, c, f) && holds_a_point(out);
}

// A near part: the (possibly cut) facing-oriented segment it lies on, and its interval.
struct NearPart {
    Segment carrier;
    Interval span;
};

// The projection metric's near part of a g exactly perpendicular to e: g's whole extent
// projects onto one point of e, and only the point where g meets e's line counts -- when
// g reaches the line and that point lies within e's closed extent; in every zero-distance
// mode (MEASURED on KLayout 0.30.9: a box's corners at angle 91, a perpendicular edge
// standing on e or crossing it; one that stops short gives nothing. Pinned by
// test_pair_rules_klayout.py's random seed 11 scene 106, seed 13 scenes 51 / 59 / 109 and
// seed 14 scene 51).
// The meeting point is g's endpoint on the line, or the crossing rounded as in near_part.
bool perpendicular_projection_part(const Segment& e, const Segment& g, const ReferenceFrame& f, i128 start_across,
                                   i128 end_across, NearPart& out) {
    if (start_across > 0 && end_across > 0) {
        return false;  // stops short of the line (a g touching it only from behind is a zero-distance case)
    }
    const i128 along = dot(vector_between(f.start, g.start), f.u);  // the same for every point of g
    if (along < 0 || along > f.length_squared) {
        return false;
    }
    Point on_line = g.start;
    if (end_across == 0) {
        on_line = g.end;
    } else if (start_across != 0) {
        const Vector dg = direction_of(g);
        on_line = point_at(e, exact_parameter(cross(vector_between(e.start, g.start), dg), cross(f.u, dg)));
    }
    out.carrier = Segment{on_line, on_line};
    out.span = whole_segment();
    out.span.high = out.span.low;
    return true;
}

// N(g|e): the part of g in front of e and closer than d (spec s.4), for e and g in facing
// orientation, e not a point. Steps: which side g's endpoints lie on; if g crosses e's line
// it is cut at the crossing ROUNDED to the grid (spec s.5.3: the rest is measured from that
// grid point); the metric's interval on what remains must have positive length. A g with
// no point strictly in front has only the on-line points the zero-distance mode admits.
// (The projection metric's exactly perpendicular g is a case of its own.) False when there
// is no part. O(1).
bool near_part(const Segment& e, FacingSide e_faces, const Segment& g, const PairQuery& q, NearPart& out) {
    const Vector u = direction_of(e);
    const i128 start_across = cross(vector_between(e.start, g.start), u);
    const i128 end_across = cross(vector_between(e.start, g.end), u);
    if (start_across < 0 && end_across < 0) {
        return false;  // wholly behind e: the common case, decided before any square root
    }
    const ReferenceFrame f = frame_of(e, q.distance);
    if (q.metric == Metric::Projection && dot(direction_of(g), u) == 0 && (start_across > 0 || end_across > 0)) {
        return perpendicular_projection_part(e, g, f, start_across, end_across, out);
    }
    if (start_across > 0 || end_across > 0) {
        Segment carrier = g;
        if (start_across < 0 || end_across < 0) {
            // g crosses e's line: keep the front piece, starting or ending at the crossing.
            // The crossing is a point of e's LINE, placed from e's start (facing
            // orientation): X = e.start + t u, t = (g.start - e.start) x dg / (u x dg). An
            // exact half therefore goes away from e's start, whichever way g runs and
            // whether X lies on e or beyond it (MEASURED on KLayout 0.30.9 over both facing
            // sides and every direction of g; pinned by test_pair_rules_klayout.py's
            // tri_vertex_into_edge scenes, all five zero-distance modes at angles 90 and
            // 180, and its random seed 11 scenes 9 / 128, seed 12 scenes 13 / 148 and seed
            // 13 scenes 59 / 134)
            const Vector dg = direction_of(g);
            const Point crossing =
                point_at(e, exact_parameter(cross(vector_between(e.start, g.start), dg), cross(u, dg)));
            if (start_across < 0) {
                carrier.start = crossing;
            } else {
                carrier.end = crossing;
            }
        }
        out.carrier = carrier;
        if (same_point(carrier.start, carrier.end)) {
            // the front piece rounds away to one grid point: that point, when it is near
            out.span = whole_segment();
            out.span.high = out.span.low;
            return point_within(carrier.start, q.metric, f);
        }
        // a g with a point strictly in front has only its generic part: the on-line points
        // below are considered only for a g that has none (MEASURED on KLayout 0.30.9 edge
        // pairs: under the projection metric a g leaving e's extent from a shared vertex
        // gives nothing; no stored answer pins this yet)
        return within_distance(f, carrier, q.metric, e, e_faces, out.span);
    }
    if ((start_across != 0 && end_across != 0) || !line_points_count(q.zero_distance, e, g, f, start_across,
                                                                     end_across)) {
        return false;
    }
    out.carrier = g;
    return zero_distance_part(f, g, q.metric, start_across, end_across, out.span);
}

// Point edges keep the same facing, metric and grid-rounding predicates as
// the preserved edge receiver. They skip only the angle test. A projection
// onto a point reports the partner's perpendicular foot; the square metric
// extends that interval by d along the partner, and Euclidean uses a disk.
bool rounded_at_least(i128 covered, i128 length_squared, i64 limit);
bool near_part_beside_point(const Segment& g, const Segment& e, const PairQuery& q, NearPart& out) {
    const bool e_point = same_point(e.start, e.end);
    const bool g_point = same_point(g.start, g.end);
    out.carrier = g;
    out.span = whole_segment();
    if (e_point && g_point) {
        out.span.high = out.span.low;
        const Vector v = vector_between(e.start, g.start);
        const i128 k = 2 * static_cast<i128>(q.distance) - 1;
        return q.distance > 0 && compare_products(dot(v, v), 4, k, k) < 0;
    }
    if (!e_point) {
        const auto f = frame_of(e, q.distance);
        const Vector v = vector_between(e.start, g.start);
        const i128 across = cross(v, f.u), along = dot(v, f.u);
        if (across < 0 || (across == 0 &&
                !line_points_count(q.zero_distance, e, g, f, 0, 0))) return false;
        out.span.high = out.span.low;
        if (q.metric == Metric::Euclidean) {
            const i128 dd = static_cast<i128>(q.distance) * q.distance;
            if (along <= 0) return dot(v, v) <= dd;
            const Vector beyond = vector_between(e.end, g.start);
            if (along >= f.length_squared) return dot(beyond, beyond) <= dd;
            return compare_products(across, across, dd, f.length_squared) <= 0;
        }
        const int extension = q.metric == Metric::Square ? 1 : 0;
        return compare_to_threshold(along, {0, -extension}, f) >= 0 &&
            compare_to_threshold(along, {f.length_squared, extension}, f) <= 0 &&
            (across == 0 || !rounded_at_least(across, f.length_squared, q.distance));
    }
    const auto gf = frame_of(g, q.metric == Metric::Square ? q.distance : 0);
    const Vector v = vector_between(g.start, e.start);
    const i128 along = dot(v, gf.u);
    const bool on = cross(v, gf.u) == 0 && along >= 0 && along <= gf.length_squared;
    if (on && q.zero_distance != ZeroDistance::Always && q.zero_distance != ZeroDistance::Touching &&
            q.zero_distance != ZeroDistance::Collinear) return false;
    if (q.metric == Metric::Euclidean) return inside_disk(g, e.start, q.distance, out.span);
    return clip_by_threshold(out.span, 0, gf.length_squared, {along, -1}, false, true, gf) &&
        clip_by_threshold(out.span, 0, gf.length_squared, {along, 1}, true, true, gf) &&
        holds_a_point(out.span);
}

// A near part as the grid edge it is reported as, in its source edge's direction.
Edge reported_part(const NearPart& part, FacingSide faces) {
    const Segment rounded{point_at(part.carrier, part.span.low), point_at(part.carrier, part.span.high)};
    return in_source_direction(rounded, faces);
}

// ------------------------------------------------------------------ admission

// How an angle limit is tested: exactly where an integer pair can sit on the limit, by
// cosine elsewhere.
enum class AngleTest : std::uint8_t { NeverAdmitted, Below45, Below90, Below135, Below180, ByCosine };

// Whether the pair's angle -- between a and the reverse of b, both in facing orientation --
// lies strictly below the limit (spec s.3.1). Neither edge is a point.
bool angle_admits(AngleTest test, real cosine_limit, const Vector& a, const Vector& b) {
    const i128 ab = dot(a, b);  // the pair's cosine is -ab / (|a| |b|)
    switch (test) {
    case AngleTest::NeverAdmitted:
        return false;
    case AngleTest::Below90:
        return ab < 0;
    case AngleTest::Below180:
        return !(cross(a, b) == 0 && ab > 0);
    case AngleTest::Below45:
        // cos > 1/sqrt(2): -ab > 0 and 2 ab^2 > |a|^2 |b|^2
        return ab < 0 && compare_products(2 * ab, ab, dot(a, a), dot(b, b)) > 0;
    case AngleTest::Below135:
        // cos > -1/sqrt(2): ab <= 0, or 2 ab^2 < |a|^2 |b|^2
        return ab <= 0 || compare_products(2 * ab, ab, dot(a, a), dot(b, b)) < 0;
    case AngleTest::ByCosine:
        break;
    }
    const real norms = std::sqrt(static_cast<real>(dot(a, a))) * std::sqrt(static_cast<real>(dot(b, b)));
    return -static_cast<real>(ab) / norms > cosine_limit;
}

// Whether both ends of g lie strictly behind the edge starting at `e_start` with direction
// `u` (facing orientation: in front is to the right). O(1), two cross products.
bool wholly_behind(const Segment& g, const Vector& u, const Point& e_start) {
    return cross(vector_between(e_start, g.start), u) < 0 && cross(vector_between(e_start, g.end), u) < 0;
}

// Whether an exactly parallel pair passes the ROUNDED gap test (spec s.4.3): the distance
// between the two lines, rounded half up, is below d. With X = (b.start - a.start) x a:
// round(|X| / |a|) < d  <=>  2 |X| < (2d - 1) |a|  <=>  4 X^2 < (2d - 1)^2 |a|^2.
bool parallel_gap_admits(const Segment& a, const Segment& b, i64 d) {
    if (d <= 0) {
        return false;
    }
    const Vector u = direction_of(a);
    const i128 x = cross(vector_between(a.start, b.start), u);
    const i128 rule = 2 * static_cast<i128>(d) - 1;
    return compare_products(2 * x, 2 * x, rule * rule, dot(u, u)) < 0;
}

// Whether round(covered / |x|) >= limit, where `covered` is a length scaled by |x| and
// |x|^2 = `length_squared` > 0. Exact: covered / |x| >= limit - 1/2.
bool rounded_at_least(i128 covered, i128 length_squared, i64 limit) {
    if (limit <= 0) {
        return true;
    }
    if (covered <= 0) {
        return false;
    }
    const i128 rule = 2 * static_cast<i128>(limit) - 1;
    return compare_products(2 * covered, 2 * covered, rule * rule, length_squared) >= 0;
}

// The projection of y on x, scaled by |x| (spec s.3.2): the length of x covered by the
// orthogonal projection of the whole of y. 0 when either is a point or they do not overlap.
i128 covered_projection(const Segment& x, const Segment& y, i128& length_squared) {
    const Vector u = direction_of(x);
    length_squared = dot(u, u);
    if (length_squared == 0) {
        return 0;
    }
    const i128 t1 = dot(vector_between(x.start, y.start), u);
    const i128 t2 = dot(vector_between(x.start, y.end), u);
    const i128 lo = (t1 < t2 ? t1 : t2) > 0 ? (t1 < t2 ? t1 : t2) : 0;
    const i128 hi = (t1 < t2 ? t2 : t1) < length_squared ? (t1 < t2 ? t2 : t1) : length_squared;
    return hi > lo ? hi - lo : 0;
}

// Whether the rounded projection of y on x lies in [low, high) (high < 0: no upper bound).
bool projection_in_window(const Segment& x, const Segment& y, i64 low, i64 high) {
    i128 length_squared = 0;
    const i128 covered = covered_projection(x, y, length_squared);
    if (length_squared == 0) {
        return low <= 0 && (high < 0 || high > 0);  // a point projects to 0
    }
    const bool above_low = rounded_at_least(covered, length_squared, low);
    const bool below_high = high < 0 || !rounded_at_least(covered, length_squared, high);
    return above_low && below_high;
}

// Whether the pair passes the projection window in either direction (spec s.3.2).
bool window_admits(const Edge& a, const Edge& b, i64 low, i64 high) {
    const Segment x{{a.x1, a.y1}, {a.x2, a.y2}};
    const Segment y{{b.x1, b.y1}, {b.x2, b.y2}};
    return projection_in_window(x, y, low, high) || projection_in_window(y, x, low, high);
}

// ------------------------------------------------------------------ shielding

// The orientation of r relative to the directed line p -> q: 1 left, -1 right, 0 on it.
int orientation(const Point& p, const Point& q, const Point& r) {
    return sign_of(cross(vector_between(p, q), vector_between(p, r)));
}

// Whether r lies inside the bounding box of p and q (used for collinear points only).
bool within_box(const Point& p, const Point& q, const Point& r) {
    return (p.x < q.x ? p.x : q.x) <= r.x && r.x <= (p.x < q.x ? q.x : p.x) && (p.y < q.y ? p.y : q.y) <= r.y &&
           r.y <= (p.y < q.y ? q.y : p.y);
}

// Twice the signed area of the loop p, q, r, s (shoelace, exact; y up: positive when the
// loop runs counter-clockwise, 0 for a flat loop or one whose two lobes cancel).
i128 twice_signed_area(const Point& p, const Point& q, const Point& r, const Point& s) {
    const Point corners[4] = {p, q, r, s};
    i128 sum = 0;
    for (int i = 0; i < 4; ++i) {
        const Point& a = corners[i];
        const Point& b = corners[(i + 1) % 4];
        sum += static_cast<i128>(a.x) * b.y - static_cast<i128>(b.x) * a.y;
    }
    return sum;
}

// The segment run the other way.
Segment reversed(const Segment& c) {
    return {c.end, c.start};
}

// The two connectors of a marker's quadrilateral (spec s.6.2 and its amendment A1): C1 from
// F's end to S's start, C2 from S's end to F's start, on the loop F, C1, S, C2 chosen and
// directed as follows (each step MEASURED on KLayout 0.30.9; step 2 is pinned by
// test_pair_rules_klayout.py's "A1" scene and its
// test_a_shield_starting_on_a_connector_keeps_the_marker, step 3 by no stored answer yet):
//   1. the way round that encloses the larger area -- S reversed when F, S-reversed bounds
//      more than F, S as given (a twisted loop's two lobes cancel);
//   2. then clockwise (y up): a counter-clockwise loop has both F and S reversed, which
//      swaps which connector is C1 and which is C2 -- the corner rule of shields_marker
//      depends on that naming;
//   3. a loop of zero area has no turning sense: F is turned against S when the two run the
//      same way, and then both are reversed when S's start lies left of F or F's start lies
//      left of S.
// f is the marker's first part, s its second (the order of the pair matters). O(1), exact.
void marker_connectors(Segment f, Segment s, Segment& c1, Segment& c2) {
    const i128 as_given = twice_signed_area(f.start, f.end, s.start, s.end);
    const i128 s_turned = twice_signed_area(f.start, f.end, s.end, s.start);
    i128 loop_area = as_given;
    if ((s_turned < 0 ? -s_turned : s_turned) > (as_given < 0 ? -as_given : as_given)) {
        s = reversed(s);
        loop_area = s_turned;
    }
    if (loop_area > 0) {
        f = reversed(f);
        s = reversed(s);
    } else if (loop_area == 0) {
        const bool both_have_length = !same_point(f.start, f.end) && !same_point(s.start, s.end);
        if (both_have_length && dot(direction_of(f), direction_of(s)) > 0) {
            f = reversed(f);
        }
        if (orientation(f.start, f.end, s.start) > 0 || orientation(s.start, s.end, f.start) > 0) {
            f = reversed(f);
            s = reversed(s);
        }
    }
    c1 = {f.end, s.start};
    c2 = {s.end, f.start};
}

// An endpoint projects onto the connector and lies strictly under half a dbu from its line.
bool connector_contains(const Segment& c, const Point& p) {
    const Vector dir = direction_of(c);
    const Vector offset = vector_between(c.start, p);
    const i128 along = dot(offset, dir);
    const i128 length2 = dot(dir, dir);
    const i128 twice_across = 2 * cross(offset, dir);
    return along >= 0 && along <= length2 &&
           compare_products(twice_across, twice_across, 1, length2) < 0;
}

// A shield crossing rounds a half-dbu tie to the lower coordinate. Measure
// from the larger end so a half always rounds away from that end.
i64 meeting_coord(i64 start, i64 end, const Parameter& t) {
    const i64 hi = std::max(start, end);
    const i64 span = hi - std::min(start, end);
    const i128 n = start == hi ? t.numerator : t.denominator - t.numerator;
    if (fits_62_bits(n)) {
        return hi - static_cast<i64>((n * span + t.denominator / 2) / t.denominator);
    }
    // For wide coordinates n * span can exceed 128 bits. Find the largest
    // grid offset whose half-step threshold the exact crossing reaches.
    i64 lo = 0, limit = span;
    while (lo < limit) {
        const i64 mid = lo + (limit - lo + 1) / 2;
        if (compare_products(2 * n, span, 2 * static_cast<i128>(mid) - 1, t.denominator) >= 0)
            lo = mid;
        else
            limit = mid - 1;
    }
    return hi - lo;
}

// Where the shield q meets the closed connector c on the grid. For a proper
// crossing, resolve ties down. Endpoint and collinear meetings are handled below.
bool meeting_point(const Segment& q, const Segment& c, Point& at) {
    const int o1 = orientation(q.start, q.end, c.start);
    const int o2 = orientation(q.start, q.end, c.end);
    const int o3 = orientation(c.start, c.end, q.start);
    const int o4 = orientation(c.start, c.end, q.end);
    if (o1 * o2 > 0 || o3 * o4 > 0) {
        return false;
    }
    const Vector qd = direction_of(q);
    const Vector cd = direction_of(c);
    const i128 denominator = cross(qd, cd);
    if (denominator != 0) {
        // When a connector endpoint lies on the shield line, the reference takes
        // the first shield endpoint contained by the connector (dbEdge.h,
        // intersect_point). A one-dbu shield can supply two different meetings.
        if (o1 == 0 || o2 == 0) {
            if (connector_contains(c, q.start)) {
                at = q.start;
                return true;
            }
            if (connector_contains(c, q.end)) {
                at = q.end;
                return true;
            }
        }
        const Parameter t = exact_parameter(cross(vector_between(q.start, c.start), cd), denominator);
        at = {meeting_coord(q.start.x, q.end.x, t), meeting_coord(q.start.y, q.end.y, t)};
        return true;
    }
    // parallel: they meet only when collinear (or one of them is a point lying on the other)
    if (o1 != 0 || o2 != 0 || o3 != 0 || o4 != 0) {
        return false;
    }
    const bool q_point = same_point(q.start, q.end);
    const bool c_point = same_point(c.start, c.end);
    if (c_point) {
        if (!within_box(q.start, q.end, c.start)) {
            return false;
        }
        at = c.start;
        return true;
    }
    if (q_point) {
        if (!within_box(c.start, c.end, q.start)) {
            return false;
        }
        at = q.start;
        return true;
    }
    // Axis-parallel intersections use the lower-left point of their
    // common bounding box, including a collinear common segment. This
    // choice matters when a whole-edge marker has collinear connectors.
    if ((qd.x == 0 || qd.y == 0) && (cd.x == 0 || cd.y == 0)) {
        at = {std::max(std::min(q.start.x, q.end.x), std::min(c.start.x, c.end.x)),
              std::max(std::min(q.start.y, q.end.y), std::min(c.start.y, c.end.y))};
        return at.x <= std::min(std::max(q.start.x, q.end.x), std::max(c.start.x, c.end.x)) &&
               at.y <= std::min(std::max(q.start.y, q.end.y), std::max(c.start.y, c.end.y));
    }
    // collinear segments: the common piece, measured along q from its start
    const i128 length_squared = dot(qd, qd);
    const i128 t_start = dot(vector_between(q.start, c.start), qd);
    const i128 t_end = dot(vector_between(q.start, c.end), qd);
    const i128 c_lo = t_start < t_end ? t_start : t_end;
    const i128 c_hi = t_start < t_end ? t_end : t_start;
    const i128 lo = c_lo > 0 ? c_lo : 0;
    const i128 hi = c_hi < length_squared ? c_hi : length_squared;
    if (lo > hi) {
        return false;
    }
    // the end of the common piece nearest q's start (KLayout twin: test_cpproute_distance's
    // enclosed-ring, where a shield runs along a marker part of zero-length partner)
    if (lo == 0) {
        at = q.start;
    } else {
        at = lo == t_start ? c.start : c.end;
    }
    return true;
}

// Whether q is collinear with the part c, shares a piece of positive length with it, and
// reaches beyond it (an end of q lies outside c's extent).
bool extends_along(const Segment& q, const Segment& c) {
    if (same_point(q.start, q.end) || same_point(c.start, c.end) || orientation(q.start, q.end, c.start) != 0 ||
        orientation(q.start, q.end, c.end) != 0) {
        return false;
    }
    // positions along q: q runs over [0, |q|^2], c over [lo, hi]
    const Vector qd = direction_of(q);
    const i128 length_squared = dot(qd, qd);
    const i128 t_start = dot(vector_between(q.start, c.start), qd);
    const i128 t_end = dot(vector_between(q.start, c.end), qd);
    const i128 lo = t_start < t_end ? t_start : t_end;
    const i128 hi = t_start < t_end ? t_end : t_start;
    const bool shares_length = (hi < length_squared ? hi : length_squared) > (lo > 0 ? lo : 0);
    return shares_length && (lo > 0 || hi < length_squared);
}

// Whether p lies on the line of segment c (on c itself when c is a point).
bool on_line_of(const Point& p, const Segment& c) {
    if (same_point(c.start, c.end)) {
        return same_point(p, c.start);
    }
    return orientation(c.start, c.end, p) == 0;
}

// Whether the shield q runs along the marker part `part` in the part's own direction --
// collinear with it, sharing a piece of positive length, pointing the same way -- while the
// marker's `other` part lies on `part`'s EMPTY side (left of it; no end strictly on the
// material side, at least one strictly on the empty side). Such a q bounds material on the
// part's own material side, behind the part and not between the two parts: it hides nothing
// (spec s.6.2, amendment A2; the contract in pair_rules.hpp). A q or part of zero length,
// or a pair that measures across material (`other` on the material side) or touches along
// the line: false, and the connector rule decides as before. O(1), exact.
bool runs_behind(const Segment& q, const Segment& part, const Segment& other) {
    if (same_point(q.start, q.end) || same_point(part.start, part.end) ||
        orientation(part.start, part.end, q.start) != 0 || orientation(part.start, part.end, q.end) != 0) {
        return false;
    }
    const Vector pd = direction_of(part);
    if (dot(direction_of(q), pd) <= 0) {
        return false;
    }
    // positions along part: part runs over [0, |part|^2], q over [lo, hi]; they must share length
    const i128 length_squared = dot(pd, pd);
    const i128 t_start = dot(vector_between(part.start, q.start), pd);
    const i128 t_end = dot(vector_between(part.start, q.end), pd);
    const i128 lo = t_start < t_end ? t_start : t_end;
    const i128 hi = t_start < t_end ? t_end : t_start;
    if ((hi < length_squared ? hi : length_squared) <= (lo > 0 ? lo : 0)) {
        return false;
    }
    const int o_start = orientation(part.start, part.end, other.start);
    const int o_end = orientation(part.start, part.end, other.end);
    return o_start >= 0 && o_end >= 0 && (o_start > 0 || o_end > 0);
}

// Defined after PairRules::find_marker, its only caller (below).
bool measure_pair(const PairQuery& q, const Edge& first, const Edge& second, const Segment& a, const Segment& b,
                  Marker& marker);

}  // namespace

// ------------------------------------------------------------------ the seam

// What PairRules prepares once: how the angle limit is tested, and its cosine.
struct PairRules::Prepared {
    AngleTest angle_test = AngleTest::Below90;
    real cosine_limit = 0;
};

// Validates the query (std::invalid_argument outside the documented ranges) and prepares
// the angle test. O(1).
PairRules::PairRules(const PairQuery& query) : query_(query) {
    if (query.distance < 0) {
        throw std::invalid_argument("pair rules: the distance must be at least 0");
    }
    if (!(query.angle_limit_deg >= 0.0 && query.angle_limit_deg <= 180.0)) {
        throw std::invalid_argument("pair rules: the angle limit must lie in [0, 180] degrees");
    }
    if (query.min_projection < 0 || query.max_projection < -1) {
        throw std::invalid_argument("pair rules: the projection window must be [min >= 0, max >= -1)");
    }
    if (static_cast<int>(query.first_faces) > 1 || static_cast<int>(query.second_faces) > 1 ||
        static_cast<int>(query.metric) > 2 || static_cast<int>(query.zero_distance) > 4) {
        throw std::invalid_argument("pair rules: unknown facing side, metric or zero-distance mode");
    }
    auto prepared = std::make_unique<Prepared>();
    const double a = query.angle_limit_deg;
    if (a == 0.0) {
        prepared->angle_test = AngleTest::NeverAdmitted;
    } else if (a == 45.0) {
        prepared->angle_test = AngleTest::Below45;
    } else if (a == 90.0) {
        prepared->angle_test = AngleTest::Below90;
    } else if (a == 135.0) {
        prepared->angle_test = AngleTest::Below135;
    } else if (a == 180.0) {
        prepared->angle_test = AngleTest::Below180;
    } else {
        prepared->angle_test = AngleTest::ByCosine;
        prepared->cosine_limit = std::cos(static_cast<real>(a) * 3.14159265358979323846264338327950288L / 180);
    }
    prepared_ = std::move(prepared);
}

PairRules::~PairRules() = default;
PairRules::PairRules(PairRules&&) noexcept = default;
PairRules& PairRules::operator=(PairRules&&) noexcept = default;

// Decides one pair (the contract is in pair_rules.hpp): points first (spec s.4.4), then the
// angle (s.3.1) and the rounded parallel gap (s.4.3), then the two near parts (s.3.3, s.4),
// then the projection window (s.3.2) on what will be reported. O(1).
bool PairRules::find_marker(const Edge& first, const Edge& second, Marker& marker) const {
    const PairQuery& q = query_;
    const Segment a = in_facing_orientation(first, q.first_faces);
    const Segment b = in_facing_orientation(second, q.second_faces);
    if (!same_point(a.start, a.end) && !same_point(b.start, b.end)) {
        // the cheap rejections, on int64 directions only -- most candidate pairs end here
        const Vector da = direction_of(a);
        const Vector db = direction_of(b);
        if (!angle_admits(prepared_->angle_test, prepared_->cosine_limit, da, db)) {
            return false;
        }
        // either edge wholly behind the other has no near part (near_part says so too), e.g.
        // the two sides of one wire under a space check
        if (wholly_behind(a, db, b.start) || wholly_behind(b, da, a.start)) {
            return false;
        }
        if (cross(da, db) == 0 && !parallel_gap_admits(a, b, q.distance)) {
            return false;
        }
    }
    return measure_pair(q, first, second, a, b, marker);
}

namespace {

// The near parts, the projection window and the marker of a pair that passed the cheap
// rejections of PairRules::find_marker (a and b in facing orientation). Kept out of line so
// that the rejected pairs never pay for constructing its parameters (long double and int128
// fields). O(1).
[[gnu::noinline]] bool measure_pair(const PairQuery& q, const Edge& first, const Edge& second, const Segment& a,
                                    const Segment& b, Marker& marker) {
    const bool a_is_point = same_point(a.start, a.end);
    const bool b_is_point = same_point(b.start, b.end);
    NearPart part_of_a, part_of_b;
    if (a_is_point || b_is_point) {
        if (a_is_point && b_is_point && same_point(a.start, b.start) &&
            q.zero_distance != ZeroDistance::Touching && q.zero_distance != ZeroDistance::Always) {
            return false;  // a point against itself needs a zero-distance mode that admits it
        }
        if (!near_part_beside_point(a, b, q, part_of_a) ||
            !near_part_beside_point(b, a, q, part_of_b)) {
            return false;
        }
    } else if (!near_part(b, q.second_faces, a, q, part_of_a) || !near_part(a, q.first_faces, b, q, part_of_b)) {
        return false;
    }
    const Edge reported_a = reported_part(part_of_a, q.first_faces);
    const Edge reported_b = reported_part(part_of_b, q.second_faces);
    if (q.min_projection > 0 || q.max_projection >= 0) {
        // measured between the two WHOLE edges for every facing combination (spec s.3.2;
        // the seam header names the stored answers that pin it)
        if (!window_admits(first, second, q.min_projection, q.max_projection)) {
            return false;
        }
    }
    if (q.whole_edges) {
        marker = {first, second};
    } else {
        marker = {reported_a, reported_b};
    }
    return true;
}

}  // namespace

// Whether `shield` hides `marker` (spec s.6.2; contract in pair_rules.hpp). O(1).
bool shields_marker(const Marker& marker, const Edge& shield) {
    const Segment f{{marker.first.x1, marker.first.y1}, {marker.first.x2, marker.first.y2}};
    const Segment s{{marker.second.x1, marker.second.y1}, {marker.second.x2, marker.second.y2}};
    Segment c1, c2;
    marker_connectors(f, s, c1, c2);
    const Segment q{{shield.x1, shield.y1}, {shield.x2, shield.y2}};
    Point meets_c1{}, meets_c2{};
    if (!meeting_point(q, c1, meets_c1) || !meeting_point(q, c2, meets_c2)) {
        return false;
    }
    // A shield running along a part in the part's own direction, the other part on the
    // part's empty side, bounds material BEHIND the part: it hides nothing (amendment A2;
    // the twin edge of a layer derived from the first -- metal1 against its own wide parts
    // -- which KLayout 0.30.14 lets hide the pair flat, and deep wherever the hierarchy
    // leaves that edge whole: test_separation_twin_edge).
    if (runs_behind(q, f, s) || runs_behind(q, s, f)) {
        return false;
    }
    // a shield lying along one of the marker's parts over a positive length and reaching
    // beyond it hides the marker (test_cpproute_distance's enclosed point pair, and its
    // coincident boxes before amendment A2); one that only covers the part does not (its
    // enclosed-ring, where the two layers share the ring's edges exactly)
    if (!same_point(meets_c1, meets_c2) || extends_along(q, f) || extends_along(q, s)) {
        return true;
    }
    // one grid point on both connectors: q hides the marker unless it starts on C2's line or
    // ends on C1's line (spec s.6.2) -- an edge that only touches the corner does not
    return !on_line_of(q.start, c2) && !on_line_of(q.end, c1);
}

// Both orders' verdicts (contract in pair_rules.hpp). The given order is decided first; only
// a shield meeting both connectors at one grid point -- the one place the order can matter --
// is decided again with the parts swapped, by the same rule. O(1).
Shielding shielding_of(const Marker& marker, const Edge& shield) {
    const Segment f{{marker.first.x1, marker.first.y1}, {marker.first.x2, marker.first.y2}};
    const Segment s{{marker.second.x1, marker.second.y1}, {marker.second.x2, marker.second.y2}};
    Segment c1, c2;
    marker_connectors(f, s, c1, c2);
    const Segment q{{shield.x1, shield.y1}, {shield.x2, shield.y2}};
    Point meets_c1{}, meets_c2{};
    if (!meeting_point(q, c1, meets_c1) || !meeting_point(q, c2, meets_c2)) {
        return Shielding::None;
    }
    if (runs_behind(q, f, s) || runs_behind(q, s, f)) {
        return Shielding::None;  // amendment A2, as in shields_marker: in either order
    }
    if (!same_point(meets_c1, meets_c2) || extends_along(q, f) || extends_along(q, s)) {
        return Shielding::Always;
    }
    const bool hides_as_given = shields_marker(marker, shield);
    const bool hides_swapped = shields_marker(Marker{marker.second, marker.first}, shield);
    if (hides_as_given == hides_swapped) {
        return hides_as_given ? Shielding::Always : Shielding::None;
    }
    return hides_as_given ? Shielding::AsGiven : Shielding::Swapped;
}

}  // namespace davinci::checks
