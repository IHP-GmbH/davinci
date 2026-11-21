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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "common/types.hpp"
#include "geometry/types.hpp"

// PATH -> polygon conversion, with no polygon-offsetting library involved.
//
// ONE RING PER PATH, WHATEVER ITS END STYLE
//
// Every path becomes ONE offset ring: the centreline shifted to each side by
// its segment's side offset, the two sides joined at every interior vertex,
// and closed at the two ends -- straight across for the square styles, by a
// half polygonal circle for a round one. Round paths were a union of pieces
// (a rectangle per segment, a disc per vertex) until 2026-10-20, which
// rounded every BEND of a round path; only its two ENDS are round.
//
// The steps, in the order stroke_path runs them:
//
//   1. simplify_centre_line -- drop vertices that sit within half a dbu of
//      the chord past them; the grid put them there, they are not bends.
//   2. make_frame, per segment -- direction, side offset, reach, length.
//   3. append_join, per interior vertex and side -- where the two sides of
//      the bend meet, or how they are cut or looped when they do not meet
//      usefully.
//   4. the two ends -- square corners, or append_round_end.
//
// Every caller still feeds the rings into the per-cell merge.
//
// Axis-aligned segments come out with NO rounding at all: their offsets are
// whole dbu, and a meeting point between two of them is an exact integer.
//
// ARITHMETIC (the contract stated at the top of src/core/common/types.hpp)
//
//   R1/R4  every emitted coordinate is an integer, rounded to nearest exactly
//          once, straight from an integer anchor plus one offset vector.
//   R5     directions and offsets are doubles; they never feed a predicate.
//   R7     the predicates -- turn side, heading, straightness -- are exact
//          integer tests on coordinate differences (product_difference_sign).
//
// The stored answers this construction reproduces point for point are in
// testing/unit/data/round_paths/; test_layout_round_paths.py reads them.

namespace davinci::geometry {

// A real-valued 2-vector, used ONLY for directions and offsets. Under R5 a
// direction may be floating point. Nothing here is a coordinate.
struct PointR {
    double x = 0.0;
    double y = 0.0;
};

namespace detail {

// Exact integer: an edge is sloped when neither component of its direction is
// zero. No tolerance, no float.
[[nodiscard]] inline bool edge_is_sloped(const common::Point& a,
                                         const common::Point& b) noexcept {
    return (a.x != b.x) && (a.y != b.y);
}

// Round one real offset applied to an integer anchor. This is the ONLY place a
// coordinate is produced from a direction, and it rounds exactly once (R4):
// each component to nearest, halves away from zero.
[[nodiscard]] inline common::Point offset_point(const common::Point& anchor,
                                                double dx,
                                                double dy) noexcept {
    return {anchor.x + static_cast<int64_t>(std::llround(dx)),
            anchor.y + static_cast<int64_t>(std::llround(dy))};
}

// Sign of a*b - c*d, exact. Two int64 products are compared directly when
// neither overflows -- which is always the case for coordinate differences
// under 2^31 -- and in long double only beyond that, where a wrong sign would
// need two products equal to within one part in 2^64. No 128-bit integer (R2).
[[nodiscard]] inline int product_difference_sign(int64_t a, int64_t b,
                                                 int64_t c, int64_t d) noexcept {
    int64_t ab = 0;
    int64_t cd = 0;
    if (!__builtin_mul_overflow(a, b, &ab) &&
        !__builtin_mul_overflow(c, d, &cd)) {
        return (ab > cd) - (ab < cd);
    }
    const long double lab = static_cast<long double>(a) * b;
    const long double lcd = static_cast<long double>(c) * d;
    return (lab > lcd) - (lab < lcd);
}

// Which side the centreline turns to at b, going a -> b -> c: > 0 left,
// < 0 right, 0 straight on or straight back. Exact.
[[nodiscard]] inline int turn_sign(const common::Point& a,
                                   const common::Point& b,
                                   const common::Point& c) noexcept {
    return product_difference_sign(b.x - a.x, c.y - b.y, b.y - a.y, c.x - b.x);
}

// Whether the centreline keeps going forward at b (> 0), turns exactly square
// (0), or heads back (< 0): the sign of the dot product of the two segments.
// Exact.
[[nodiscard]] inline int heading_sign(const common::Point& a,
                                      const common::Point& b,
                                      const common::Point& c) noexcept {
    return product_difference_sign(b.x - a.x, c.x - b.x, -(b.y - a.y), c.y - b.y);
}

// Euclidean length of an integer difference, in double. Computed as the
// square root of the double sum of squares -- not std::hypot -- because the
// rounding of a tie in the last bit then lands where the stored KLayout 0.30.9
// answers (testing/unit/data/round_paths/) put it (a 3e8 dbu segment with an
// odd width is the case that shows it).
[[nodiscard]] inline double length_of(int64_t dx, int64_t dy) noexcept {
    const double fx = static_cast<double>(dx);
    const double fy = static_cast<double>(dy);
    return std::sqrt(fx * fx + fy * fy);
}

// Emit a ring with the outer-contour convention: CLOCKWISE (see
// common::is_clockwise). Repeated points are stripped first; a ring that is
// left with fewer than three points has no area and is dropped.
//
// A ring whose signed area is exactly ZERO -- a path folded over itself by a
// negative extension into two equal lobes of opposite turn, which covers area
// all the same -- is reversed too, as is_clockwise says no; the stored KLayout
// 0.30.9 answers (testing/unit/data/path_extensions/) list such a ring in
// that same order.
inline void emit_ring(common::Rings& out, common::Ring&& ring) {
    common::strip_duplicates(ring, true);
    if (ring.size() < 3u) return;
    if (!common::is_clockwise(ring)) {
        std::reverse(ring.begin(), ring.end());
    }
    out.push_back(std::move(ring));
}

// HOW A ROUND END IS APPROXIMATED. A full circle is 32 points; a round end is
// half of it, 16. The points sit on the CIRCUMSCRIBED circle -- radius over
// cos(pi/32) -- so every edge is tangent to the true circle at its midpoint
// instead of chording it, and the first point is half a step off the axis.
// A circle has no exact polygon, so "correct" here means the same
// approximation as the stored KLayout 0.30.9 answers
// (testing/unit/data/round_paths/), point for point; the OASIS reader's
// CIRCLE record uses the same count (oasis_polygon_processor.cpp).
inline constexpr int kCirclePoints = 32;

// Positions are compared with this slack, in dbu. A meeting point that lies
// exactly at a segment's reach is common on diagonal segments, where both are
// whole multiples of sqrt(2); the slack makes such a tie count as within
// reach instead of leaving it to the last bit of a double. It is far below
// anything that survives rounding to the grid.
inline constexpr double kReachSlack = 1e-6;

// STEP 1: drop the vertices the grid made, keep the ones that bend.
//
// Input: the centreline as read, repeated points included. Output: the
// vertices kept, first and last always among them.
//
// A vertex b is dropped when the centreline goes on forward through it and it
// lies less than HALF A DBU from the chord a -> c, where a is the last vertex
// kept and c the next one read. Such a vertex is what snapping a smooth curve
// or a long straight line to the integer grid leaves behind; joining at it
// would only add rounding. Measuring from the last vertex KEPT (not the last
// one read) is what stops a long run of small drops from bending the line
// away by more than half a dbu in total.
//
// A kept vertex can still end up exactly in line with its kept neighbours
// once the vertices between them are gone; it is removed as the next one is
// kept, so the result never runs straight through a vertex.
//
// Repeated points are skipped as the input is read; it is not copied.
// O(n) time, one output vector of at most n points.
[[nodiscard]] inline common::Ring simplify_centre_line(const common::Ring& line) {
    const size_t n = line.size();
    common::Ring kept;
    if (n == 0u) return kept;
    kept.reserve(n);

    // The index of the first point after j that differs from line[j].
    auto next_distinct = [&line, n](size_t j) {
        size_t k = j + 1u;
        while (k < n && line[k] == line[j]) ++k;
        return k;
    };
    // Append p, first removing any kept vertex it makes straight-through.
    auto keep = [&kept](const common::Point& p) {
        while (kept.size() >= 2u &&
               turn_sign(kept[kept.size() - 2u], kept.back(), p) == 0 &&
               heading_sign(kept[kept.size() - 2u], kept.back(), p) > 0) {
            kept.pop_back();
        }
        kept.push_back(p);
    };

    kept.push_back(line.front());
    size_t at = next_distinct(0u);
    while (at < n) {
        const size_t after = next_distinct(at);
        if (after == n) break;                 // `at` is the last point
        const common::Point& a = kept.back();
        const common::Point& b = line[at];
        const common::Point& c = line[after];
        at = after;
        if (heading_sign(a, b, c) > 0) {
            // Twice the triangle's area over the chord is b's distance from
            // it; compared without a division.
            const double area2 =
                static_cast<double>(b.x - a.x) * static_cast<double>(c.y - b.y) -
                static_cast<double>(b.y - a.y) * static_cast<double>(c.x - b.x);
            if (std::fabs(area2) < 0.5 * length_of(c.x - a.x, c.y - a.y)) {
                continue;
            }
        }
        keep(b);
    }
    if (at < n) keep(line[at]);
    return kept;
}

// What a segment contributes to both sides of the ring.
//
//   along   unit direction, from the segment's start to its end.
//   side    the offset from the centreline to its LEFT side; the right side
//           is -side.
//   reach   |side|: how far the side runs past either end of the segment
//           before it is cut, and how far a bend's meeting point may lie
//           beyond the segment before the sides are said not to meet.
//   length  the segment's length.
//
// The side offset is a whole number of dbu per component wherever that is
// possible: an axis-aligned segment is offset by the half width rounded to
// nearest, a diagonal one (|dx| == |dy|) by half width / sqrt(2) rounded per
// component, so its sides stay on the grid and lines meet at grid-friendly
// points. Any other slope is offset by exactly half the width -- and so is
// a zero-length segment: a path collapsed to one point has no sides to keep
// on the grid, only its ends, and a round end there spans exactly the width
// (an odd width's cap rounded across from the whole reach came out a dbu
// wide at the points nearest the side).
struct SegmentFrame {
    PointR along;
    PointR side;
    double reach = 0.0;
    double length = 0.0;
};

// STEP 2: the frame of segment a -> b for a path of half width `half`.
// A zero-length segment (a path collapsed to one point) is taken to run
// along +x, so its two ends still close around the point.
[[nodiscard]] inline SegmentFrame make_frame(const common::Point& a,
                                             const common::Point& b,
                                             double half) noexcept {
    const int64_t dx = b.x - a.x;
    const int64_t dy = b.y - a.y;
    SegmentFrame f;
    f.length = length_of(dx, dy);
    if (dy == 0) {
        f.along = {dx < 0 ? -1.0 : 1.0, 0.0};
    } else if (dx == 0) {
        f.along = {0.0, dy > 0 ? 1.0 : -1.0};
    } else {
        f.along = {static_cast<double>(dx) / f.length,
                   static_cast<double>(dy) / f.length};
    }
    const PointR normal{-f.along.y, f.along.x};
    if (dx == 0 && dy == 0) {
        f.side = {normal.x * half, normal.y * half};
    } else if (dx == 0 || dy == 0) {
        const double whole = static_cast<double>(std::llround(half));
        f.side = {normal.x * whole, normal.y * whole};
    } else if (dx == dy || dx == -dy) {
        const double whole =
            static_cast<double>(std::llround(half / std::sqrt(2.0)));
        f.side = {std::copysign(whole, normal.x), std::copysign(whole, normal.y)};
    } else {
        f.side = {normal.x * half, normal.y * half};
    }
    f.reach = std::sqrt(f.side.x * f.side.x + f.side.y * f.side.y);
    return f;
}

// STEP 3: the points one side of the ring takes at interior vertex `v`.
//
// Inputs: the incoming and outgoing segments' frames; `side_sign` +1 for the
// left side, -1 for the right; `turn` and `heading` from turn_sign and
// heading_sign at v. Output: one to three points appended to `out`, in path
// order.
//
// Each side of a segment is a line: v + side + t * along. The incoming and
// outgoing lines meet at one point; t_in is where along the incoming line
// (positive = past v), t_out where along the outgoing one (positive = past v).
//
//   * The sides do not meet usefully when the meeting point lies further back
//     than the incoming segment's start, or further on than the outgoing
//     segment's end, by more than a reach. That is the inner side of a sharp
//     turn on short segments: the side then runs to v's offset on the
//     incoming line, through v itself, and out from v's offset on the
//     outgoing line.
//   * Otherwise the side runs along the incoming line to the meeting point
//     and leaves along the outgoing one -- the mitre -- except that it may
//     not run more than a reach PAST v on the incoming line, nor start more
//     than a reach BEFORE v on the outgoing one. Where it would, the
//     incoming line stops a reach past v and/or the outgoing one starts a
//     reach before v; when both apply the meeting point is not used at all.
//     That is the outer side of any turn sharper than a right angle (the
//     mitre would run to infinity at a hairpin), and on the inner side the
//     same stops keep a near-straight bend between a grid-snapped offset and
//     an exact one from running away.
//   * Segments that are exactly parallel have no meeting point: going on
//     forward cannot happen (simplify_centre_line removed that vertex), so
//     the side just passes v's offset; going straight back cuts both sides
//     a reach past v.
//
// O(1); the only division is by the sine of the turn, which is nonzero there.
inline void append_join(common::Ring& out,
                        const common::Point& v,
                        const SegmentFrame& in,
                        const SegmentFrame& next,
                        double side_sign,
                        int turn,
                        int heading) {
    const PointR side_in{side_sign * in.side.x, side_sign * in.side.y};
    const PointR side_out{side_sign * next.side.x, side_sign * next.side.y};
    const common::Point stop_in = offset_point(
        v, side_in.x + in.along.x * in.reach, side_in.y + in.along.y * in.reach);
    const common::Point start_out = offset_point(
        v, side_out.x - next.along.x * next.reach,
        side_out.y - next.along.y * next.reach);

    // A turn too small for a double to see (two directions equal to the last
    // bit) is treated as the parallel case it is numerically.
    const double sine = in.along.x * next.along.y - in.along.y * next.along.x;
    if (turn == 0 || sine == 0.0) {
        if (heading < 0) {
            out.push_back(stop_in);
            out.push_back(start_out);
        } else {
            out.push_back(offset_point(v, side_in.x, side_in.y));
        }
        return;
    }

    // Solve side_in + t_in * in.along == side_out + t_out * next.along.
    const double gap_x = side_out.x - side_in.x;
    const double gap_y = side_out.y - side_in.y;
    const double t_in = (gap_x * next.along.y - gap_y * next.along.x) / sine;
    const double t_out = (gap_x * in.along.y - gap_y * in.along.x) / sine;

    if (-t_in > in.length + in.reach + kReachSlack ||
        t_out > next.length + next.reach + kReachSlack) {
        out.push_back(offset_point(v, side_in.x, side_in.y));
        out.push_back(v);
        out.push_back(offset_point(v, side_out.x, side_out.y));
        return;
    }

    const bool runs_past = t_in > in.reach;
    const bool starts_before = t_out < -next.reach;
    if (runs_past) out.push_back(stop_in);
    if (!(runs_past && starts_before)) {
        out.push_back(offset_point(v, side_in.x + in.along.x * t_in,
                                   side_in.y + in.along.y * t_in));
    }
    if (starts_before) out.push_back(start_out);
}

// STEP 4 (round style): the 16 points of a round end at `v`.
//
// `facing` is the unit direction the end faces (out of the path), `side` the
// offset of the side the end starts from -- it finishes at -side -- and
// `extension` how far the end reaches past v along `facing`. The points are
// half of a 32-gon on the circumscribed curve (kCirclePoints): the across
// semi-axis is |side| and the along one `extension`, so a path whose width
// is odd gets an end that is half a dbu longer across than along, exactly as
// its sides are half a dbu further out than half the width.
//
// HOW THE POINTS ARE COMPUTED, and why in this order. The full 32-gon has its
// corners at odd multiples of half a step from the facing direction, counted
// once round the circle (0 to 2 pi); the end takes the 16 from just below +90
// degrees down through 0 to just above -90, i.e. corners 7, 6, ..., 0, 31,
// ..., 24. Both semi-axes are first stretched to the circumscribed radius
// (divided by the cosine of half a step) and then scaled by the sine and
// cosine of the corner's angle. Mathematically the order is irrelevant; it
// matters only where a coordinate lands exactly on .5 dbu, which happens for
// a path collapsed to one point with an ODD width (its across semi-axis is
// then exactly half the width, see SegmentFrame). That is the order whose
// last-bit rounding reproduces every stored KLayout 0.30.9 answer -- the
// one-point caps of testing/unit/test_layout_path_extensions.py among them
// -- where the angle written as 90 degrees minus an offset put two corners
// of such a cap a dbu inside.
//
// O(16); 16 points appended to `out`, from the `side` end to the -side end.
inline void append_round_end(common::Ring& out,
                             const common::Point& v,
                             const PointR& facing,
                             const PointR& side,
                             double extension) {
    const double half_step = M_PI / static_cast<double>(kCirclePoints);
    const double corner_step = 2.0 * half_step;
    const double tangent_cosine = std::cos(half_step);
    const PointR across_radius{side.x / tangent_cosine, side.y / tangent_cosine};
    const double ahead_radius = extension / tangent_cosine;
    for (int k = 0; k < kCirclePoints / 2; ++k) {
        // Corner kCirclePoints/4 - 1 sits just below +90 degrees, at `side`;
        // the count runs down and wraps past 0 to the -side end.
        const int corner =
            (kCirclePoints / 4 - 1 - k + kCirclePoints) % kCirclePoints;
        const double angle = half_step + static_cast<double>(corner) * corner_step;
        const double across = std::sin(angle);
        const double ahead = ahead_radius * std::cos(angle);
        out.push_back(offset_point(v, across_radius.x * across + facing.x * ahead,
                                   across_radius.y * across + facing.y * ahead));
    }
}

} // namespace detail

// Exact integer test: does this ring have any non-axis-aligned edge? Callers
// use it to prefer the precise union for sloped geometry.
[[nodiscard]] inline bool path_has_sloped_edges(const common::Ring& ring) {
    const size_t count = ring.size();
    if (count < 2u) return false;
    for (size_t i = 0; i + 1 < count; ++i) {
        if (detail::edge_is_sloped(ring[i], ring[i + 1])) return true;
    }
    // closing edge
    return count > 2u && detail::edge_is_sloped(ring[count - 1], ring[0]);
}

// Convert one PATH into its ring.
//
// `centerline` is the open polyline in integer dbu. `width`, `bg_ext` and
// `end_ext` are integer dbu as they appear in the file. Returns ONE clockwise
// ring (none for a non-positive width, or when the path has no area).
//
// End extensions: Flush adds nothing; HalfWidth and Round reach width/2
// (rounded down) past each end point; Extended takes the explicit amounts,
// which may be negative. A centreline that collapses to one point still
// covers its end style around that point.
//
// A NEGATIVE extension moves that end's two corners back along its end
// segment by the amount, and nothing else changes: the bends are built as
// for any path. Measured against KLayout 0.30.9 (2,400 probe paths, every
// case also in test_layout_path_extensions.py), that plain construction IS
// the answer in every case:
//   * shorter than the end segment -- the path is simply shorter;
//   * exactly the end segment -- the end lands on the next vertex;
//   * longer than the end segment -- the end runs on backwards past the
//     vertex along the SAME line (not along the next segment), so the ring
//     folds over the bend and overlaps itself; the ring is kept as it is;
//   * both ends together longer than a straight path -- the two ends pass
//     each other and the ring is the span between them, traversed the other
//     way round; emit_ring turns it clockwise like any other, so the path
//     covers that span (it does NOT vanish).
// No case is dropped or clamped: a ring with area is emitted.
//
// Memory: the simplified centreline (n points) and the right side
// (about n points) besides the returned ring; the frames are two at a time.
[[nodiscard]] inline common::Rings stroke_path(const common::Ring& centerline,
                                               PathType path_type,
                                               int64_t width,
                                               int64_t bg_ext,
                                               int64_t end_ext) {
    common::Rings out;
    if (centerline.empty() || width <= 0) return out;

    common::Ring line = detail::simplify_centre_line(centerline);
    if (line.size() < 2u) line.push_back(line.front());

    const double half = static_cast<double>(width) * 0.5;
    int64_t begin_reach = 0;
    int64_t finish_reach = 0;
    if (path_type == PathType::HalfWidth || path_type == PathType::Round) {
        begin_reach = finish_reach = width / 2;
    } else if (path_type == PathType::Extended) {
        begin_reach = bg_ext;
        finish_reach = end_ext;
    }
    const bool round_ends = path_type == PathType::Round;

    const size_t n = line.size();
    common::Ring ring;
    common::Ring right;
    ring.reserve(2u * n + (round_ends ? static_cast<size_t>(detail::kCirclePoints) : 4u));
    right.reserve(n);

    // The start: from the right side round (or straight across) to the left.
    detail::SegmentFrame frame = detail::make_frame(line[0], line[1], half);
    const auto start_ext = static_cast<double>(begin_reach);
    if (round_ends) {
        detail::append_round_end(ring, line[0],
                                 {-frame.along.x, -frame.along.y},
                                 {-frame.side.x, -frame.side.y}, start_ext);
    } else {
        ring.push_back(detail::offset_point(
            line[0], -frame.side.x - frame.along.x * start_ext,
            -frame.side.y - frame.along.y * start_ext));
        ring.push_back(detail::offset_point(
            line[0], frame.side.x - frame.along.x * start_ext,
            frame.side.y - frame.along.y * start_ext));
    }

    // The bends: the left side goes straight into the ring, the right side
    // is collected and appended backwards after the far end.
    for (size_t i = 1; i + 1 < n; ++i) {
        const detail::SegmentFrame next =
            detail::make_frame(line[i], line[i + 1u], half);
        const int turn = detail::turn_sign(line[i - 1u], line[i], line[i + 1u]);
        const int heading = detail::heading_sign(line[i - 1u], line[i], line[i + 1u]);
        detail::append_join(ring, line[i], frame, next, 1.0, turn, heading);
        detail::append_join(right, line[i], frame, next, -1.0, turn, heading);
        frame = next;
    }

    // The far end: from the left side round (or straight across) to the right.
    const auto end_ext_d = static_cast<double>(finish_reach);
    if (round_ends) {
        detail::append_round_end(ring, line[n - 1u], frame.along, frame.side,
                                 end_ext_d);
    } else {
        ring.push_back(detail::offset_point(
            line[n - 1u], frame.side.x + frame.along.x * end_ext_d,
            frame.side.y + frame.along.y * end_ext_d));
        ring.push_back(detail::offset_point(
            line[n - 1u], -frame.side.x + frame.along.x * end_ext_d,
            -frame.side.y + frame.along.y * end_ext_d));
    }
    ring.insert(ring.end(), right.rbegin(), right.rend());

    detail::emit_ring(out, std::move(ring));
    return out;
}

} // namespace davinci::geometry
