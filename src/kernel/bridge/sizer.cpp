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

#include "bridge/sizer.hpp"

#include "bridge/box_grid.hpp"
#include "bridge/exact.hpp"

#include "api/polygon_set.hpp"
#include "geometry/topology.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

// Exact products of two coordinate differences. A difference of two int32
// coordinates needs 33 bits, a product 66, a sum of two 67: past int64.
using Wide = __int128;

constexpr double kSqrt2 = 1.41421356237309504880;

// THE STRAIGHT BAND: a turn whose sine is below this is read as no turn at
// all (or, past 90 degrees, as a full reversal). Measured on KLayout 0.30.9
// twins (twin_band*.py): a spike whose edges' sine is 0.0099998 gets no
// run-on and one at 0.0101 does, at every offset and edge length tried; a
// roof of the same sines is one shifted vertex on one side of the line and
// a miter on the other.
constexpr double kStraightSine = 0.01;

// What every ring of one sizing shares: the offsets as positive amounts
// (a shrink is built on the reversed contours), and the corner rule.
struct SweepRules {
    double dx;            // how far a vertical edge moves
    double dy;            // how far a horizontal edge moves
    double diagonal;      // per-axis step of a 45-degree edge: round(d / sqrt 2)
    double reach;         // the mode's k: how far a cut corner runs on
    bool isotropic;       // dx == dy
    bool keep_incoming;   // in the straight band keep the moved end of the edge
                          // entering the vertex on this walk (else the leaving one's)
    bool shortcuts;       // whether a concave joint may take its crossing shortcut;
                          // a growth keeps every loop and nodes its rings instead
                          // (node_on_pixels)
    CornerMode mode;
};

// One edge of a contour with its offset: where it goes and how far.
struct MovedEdge {
    int64_t ex, ey;   // the integer edge vector, start to end
    double length;    // |e|
    double ux, uy;    // e / |e|
    double vx, vy;    // the offset vector, to the right of the edge
    double h;         // the offset distance along the right normal (v . n)
    double tau;       // the offset's component along the edge (v . u); 0 unless anisotropic
    double run_on;    // how far a cut corner continues this edge: k |v|
    double stretch;   // how much the straight band narrows for this edge: 1, or
                      // dx dy / h for an anisotropic offset with both axes moving
};

// The miter reach k of a mode: the miter of a convex turn theta is kept
// while tan(theta / 2) <= k. Values from the specification's mode table.
double reach_of(CornerMode mode) {
    switch (mode) {
        case CornerMode::Diamond: return 0.0;
        case CornerMode::Octagon: return kSqrt2 - 1.0;
        case CornerMode::Square: return 1.0;
        case CornerMode::Acute: return kSqrt2 + 1.0;
        case CornerMode::NoLimit: return 10.0;
    }
    throw std::invalid_argument("sized: unknown corner mode");
}

// Whether a convex turn (cross > 0) keeps its miter under `mode`, decided
// EXACTLY on the integer edge vectors: tan(theta/2) <= k rewritten as a
// comparison of cross and dot, so a turn exactly at the limit (a 135-degree
// tip under acute_limit) is never decided by a rounding. For no_limit,
// tan(theta/2) <= 10 is cos(theta) >= -99/101; with dot < 0 that squares to
// 400 dot^2 <= 9801 cross^2, and both sides are non-negative, so their roots
// compare: 20 |dot| <= 99 |cross|.
bool keeps_miter(CornerMode mode, Wide cross, Wide dot) {
    const Wide abs_cross = cross < 0 ? -cross : cross;
    switch (mode) {
        case CornerMode::Diamond: return false;
        case CornerMode::Octagon: return dot > 0 && dot >= abs_cross;
        case CornerMode::Square: return dot >= 0;
        case CornerMode::Acute: return dot >= -abs_cross;
        case CornerMode::NoLimit: return dot >= 0 || Wide(20) * -dot <= Wide(99) * abs_cross;
    }
    return false;
}

// The edge from `a` to `b` with its offset to the RIGHT (the side away from
// the material for the geometry core's orientation).
//   isotropic: an axis edge moves by the exact integer d; a 45-degree edge
//     by the rounded diagonal step on both axes, so the moved edge stays on
//     the 45-degree grid; any other edge by d along its exact unit normal.
//   anisotropic: the edge's line moves to the support line of the ellipse
//     with half-axes dx, dy in the direction of its normal n, and its ends
//     move to the ellipse's touching point (dx^2 n_x, dy^2 n_y) / h, h =
//     sqrt(dx^2 n_x^2 + dy^2 n_y^2) -- an axis edge by exactly dx or dy.
//     Read from KLayout 0.30.9 twins (SIZING_SPEC Z2: the moved hypotenuse
//     and both cut points of the 45-degree triangle sized (100, 40)).
// A cut corner continues the moved edge by k |d| (isotropic, the exact |d|
// even where the 45-degree step was rounded) or k |v| (anisotropic) -- and
// not at all when one axis is zero: the sizing is then the sum with a
// segment, whose corners are straight joins (twins: the triangle sized
// (100, 0) has its tip joined (-100,1000)-(100,1000), and (100, 1) runs on).
// Precondition: a != b.
MovedEdge move_edge(const Point64& a, const Point64& b, const SweepRules& rules) {
    MovedEdge m;
    m.ex = b.x - a.x;
    m.ey = b.y - a.y;
    m.length = std::hypot(static_cast<double>(m.ex), static_cast<double>(m.ey));
    m.ux = static_cast<double>(m.ex) / m.length;
    m.uy = static_cast<double>(m.ey) / m.length;
    const double nx = m.uy;
    const double ny = -m.ux;
    if (m.ey == 0) {
        m.vx = 0.0;
        m.vy = m.ex > 0 ? -rules.dy : rules.dy;
        m.h = rules.dy;
    } else if (m.ex == 0) {
        m.vx = m.ey > 0 ? rules.dx : -rules.dx;
        m.vy = 0.0;
        m.h = rules.dx;
    } else if (!rules.isotropic) {
        m.h = std::hypot(rules.dx * nx, rules.dy * ny);
        m.vx = m.h > 0.0 ? rules.dx * rules.dx * nx / m.h : 0.0;
        m.vy = m.h > 0.0 ? rules.dy * rules.dy * ny / m.h : 0.0;
    } else if (std::llabs(m.ex) == std::llabs(m.ey)) {
        m.vx = m.ey > 0 ? rules.diagonal : -rules.diagonal;
        m.vy = m.ex > 0 ? -rules.diagonal : rules.diagonal;
        m.h = rules.diagonal * kSqrt2;
    } else {
        m.vx = rules.dx * nx;
        m.vy = rules.dx * ny;
        m.h = rules.dx;
    }
    m.tau = m.vx * m.ux + m.vy * m.uy;
    m.stretch = 1.0;
    if (rules.isotropic) {
        m.tau = 0.0;  // exactly normal; the 45-degree step is too, up to the last bit
        m.run_on = rules.reach * rules.dx;
    } else if (rules.dx == 0.0 || rules.dy == 0.0) {
        m.run_on = 0.0;
    } else {
        m.run_on = rules.reach * std::hypot(m.vx, m.vy);
        m.stretch = m.h > 0.0 ? rules.dx * rules.dy / m.h : 1.0;
    }
    return m;
}

// A constructed point rounded once, half away from zero.
Point64 rounded(double x, double y) {
    return Point64(static_cast<int64_t>(std::llround(x)), static_cast<int64_t>(std::llround(y)));
}

// Appends a point unless it repeats the ring's last point.
void push(const Point64& p, Path64& ring) {
    if (ring.empty() || ring.back() != p) ring.push_back(p);
}

// num / den rounded to the nearest integer, an exact half DOWN (toward
// minus infinity): KLayout's rounding of a crossing it computes (twin_tie.py:
// a house shrunk so its roof edges cross at y = 7021.5 answers 7021, the
// same house mirrored answers -7022 for -7021.5). Precondition: den > 0.
int64_t round_half_down(Wide num, Wide den) {
    // ceil(num/den - 1/2) = -floor((den - 2 num) / (2 den)).
    const Wide top = den - 2 * num;
    const Wide bottom = 2 * den;
    Wide q = top / bottom;
    if ((top % bottom != 0) && (top < 0)) --q;  // floor for a negative numerator
    return static_cast<int64_t>(-q);
}

// Where the segments p0-p1 and q0-q1 (integer points) cross, if they do:
// the crossing rounded exactly (round_half_down), or false when they are
// parallel or miss. The coordinates are within int32, so every product
// below fits 128 bits.
bool segments_cross(const Point64& p0, const Point64& p1, const Point64& q0, const Point64& q1,
                    Point64& at) {
    const Wide px = p1.x - p0.x, py = p1.y - p0.y;
    const Wide qx = q1.x - q0.x, qy = q1.y - q0.y;
    const Wide det = px * qy - py * qx;
    if (det == 0) return false;
    const Wide wx = q0.x - p0.x, wy = q0.y - p0.y;
    const Wide along_p = wx * qy - wy * qx;  // t * det
    const Wide along_q = wx * py - wy * px;  // u * det
    const bool positive = det > 0;
    if (positive ? (along_p < 0 || along_p > det || along_q < 0 || along_q > det)
                 : (along_p > 0 || along_p < det || along_q > 0 || along_q < det)) {
        return false;
    }
    // The crossing p0 + (along_p / det) P, as exact fractions over |det|.
    const Wide sign = positive ? 1 : -1;
    const Wide den = det * sign;
    at = Point64(round_half_down((Wide(p0.x) * det + along_p * px) * sign, den),
                 round_half_down((Wide(p0.y) * det + along_p * py) * sign, den));
    return true;
}

// THE JOINT AT ONE VERTEX: the part of the swept ring from the moved end A
// of the incoming edge to the moved start B of the outgoing one.
//   in the straight band: one point, a moved end of one of the two edges --
//     which one is `rules.keep_incoming` (set in size_merged_layer from the
//     stored answers);
//   convex (left turn): the mode's corner -- the miter M where the moved
//     lines meet, or A, A', B', B cut at the mode's run-on;
//   concave (right turn): the crossing X of the moved edges where removing
//     the loop it closes provably changes nothing, else back through V.
// The strips and corner pieces of the specification are what this chains;
// see the design document for why the ring's winding is the answer.
// Returns whether the concave shortcut was taken (never when
// `allow_shortcut` is false), its crossing X then in `*shortcut_point`.
bool emit_joint(const Point64& v, const MovedEdge& in, const MovedEdge& out,
                const SweepRules& rules, bool allow_shortcut, Path64& ring,
                Point64* shortcut_point) {
    const Wide cross = Wide(in.ex) * out.ey - Wide(in.ey) * out.ex;
    const Wide dot = Wide(in.ex) * out.ex + Wide(in.ey) * out.ey;
    const double vx = static_cast<double>(v.x);
    const double vy = static_cast<double>(v.y);
    const double ax = vx + in.vx, ay = vy + in.vy;     // A, exact
    const double bx = vx + out.vx, by = vy + out.vy;   // B, exact
    const Point64 a = rounded(ax, ay);
    const Point64 b = rounded(bx, by);
    const double lengths = in.length * out.length;
    const double sin_t = static_cast<double>(cross) / lengths;
    const double cos_t = static_cast<double>(dot) / lengths;
    // An anisotropic offset with both axes moving narrows the band by both
    // edges' stretch (dx dy / h, between the smaller and the larger offset,
    // so the band all but closes for offsets of tens of dbu). KLayout 0.30.9 twins of a
    // crack whose apex turns by sine 0.0075: shrunk by (100, 1) (stretch ~1)
    // the apex is straight; the 179.9-degree apex shrunk by (60, 25) is cut.
    const bool straight_band = std::fabs(sin_t) * in.stretch * out.stretch < kStraightSine;
    if (straight_band && dot > 0) {
        push(rules.keep_incoming ? a : b, ring);
        return false;
    }
    if (cross < 0 && !straight_band) {
        // CONCAVE. The shortcut is taken only when all four corners of the
        // loop X, A, V, B lie in BOTH edges' strips (theta <= 90, each
        // moved start inside the other edge's strip, X on both moved
        // edges): then every point of the loop is covered twice and
        // dropping it cannot uncover anything. X is where the two ROUNDED
        // moved edges cross, which is the vertex the union would make of
        // them (and KLayout's: a hexagon shrunk by 37 is off by a diagonal
        // dbu with the exact crossing); on a box shrink the shortcut leaves
        // the inner box itself. Only for offsets normal to both edges (the
        // strip test assumes it; an anisotropic sloped edge's ends also move
        // along it), and see sweep_contour for the one way loops of
        // different vertices can stack.
        // A turn a hair past 90 degrees still qualifies: its moved starts then
        // lie at most half a dbu outside the other strip (h cos >= -1/2), a
        // sliver below the grid -- and a rotated rectangle's corners, which
        // alternate 89.96 and 90.04 degrees, all take the same shortcut, so
        // each moved edge is drawn between two crossings on both sides (with
        // a detour on one side the next crossing was taken on another line:
        // 108 corners a diagonal dbu off KLayout on rev-size's bench).
        const double abs_sin = -sin_t;
        const bool inside_both = allow_shortcut && in.tau == 0.0 && out.tau == 0.0 &&
                                 out.h * cos_t >= -0.5 && in.h * cos_t >= -0.5 &&
                                 out.h * cos_t <= in.h && in.h * cos_t <= out.h &&
                                 out.h * abs_sin <= in.length && in.h * abs_sin <= out.length;
        if (inside_both) {
            const Point64 in_start = rounded(ax - static_cast<double>(in.ex), ay - static_cast<double>(in.ey));
            const Point64 out_end = rounded(bx + static_cast<double>(out.ex), by + static_cast<double>(out.ey));
            // THE CROSSING, even at a shallow joint whose two rounded ends
            // each sit on the other moved edge. KLayout sometimes answers
            // those ends instead (both where they are pixels apart on long
            // edges, twin_joint.py: 194 of 200), but on a curve's short
            // edges the crossing agrees with it more often: the four ring
            // cuts at six offsets differ in 60 vertices this way, 119 with
            // the ends kept wherever an edge crosses the other end's pixel,
            // 91 with them kept only two or more dbu apart.
            Point64 x;
            if (segments_cross(in_start, a, b, out_end, x)) {
                // X alone. Keeping the moved ends around it (A, X, B), so a
                // neighbour's crossing is taken on the line through those
                // ends as KLayout's is, was tried and measured worse: the
                // folded spikes left slivers (rotated rectangles shrunk by
                // 0.3 um: 14,444 pieces against 14,400; corpus 269 against
                // 292). The residual is the open item "neighbour lines".
                push(x, ring);
                *shortcut_point = x;
                return true;
            }
        }
        push(a, ring);
        push(v, ring);
        push(b, ring);
        return false;
    }
    if (cross < 0) {
        // Concave and nearly a reversal: back through V.
        push(a, ring);
        push(v, ring);
        push(b, ring);
        return false;
    }
    // CONVEX, or nearly / exactly a reversal (cut, and with no run-on: a
    // KLayout twin of a 179.4-degree tip is A joined to B).
    //
    // THE CORNER'S OWN POINTS END THE MOVED EDGES: a kept miter is emitted
    // alone, a cut as its two run-on points alone -- not after A and before
    // B. In exact geometry A lies on the moved line between them either way;
    // rounded, the line a moved edge is drawn on is fixed by its two ends,
    // and a crossing with a far edge moves along a near-parallel pair by
    // several dbu when those ends change. KLayout's crossings are those of
    // the corner-point lines (corpus: hole vertex (-35,-766) of pair_0 grown
    // by 50, against (-37,-766) with A and B kept).
    // Anisotropic too, inside its narrowed band: a crack's 179.6-degree apex
    // shrunk by (100, 1) (stretch ~1) keeps all KLayout keeps, while the
    // 179.9-degree apex of a crack shrunk by (60, 25) (stretch ~25, outside
    // the band) runs on by k |v| as any cut does and ends 60 below the
    // vertex, (940,1085)-(1060,1085).
    if (straight_band) {
        push(a, ring);
        push(b, ring);
        return false;
    }
    // tan(theta/2) without cancellation, from the exact cross and dot.
    const double tan_half =
        dot >= 0 ? static_cast<double>(cross) / (lengths + static_cast<double>(dot))
                 : (lengths - static_cast<double>(dot)) / static_cast<double>(cross);
    // From A along the incoming edge to the miter, and from B back along
    // the outgoing edge to it: (h_out - h_in cos) / sin and its mirror,
    // measured from the feet V + h n, written so a near-straight turn loses
    // nothing (the second terms vanish unless the two offsets differ); then
    // from A and B themselves, which an anisotropic offset also slides
    // along their edges by tau.
    const double to_miter_in = in.h * tan_half + (out.h - in.h) / sin_t - in.tau;
    const double to_miter_out = out.h * tan_half + (in.h - out.h) / sin_t + out.tau;
    double run_in = in.run_on;
    double run_out = out.run_on;
    bool miter = false;
    if (rules.isotropic) {
        // The miter is where the MOVED lines meet, the 45-degree step's
        // rounding included even where that slides it several dbu along a
        // shallow turn: daisy's circles shrunk by 0.2 um alternate 45-degree
        // edges (h = 141 sqrt 2) with others (h = 200), and KLayout grows
        // them back to the moved lines' miter, (1862351,1365678).
        if (keeps_miter(rules.mode, cross, dot)) {
            miter = true;
            run_in = run_out = 0.0;
        }
    } else {
        // ANISOTROPIC, every mode: each moved edge runs on by k |v| (k the
        // mode's reach), but never past the miter -- the two run-ons differ,
        // and the shorter side's cut would otherwise reach beyond the other
        // moved line (a twin's 135-degree corner of the triangle sized
        // (100, 40) keeps its miter on that account; a box's right angle
        // stays square wherever k max(dx, dy) >= min(dx, dy)). Both reaching
        // it is the miter.
        // A REFLECTING CORNER -- the moved lines meet behind A on one edge
        // and ahead of B on the other, which the unequal offsets of a sloped
        // edge beside an axis one can make -- has no corner to keep: A is
        // joined to B.
        if ((to_miter_in < 0.0) != (to_miter_out < 0.0)) {
            push(a, ring);
            push(b, ring);
            return false;
        }
        run_in = std::max(0.0, std::min(in.run_on, to_miter_in));
        run_out = std::max(0.0, std::min(out.run_on, to_miter_out));
        miter = run_in >= to_miter_in && run_out >= to_miter_out;
    }
    if (miter) {
        push(rounded(ax + to_miter_in * in.ux, ay + to_miter_in * in.uy), ring);
    } else {
        push(rounded(ax + run_in * in.ux, ay + run_in * in.uy), ring);
        push(rounded(bx - run_out * out.ux, by - run_out * out.uy), ring);
    }
    return false;
}

// The vertices of a contour without consecutive repeats (a repeated vertex
// is a zero-length edge, which has no direction to offset along).
Path64 distinct_vertices(const Path64& contour) {
    Path64 out;
    out.reserve(contour.size());
    for (const auto& p : contour) {
        if (out.empty() || out.back() != p) out.push_back(p);
    }
    while (out.size() > 1 && out.back() == out.front()) out.pop_back();
    return out;
}

// ---------------------------------------------------------------------------
// THE REFERENCE'S CONTOUR SIZING, PORTED (W328; decision 349: match KLayout
// 0.30.9 exactly). A growth's polygon with a sloped edge is sized as the
// reference sizes it: its contours stored as the reference stores a merged
// polygon (kl_assign: compressed, started at the least point, the hull
// clockwise and the holes counter-clockwise), each contour sized by
// kl_size_points -- the reference's polygon_contour<int>::size (dbPolygon.cc)
// with compute_normals, dpx and the vprod / sprod sign bands, operation for
// operation in double precision (every translation unit builds with
// -ffp-contract=off) -- and the result stored again by kl_assign (no
// re-orientation). Each polygon's raw contours are then merged on their own
// (the reference's SizingPolygonFilter: one SimpleMerge, winding > 0, per
// polygon) and the polygons' answers merged together, which is the
// reference's region answer read under merged semantics. Measured before this
// port (15 Dec 2026, the 36 W328 scenes): the engine's merge of the
// reference's own raw contours is the reference's merge on every hole-free
// polygon, and merging all raw contours in ONE union instead of per polygon
// misses the reference in all 36.
// ---------------------------------------------------------------------------

// The reference's rounding of a double to a coordinate (coord_traits<int>::
// rounded): a half added away from zero, then truncated.
inline int64_t kl_round(double v) { return static_cast<int64_t>(v > 0 ? v + 0.5 : v - 0.5); }

struct KlVec {
    double x = 0.0;
    double y = 0.0;
};
inline KlVec kl_add(const KlVec& a, const KlVec& b) { return {a.x + b.x, a.y + b.y}; }
inline KlVec kl_sub(const KlVec& a, const KlVec& b) { return {a.x - b.x, a.y - b.y}; }
inline KlVec kl_scaled(const KlVec& a, double s) { return {a.x * s, a.y * s}; }
inline double kl_vprod(const KlVec& a, const KlVec& b) { return a.x * b.y - a.y * b.x; }
inline double kl_sprod(const KlVec& a, const KlVec& b) { return a.x * b.x + a.y * b.y; }
inline double kl_length(const KlVec& a) { return std::sqrt(a.x * a.x + a.y * a.y); }
constexpr double kKlEpsilon = 1e-10;                    // db::epsilon
constexpr double kKlSqrt2 = 1.41421356237309504880;     // M_SQRT2
constexpr double kKlSqrt1_2 = 0.70710678118654752440;   // M_SQRT1_2

// dpx<Coord>: the reference's multiplication of a unit normal by the offset,
// keeping an axis or 45-degree edge on the grid.
KlVec kl_dpx(const KlVec& p, double d) {
    if (std::fabs(p.x) < kKlEpsilon || std::fabs(p.y) < kKlEpsilon) {
        return kl_scaled(p, static_cast<double>(kl_round(d)));
    }
    if (std::fabs(std::fabs(p.x) - std::fabs(p.y)) < kKlEpsilon) {
        return kl_scaled(p, kKlSqrt2 * static_cast<double>(kl_round(d * kKlSqrt1_2)));
    }
    return kl_scaled(p, d);
}

// compute_normals: the edge direction ed and the offset nd of an edge vector
// (vx, vy) for the (positive) offsets dx, dy.
void kl_normals(int64_t vx, int64_t vy, int64_t dx, int64_t dy, int nsign, KlVec& ed, KlVec& nd) {
    if (dx == dy) {
        const double f = std::sqrt(static_cast<double>(vx) * static_cast<double>(vx) +
                                   static_cast<double>(vy) * static_cast<double>(vy));
        if (f < 1e-5) {  // coord_traits<double>::prec_distance
            ed = KlVec{};
            nd = KlVec{};
        } else {
            const double inv = 1.0 / f;
            ed = KlVec{static_cast<double>(vx) * inv, static_cast<double>(vy) * inv};
            nd = KlVec{-ed.y, ed.x};
            nd = kl_dpx(nd, std::fabs(static_cast<double>(dx)) * nsign);
        }
    } else {
        const double fdx = static_cast<double>(dx), fdy = static_cast<double>(dy);
        const double fvx = static_cast<double>(vx), fvy = static_cast<double>(vy);
        const double f = std::sqrt(fdx * fdx * fvy * fvy + fdy * fdy * fvx * fvx);
        if (f < 1e-10) {  // coord_traits<double>::prec_area
            if (dx == 0) {
                ed = KlVec{0.0, 1.0};
            } else if (dy == 0) {
                ed = KlVec{1.0, 0.0};
            } else {
                ed = KlVec{};
            }
            nd = KlVec{};
        } else {
            const double s = fdx * fdy / f;
            ed = KlVec{fvx * s, fvy * s};
            nd = KlVec{static_cast<double>(-vy) * fdx * fdx, fvx * fdy * fdy};
            const double t = nsign / f;
            nd = KlVec{nd.x * t, nd.y * t};
        }
    }
}

// vprod_sign_for / sprod_sign_for for integer contours: zero within 1e-2.
int kl_band_sign(double v) {
    if (v <= -1e-2) return -1;
    if (v < 1e-2) return 0;
    return 1;
}

// polygon_contour<int>::size: the raw new points of one contour stored as
// the reference stores it (no repeated point; started at its least point;
// hull clockwise, hole counter-clockwise). Positive offsets grow.
void kl_size_points(const Path64& pts, int64_t dx, int64_t dy, int mode, Path64& out) {
    out.clear();
    const size_t n = pts.size();
    if ((dx == 0 && dy == 0) || n < 2) {
        out = pts;
        return;
    }
    double ext = 100.0;
    if (mode == 0) {
        ext = 0.0;
    } else if (mode == 1) {
        ext = std::sqrt(2.0) - 1.0;
    } else if (mode == 2) {
        ext = 1.0;
    } else if (mode == 3) {
        ext = std::sqrt(2.0) + 1.0;
    } else if (mode == 4) {
        ext = 10.0;
    }
    const bool outside = (dx + dy) > 0;
    const int nsign = outside ? 1 : -1;
    dx *= nsign;
    dy *= nsign;
    out.reserve(2 * n);
    size_t p = 0, pp = 1;
    KlVec ed, nd;
    kl_normals(pts[pp].x - pts[p].x, pts[pp].y - pts[p].y, dx, dy, nsign, ed, nd);
    do {
        size_t ppp = pp + 1;
        if (ppp == n) ppp = 0;
        KlVec eed, nnd;
        kl_normals(pts[ppp].x - pts[pp].x, pts[ppp].y - pts[pp].y, dx, dy, nsign, eed, nnd);
        const int vpsign = kl_band_sign(kl_vprod(eed, ed)) * nsign;
        const Point64 v = pts[pp];
        const auto at = [&v](const KlVec& o) { return Point64(v.x + kl_round(o.x), v.y + kl_round(o.y)); };
        if (vpsign <= 0) {
            if (kl_length(nd) < kKlEpsilon) {
                out.push_back(v);
                out.push_back(at(nnd));
            } else if (kl_length(nnd) < kKlEpsilon) {
                out.push_back(at(nd));
                out.push_back(v);
            } else if (vpsign == 0 && kl_band_sign(kl_sprod(nd, nnd)) > 0) {
                out.push_back(at(nd));
            } else {
                out.push_back(at(nd));
                out.push_back(v);
                out.push_back(at(nnd));
            }
        } else {
            const double l1max = ext * kl_length(nd) / kl_length(ed);
            const double l2max = ext * kl_length(nnd) / kl_length(eed);
            const double dv = kl_vprod(ed, eed);
            const double l1 = kl_vprod(kl_sub(nnd, nd), eed) / dv;
            const double l2 = kl_vprod(kl_sub(nd, nnd), ed) / dv;
            if ((l1 < -kKlEpsilon) != (l2 < -kKlEpsilon)) {
                out.push_back(at(nd));
                out.push_back(at(nnd));
            } else if (l1 < l1max + kKlEpsilon && l2 < l2max + kKlEpsilon) {
                out.push_back(at(kl_add(nd, kl_scaled(ed, l1))));
            } else {
                out.push_back(at(kl_add(nd, kl_scaled(ed, std::min(l1max, l1)))));
                out.push_back(at(kl_sub(nnd, kl_scaled(eed, std::min(l2max, l2)))));
            }
        }
        p = pp;
        pp = ppp;
        ed = eed;
        nd = nnd;
    } while (p != 0);
}

// polygon_contour::is_colinear without remove_reflected: p2 between its
// collinear neighbours p1 and p3.
bool kl_colinear(const Point64& p1, const Point64& p2, const Point64& p3) {
    const Wide v = (Wide(p1.x) - p2.x) * (Wide(p3.y) - p2.y) - (Wide(p1.y) - p2.y) * (Wide(p3.x) - p2.x);
    if (v != 0) return false;
    return (Wide(p1.x) - p2.x) * (Wide(p3.x) - p2.x) + (Wide(p1.y) - p2.y) * (Wide(p3.y) - p2.y) < 0;
}

// point<int>::operator<: y first, then x.
inline bool kl_less(const Point64& a, const Point64& b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

// polygon_contour::assign with compression (remove_reflected false), no
// manhattan packing: repeated points and points between two collinear
// neighbours dropped, the contour started at its least point. With
// `orient`, the orientation normalized (hull clockwise, hole counter-
// clockwise: the points after the first reversed); without, kept. Fewer
// than three points: empty.
void kl_assign(const Path64& in, bool orient, bool hole, Path64& out) {
    out.clear();
    const size_t N = in.size();
    if (N < 3) return;
    // First round: count the kept points and find the least.
    size_t p = 0;
    Point64 plast = in[p++];
    size_t pp = p;
    Point64 pcurr = in[p++];
    if (pcurr == plast) {
        do {
            pp = p;
            pcurr = in[p++];
        } while (pcurr == plast && p != N);
        if (p == N) return;
    }
    if (p == N) p = 0;
    bool min_set = false, one_round = false;
    Point64 pmin;
    size_t min = p, pstop = N, n = 0;
    while (true) {
        const Point64 pnext = in[p];
        if (pcurr == plast || pcurr == pnext || kl_colinear(plast, pcurr, pnext)) {
            // skipped
        } else {
            if (one_round) {
                if (pp == pstop) break;
            } else if (pstop == N) {
                pstop = pp;
            }
            ++n;
            if (!min_set || kl_less(pcurr, pmin)) {
                pmin = pcurr;
                min = pp;
                min_set = true;
            }
            plast = pcurr;
        }
        pcurr = pnext;
        pp = p;
        if (++p == N) p = 0;
        if (pp == 0) {
            if (one_round) return;
            one_round = true;
        }
    }
    if (n < 3) return;
    // Second round: copy from the least point.
    out.reserve(n);
    p = min;
    plast = in[p++];
    if (p == N) p = 0;
    pcurr = in[p++];
    if (p == N) p = 0;
    Wide area = 0;
    out.push_back(plast);
    while (true) {
        const Point64 pnext = in[p];
        if (pcurr == plast || pcurr == pnext || kl_colinear(plast, pcurr, pnext)) {
            // skipped
        } else if (out.size() == n) {
            area += Wide(plast.x) * pcurr.y - Wide(plast.y) * pcurr.x;
            break;
        } else {
            out.push_back(pcurr);
            area += Wide(plast.x) * pcurr.y - Wide(plast.y) * pcurr.x;
            plast = pcurr;
        }
        pcurr = pnext;
        if (++p == N) p = 0;
    }
    if (orient) {
        const bool clockwise = area < 0;
        if ((!clockwise) != hole) std::reverse(out.begin() + 1, out.end());
    }
}

// One contour of a growth sized as the reference sizes it, as a ring of
// the engine's orientation (the material to the left: hulls counter-
// clockwise) for the positive merge: the contour as the reference stores
// it, sized, stored again and turned back. Empty when nothing is left.
void kl_sized_ring(const Path64& contour, bool hole, int64_t dx, int64_t dy, CornerMode mode, Path64& ring) {
    ring.clear();
    Path64 stored, raw;
    kl_assign(contour, true, hole, stored);
    if (stored.size() < 3) return;
    kl_size_points(stored, dx, dy, static_cast<int>(mode), raw);
    kl_assign(raw, false, hole, ring);
    std::reverse(ring.begin(), ring.end());
}

// THE SWEPT RING of one contour: every joint, in order. With `reversed` the
// contour is walked backwards -- the material is then on the right, so the
// offset goes INTO it -- and the ring is reversed back at the end: the
// positive fill of those rings is the shrink (design document, section 3).
//
// STACKED SHORTCUTS. Each shortcut drops a loop covered by both of its
// vertex's strips, which lowers the winding there by one. A point lies in
// the loops of at most as many vertices as there are pairs of neighbouring
// strips covering it -- fewer than the strips covering it, unless EVERY strip
// of the contour does, and then the drops can cancel the cover entirely (a
// 500-dbu box shrunk by 300 came back as the box (200..300)^2 instead of
// nothing). That needs every vertex to have taken a shortcut, and shows as
// two consecutive crossings X running against their source edge; such a
// contour is swept again without shortcuts, which is always exact.
// Precondition: the contour has at least three distinct vertices.
void sweep_contour(const Path64& vertices, const SweepRules& rules, bool reversed, Path64& ring) {
    const size_t n = vertices.size();
    auto at = [&](size_t i) -> const Point64& {
        return reversed ? vertices[n - 1 - i] : vertices[i];
    };
    // Each joint's shortcut crossing, for the check below.
    std::vector<Point64> crossing(n);
    auto sweep = [&](bool allow_shortcut) -> size_t {
        ring.clear();
        ring.reserve(2 * n + 8);
        size_t shortcuts = 0;
        MovedEdge incoming = move_edge(at(n - 1), at(0), rules);
        for (size_t i = 0; i < n; ++i) {
            const MovedEdge outgoing = move_edge(at(i), at((i + 1) % n), rules);
            shortcuts += emit_joint(at(i), incoming, outgoing, rules, allow_shortcut, ring, &crossing[i]) ? 1 : 0;
            incoming = outgoing;
        }
        return shortcuts;
    };
    if (sweep(rules.shortcuts) == n) {
        // Every vertex dropped a loop. Crossings i and i + 1 both lie on
        // moved edge i; they must follow each other the way edge i runs.
        bool runs_along = true;
        for (size_t i = 0; runs_along && i < n; ++i) {
            const Point64& p = crossing[i];
            const Point64& q = crossing[(i + 1) % n];
            const Point64& s = at(i);
            const Point64& t = at((i + 1) % n);
            runs_along = Wide(q.x - p.x) * (t.x - s.x) + Wide(q.y - p.y) * (t.y - s.y) > 0;
        }
        if (!runs_along) sweep(false);
    }
    while (ring.size() > 1 && ring.back() == ring.front()) ring.pop_back();
    if (reversed) std::reverse(ring.begin(), ring.end());
}

// ---------------------------------------------------------------------------
// PIXEL NODING OF A GROWTH'S SWEPT RINGS (node_on_pixels and its helpers).
//
// A growth's rings keep every concave loop (A, V, B), so the union decides
// where the moved edges meet. The stored KLayout 0.30.9 answers show that the
// reference settles each such meeting on the integer grid before it fills
// anything: a crossing is rounded to its nearest grid point, and every edge
// that passes through that point's PIXEL is bent through it; a vertex that
// lies in another edge's pixel bends that edge only when the edge is bent
// through some other point anyway. The curves corpus ring grown by 17 dbu
// differs from the reference by 1,380 dbu^2 without this (both moved ends of
// a concave joint kept where the rounded edges miss each other by less than
// a pixel); with it the union of the noded rings is the reference's answer.
//
// THE PIXEL of a grid point p is the half-open unit square
// (p.x - 1/2, p.x + 1/2] x (p.y - 1/2, p.y + 1/2]: an edge "passes through"
// p when p lies in the edge's closed bounding box, is not one of its ends,
// and the edge's line meets that square. Every decision below is exact
// integer arithmetic.
// ---------------------------------------------------------------------------

// One edge of the rings being noded, with the ring it belongs to.
struct NodedEdge {
    Point64 from;
    Point64 to;
    uint32_t ring;
};

// Whether p lies in the closed bounding box of edge e. O(1).
bool in_edge_box(const NodedEdge& e, const Point64& p) {
    return p.x >= std::min(e.from.x, e.to.x) && p.x <= std::max(e.from.x, e.to.x) &&
           p.y >= std::min(e.from.y, e.to.y) && p.y <= std::max(e.from.y, e.to.y);
}

// Whether p lies exactly on edge e (ends included). O(1).
bool on_edge_exactly(const NodedEdge& e, const Point64& p) {
    if (!in_edge_box(e, p)) return false;
    if (e.from.x == e.to.x || e.from.y == e.to.y) return true;
    return Wide(p.x - e.from.x) * (e.to.y - e.from.y) == Wide(p.y - e.from.y) * (e.to.x - e.from.x);
}

// Whether edge e passes through the pixel of p (see the section head).
// With d the edge vector and s twice the signed area of (from, p, from + d),
// the line meets the open square when |s| < |dx| + |dy|; on the square's
// boundary it touches one corner, and the half-open square keeps only its
// upper-right one, (p.x + 1/2, p.y + 1/2), where s = dx - dy. O(1).
bool passes_through_pixel(const NodedEdge& e, const Point64& p) {
    if (p == e.from || p == e.to || !in_edge_box(e, p)) return false;
    const Wide dx = Wide(e.to.x) - e.from.x;
    const Wide dy = Wide(e.to.y) - e.from.y;
    if (dx == 0 || dy == 0) return true;
    const Wide s = 2 * ((Wide(p.x) - e.from.x) * dy - (Wide(p.y) - e.from.y) * dx);
    const Wide reach = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    const Wide abs_s = s < 0 ? -s : s;
    return abs_s < reach || s == dx - dy;
}

bool is_horizontal(const NodedEdge& e) { return e.from.y == e.to.y; }

// What one pair of nearby edges contributes: a rounded crossing (to be
// tried against every edge near it), the start vertex of one lying exactly
// on the other (a cut that bends nothing but marks the edge as cut), or the
// start vertex of one lying in the other's pixel without being on it (a
// candidate cut, taken only if that edge is cut anyway).
struct PairFindings {
    std::vector<Point64> crossings;
    std::vector<std::pair<uint32_t, Point64>> exact_cuts;   // (edge cut, point)
    std::vector<std::pair<uint32_t, uint32_t>> candidates;  // (edge whose start, edge it may cut)
};

// The findings of the ordered pair: `a`'s start vertex against `b`.
// Horizontal edges are never cut (the fill reads them from the scanline),
// so a horizontal `b` takes nothing.
void start_vertex_against(const std::vector<NodedEdge>& edges, uint32_t a, uint32_t b,
                          PairFindings& found) {
    const NodedEdge& eb = edges[b];
    if (is_horizontal(eb)) return;
    const Point64& start = edges[a].from;
    if (!passes_through_pixel(eb, start)) return;
    if (on_edge_exactly(eb, start)) {
        found.exact_cuts.emplace_back(b, start);
    } else {
        found.candidates.emplace_back(a, b);
    }
}

// Everything the unordered pair (a, b) contributes. Two edges on one line
// add nothing (a point of one on the other bends neither). A crossing is
// taken only between edges that share no end, and only where at least one
// of them is not horizontal. O(1).
void examine_pair(const std::vector<NodedEdge>& edges, uint32_t a, uint32_t b, PairFindings& found) {
    const NodedEdge& ea = edges[a];
    const NodedEdge& eb = edges[b];
    if (is_horizontal(ea) && is_horizontal(eb)) return;
    const Wide ax = Wide(ea.to.x) - ea.from.x, ay = Wide(ea.to.y) - ea.from.y;
    const Wide bx = Wide(eb.to.x) - eb.from.x, by = Wide(eb.to.y) - eb.from.y;
    const bool parallel = ax * by == ay * bx;
    if (parallel && (Wide(eb.from.x) - ea.from.x) * ay == (Wide(eb.from.y) - ea.from.y) * ax) return;
    const bool share_end = ea.from == eb.from || ea.from == eb.to || ea.to == eb.from || ea.to == eb.to;
    Point64 at;
    if (!parallel && !share_end && segments_cross(ea.from, ea.to, eb.from, eb.to, at)) {
        found.crossings.push_back(at);
    }
    start_vertex_against(edges, a, b, found);
    start_vertex_against(edges, b, a, found);
}

// A uniform grid over the edges' boxes grown by one dbu (so a point in an
// edge's pixel band lies in a cell the edge is filed under). The cell side
// is taken from the data: the 90th percentile of the edges' larger extent,
// so most edges fall in at most four cells and only the long ones in more.
// Entries are (cell key, edge), sorted by cell; 16 bytes per entry.
struct EdgeGrid {
    int64_t side = 1;
    std::vector<std::pair<uint64_t, uint32_t>> entries;

    static int64_t cell_of(int64_t v, int64_t side) {
        return v >= 0 ? v / side : -((-v + side - 1) / side);
    }
    static uint64_t key(int64_t cx, int64_t cy) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32) | static_cast<uint32_t>(cy);
    }
    // The edges filed under the cell holding p, as a range of `entries`.
    std::pair<size_t, size_t> at(const Point64& p) const {
        const uint64_t k = key(cell_of(p.x, side), cell_of(p.y, side));
        auto lo = std::lower_bound(entries.begin(), entries.end(), std::make_pair(k, uint32_t{0}));
        auto hi = std::lower_bound(lo, entries.end(), std::make_pair(k + 1, uint32_t{0}));
        return {static_cast<size_t>(lo - entries.begin()), static_cast<size_t>(hi - entries.begin())};
    }
};

// The cells an edge's band (the edge grown by one dbu, plus a dbu of slack
// for the rounding below) passes through, appended as (cell, edge) entries:
// column by column, the rows its y range covers inside that column. A long
// sloped edge is filed under O(length / side) cells, never under every cell
// of its bounding box.
void file_edge(const NodedEdge& e, uint32_t index, int64_t side,
               std::vector<std::pair<uint64_t, uint32_t>>& entries) {
    const int64_t x_lo = std::min(e.from.x, e.to.x) - 1, x_hi = std::max(e.from.x, e.to.x) + 1;
    const int64_t c_lo = EdgeGrid::cell_of(x_lo, side), c_hi = EdgeGrid::cell_of(x_hi, side);
    const double dx = static_cast<double>(e.to.x - e.from.x);
    const double dy = static_cast<double>(e.to.y - e.from.y);
    for (int64_t cx = c_lo; cx <= c_hi; ++cx) {
        int64_t y_lo = std::min(e.from.y, e.to.y), y_hi = std::max(e.from.y, e.to.y);
        if (dx != 0.0) {
            // The edge's y over the column's x range (clipped to the edge).
            const double xa = static_cast<double>(std::max(x_lo + 1, cx * side));
            const double xb = static_cast<double>(std::min(x_hi - 1, (cx + 1) * side - 1));
            const double ya = static_cast<double>(e.from.y) + (xa - static_cast<double>(e.from.x)) * dy / dx;
            const double yb = static_cast<double>(e.from.y) + (xb - static_cast<double>(e.from.x)) * dy / dx;
            y_lo = std::max(y_lo, static_cast<int64_t>(std::floor(std::min(ya, yb))) - 1);
            y_hi = std::min(y_hi, static_cast<int64_t>(std::ceil(std::max(ya, yb))) + 1);
        }
        const int64_t r_lo = EdgeGrid::cell_of(y_lo - 1, side), r_hi = EdgeGrid::cell_of(y_hi + 1, side);
        for (int64_t cy = r_lo; cy <= r_hi; ++cy) entries.emplace_back(EdgeGrid::key(cx, cy), index);
    }
}

// Builds the grid. Work O(E log E + entries); cells are keyed on 32-bit
// cell numbers, which the int32-range coordinates of a sizing never exceed.
EdgeGrid build_edge_grid(const std::vector<NodedEdge>& edges) {
    EdgeGrid grid;
    if (edges.empty()) return grid;
    std::vector<int64_t> extent(edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        const NodedEdge& e = edges[i];
        extent[i] = std::max(std::llabs(e.to.x - e.from.x), std::llabs(e.to.y - e.from.y)) + 2;
    }
    const size_t q = extent.size() * 9 / 10;
    std::nth_element(extent.begin(), extent.begin() + static_cast<std::ptrdiff_t>(q), extent.end());
    grid.side = std::max<int64_t>(2, extent[q]);
    for (size_t i = 0; i < edges.size(); ++i) file_edge(edges[i], static_cast<uint32_t>(i), grid.side, grid.entries);
    std::sort(grid.entries.begin(), grid.entries.end());
    return grid;
}

// THE NODING: every ring's edges bent through the grid points the section
// head names, in place. Steps: (1) every pair of edges filed under a common
// grid cell whose grown boxes meet is examined (in each cell they share; the
// findings are made unique); (2) every rounded crossing cuts each non-horizontal edge
// through whose pixel it passes -- a STRONG cut unless the point lies exactly
// on the edge; an exact start-vertex contact is a strong cut too; (3) a start
// vertex in an edge's pixel but off it cuts that edge only once the edge has
// a strong cut, and then cuts every edge its vertex lies in the pixel of
// (one candidate taken takes its whole group, repeated until nothing
// changes); (4) each edge is replaced by the path through its cuts, ordered
// along it. Deterministic at any thread count (findings are sorted).
// Work: O(E log E) plus the pairs of edges sharing grid cells; memory: the
// grid (16 B per entry) and the findings.
void node_on_pixels(Paths64& rings, Cancellation& cancel) {
    std::vector<NodedEdge> edges;
    size_t total = 0;
    for (const auto& r : rings) total += r.size();
    edges.reserve(total);
    for (size_t r = 0; r < rings.size(); ++r) {
        const Path64& ring = rings[r];
        if (ring.size() < 3) continue;
        for (size_t i = 0; i < ring.size(); ++i) {
            const Point64& a = ring[i];
            const Point64& b = ring[(i + 1) % ring.size()];
            if (a != b) edges.push_back(NodedEdge{a, b, static_cast<uint32_t>(r)});
        }
    }
    if (edges.size() < 2) return;
    const EdgeGrid grid = build_edge_grid(edges);
    cancel.checkpoint();

    // (1) the pairs, cell by cell.
    std::vector<size_t> cell_start;
    for (size_t k = 0; k < grid.entries.size(); ++k)
        if (k == 0 || grid.entries[k].first != grid.entries[k - 1].first) cell_start.push_back(k);
    cell_start.push_back(grid.entries.size());
    const auto cells = static_cast<int64_t>(cell_start.size()) - 1;
    PairFindings found;
#pragma omp parallel if (cells > 64)
    {
        PairFindings mine;
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t c = 0; c < cells; ++c) {
            const size_t lo = cell_start[static_cast<size_t>(c)];
            const size_t hi = cell_start[static_cast<size_t>(c) + 1];
            for (size_t i = lo; i < hi; ++i) {
                const NodedEdge& ei = edges[grid.entries[i].second];
                for (size_t j = i + 1; j < hi; ++j) {
                    const NodedEdge& ej = edges[grid.entries[j].second];
                    const int64_t ox = std::max(std::min(ei.from.x, ei.to.x), std::min(ej.from.x, ej.to.x)) - 1;
                    const int64_t oy = std::max(std::min(ei.from.y, ei.to.y), std::min(ej.from.y, ej.to.y)) - 1;
                    const int64_t ux = std::min(std::max(ei.from.x, ei.to.x), std::max(ej.from.x, ej.to.x)) + 1;
                    const int64_t uy = std::min(std::max(ei.from.y, ei.to.y), std::max(ej.from.y, ej.to.y)) + 1;
                    if (ox > ux || oy > uy) continue;  // the grown boxes do not meet
                    // A pair sharing several cells is examined in each; the
                    // findings are made unique below.
                    examine_pair(edges, grid.entries[i].second, grid.entries[j].second, mine);
                }
            }
        }
#pragma omp critical(sizer_noding_pairs)
        {
            found.crossings.insert(found.crossings.end(), mine.crossings.begin(), mine.crossings.end());
            found.exact_cuts.insert(found.exact_cuts.end(), mine.exact_cuts.begin(), mine.exact_cuts.end());
            found.candidates.insert(found.candidates.end(), mine.candidates.begin(), mine.candidates.end());
        }
    }
    cancel.checkpoint();
    auto by_xy = [](const Point64& a, const Point64& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; };
    std::sort(found.crossings.begin(), found.crossings.end(), by_xy);
    found.crossings.erase(std::unique(found.crossings.begin(), found.crossings.end()), found.crossings.end());

    // (2) the cuts every crossing makes; `strong` per edge.
    std::vector<std::pair<uint32_t, Point64>> cuts = std::move(found.exact_cuts);
    std::vector<uint8_t> strong(edges.size(), 0);
    for (const auto& cut : cuts) strong[cut.first] = 1;
    const auto crossings = static_cast<int64_t>(found.crossings.size());
#pragma omp parallel if (crossings > 256)
    {
        std::vector<std::pair<uint32_t, Point64>> mine;
        std::vector<uint32_t> made_strong;
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < crossings; ++k) {
            const Point64& p = found.crossings[static_cast<size_t>(k)];
            const auto range = grid.at(p);
            for (size_t i = range.first; i < range.second; ++i) {
                const uint32_t e = grid.entries[i].second;
                if (is_horizontal(edges[e]) || !passes_through_pixel(edges[e], p)) continue;
                mine.emplace_back(e, p);
                if (!on_edge_exactly(edges[e], p)) made_strong.push_back(e);
            }
        }
#pragma omp critical(sizer_noding_crossings)
        {
            cuts.insert(cuts.end(), mine.begin(), mine.end());
            for (uint32_t e : made_strong) strong[e] = 1;
        }
    }
    cancel.checkpoint();

    // (3) the candidate start vertices: a group per start vertex, taken whole
    // once any edge of it is strong; taking it makes all its edges strong.
    auto& candidates = found.candidates;
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    std::vector<size_t> group_start;
    for (size_t k = 0; k < candidates.size(); ++k)
        if (k == 0 || candidates[k].first != candidates[k - 1].first) group_start.push_back(k);
    group_start.push_back(candidates.size());
    const size_t groups = group_start.size() - 1;
    std::vector<std::pair<uint32_t, uint32_t>> edge_group;  // (edge, group), sorted
    edge_group.reserve(candidates.size());
    for (size_t g = 0; g < groups; ++g)
        for (size_t k = group_start[g]; k < group_start[g + 1]; ++k)
            edge_group.emplace_back(candidates[k].second, static_cast<uint32_t>(g));
    std::sort(edge_group.begin(), edge_group.end());
    std::vector<uint8_t> taken(groups, 0);
    std::vector<uint32_t> work;  // groups to take
    for (size_t g = 0; g < groups; ++g)
        for (size_t k = group_start[g]; k < group_start[g + 1]; ++k)
            if (strong[candidates[k].second]) { work.push_back(static_cast<uint32_t>(g)); break; }
    while (!work.empty()) {
        const uint32_t g = work.back();
        work.pop_back();
        if (taken[g]) continue;
        taken[g] = 1;
        const Point64 start = edges[candidates[group_start[g]].first].from;
        for (size_t k = group_start[g]; k < group_start[g + 1]; ++k) {
            const uint32_t e = candidates[k].second;
            cuts.emplace_back(e, start);
            if (strong[e]) continue;
            strong[e] = 1;
            auto lo = std::lower_bound(edge_group.begin(), edge_group.end(), std::make_pair(e, uint32_t{0}));
            for (; lo != edge_group.end() && lo->first == e; ++lo)
                if (!taken[lo->second]) work.push_back(lo->second);
        }
    }
    cancel.checkpoint();

    // (4) each edge as the path through its cuts.
    std::sort(cuts.begin(), cuts.end(), [&](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        const NodedEdge& e = edges[a.first];
        const Wide dx = Wide(e.to.x) - e.from.x, dy = Wide(e.to.y) - e.from.y;
        const Wide pa = (Wide(a.second.x) - e.from.x) * dx + (Wide(a.second.y) - e.from.y) * dy;
        const Wide pb = (Wide(b.second.x) - e.from.x) * dx + (Wide(b.second.y) - e.from.y) * dy;
        if (pa != pb) return pa < pb;
        return a.second.x != b.second.x ? a.second.x < b.second.x : a.second.y < b.second.y;
    });
    if (cuts.empty()) return;
    std::vector<Path64> noded(rings.size());
    size_t next_cut = 0;
    for (size_t e = 0; e < edges.size(); ++e) {
        Path64& out = noded[edges[e].ring];
        push(edges[e].from, out);
        for (; next_cut < cuts.size() && cuts[next_cut].first == e; ++next_cut) {
            const Point64& p = cuts[next_cut].second;
            if (p != edges[e].to) push(p, out);
        }
    }
    for (size_t r = 0; r < rings.size(); ++r) {
        if (rings[r].size() < 3) continue;
        Path64& out = noded[r];
        while (out.size() > 1 && out.back() == out.front()) out.pop_back();
        rings[r] = std::move(out);
    }
}

// THE BOX A HULL IS, if it is one: four vertices, its edges alternately
// horizontal and vertical, each of positive length, walked counter-clockwise
// (the geometry core's outers). Writes its corners into `box` and answers
// true; false for any other ring -- one with a fifth, collinear vertex too,
// which the swept path sizes exactly like any polygon. O(1).
bool as_box(const Path64& path, GridBox& box) {
    if (path.size() != 4) return false;
    const Point64& p0 = path[0];
    const Point64& p1 = path[1];
    const Point64& p2 = path[2];
    const Point64& p3 = path[3];
    const bool alternating = (p0.y == p1.y && p1.x == p2.x && p2.y == p3.y && p3.x == p0.x) ||
                             (p0.x == p1.x && p1.y == p2.y && p2.x == p3.x && p3.y == p0.y);
    if (!alternating) return false;
    box = GridBox{std::min(p0.x, p2.x), std::min(p0.y, p2.y), std::max(p0.x, p2.x), std::max(p0.y, p2.y)};
    if (box.x0 == box.x1 || box.y0 == box.y1) return false;
    const Wide first_turn = Wide(p1.x - p0.x) * (p2.y - p1.y) - Wide(p1.y - p0.y) * (p2.x - p1.x);
    return first_turn > 0;
}

// A BOX'S OWN SIZING: every edge moves straight out by its axis' offset (in
// for a negative one), so the answer is the box with its corners moved by
// (dx, dy) -- empty once a side reaches zero length. For a shrink that holds
// at every corner mode (a box has no concave corner whose miter could reach
// in); for a growth only where the right-angle corner keeps its miter (see
// box_growth_is_a_box). The ring is counter-clockwise from its lower-left
// corner, so the exported row (reversed to the product's clockwise outers)
// starts at the UPPER-LEFT corner. The union starts a rectangle elsewhere --
// exported, at its lower-left corner or at its lower-right one, both seen
// on the same scenes -- so a box answered here is the swept path's polygon,
// in the same row, with its ring rotated; no reader depends on the start
// vertex. Leaves `ring` empty for a box that vanishes.
void sized_box(const GridBox& box, int64_t dx, int64_t dy, Path64& ring) {
    const int64_t x0 = box.x0 - dx;
    const int64_t y0 = box.y0 - dy;
    const int64_t x1 = box.x1 + dx;
    const int64_t y1 = box.y1 + dy;
    ring.clear();
    if (x0 >= x1 || y0 >= y1) return;
    ring = Path64{Point64(x0, y0), Point64(x1, y0), Point64(x1, y1), Point64(x0, y1)};
}

// Whether a GROWN box keeps its four right-angle corners: isotropic under a
// mode that keeps a 90-degree miter (square, acute, no_limit -- diamond and
// octagon cut it). Anisotropic, a right angle's miter lies the OTHER axis'
// offset beyond each moved end, along its moved edge, and each edge runs on
// by k times its own offset: the edge moved by max(dx, dy) reaches the miter
// when k max(dx, dy) >= min(dx, dy), and then the other edge's cut point
// lies on the same moved line, so the cut is that line and the corner square. Never for diamond (k = 0); for
// octagon only past a ratio of 1 / (sqrt 2 - 1); always for the other modes;
// always with a zero axis, where the box grows along one axis alone. k is
// irrational or an integer and the offsets integers, so k max = min happens
// only isotropically (k = 1), which the first case decides exactly. O(1).
bool box_growth_is_a_box(int64_t dx, int64_t dy, CornerMode mode) {
    if (dx == dy) return mode == CornerMode::Square || mode == CornerMode::Acute || mode == CornerMode::NoLimit;
    const auto larger = static_cast<double>(std::max(std::llabs(dx), std::llabs(dy)));
    const auto smaller = static_cast<double>(std::min(std::llabs(dx), std::llabs(dy)));
    return smaller == 0.0 || reach_of(mode) * larger >= smaller;
}

// set_tight_growth_reach's switch: true, a growth's box test takes its
// mode's reach (growth_reach) and a long path's edges, not its whole box.
std::atomic<bool> tight_growth_reach{true};

// THE ROWS SIZED AS BOXES, 1 per such hull path of `merged` (empty when
// none is, or the input has no topology, which alone says what a hull is).
// A hull without holes that is a box (as_box) qualifies
//   - in a SHRINK always: the shrink is per polygon anyway (the union is
//     MergePositiveEach), and a box's answer lies inside it, apart from
//     every other polygon's;
//   - in a GROWTH when its grown box is a box (box_growth_is_a_box) and
//     meets nothing another row's answer can reach -- not even at a point,
//     where the union would make one polygon of the two or keep them as
//     touching rows: the other boxes' grown boxes, exactly, and every other
//     path's box grown by `reach` (no constructed point of a sizing lies
//     farther from its vertex; a hole's lies inside its hull's) -- taken
//     edge by edge.
// Work: one pass over the paths; a growth also indexes one box per box and
// one per edge of every other path (BoxGrid: 32 B per box plus ~8 B of cells),
// and asks it once per box. Memory beyond the answer: 1 B per path, plus
// the growth's index and 4 B per path and per indexed box, transient. A
// growth with more boxes to index than a box grid holds answers none.
std::vector<uint8_t> rows_sized_as_boxes(const geometry::LayerPolygons& merged, int64_t dx, int64_t dy,
                                         CornerMode mode, bool shrink, int64_t reach) {
    const size_t n = merged.paths.size();
    if (!merged.has_valid_topology() || (!shrink && !box_growth_is_a_box(dx, dy, mode))) return {};
    std::vector<uint8_t> boxed(n, 0);  // first: which hulls have a hole
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
        if (owner != k) boxed[owner] = 1;
    }
    bool any = false;
    for (size_t k = 0; k < n; ++k) {
        const bool hull = static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k)) == k;
        GridBox box;
        const bool is_box = hull && boxed[k] == 0 && as_box(merged.paths[k], box);
        boxed[k] = is_box ? 1 : 0;
        any = any || is_box;
    }
    if (!any) return {};
    if (shrink) return boxed;
    // What each path's answer can reach: exactly its grown box for a box;
    // for anything else each EDGE's box grown by `reach`: every point its
    // swept ring builds lies within `reach` of one of an edge's two vertices
    // (the ring's segments join such points), so within that box. One
    // extent per path -- its whole box -- left a chip-wide power ring (after
    // a shrink: a four-vertex hull with a hole) over every rectangle of the
    // layer: on greyhound_09's Metal1 opening (2.4 M rectangles, 109 k other
    // rows) not one rectangle was alone, and the growth took 42 s where the
    // rectangles alone take 0.4 s and the other rows alone 5.7 s (laptop,
    // 12 threads). Whole boxes for every path while the switch
    // set_tight_growth_reach is off, as before.
    const size_t kEdgeExtentsFrom =
        tight_growth_reach.load(std::memory_order_relaxed) ? 0 : std::numeric_limits<size_t>::max();
    std::vector<GridBox> extents;
    std::vector<uint32_t> extent_path;  // the path each extent belongs to
    std::vector<uint32_t> box_extent(n, 0);
    size_t total = 0;
    for (size_t k = 0; k < n; ++k) {
        const size_t m = merged.paths[k].size();
        total += boxed[k] != 0 || m <= kEdgeExtentsFrom ? 1 : m;
    }
    if (!box_grid_fits(total)) return {};
    extents.reserve(total);
    extent_path.reserve(total);
    const auto add = [&](size_t k, const GridBox& e) {
        extents.push_back(e);
        extent_path.push_back(static_cast<uint32_t>(k));
    };
    for (size_t k = 0; k < n; ++k) {
        const Path64& path = merged.paths[k];
        GridBox box;
        if (boxed[k] != 0 && as_box(path, box)) {
            box_extent[k] = static_cast<uint32_t>(extents.size());
            add(k, GridBox{box.x0 - dx, box.y0 - dy, box.x1 + dx, box.y1 + dy});
            continue;
        }
        const size_t m = path.size();
        if (m == 0) {
            add(k, GridBox{0, 0, 0, 0});
        } else if (m <= kEdgeExtentsFrom) {
            GridBox e{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
                      std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
            for (const Point64& p : path) {
                e.x0 = std::min(e.x0, p.x);
                e.y0 = std::min(e.y0, p.y);
                e.x1 = std::max(e.x1, p.x);
                e.y1 = std::max(e.y1, p.y);
            }
            add(k, GridBox{e.x0 - reach, e.y0 - reach, e.x1 + reach, e.y1 + reach});
        } else {
            for (size_t i = 0; i < m; ++i) {
                const Point64& p = path[i];
                const Point64& q = path[i + 1 == m ? 0 : i + 1];
                add(k, GridBox{std::min(p.x, q.x) - reach, std::min(p.y, q.y) - reach,
                               std::max(p.x, q.x) + reach, std::max(p.y, q.y) + reach});
            }
        }
    }
    const BoxGrid index(std::move(extents));
    const auto count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384)
    for (int64_t k = 0; k < count; ++k) {
        if (boxed[static_cast<size_t>(k)] == 0) continue;
        const auto self = static_cast<uint32_t>(k);
        const bool alone = index.for_each_meeting(index.box(box_extent[static_cast<size_t>(k)]),
                                                  [&](uint32_t other) { return extent_path[other] == self; });
        if (!alone) boxed[static_cast<size_t>(k)] = 0;
    }
    return boxed;
}

// Whether every edge of a closed path is horizontal or vertical. O(n).
bool is_rectilinear(const Path64& path) {
    const size_t n = path.size();
    for (size_t k = 0; k < n; ++k) {
        const Point64& a = path[k];
        const Point64& b = path[k + 1 == n ? 0 : k + 1];
        if (a.x != b.x && a.y != b.y) return false;
    }
    return true;
}

// THE POLYGONS A SHRINK REMOVES WHOLE, 1 per path of such a polygon (empty
// when there is none, or the input has no topology to say what a polygon
// is). `sx`, `sy` are the shrink's amounts, |dx| and |dy|.
// A polygon qualifies when every ring of it -- hull and holes -- is
// rectilinear and its hull's box is at most 2 sx wide or at most 2 sy tall.
// Why its answer is empty, at every corner mode: the answer is the polygon
// less the inward cover of its edges, and that cover holds each edge's whole
// strip -- the edge swept inward by its axis' amount. Going left from an
// interior point of a rectilinear polygon, the first boundary met is a
// vertical edge (any other first hit -- a vertex, or a horizontal edge along
// the ray -- happens only on a set of no area), and it is nearer than the
// box's left side; likewise going right. In a box at most 2 sx wide one of
// the two is within sx, so the point is in that edge's strip; the same holds
// for height and sy. So the cover leaves no area, and the polygon's answer
// is nothing -- which the shrink, unioned polygon by polygon, needs from no
// other polygon. On a standard-cell Metal1 shrunk by half a slit window
// nearly every polygon is such a thin wire or rail.
// Work: two passes over the paths. Memory: 1 B per path, transient.
std::vector<uint8_t> polygons_shrunk_away(const geometry::LayerPolygons& merged, int64_t sx, int64_t sy) {
    const size_t n = merged.paths.size();
    if (!merged.has_valid_topology() || n == 0) return {};
    const auto owner_of = [&](size_t k) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
    };
    // 1 = rectilinear; a hull is then cleared by any ring of its own that is not
    std::vector<uint8_t> state(n, 0);
    const auto count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384)
    for (int64_t k = 0; k < count; ++k) {
        state[static_cast<size_t>(k)] = is_rectilinear(merged.paths[static_cast<size_t>(k)]) ? 1 : 0;
    }
    for (size_t k = 0; k < n; ++k) {
        if (state[k] == 0) state[owner_of(k)] = 0;
    }
    // 2 = a hull whose polygon vanishes; its holes follow it below
    bool any = false;
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384) reduction(|| : any)
    for (int64_t k = 0; k < count; ++k) {
        const auto at = static_cast<size_t>(k);
        if (state[at] == 0 || owner_of(at) != at) continue;
        int64_t x0 = std::numeric_limits<int64_t>::max();
        int64_t y0 = std::numeric_limits<int64_t>::max();
        int64_t x1 = std::numeric_limits<int64_t>::min();
        int64_t y1 = std::numeric_limits<int64_t>::min();
        for (const Point64& p : merged.paths[at]) {
            x0 = std::min(x0, p.x);
            y0 = std::min(y0, p.y);
            x1 = std::max(x1, p.x);
            y1 = std::max(y1, p.y);
        }
        if (x1 - x0 <= 2 * sx || y1 - y0 <= 2 * sy) {
            state[at] = 2;
            any = true;
        }
    }
    if (!any) return {};
    std::vector<uint8_t> gone(n, 0);
#pragma omp parallel for schedule(static) if (count > 16384)
    for (int64_t k = 0; k < count; ++k) {
        gone[static_cast<size_t>(k)] = state[owner_of(static_cast<size_t>(k))] == 2 ? 1 : 0;
    }
    return gone;
}

// Whether every vertex lies within [lo, hi] on both axes.
bool within(const geometry::LayerPolygons& layer, int64_t lo, int64_t hi) {
    for (const auto& path : layer.paths) {
        for (const auto& p : path) {
            if (p.x < lo || p.x > hi || p.y < lo || p.y > hi) return false;
        }
    }
    return true;
}

// HOW FAR FROM ITS PATH'S BOX A GROWTH'S SWEPT RING CAN REACH, in dbu, for
// the box shortcut's "alone" test (rows_sized_as_boxes): `budget` (11
// offsets, the no_limit miter, whatever the mode) unless the offset is
// isotropic, when the mode's own bound is tighter. Every constructed point
// lies within it of its vertex:
//   - a moved end A or B: |v| <= d + 1 (a 45-degree edge moves by
//     round(d / sqrt 2) per axis), plus half a dbu per axis of rounding;
//   - a kept miter: |v| sqrt(1 + tan^2(theta/2)) with tan(theta/2) <= k
//     (keeps_miter, exact), so |v| sqrt(1 + k^2); a cut corner's run-on
//     points: |v| sqrt(1 + k^2) too (run-on k |v| along the moved edge);
//   - a concave crossing X: only for turns of at most 90 degrees and a
//     hair (h cos >= -1/2), so |v| sqrt 2 and under a dbu more;
//   - a moved edge's offsets differ by at most sqrt(2) / 2 between a
//     45-degree edge and any other, and the miter slides along a turn by
//     that over its sine, which is at least kStraightSine outside the
//     straight band: < 71 dbu.
// So (d + 1) * sqrt(1 + max(k, 1)^2) + 80 bounds them all (k of the mode,
// at least 1 for the concave crossings), and never more than `budget`.
int64_t growth_reach(int64_t dx, int64_t dy, CornerMode mode, int64_t budget) {
    if (dx != dy || dx <= 0 || !tight_growth_reach.load(std::memory_order_relaxed)) return budget;
    const double k = std::max(1.0, reach_of(mode));
    const double bound = (static_cast<double>(dx) + 1.0) * std::sqrt(1.0 + k * k) + 80.0;
    return std::min(budget, static_cast<int64_t>(std::ceil(bound)));
}

// set_staged_shrink's switch: true, large shrinks are taken in steps.
std::atomic<bool> staged_shrink{true};
// How many shrinks were taken in steps (staged_shrinks_taken).
std::atomic<uint64_t> staged_shrinks{0};
// set_shrink_batch's setting: a shrink of more polygons than this is
// answered in batches of as many (shrink_in_batches); 0 turns it off.
constexpr size_t kShrinkBatch = size_t{1} << 18;
std::atomic<size_t> shrink_batch{kShrinkBatch};
// How many shrinks were answered in batches (batched_shrinks_taken).
std::atomic<uint64_t> batched_shrinks{0};

// Carry cancellation through contour batches, shrink stages, and exact union.
SizeRefusal size_merged_impl(const geometry::LayerPolygons& merged, int64_t dx, int64_t dy, CornerMode mode,
                             geometry::LayerPolygons& out, geometry::LayerPolygons* merged_view,
                             bool* view_differs, bool may_stage, Cancellation cancel,
                             bool extended_range = false);

// A MERGED SET CUT IN TWO by polygon: `part[k]` (per path, 0 or 1) says
// which side path k's polygon goes to; 2 drops it. Each side keeps its
// paths in order with the topology renumbered (a hull owns itself and has no
// parent, a hole is owned by and parented to its hull), and stays merged.
// Preconditions: `merged` has valid topology and a polygon's paths share one
// `part`. Work and memory: one pass, the paths copied once, 4 B per path.
void split_by_polygon(const geometry::LayerPolygons& merged, const std::vector<uint8_t>& part,
                      geometry::LayerPolygons sides[2]) {
    const size_t n = merged.paths.size();
    std::vector<int32_t> renumbered(n, -1);
    for (int s = 0; s < 2; ++s) {
        sides[s] = geometry::LayerPolygons{};
        sides[s].layer_key = merged.layer_key;
    }
    for (size_t k = 0; k < n; ++k) {
        if (part[k] > 1) continue;
        geometry::LayerPolygons& side = sides[part[k]];
        renumbered[k] = static_cast<int32_t>(side.paths.size());
        side.paths.push_back(merged.paths[k]);
    }
    for (size_t k = 0; k < n; ++k) {
        if (part[k] > 1) continue;
        geometry::LayerPolygons& side = sides[part[k]];
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
        const int32_t hull = renumbered[owner];
        side.owner_idx.push_back(hull);
        side.parent_idx.push_back(owner == k ? -1 : hull);
    }
    for (int s = 0; s < 2; ++s) {
        sides[s].topology_valid = true;
        sides[s].merge_normalized = merged.merge_normalized;
    }
}

// `tail` appended to `head`, topology renumbered. Both must be merged
// answers whose polygons are apart (a shrink's answers lie inside disjoint
// polygons), so the result is merged too. The paths are moved.
void append_answer(geometry::LayerPolygons& head, geometry::LayerPolygons&& tail) {
    if (tail.paths.empty()) return;
    const auto shift = static_cast<int32_t>(head.paths.size());
    const bool topology = head.has_valid_topology() && tail.has_valid_topology();
    for (auto& path : tail.paths) head.paths.push_back(std::move(path));
    if (topology) {
        for (int32_t owner : tail.owner_idx) head.owner_idx.push_back(owner < 0 ? owner : owner + shift);
        for (int32_t parent : tail.parent_idx) head.parent_idx.push_back(parent < 0 ? parent : parent + shift);
    } else {
        head.owner_idx.clear();
        head.parent_idx.clear();
    }
    head.topology_valid = topology;
    head.merge_normalized = head.merge_normalized && tail.merge_normalized;
}

// THE STEPS OF A STAGED SHRINK by `amount` dbu, in the order they are taken:
// halves of what is left, from the top, until what is left is at most
// `first_most` -- that goes first. They add up to `amount` exactly.
// e.g. 5000 with 400: 312, 313, 625, 1250, 2500. Empty when `amount` is at
// most `first_most` (one step: no stages).
std::vector<int64_t> shrink_steps(int64_t amount, int64_t first_most) {
    std::vector<int64_t> steps;
    int64_t left = amount;
    while (left > first_most && left > 1) {
        const int64_t step = left - left / 2;
        steps.push_back(step);
        left -= step;
    }
    if (steps.empty()) return steps;
    if (left > 0) steps.push_back(left);
    std::reverse(steps.begin(), steps.end());
    return steps;
}

// A LARGE SHRINK OF RECTILINEAR POLYGONS, TAKEN IN STEPS. Writes the answer
// into `out` and returns true, or returns false (out untouched) when it does
// not apply and the one-step sizing must answer.
//
// WHY. A shrink by d sweeps every contour edge into a strip d deep and
// unions each polygon's strips. Where d is many times a polygon's wire
// width -- a 5 um wide-line opening of a Metal1 rail with 0.16 um fingers --
// every strip crosses dozens of others and the union pays for all of the
// crossings, though the thin parts all vanish. Shrunk first by about half
// the typical width, the thin parts are gone before the deep strips are
// built, and every later step is at most what was already taken, so its
// strips reach at most the middle of what survived.
//
// WHY IT IS EXACT. A rectilinear polygon shrunk by d in a mode that keeps
// a right-angle miter (square, acute, no_limit) is its erosion by the
// 2d x 2d square: every edge moves in by d and every concave vertex gives
// a square corner. A square of side 2(a + b) is the Minkowski sum of
// squares of sides 2a and 2b, so the erosion by it is the erosion by one
// followed by the other -- a shrink by a + b is a shrink by a, then by b,
// as point sets. Area that a step drops as lower-dimensional (a neck
// exactly 2a wide) cannot hold a square of positive side, so dropping it
// changes no later step. The polygons that are not rectilinear, or are
// boxes (sized in O(1) anyway), take the one-step shrink; both answers lie
// inside their own input polygons, which are apart, so they are appended,
// not merged.
//
// WHEN. Isotropic offsets in one of those modes on a merged set with its
// topology, and only when `amount` exceeds the candidates' typical width
// 2 * area / perimeter (perimeter-weighted, so their thin parts count): the
// steps start at half that width. A polygon the whole shrink removes
// (`gone`) is dropped here too.
// Work: a pass over the paths to sort them and measure the candidates, then
// one shrink per step over what is left. Memory: one copy of the merged
// input split in two, 5 B per path, and each step's answer, transient.
bool shrink_in_stages(const geometry::LayerPolygons& merged, const std::vector<uint8_t>& gone,
                      const std::vector<uint8_t>& boxed, int64_t amount, CornerMode mode,
                      geometry::LayerPolygons& out, Cancellation cancel) {
    cancel.checkpoint();
    if (!staged_shrink.load(std::memory_order_relaxed) || !merged.has_valid_topology()) return false;
    if (mode != CornerMode::Square && mode != CornerMode::Acute && mode != CornerMode::NoLimit) return false;
    const size_t n = merged.paths.size();
    const auto owner_of = [&](size_t k) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
    };
    // 0 = staged (rectilinear, not a box), 1 = one step, 2 = removed whole
    std::vector<uint8_t> part(n, 0);
    const auto count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384)
    for (int64_t k = 0; k < count; ++k) {
        const auto at = static_cast<size_t>(k);
        part[at] = is_rectilinear(merged.paths[at]) ? 0 : 1;
    }
    for (size_t k = 0; k < n; ++k) {
        if (part[k] == 1) part[owner_of(k)] = 1;
    }
    for (size_t k = 0; k < n; ++k) {
        const size_t hull = owner_of(k);
        if (hull != k) continue;
        if (!gone.empty() && gone[k] != 0) {
            part[k] = 2;
        } else if (!boxed.empty() && boxed[k] != 0) {
            part[k] = 1;
        }
    }
    // every path takes its hull's side; the candidates' doubled area and perimeter
    Wide doubled_area = 0;
    Wide perimeter = 0;
    bool any_staged = false;
    for (size_t k = 0; k < n; ++k) {
        part[k] = part[owner_of(k)];
        if (part[k] != 0) continue;
        any_staged = true;
        const Path64& path = merged.paths[k];
        const size_t m = path.size();
        for (size_t i = 0; i < m; ++i) {
            const Point64& a = path[i];
            const Point64& b = path[i + 1 == m ? 0 : i + 1];
            doubled_area += static_cast<Wide>(a.x) * b.y - static_cast<Wide>(b.x) * a.y;
            perimeter += std::llabs(b.x - a.x) + std::llabs(b.y - a.y);
        }
    }
    if (!any_staged || perimeter == 0) return false;
    // hulls wind one way and holes the other, so the sum is the area's, signed
    if (doubled_area < 0) doubled_area = -doubled_area;
    // typical width 2 A / P = doubled area / perimeter; the first step at most half of it
    const auto width = static_cast<int64_t>(doubled_area / perimeter);
    const std::vector<int64_t> steps = shrink_steps(amount, std::max<int64_t>(1, width / 2));
    if (steps.size() < 2) return false;

    geometry::LayerPolygons sides[2];
    split_by_polygon(merged, part, sides);
    geometry::LayerPolygons staged = std::move(sides[0]);
    for (const int64_t step : steps) {
        cancel.checkpoint();
        if (staged.paths.empty()) break;
        geometry::LayerPolygons next;
        if (size_merged_impl(staged, -step, -step, mode, next, nullptr, nullptr, false, cancel) != SizeRefusal::Answered ||
            (!next.paths.empty() && !next.has_valid_topology())) {
            return false;
        }
        staged = std::move(next);
    }
    geometry::LayerPolygons rest;
    if (!sides[1].paths.empty() &&
        size_merged_impl(sides[1], -amount, -amount, mode, rest, nullptr, nullptr, false, cancel) != SizeRefusal::Answered) {
        return false;
    }
    if (staged.paths.empty()) {
        staged.topology_valid = true;
        staged.merge_normalized = true;
    }
    append_answer(staged, std::move(rest));
    staged.layer_key = merged.layer_key;
    out = std::move(staged);
    staged_shrinks.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// How many polygons (hull rings) a merged layer with topology holds.
size_t hull_count(const geometry::LayerPolygons& merged) {
    const size_t n = merged.paths.size();
    size_t hulls = 0;
    for (size_t k = 0; k < n; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k)) == k) ++hulls;
    }
    return hulls;
}

// A LARGE SHRINK IS ANSWERED IN BATCHES OF POLYGONS. A shrink's work is
// per polygon: each merged polygon is swept and unioned on its own (its
// rings travel together, MergePositiveEach), its answer lies inside it, and
// no polygon's answer touches another's -- so the polygons can be taken in
// any number of batches and the answers appended (append_answer), the same
// rows as at once. What the batches change is the transient: a shrink of
// N polygons at once holds N polygons' swept rings, owners, per-polygon
// clusters and union output at its peak, about 1 KB per polygon. On
// basilisk's Metal1 (10,273,794 merged polygons) the opening's first step,
// ``metal1_drw.sized(-0.15)`` of the M1.e wide-line rule, took 65.7 s and
// held 9.5 GiB above its answer at the peak (rss 3.0 -> 4.0 GiB, hwm 13.5
// GiB) -- the metal1 table's peak, and a part of the run's. In batches of
// kShrinkBatch polygons the transient is a batch's. Each batch is a full
// shrink of its own (boxes as boxes, polygons shrunk away dropped, the
// staged ladder where it applies), on a copy of its polygons' paths and
// renumbered owners; the copy is spent before the next batch is made.
// Only a shrink without a merged view is batched: a growth's rings are
// unioned together across polygons; a view is made by the whole union.
SizeRefusal shrink_in_batches(const geometry::LayerPolygons& merged, int64_t dx, int64_t dy,
                              CornerMode mode, size_t batch, geometry::LayerPolygons& out,
                              Cancellation cancel, bool extended_range) {
    cancel.checkpoint();
    const size_t n = merged.paths.size();
    const auto owner_of = [&](size_t k) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
    };
    // The hulls in path order, each ring filed under its hull: the rings
    // of hull h are rings[first[h] .. first[h + 1]).
    std::vector<int32_t> rank(n, -1);
    size_t hulls = 0;
    for (size_t k = 0; k < n; ++k) {
        if (owner_of(k) == k) rank[k] = static_cast<int32_t>(hulls++);
    }
    std::vector<uint32_t> first(hulls + 1, 0);
    for (size_t k = 0; k < n; ++k) ++first[static_cast<size_t>(rank[owner_of(k)]) + 1];
    for (size_t h = 0; h < hulls; ++h) first[h + 1] += first[h];
    std::vector<uint32_t> rings(n);
    {
        std::vector<uint32_t> next(first.begin(), first.end() - 1);
        for (size_t k = 0; k < n; ++k) rings[next[static_cast<size_t>(rank[owner_of(k)])]++] = static_cast<uint32_t>(k);
    }
    std::vector<int32_t>().swap(rank);
    out = geometry::LayerPolygons{};
    out.layer_key = merged.layer_key;
    out.topology_valid = true;
    out.merge_normalized = true;
    std::vector<int32_t> local(n, -1);  // a ring's index within its batch
    for (size_t from = 0; from < hulls; from += batch) {
        cancel.checkpoint();
        const size_t to = std::min(from + batch, hulls);
        const size_t begin = first[from];
        const size_t end = first[to];
        geometry::LayerPolygons part;
        part.layer_key = merged.layer_key;
        part.paths.reserve(end - begin);
        part.owner_idx.reserve(end - begin);
        part.parent_idx.reserve(end - begin);
        for (size_t i = begin; i < end; ++i) local[rings[i]] = static_cast<int32_t>(i - begin);
        for (size_t i = begin; i < end; ++i) {
            const size_t k = rings[i];
            const size_t owner = owner_of(k);
            part.paths.push_back(merged.paths[k]);
            part.owner_idx.push_back(local[owner]);
            part.parent_idx.push_back(owner == k ? -1 : local[owner]);
        }
        part.topology_valid = true;
        part.merge_normalized = merged.merge_normalized;
        geometry::LayerPolygons answer;
        const SizeRefusal why =
            size_merged_impl(part, dx, dy, mode, answer, nullptr, nullptr, true, cancel, extended_range);
        if (why != SizeRefusal::Answered) {
            out = geometry::LayerPolygons{};
            return why;
        }
        part = geometry::LayerPolygons{};  // spent
        append_answer(out, std::move(answer));
    }
    batched_shrinks.fetch_add(1, std::memory_order_relaxed);
    return SizeRefusal::Answered;
}

}  // namespace

bool set_staged_shrink(bool staged) {
    return staged_shrink.exchange(staged, std::memory_order_relaxed);
}

bool set_tight_growth_reach(bool tight) {
    return tight_growth_reach.exchange(tight, std::memory_order_relaxed);
}

uint64_t staged_shrinks_taken() {
    return staged_shrinks.load(std::memory_order_relaxed);
}

size_t set_shrink_batch(size_t polygons) {
    return shrink_batch.exchange(polygons, std::memory_order_relaxed);
}

uint64_t batched_shrinks_taken() {
    return batched_shrinks.load(std::memory_order_relaxed);
}

// Poll between sizing stages and delegate cancellation to the final union.
SizeRefusal size_merged_layer(const geometry::LayerPolygons& merged,
                              int64_t dx, int64_t dy, CornerMode mode,
                              geometry::LayerPolygons& out,
                              geometry::LayerPolygons* merged_view, bool* view_differs, Cancellation cancel) {
    return size_merged_impl(merged, dx, dy, mode, out, merged_view, view_differs, true, cancel);
}

namespace {

// Carry cancellation through contour batches, shrink stages, and exact union.
SizeRefusal size_merged_impl(const geometry::LayerPolygons& merged, int64_t dx, int64_t dy, CornerMode mode,
                             geometry::LayerPolygons& out, geometry::LayerPolygons* merged_view,
                             bool* view_differs, bool may_stage, Cancellation cancel,
                             bool extended_range) {
    cancel.checkpoint();
    if (view_differs != nullptr) *view_differs = false;
    if ((dx > 0 && dy < 0) || (dx < 0 && dy > 0)) return SizeRefusal::MixedSigns;
    // THE RANGE. Default callers keep the int32 gate. The extended entry
    // uses the proven cubic-product envelope below. Every constructed point
    // must stay in the selected range. No constructed point lies farther
    // from its vertex than sqrt(1 + 10^2) < 11 offsets (the no_limit miter),
    // and that holds for a SHRINK as well: its rings are built the same way
    // on the reversed contours, so a corner at a concave vertex puts a miter
    // up to that far INTO the material -- and through a part thinner than
    // that, out past its far side. So the budget is the larger offset of
    // either sign; the offsets are bounded first, so the products below
    // cannot overflow (nor can negating an offset).
    // A crossing's largest exact term is cubic in coordinates. Reserve
    // two bits per factor for differences and sums, and stay below the
    // double mantissa so constructed integer vertices remain representable.
    constexpr int safe_bits = std::min(std::numeric_limits<Wide>::digits / 3 - 2,
                                       std::numeric_limits<double>::digits - 2);
    const int64_t kHi = extended_range ? (int64_t{1} << safe_bits) - 1
                                     : std::numeric_limits<int32_t>::max();
    const int64_t kLo = -kHi - 1;
    const int64_t kLargestOffset = kHi / 16;
    if (dx > kLargestOffset || dx < -kLargestOffset || dy > kLargestOffset || dy < -kLargestOffset) {
        return SizeRefusal::CoordinateRange;
    }
    const int64_t offset_budget = 11 * std::max(std::llabs(dx), std::llabs(dy)) + 2;
    if (!within(merged, kLo + offset_budget, kHi - offset_budget)) {
        return SizeRefusal::CoordinateRange;
    }
    // THE MODE HOLDS FOR EVERY OFFSET, anisotropic ones too: a cut corner
    // runs on by the mode's k times the edge's own offset (KLayout 0.30.9
    // twins of boxes, L-, U- and comb shapes, triangles and curves at
    // (100, 40), (-60, -25), (-37, -50) and both axes swapped).
    const double reach = reach_of(mode);

    out = geometry::LayerPolygons{};
    out.layer_key = merged.layer_key;
    if (dx == 0 && dy == 0) {
        // d = 0 is the merge, and the receiver is merged already.
        out = merged;
        return SizeRefusal::Answered;
    }
    const bool shrink = dx < 0 || dy < 0;
    // A LARGE SHRINK IS TAKEN IN BATCHES OF POLYGONS (shrink_in_batches);
    // the batches themselves come back here, each holding at most the batch's
    // polygons (counted as hulls: a polygon's holes are rings of their own).
    const size_t batch = shrink_batch.load(std::memory_order_relaxed);
    if (shrink && may_stage && merged_view == nullptr && batch > 0 && merged.paths.size() > batch &&
        merged.has_valid_topology() && hull_count(merged) > batch) {
        return shrink_in_batches(merged, dx, dy, mode, batch, out, cancel, extended_range);
    }
    SweepRules rules;
    rules.dx = static_cast<double>(std::llabs(dx));
    rules.dy = static_cast<double>(std::llabs(dy));
    rules.diagonal = static_cast<double>(std::llround(rules.dx / kSqrt2));
    rules.reach = reach;
    rules.isotropic = dx == dy;
    // THE STRAIGHT BAND'S POINT, as the stored KLayout 0.30.9 answers have
    // it (twin_roof.py): the moved end of the edge that ENTERS the vertex
    // when the contour is walked with the material on its right. A shrink
    // walks its reversed contours that way, so it keeps the entering edge's
    // end; a growth walks the other way and keeps the leaving edge's.
    rules.keep_incoming = shrink;
    rules.shortcuts = shrink;
    rules.mode = mode;

    // BOXES ARE SIZED AS BOXES (rows_sized_as_boxes): each is its own
    // answer -- moved corners, or nothing -- so it gets no swept ring and
    // no part in a union, which is where a sizing spends its memory (597 B
    // per box at the peak for 2,053,530 boxes shrunk to nothing, 22 B here).
    // Every other row takes the swept path, and the union keeps the boxes'
    // answers in their places (exact_boolean_split's `answered`).
    const size_t n = merged.paths.size();
    const std::vector<uint8_t> boxed =
        rows_sized_as_boxes(merged, dx, dy, rules.mode, shrink, growth_reach(dx, dy, mode, offset_budget));
    // AND A SHRINK DROPS THE POLYGONS IT REMOVES WHOLE (polygons_shrunk_away)
    // before any ring is swept: on basilisk's Metal1 (10.3 M merged polygons,
    // all but one at most 35 um on their shorter side) shrunk by 17.5 um the
    // swept rings and their unions took 184 s and +4.9 GB at the peak for an
    // empty answer; with the drop, 0.4 s and nothing added (laptop, 12
    // threads).
    const std::vector<uint8_t> gone =
        shrink ? polygons_shrunk_away(merged, std::llabs(dx), std::llabs(dy)) : std::vector<uint8_t>{};
    // AND A LARGE ONE OF RECTILINEAR POLYGONS IS TAKEN IN STEPS
    // (shrink_in_stages); the stages themselves are one-step shrinks. Both
    // callers pass no merged view, and the steps make none.
    if (shrink && may_stage && dx == dy && merged_view == nullptr &&
        shrink_in_stages(merged, gone, boxed, -dx, mode, out, cancel)) {
        return SizeRefusal::Answered;
    }

    cancel.checkpoint();
    // THE REFERENCE'S CONTOURS FOR A SLOPED GROWTH (kl_sized_ring): every
    // polygon of a growth with a sloped edge on any of its rings is sized as
    // the reference sizes it and merged on its own first (below); a
    // rectilinear polygon keeps its swept ring, which is the reference's
    // answer already (its moved edges cross on grid points: nothing to
    // round). The polygons are the rings' owners; without them the swept
    // path stands for every ring.
    const bool kl_growth = !shrink && merged.has_valid_topology();
    std::vector<uint8_t> kl_polygon;  // per path: its polygon takes the reference's contours
    size_t kl_paths = 0;
    if (kl_growth) {
        kl_polygon.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            if (!is_rectilinear(merged.paths[k])) {
                kl_polygon[static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k))] = 1;
            }
        }
        for (size_t k = 0; k < n; ++k) {
            kl_polygon[k] = kl_polygon[static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k))];
            kl_paths += kl_polygon[k];
        }
    }
    // One swept ring per contour, independent of each other; for a box,
    // its answer; none for a polygon the shrink removes whole.
    Paths64 rings(n);
#pragma omp parallel for schedule(dynamic, 256) if (n > 4096)
    for (size_t k = 0; k < n; ++k) {
        if (cancel.stopped()) continue;
        if (!gone.empty() && gone[k] != 0) continue;
        GridBox box;
        if (!boxed.empty() && boxed[k] != 0 && as_box(merged.paths[k], box)) {
            sized_box(box, dx, dy, rings[k]);
            continue;
        }
        if (kl_paths != 0 && kl_polygon[k] != 0) {
            const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
            kl_sized_ring(merged.paths[k], owner != k, dx, dy, mode, rings[k]);
            continue;
        }
        const Path64 vertices = distinct_vertices(merged.paths[k]);
        if (vertices.size() < 3) continue;
        // A RECTILINEAR CONTOUR KEEPS ITS CONCAVE SHORTCUTS in a growth too:
        // its moved edges are axis-parallel, so a concave joint's crossing is
        // a grid point and the shortcut covers exactly what the loop's union
        // would -- the 1.2.0 sizer's ring (flat/src/bridge/sizer.cpp at
        // 7e98fa4d, which took shortcuts in every sweep). Only a contour with
        // a sloped edge keeps every loop for the noding below.
        if (!shrink && !rules.shortcuts && is_rectilinear(vertices)) {
            SweepRules with_shortcuts = rules;
            with_shortcuts.shortcuts = true;
            sweep_contour(vertices, with_shortcuts, shrink, rings[k]);
        } else {
            sweep_contour(vertices, rules, shrink, rings[k]);
        }
    }

    cancel.checkpoint();
    // A GROWTH'S LOOPS ARE SETTLED ON THE GRID before the union (see
    // node_on_pixels); a shrink keeps its shortcuts and per-polygon unions.
    // Only where some ring was swept: a layer of boxes has no loop to settle.
    // And only where some swept ring has a sloped edge: axis-parallel edges
    // cross on grid points, and a grid point in an axis-parallel edge's pixel
    // lies on the edge, so noding them would only add vertices the union
    // drops again. Measured on GF180 caravel_1800c979 (deep, server):
    // `ngate.sized(0.32)` of the pplus table, rectilinear, took 8.2 s with
    // the noding against 1.2.0's 3.4 s without it.
    const auto sloped = [](const Path64& ring) {
        for (size_t i = 0; i < ring.size(); ++i) {
            const Point64& a = ring[i];
            const Point64& b = ring[(i + 1) % ring.size()];
            if (a.x != b.x && a.y != b.y) return true;
        }
        return false;
    };
    // The reference's contours are never noded: their polygon's own merge
    // settles them as the reference's does.
    bool swept_sloped = false;
    for (size_t k = 0; k < n && !swept_sloped; ++k) {
        swept_sloped = (kl_paths == 0 || kl_polygon[k] == 0) && sloped(rings[k]);
    }
    if (!shrink && (boxed.empty() || std::any_of(boxed.begin(), boxed.end(), [](uint8_t b) { return b == 0; })) &&
        swept_sloped) {
        node_on_pixels(rings, cancel);
    }
    cancel.checkpoint();
    // THE RINGS OF ONE POLYGON TRAVEL TOGETHER into the union: each ring is
    // owned by its source polygon's hull ring, so the union's clustering
    // takes a polygon as its unit, as it does for any merged operand.
    // Rings that came out empty are dropped and the owners renumbered.
    std::vector<int32_t> renumbered(n, -1);
    geometry::LayerPolygons swept;
    swept.layer_key = merged.layer_key;
    std::vector<uint8_t> answered;  // per swept path: a box's answer
    size_t kept = 0;
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        kept += rings[k].size() >= 3 ? 1 : 0;
    }
    swept.paths.reserve(kept);
    if (!boxed.empty()) answered.reserve(kept);
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        if (rings[k].size() < 3) continue;
        renumbered[k] = static_cast<int32_t>(swept.paths.size());
        swept.paths.push_back(std::move(rings[k]));
        if (!boxed.empty()) answered.push_back(boxed[k]);
    }
    Paths64().swap(rings);
    if (merged.has_valid_topology()) {
        bool complete = true;
        for (size_t k = 0; k < n; ++k) {
            if ((k & 16383) == 0) cancel.checkpoint();
            if (renumbered[k] < 0) continue;
            const auto owner = static_cast<size_t>(
                geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
            const int32_t mine = renumbered[k];
            const int32_t theirs = renumbered[owner];
            if (theirs < 0) {
                complete = false;  // the hull's ring vanished: let every ring stand alone
                break;
            }
            swept.owner_idx.push_back(theirs);
            swept.parent_idx.push_back(theirs == mine ? -1 : theirs);
        }
        swept.topology_valid = complete;
        if (!complete) {
            swept.owner_idx.clear();
            swept.parent_idx.clear();
        }
    }
    // A SHRINK IS UNIONED POLYGON BY POLYGON. Every polygon's rings wind
    // [x in it] - (its inward cover), and an inward strip of a part thinner
    // than |d| leaves its polygon: summed with a neighbour's rings, it would
    // cut into the neighbour where the neighbour's own corner (a diamond or
    // octagon cut at a concave vertex) keeps material within |d| of its
    // boundary. The specification sizes each merged polygon on its own, and
    // a shrink's answers lie inside disjoint polygons, so separate unions
    // are the answer and need no merge between them. A growth's rings wind
    // non-negatively per polygon, so one positive union of all of them is
    // the union of the polygons' answers.
    //
    // A shrink therefore NEEDS the rings' owners. Without them (an input
    // without topology, or a polygon whose hull ring came out empty) the
    // only union left is the clustered one, which can cut a neighbour as
    // described above -- so the sizing is refused, counted, rather than
    // answered wrong; the caller takes another path or refuses the call. No
    // route input is known
    // to reach this: the route's merged regions carry topology, and a hull
    // of three distinct vertices always sweeps to a ring.
    if (shrink && !swept.topology_valid) {
        out = geometry::LayerPolygons{};
        return SizeRefusal::ShrinkWithoutOwners;
    }
    const ExactOp op = shrink ? ExactOp::MergePositiveEach : ExactOp::MergePositive;
    if (!answered.empty() && swept.topology_valid &&
        std::all_of(answered.begin(), answered.end(), [](uint8_t a) { return a != 0; })) {
        // ONLY BOXES ARE LEFT: they are the answer as they stand, each its
        // own polygon and merged view, so they are moved into it, not copied.
        out = std::move(swept);
        out.topology_valid = true;
        out.merge_normalized = true;
        return SizeRefusal::Answered;
    }
    if (kl_paths != 0 && swept.topology_valid) {
        // THE REFERENCE'S TWO MERGES: the reference-sized polygons merged
        // one by one (its SizingPolygonFilter), then everything together.
        // The swept rings of the rectilinear polygons and the boxes' answers
        // join the second merge as they are.
        const size_t m = swept.paths.size();
        std::vector<uint8_t> kl_path(m, 0);
        for (size_t k = 0; k < n; ++k) {
            if (renumbered[k] >= 0 && kl_polygon[k] != 0) kl_path[static_cast<size_t>(renumbered[k])] = 1;
        }
        geometry::LayerPolygons each, rest;
        each.layer_key = rest.layer_key = merged.layer_key;
        std::vector<int32_t> part_index(m, -1);
        std::vector<uint8_t> rest_answered;
        for (size_t i = 0; i < m; ++i) {
            geometry::LayerPolygons& part = kl_path[i] != 0 ? each : rest;
            part_index[i] = static_cast<int32_t>(part.paths.size());
            part.paths.push_back(std::move(swept.paths[i]));
            if (kl_path[i] == 0 && !answered.empty()) rest_answered.push_back(answered[i]);
        }
        for (size_t i = 0; i < m; ++i) {
            geometry::LayerPolygons& part = kl_path[i] != 0 ? each : rest;
            const int32_t owner = part_index[static_cast<size_t>(swept.owner_idx[i])];
            part.owner_idx.push_back(owner);
            part.parent_idx.push_back(owner == part_index[i] ? -1 : owner);
        }
        each.topology_valid = rest.topology_valid = true;
        Paths64().swap(swept.paths);
        geometry::LayerPolygons merged_each =
            exact_boolean_split(each, nullptr, ExactOp::MergePositiveEach, merged.layer_key, nullptr, nullptr, nullptr, cancel);
        each = geometry::LayerPolygons{};
        append_answer(rest, std::move(merged_each));
        if (!rest_answered.empty()) rest_answered.resize(rest.paths.size(), 0);
        out = exact_boolean_split(rest, nullptr, ExactOp::MergePositive, merged.layer_key, merged_view, view_differs,
                                  rest_answered.empty() ? nullptr : &rest_answered, cancel);
        return SizeRefusal::Answered;
    }
    out = exact_boolean_split(swept, nullptr, op, merged.layer_key, merged_view, view_differs,
                              answered.empty() ? nullptr : &answered, cancel);
    return SizeRefusal::Answered;
}

}  // namespace

// Keep the original entry's range gate for existing route and direct callers.
std::unique_ptr<api::PolygonSet> sized_exact(api::PolygonSet& set, int64_t dx, int64_t dy,
                                             int32_t mode, int32_t* refusal, Cancellation cancel) {
    return sized_exact(set, dx, dy, mode, refusal, cancel, false);
}

// Carry the attempt token through native contour and merge stages.
std::unique_ptr<api::PolygonSet> sized_exact(api::PolygonSet& set, int64_t dx, int64_t dy,
                                             int32_t mode, int32_t* refusal, Cancellation cancel,
                                             bool extended_range) {
    cancel.checkpoint();
    if (mode < 0 || mode > static_cast<int32_t>(CornerMode::NoLimit)) {
        throw std::invalid_argument("sized: unknown corner mode");
    }
    const geometry::LayerPolygons& data = set.get_data();
    geometry::LayerPolygons answer;
    // No merged view: a sizing's rows ARE its merged answer -- the product
    // reads results kissing at a point as two rows ever after, as KLayout's
    // sizing answers them (test_cmd_merged_semantics).
    const SizeRefusal why =
        size_merged_impl(data, dx, dy, static_cast<CornerMode>(mode), answer, nullptr, nullptr,
                         true, cancel, extended_range);
    if (refusal != nullptr) *refusal = static_cast<int32_t>(why);
    if (why != SizeRefusal::Answered) return nullptr;
    auto out = std::make_unique<api::PolygonSet>(std::move(answer));
    out->set_derived_layer(true);
    return out;
}

namespace {

// A frame of the deep sizing: which cell, and its rings as a run of the
// stream's ring order sorted by frame.
struct FrameRun {
    int64_t frame = 0;
    size_t first = 0;  // position of its first ring in the sorted order
    size_t count = 0;  // how many rings it holds
};

// A frame holding more rings than this is sized alone, its merge and union
// spreading over the threads (they go parallel past 2,048 items); smaller
// frames are sized side by side, one frame per thread.
constexpr size_t kFrameSizedAlone = 2048;

// Sizes ONE frame of a ring stream: the rings `rings[0 .. count)` (indices
// into the stream, ascending) are merged together, sized and exported into
// `answer` in the product's convention. They are read where they lie when
// they are back to back in the stream (the halo grouping lists each group's
// rings together, so a frame holding one group always is) and gathered
// into one frame-local copy otherwise. Returns the sizing's refusal,
// Answered when it answered.
template <typename Coord>
SizeRefusal size_one_frame(const RingSpans<Coord>& stream, const std::vector<uint64_t>& ring_start,
                           const size_t* rings, size_t count, int64_t dx, int64_t dy,
                           CornerMode mode, uint32_t layer_key, RingStream& answer) {
    bool back_to_back = true;
    for (size_t k = 1; k < count && back_to_back; ++k) {
        back_to_back = rings[k] == rings[k - 1] + 1;
    }
    std::vector<Coord> gathered_x;
    std::vector<Coord> gathered_y;
    std::vector<int64_t> gathered_sizes;
    RingSpans<Coord> spans;
    spans.ring_count = count;
    spans.clockwise = false;
    if (back_to_back) {
        const uint64_t first_vertex = ring_start[rings[0]];
        spans.x = stream.x + first_vertex;
        spans.y = stream.y + first_vertex;
        spans.sizes = stream.sizes + rings[0];
        spans.vertex_count = ring_start[rings[0] + count] - first_vertex;
    } else {
        uint64_t vertices = 0;
        for (size_t k = 0; k < count; ++k) vertices += static_cast<uint64_t>(stream.sizes[rings[k]]);
        gathered_x.reserve(vertices);
        gathered_y.reserve(vertices);
        gathered_sizes.reserve(count);
        for (size_t k = 0; k < count; ++k) {
            const uint64_t from = ring_start[rings[k]];
            const uint64_t to = ring_start[rings[k] + 1];
            gathered_x.insert(gathered_x.end(), stream.x + from, stream.x + to);
            gathered_y.insert(gathered_y.end(), stream.y + from, stream.y + to);
            gathered_sizes.push_back(stream.sizes[rings[k]]);
        }
        spans.x = gathered_x.data();
        spans.y = gathered_y.data();
        spans.sizes = gathered_sizes.data();
        spans.vertex_count = vertices;
    }
    geometry::LayerPolygons merged = exact_merge_spans(spans, layer_key);
    std::vector<Coord>().swap(gathered_x);  // the copy is spent once merged
    std::vector<Coord>().swap(gathered_y);
    geometry::LayerPolygons sized;
    const SizeRefusal why = size_merged_layer(merged, dx, dy, mode, sized, nullptr, nullptr);
    if (why != SizeRefusal::Answered) return why;
    merged = geometry::LayerPolygons{};
    rings_from_layer_polygons(sized, answer);
    return SizeRefusal::Answered;
}

// sized_rings_per_frame at either coordinate width (see sizer.hpp).
template <typename Coord>
int32_t size_stream_per_frame(uint32_t layer_key, const Coord* x, const Coord* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
                              std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames) {
    if (mode < 0 || mode > static_cast<int32_t>(CornerMode::NoLimit)) {
        throw std::invalid_argument("sized: unknown corner mode");
    }
    answers.clear();
    answer_frames.clear();
    // WHERE EACH RING STARTS, and the check that the sizes tile the columns
    // exactly: every later read trusts these offsets.
    std::vector<uint64_t> ring_start(ring_count + 1, 0);
    for (size_t r = 0; r < ring_count; ++r) {
        if (sizes[r] < 0 || static_cast<uint64_t>(sizes[r]) > vertex_count - ring_start[r]) {
            throw std::invalid_argument("sized per frame: the ring sizes overrun the vertex columns");
        }
        ring_start[r + 1] = ring_start[r] + static_cast<uint64_t>(sizes[r]);
    }
    if (ring_start[ring_count] != vertex_count) {
        throw std::invalid_argument("sized per frame: the ring sizes do not add up to the vertex count");
    }
    RingSpans<Coord> stream;
    stream.x = x;
    stream.y = y;
    stream.sizes = sizes;
    stream.ring_count = ring_count;
    stream.vertex_count = vertex_count;

    // THE RINGS BY FRAME. A stable sort keeps each frame's rings in stream
    // order (ascending indices), so a group listed together stays back to
    // back, which is what lets size_one_frame read it in place.
    std::vector<size_t> order(ring_count);
    for (size_t r = 0; r < ring_count; ++r) order[r] = r;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return ring_frame[a] < ring_frame[b]; });
    std::vector<FrameRun> frames;
    for (size_t k = 0; k < ring_count; ++k) {
        if (frames.empty() || frames.back().frame != ring_frame[order[k]]) {
            frames.push_back(FrameRun{ring_frame[order[k]], k, 0});
        }
        ++frames.back().count;
    }

    answers.resize(frames.size());
    std::vector<int32_t> refusals(frames.size(), 0);
    const auto corner = static_cast<CornerMode>(mode);
    auto size_frame = [&](size_t f) {
        const FrameRun& run = frames[f];
        refusals[f] = static_cast<int32_t>(size_one_frame(stream, ring_start, order.data() + run.first,
                                                          run.count, dx, dy, corner, layer_key,
                                                          answers[f]));
    };
    // THE BIG FRAMES ONE AFTER ANOTHER, each spreading its own merge and
    // union over the threads; the small ones side by side, a frame per
    // thread (their inner loops stay serial inside this parallel loop).
    std::vector<size_t> side_by_side;
    for (size_t f = 0; f < frames.size(); ++f) {
        if (frames[f].count > kFrameSizedAlone) {
            size_frame(f);
        } else {
            side_by_side.push_back(f);
        }
    }
    std::exception_ptr failure;
    const auto n_small = static_cast<int64_t>(side_by_side.size());
#pragma omp parallel for schedule(dynamic, 1) if (n_small > 1)
    for (int64_t i = 0; i < n_small; ++i) {
        try {
            size_frame(side_by_side[static_cast<size_t>(i)]);
        } catch (...) {
#pragma omp critical(davinci_bridge_sized_frame_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    for (int32_t why : refusals) {
        if (why != 0) {
            answers.clear();
            return why;
        }
    }
    // The answers stay per frame: the caller copies each into its own
    // columns and frees it, so the answer never exists twice whole here.
    answer_frames.reserve(frames.size());
    for (const FrameRun& run : frames) answer_frames.push_back(run.frame);
    return 0;
}

}  // namespace

int32_t sized_rings_per_frame(uint32_t layer_key, const int32_t* x, const int32_t* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
                              std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames) {
    return size_stream_per_frame(layer_key, x, y, sizes, ring_count, vertex_count, ring_frame, dx, dy,
                                 mode, answers, answer_frames);
}

int32_t sized_rings_per_frame(uint32_t layer_key, const int64_t* x, const int64_t* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
                              std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames) {
    return size_stream_per_frame(layer_key, x, y, sizes, ring_count, vertex_count, ring_frame, dx, dy,
                                 mode, answers, answer_frames);
}

}  // namespace davinci::bridge
