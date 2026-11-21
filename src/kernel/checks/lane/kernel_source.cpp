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

// THE DEVICE LANE'S KERNELS, as OpenCL C source built at run time (lane/driver.cpp).
//
// What runs on the device for one self-pool distance check (space, isolated):
//   lane_owners  -- the polygon of every edge (a binary search in the polygon offsets);
//   lane_pairs   -- one work-item per edge: its candidate partners from the edge grid,
//                   the pipeline's counting rules, then the pair rules (find_marker);
//   lane_shields -- one work-item per marker: the shields the CPU pipeline would offer
//                   (every edge of the subject's pool whose box meets the marker's box),
//                   and the shielding verdicts.
//
// THE PAIR RULES HERE ARE A SECOND IMPLEMENTATION of checks/pair_rules.hpp's contract,
// step for step the same decisions as the CPU implementation, with a device's arithmetic:
//   - the lane runs only while every coordinate and the rule distance lie inside +-2^29
//     (lane/driver.cpp checks it). A coordinate difference then stays below 2^30, a dot
//     or cross product of two differences below 2^61, and every such value -- and every
//     sum the rules form of two or three of them -- fits a 64-bit `long` exactly. OpenCL
//     C has no 128-bit integer, and none is needed for those values;
//   - the few values that do need more than 64 bits -- a product of two such products
//     inside an exact comparison, the discriminant of a disk crossing, a fraction's
//     numerator times a direction -- are formed exactly as two 64-bit limbs (`Wide`,
//     `UWide`, built from mul_hi);
//   - the CPU rules use long double in four places (an irrational parameter along an
//     edge, its rounding to the grid, the edge length under a sloped threshold, the
//     cosine of a general angle limit). Here those are float64 values that carry an error
//     bound (no fused multiply-add: FP_CONTRACT is off, so every bound holds). When a
//     decision taken on such a value lies within four times its bound of the decision's
//     boundary, the pair is UNSURE: the device does not answer it, and the whole subject
//     polygon is handed back to the CPU pipeline. Outside the margin the float64 decision
//     is the true one, and so is the CPU's, whose own error is smaller.
// So every answer the device gives is the CPU rules' answer, and the uncommon ones are the
// CPU's own. The equality tests (testing/unit/test_cpplane.py) hold the two to each other.
//
// The host defines LANE_COUNTER64 to 1 when the device has 64-bit global atomics (the
// marker counter is then 64-bit; else a 32-bit counter that saturates, and the host
// declines a check whose count reached the top).

namespace davinci::checks::lane {

extern const char kSharedKernelSource[];
extern const char kLaneKernelSource[];

// Integer counters, grid coordinates and scans shared by both operation programs.
const char kSharedKernelSource[] = R"SHARED(
#if LANE_COUNTER64
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
typedef ulong counter_t;
#define COUNTER_NEXT(p) atom_inc((volatile __global ulong*)(p))
#else
typedef uint counter_t;
// A 32-bit counter that stops at its largest value instead of wrapping (the host then
// declines the check): compare-and-swap, so it never passes 0xFFFFFFFF.
uint counter_next32(volatile __global uint* counter) {
    uint seen = *counter;
    while (seen != 0xFFFFFFFFu) {
        const uint before = atomic_cmpxchg(counter, seen, seen + 1u);
        if (before == seen) {
            return seen;
        }
        seen = before;
    }
    return seen;
}
#define COUNTER_NEXT(p) counter_next32((volatile __global uint*)(p))
#endif

// The clamped cell of coordinate v along an axis (the host keeps v - origin inside int).
int cell_of(long v, long origin, int cs, int cells) {
    const int offset = (int)(v - origin);
    int q = offset / cs;
    if (offset % cs < 0) {
        --q;
    }
    return clamp(q, 0, cells - 1);
}

// The inclusive scan of a work-group's share of `values` (n of them) in local memory, in
// place; the group's total goes to block_sums[group].
__kernel void lane_scan_blocks(__global int* values, __global int* block_sums, const long n, __local int* scratch) {
    const long g = get_global_id(0);
    const int lid = (int)get_local_id(0);
    const int size = (int)get_local_size(0);
    scratch[lid] = g < n ? values[g] : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset = 1; offset < size; offset <<= 1) {
        const int below = lid >= offset ? scratch[lid - offset] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        scratch[lid] += below;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (g < n) {
        values[g] = scratch[lid];
    }
    if (lid == size - 1) {
        block_sums[get_group_id(0)] = scratch[lid];
    }
}

// ONE work-group: the block sums turned into their exclusive prefix (each block's offset),
// a chunk of the group's size at a time with a running carry.
__kernel void lane_scan_sums(__global int* block_sums, const long blocks, __local int* scratch) {
    const int lid = (int)get_local_id(0);
    const int size = (int)get_local_size(0);
    int carry = 0;
    for (long base = 0; base < blocks; base += size) {
        const long k = base + lid;
        const int own = k < blocks ? block_sums[k] : 0;
        scratch[lid] = own;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int offset = 1; offset < size; offset <<= 1) {
            const int below = lid >= offset ? scratch[lid - offset] : 0;
            barrier(CLK_LOCAL_MEM_FENCE);
            scratch[lid] += below;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (k < blocks) {
            block_sums[k] = carry + scratch[lid] - own;
        }
        const int total = scratch[size - 1];
        barrier(CLK_LOCAL_MEM_FENCE);
        carry += total;
    }
}

// Each block's offset added to its scanned values (launched with lane_scan_blocks' groups).
__kernel void lane_scan_add(__global int* values, __global const int* block_sums, const long n) {
    const long g = get_global_id(0);
    if (g < n) {
        values[g] += block_sums[get_group_id(0)];
    }
}

)SHARED";

const char kLaneKernelSource[] = R"LANE(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
// ------------------------------------------------------------------ the launch parameters
// Every field is 8 bytes: the host's struct (lane/driver.cpp, LaneParams) has the same layout.
typedef struct {
    long n_edges, n_polys, capacity, n_records;
    long gx0, gy0, cs, nx, ny;
    long distance;      // the pair rules' d in dbu (a "<=" check already added one)
    long first_faces, second_faces, metric, zero_distance, angle_test;
    long min_projection, max_projection, whole_edges, different_polygons, with_shielding;
    long rule_reach;    // the rule value in whole dbu: the reach of a subject's scan set
    double cosine_limit;
} LaneParams;

typedef struct { long x, y; } Point;
typedef struct { long x, y; } Vec;
typedef struct { Point start, end; } Segment;
typedef struct { long x1, y1, x2, y2; } Edge;
typedef struct { Edge first, second; } Marker;

#define FACES_MATERIAL 0
#define METRIC_EUCLIDEAN 0
#define METRIC_SQUARE 1
#define METRIC_PROJECTION 2
#define ZD_NEVER 0
#define ZD_OVERLAPPING 1
#define ZD_COLLINEAR 2
#define ZD_TOUCHING 3
#define ZD_ALWAYS 4
#define ANGLE_NEVER 0
#define ANGLE_45 1
#define ANGLE_90 2
#define ANGLE_135 3
#define ANGLE_180 4
#define ANGLE_COSINE 5

// The rules of one check as a work-item reads them.
typedef struct {
    int first_faces, second_faces, metric, zero_distance, angle_test;
    long distance, min_projection, max_projection;
    int whole_edges;
    double cosine_limit;
} Query;

// Relative error of one float64 rounding, with headroom.
#define ULP 2.3e-16
// How many error bounds a float64 decision must clear before the device trusts it.
#define MARGIN 4.0
// The most whole steps an estimate-and-correct loop may take before the pair is unsure
// (inside the window one or two suffice).
#define MAX_STEPS 64

// ------------------------------------------------------------------ 128-bit values

// An unsigned 128-bit value as two limbs.
typedef struct { ulong lo, hi; } UWide;
// A signed 128-bit value, two's complement, as two limbs.
typedef struct { ulong lo; long hi; } Wide;

// a * b, exactly.
UWide uwide_product(ulong a, ulong b) { UWide r; r.lo = a * b; r.hi = mul_hi(a, b); return r; }

// a as a 128-bit value.
UWide uwide_of(ulong a) { UWide r; r.lo = a; r.hi = 0; return r; }

// -1, 0 or 1 as a is below, equal to or above b.
int uwide_order(UWide a, UWide b) {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}

// a + b (the caller keeps the sum below 2^128).
UWide uwide_sum(UWide a, UWide b) {
    UWide r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1UL : 0UL);
    return r;
}

// a - b for a >= b.
UWide uwide_difference(UWide a, UWide b) {
    UWide r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1UL : 0UL);
    return r;
}

// 2a (the caller keeps a below 2^127).
UWide uwide_twice(UWide a) { UWide r; r.hi = (a.hi << 1) | (a.lo >> 63); r.lo = a.lo << 1; return r; }

// One rounding of each limb, then one of the sum.
double uwide_to_double(UWide a) { return (double)a.hi * 18446744073709551616.0 + (double)a.lo; }

// a * b, signed, exactly.
Wide wide_product(long a, long b) { Wide r; r.lo = (ulong)a * (ulong)b; r.hi = mul_hi(a, b); return r; }

// a - b, signed (the caller keeps it inside 128 bits).
Wide wide_difference(Wide a, Wide b) {
    Wide r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1L : 0L);
    return r;
}

// -1, 0 or 1: the sign of a.
int wide_sign(Wide a) { return a.hi < 0 ? -1 : ((a.hi | (long)a.lo) == 0 ? 0 : 1); }

// |a| as an unsigned value.
UWide wide_magnitude(Wide a) {
    UWide r;
    if (a.hi >= 0) {
        r.lo = a.lo;
        r.hi = (ulong)a.hi;
        return r;
    }
    r.lo = ~a.lo + 1UL;
    r.hi = ~(ulong)a.hi + (r.lo == 0 ? 1UL : 0UL);
    return r;
}

// ------------------------------------------------------------------ exact arithmetic

// -1, 0 or 1: the sign of v.
int sign_of(long v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }

// |v| as an unsigned value (exact also for the most negative long).
ulong magnitude_of(long v) { return v < 0 ? 0UL - (ulong)v : (ulong)v; }

// The sign of a*b - c*e, exactly (each product formed in 128 bits).
int compare_products(long a, long b, long c, long e) {
    const int left = sign_of(a) * sign_of(b);
    const int right = sign_of(c) * sign_of(e);
    if (left != right) {
        return left < right ? -1 : 1;
    }
    if (left == 0) {
        return 0;
    }
    const int by_size = uwide_order(uwide_product(magnitude_of(a), magnitude_of(b)),
                                    uwide_product(magnitude_of(c), magnitude_of(e)));
    return left > 0 ? by_size : -by_size;
}

// floor(sqrt(n)) of a 64-bit value below 2^62, exactly: a float64 estimate, then unit
// corrections (the root is below 2^31, so its square never overflows).
ulong root_of(ulong n) {
    ulong root = (ulong)sqrt((double)n);
    while (root > 0 && root * root > n) {
        --root;
    }
    while ((root + 1) * (root + 1) <= n) {
        ++root;
    }
    return root;
}

// floor(sqrt(n)) of a 128-bit value below 2^126, exactly: a float64 estimate, one Newton
// step, then unit corrections; `unsure` set if the corrections do not settle.
ulong wide_root_of(UWide n, bool* unsure) {
    if (n.hi == 0 && n.lo == 0) {
        return 0;
    }
    ulong root = (ulong)sqrt(uwide_to_double(n));
    if (root > 0) {
        const UWide square = uwide_product(root, root);
        const double excess = uwide_order(n, square) >= 0 ? uwide_to_double(uwide_difference(n, square))
                                                          : -uwide_to_double(uwide_difference(square, n));
        const long step = convert_long(round(excess / (2.0 * (double)root)));
        root = (ulong)((long)root + step);
    }
    int steps = 0;
    while (root > 0 && uwide_order(uwide_product(root, root), n) > 0 && steps < MAX_STEPS) {
        --root;
        ++steps;
    }
    while (uwide_order(uwide_product(root + 1, root + 1), n) <= 0 && steps < MAX_STEPS) {
        ++root;
        ++steps;
    }
    if (steps >= MAX_STEPS) {
        *unsure = true;
    }
    return root;
}

// floor(n / d) for d > 0 whose quotient is below 2^62: a float64 estimate corrected by
// whole steps; `unsure` set if the steps do not settle.
ulong wide_quotient(UWide n, ulong d, bool* unsure) {
    double estimate = uwide_to_double(n) / (double)d;
    estimate = estimate < 0.0 ? 0.0 : (estimate > 4.0e18 ? 4.0e18 : estimate);
    ulong q = (ulong)estimate;
    int steps = 0;
    while (q > 0 && uwide_order(uwide_product(q, d), n) > 0 && steps < MAX_STEPS) {
        --q;
        ++steps;
    }
    while (uwide_order(uwide_product(q + 1, d), n) <= 0 && steps < MAX_STEPS) {
        ++q;
        ++steps;
    }
    if (steps >= MAX_STEPS) {
        *unsure = true;
    }
    return q;
}

// numerator / denominator rounded to the nearest integer, an exact half away from zero.
// Precondition: 0 < denominator < 2^62.
long rounded_ratio(Wide numerator, long denominator, bool* unsure) {
    const UWide twice_numerator = uwide_twice(wide_magnitude(numerator));
    const ulong twice_denominator = 2UL * (ulong)denominator;
    const ulong q = wide_quotient(uwide_sum(twice_numerator, uwide_of((ulong)denominator)), twice_denominator, unsure);
    return wide_sign(numerator) >= 0 ? (long)q : -(long)q;
}

// ------------------------------------------------------------------ points and segments

// Whether p and q are the same grid point.
bool same_point(Point p, Point q) { return p.x == q.x && p.y == q.y; }

// q - p.
Vec vector_between(Point p, Point q) { Vec v; v.x = q.x - p.x; v.y = q.y - p.y; return v; }

// The segment's vector, start to end.
Vec direction_of(Segment s) { return vector_between(s.start, s.end); }

// v . w; exact while both vectors' components lie below 2^30 (inside the window).
long dot(Vec v, Vec w) { return v.x * w.x + v.y * w.y; }

// v x w (the z component); exact under the same bound as dot.
long cross(Vec v, Vec w) { return v.x * w.y - v.y * w.x; }

// The point (x, y).
Point point_xy(long x, long y) { Point p; p.x = x; p.y = y; return p; }

// An edge row as a segment from its first point to its second.
Segment segment_of(Edge e) { Segment s; s.start = point_xy(e.x1, e.y1); s.end = point_xy(e.x2, e.y2); return s; }

// The segment run the other way.
Segment reversed(Segment c) { Segment r; r.start = c.end; r.end = c.start; return r; }

// The edge as a segment oriented for the faces tested: as stored (material on the right)
// for FACES_MATERIAL, reversed otherwise.
Segment in_facing_orientation(Edge e, int faces) {
    const Segment s = segment_of(e);
    return faces == FACES_MATERIAL ? s : reversed(s);
}

// A part of a facing-oriented segment turned back into the stored edge's direction (the
// inverse of in_facing_orientation), as an edge row.
Edge in_source_direction(Segment part, int faces) {
    const Segment s = faces == FACES_MATERIAL ? part : reversed(part);
    Edge e;
    e.x1 = s.start.x; e.y1 = s.start.y; e.x2 = s.end.x; e.y2 = s.end.y;
    return e;
}

// ------------------------------------------------------------------ parameters along an edge

// A position along a segment: an exact fraction when rational, else a float64 value with
// an absolute error bound. An exact parameter carries no float64 value: one is formed only
// when it meets an inexact one (value_of), so the common, all-exact path never divides in
// float64 -- an operation many GPUs run at a small fraction of their integer rate.
typedef struct {
    double value;  // inexact only
    double error;  // inexact only
    long numerator;
    long denominator;
    bool exact;
} Parameter;

// The exact parameter numerator / denominator, kept with a positive denominator.
// Precondition: denominator != 0.
Parameter exact_parameter(long numerator, long denominator) {
    if (denominator < 0) {
        numerator = -numerator;
        denominator = -denominator;
    }
    Parameter p;
    p.numerator = numerator;
    p.denominator = denominator;
    p.value = 0.0;
    p.error = 0.0;
    p.exact = true;
    return p;
}

// The float64 value of a parameter (one division for an exact one).
double value_of(Parameter p) { return p.exact ? (double)p.numerator / (double)p.denominator : p.value; }

// The absolute error bound of `value` = value_of(p): that one division's for an exact
// parameter, the carried bound for an inexact one.
double error_of(Parameter p, double value) { return p.exact ? fabs(value) * 4.0 * ULP : p.error; }

// An inexact parameter: `value` with the error bound `error` plus its own rounding.
Parameter approximate_parameter(double value, double error) {
    Parameter p;
    p.value = value;
    p.error = error + fabs(value) * ULP;
    p.numerator = 0;
    p.denominator = 1;
    p.exact = false;
    return p;
}

// -1, 0 or 1 as p lies before, at or after q: exact for two fractions; by value otherwise,
// unsure when the two values lie within their error margins of each other.
int compare_parameters(Parameter p, Parameter q, bool* unsure) {
    if (p.exact && q.exact) {
        return compare_products(p.numerator, q.denominator, q.numerator, p.denominator);
    }
    const double pv = value_of(p), qv = value_of(q);
    if (fabs(pv - qv) <= MARGIN * (error_of(p, pv) + error_of(q, qv)) + 1e-300) {
        *unsure = true;
    }
    return pv < qv ? -1 : (pv > qv ? 1 : 0);
}

// A range of parameters along a segment, each end open or closed.
typedef struct {
    Parameter low, high;
    bool low_closed, high_closed;
} Interval;

// The closed interval [0, 1]: the whole segment.
Interval whole_segment(void) {
    Interval iv;
    iv.low = exact_parameter(0, 1);
    iv.high = exact_parameter(1, 1);
    iv.low_closed = true;
    iv.high_closed = true;
    return iv;
}

// The one-point interval at the segment's start.
Interval start_point_only(void) {
    Interval iv = whole_segment();
    iv.high = iv.low;
    return iv;
}

// Whether the interval is longer than a point (low before high); `unsure` as for
// compare_parameters.
bool has_length(const Interval* iv, bool* unsure) {
    return compare_parameters(iv->low, iv->high, unsure) < 0;
}

// Whether the interval holds any point: it has length, or it is one point closed at both
// ends; `unsure` as for compare_parameters.
bool holds_a_point(const Interval* iv, bool* unsure) {
    const int order = compare_parameters(iv->low, iv->high, unsure);
    return order < 0 || (order == 0 && iv->low_closed && iv->high_closed);
}

// A coordinate offset rounded to the nearest integer, an exact half away from zero, unsure
// when the float64 value lies within its margin of a half.
long rounded_offset(double value, double error, bool* unsure) {
    const double fraction = fabs(value - trunc(value));
    if (fabs(fraction - 0.5) <= MARGIN * (error + fabs(value) * ULP) + 1e-300) {
        *unsure = true;
    }
    return convert_long(round(value));
}

// The grid point of `segment` at parameter s.
Point point_at(Segment segment, Parameter s, bool* unsure) {
    const Vec dir = direction_of(segment);
    if (s.exact) {
        if (s.numerator == 0) {
            return segment.start;
        }
        if (s.numerator == s.denominator) {
            return segment.end;
        }
        return point_xy(segment.start.x + rounded_ratio(wide_product(s.numerator, dir.x), s.denominator, unsure),
                        segment.start.y + rounded_ratio(wide_product(s.numerator, dir.y), s.denominator, unsure));
    }
    return point_xy(segment.start.x + rounded_offset(s.value * (double)dir.x, s.error * fabs((double)dir.x), unsure),
                    segment.start.y + rounded_offset(s.value * (double)dir.y, s.error * fabs((double)dir.y), unsure));
}

// ------------------------------------------------------------------ the frame of an edge

typedef struct {
    Point start;
    Vec u;
    long length_squared;
    long exact_length;  // |u| when |u|^2 is a perfect square, else -1
    double length;
    double length_error;
    long d;
} ReferenceFrame;

// The frame of edge e for rule distance d: its start, direction u, |u|^2, |u| (exact for an
// axis-parallel edge or a perfect square, else float64 with its error bound) and d.
ReferenceFrame frame_of(Segment e, long d) {
    ReferenceFrame f;
    f.start = e.start;
    f.u = direction_of(e);
    f.length_squared = dot(f.u, f.u);
    if (f.u.x == 0 || f.u.y == 0) {
        f.exact_length = (long)magnitude_of(f.u.x == 0 ? f.u.y : f.u.x);
        f.length = (double)f.exact_length;
        f.length_error = 0.0;
    } else {
        const ulong root = root_of((ulong)f.length_squared);
        f.exact_length = root * root == (ulong)f.length_squared ? (long)root : -1L;
        f.length = sqrt((double)f.length_squared);
        f.length_error = f.length * 2.0 * ULP;
    }
    f.d = d;
    return f;
}

// The side of `value` against the threshold base + k * d * |u| (k in -1, 0, 1), exactly.
int compare_to_threshold(long value, long base, int k, const ReferenceFrame* f) {
    const long x = value - base;
    if (k == 0 || f->d == 0) {
        return sign_of(x);
    }
    if (k > 0 && x <= 0) {
        return -1;
    }
    if (k < 0 && x >= 0) {
        return 1;
    }
    const int by_squares = compare_products(x, x, f->d * f->d, f->length_squared);
    return k > 0 ? by_squares : -by_squares;
}

// The parameter where start_value + s * slope meets that threshold.
Parameter crossing_of_threshold(long start_value, long slope, long base, int k, const ReferenceFrame* f) {
    if (k == 0 || f->d == 0) {
        return exact_parameter(base - start_value, slope);
    }
    if (f->exact_length >= 0) {
        return exact_parameter(base + k * f->d * f->exact_length - start_value, slope);
    }
    const double reach = (double)f->d * f->length;
    const double threshold = (double)base + k * reach;
    const double numerator = threshold - (double)start_value;
    const double denominator = (double)slope;
    const double numerator_error =
        (fabs((double)base) + fabs(reach) + fabs((double)start_value)) * 3.0 * ULP + (double)f->d * f->length_error;
    return approximate_parameter(numerator / denominator, numerator_error / fabs(denominator));
}

// Narrows `iv` to the parameters on the kept side of a threshold; false when none remain
// for a constant value on the wrong side.
bool clip_by_threshold(Interval* iv, long start_value, long slope, long base, int k, bool keep_below, bool closed,
                       const ReferenceFrame* f, bool* unsure) {
    if (slope == 0) {
        const int side = compare_to_threshold(start_value, base, k, f);
        return keep_below ? (side < 0 || (closed && side == 0)) : (side > 0 || (closed && side == 0));
    }
    const Parameter s = crossing_of_threshold(start_value, slope, base, k, f);
    if ((slope > 0) == keep_below) {
        const int order = compare_parameters(s, iv->high, unsure);
        if (order < 0 || (order == 0 && !closed)) {
            iv->high = s;
            iv->high_closed = closed;
        }
    } else {
        const int order = compare_parameters(s, iv->low, unsure);
        if (order > 0 || (order == 0 && !closed)) {
            iv->low = s;
            iv->low_closed = closed;
        }
    }
    return true;
}

// A segment g in an edge's frame, as linear functions of g's parameter s: along(s) =
// along_start + s * along_slope (the dot product with u) and across(s) likewise (the cross
// product with u), both scaled by |u|.
typedef struct {
    long along_start, along_slope;
    long across_start, across_slope;
} LinearCoordinates;

// g's along / across functions in frame f.
LinearCoordinates coordinates_in(const ReferenceFrame* f, Segment g) {
    const Vec offset = vector_between(f->start, g.start);
    const Vec dir = direction_of(g);
    LinearCoordinates c;
    c.along_start = dot(offset, f->u);
    c.along_slope = dot(dir, f->u);
    c.across_start = cross(offset, f->u);
    c.across_slope = cross(dir, f->u);
    return c;
}

// Narrows iv to the parameters whose projection lies on the edge itself (0 <= along <=
// |u|^2, closed); false when none can.
bool clip_to_extent(Interval* iv, const LinearCoordinates* c, const ReferenceFrame* f, bool* u) {
    return clip_by_threshold(iv, c->along_start, c->along_slope, 0, 0, false, true, f, u) &&
           clip_by_threshold(iv, c->along_start, c->along_slope, f->length_squared, 0, true, true, f, u);
}

// Narrows iv to the open band closer than d to the edge's line, on either side.
bool clip_to_band(Interval* iv, const LinearCoordinates* c, const ReferenceFrame* f, bool* u) {
    return clip_by_threshold(iv, c->across_start, c->across_slope, 0, -1, false, false, f, u) &&
           clip_by_threshold(iv, c->across_start, c->across_slope, 0, 1, true, false, f, u);
}

// Narrows iv to the edge's front side (across >= 0, closed).
bool clip_to_front(Interval* iv, const LinearCoordinates* c, const ReferenceFrame* f, bool* u) {
    return clip_by_threshold(iv, c->across_start, c->across_slope, 0, 0, false, true, f, u);
}

// Narrows iv to the edge's extent grown by d at both ends (open): the square metric's
// reach along the edge.
bool clip_to_extended_extent(Interval* iv, const LinearCoordinates* c, const ReferenceFrame* f, bool* u) {
    return clip_by_threshold(iv, c->along_start, c->along_slope, 0, -1, false, false, f, u) &&
           clip_by_threshold(iv, c->along_start, c->along_slope, f->length_squared, 1, true, false, f, u);
}

// Whether a point's along value lies within the metric's reach of the edge: the edge's own
// extent (closed) for the projection metric, the extent grown by d (open) for the others.
bool along_within(long along, int metric, const ReferenceFrame* f) {
    if (metric == METRIC_PROJECTION) {
        return along >= 0 && along <= f->length_squared;
    }
    return compare_to_threshold(along, 0, -1, f) > 0 && compare_to_threshold(along, f->length_squared, 1, f) < 0;
}

// Whether point p lies strictly within the metric's distance d of the frame's edge: inside
// the band and the along reach (square, projection), or the euclidean stadium (the band
// beside the edge, a disk of radius d at each end). Exact.
bool point_within(Point p, int metric, const ReferenceFrame* f) {
    const Vec offset = vector_between(f->start, p);
    const long along = dot(offset, f->u);
    const long across = cross(offset, f->u);
    const bool in_band = compare_to_threshold(across, 0, -1, f) > 0 && compare_to_threshold(across, 0, 1, f) < 0;
    if (metric != METRIC_EUCLIDEAN) {
        return in_band && along_within(along, metric, f);
    }
    if (along >= 0 && along <= f->length_squared) {
        return in_band;
    }
    if (along < 0) {
        return dot(offset, offset) < f->d * f->d;
    }
    Vec beyond;
    beyond.x = offset.x - f->u.x;
    beyond.y = offset.y - f->u.y;
    return dot(beyond, beyond) < f->d * f->d;
}

// Whether point p lies strictly closer than d (euclidean) to segment s (a point when s has
// no length). Exact.
bool point_near_segment(Point p, Segment s, long d) {
    const long d_squared = d * d;
    const Vec dir = direction_of(s);
    const Vec offset = vector_between(s.start, p);
    const long along = dot(offset, dir);
    const long length_squared = dot(dir, dir);
    if (along <= 0 || length_squared == 0) {
        return dot(offset, offset) < d_squared;
    }
    if (along >= length_squared) {
        const Vec beyond = vector_between(s.end, p);
        return dot(beyond, beyond) < d_squared;
    }
    const long across = cross(offset, dir);
    return compare_products(across, across, d_squared, length_squared) < 0;
}

// The parameters of g strictly inside the disk of radius d around `center`.
bool inside_disk(Segment g, Point center, long d, Interval* out, bool* u) {
    const Vec dir = direction_of(g);
    const Vec offset = vector_between(center, g.start);
    const long a = dot(dir, dir);
    const long b = dot(dir, offset);
    const long c = dot(offset, offset) - d * d;
    if (a == 0) {
        return false;
    }
    const Wide discriminant = wide_difference(wide_product(b, b), wide_product(a, c));
    if (wide_sign(discriminant) <= 0) {
        return false;
    }
    const UWide magnitude = wide_magnitude(discriminant);
    const ulong root = wide_root_of(magnitude, u);
    Parameter low, high;
    if (uwide_order(uwide_product(root, root), magnitude) == 0) {
        low = exact_parameter(-b - (long)root, a);
        high = exact_parameter(-b + (long)root, a);
    } else {
        const double r = sqrt(uwide_to_double(magnitude));
        const double rb = (double)b, ra = (double)a;
        const double error = (fabs(rb) + r) * 3.0 * ULP / ra;
        low = approximate_parameter((-rb - r) / ra, error);
        high = approximate_parameter((-rb + r) / ra, error);
    }
    *out = whole_segment();
    if (compare_parameters(low, out->low, u) > 0) {
        out->low = low;
        out->low_closed = false;
    }
    if (compare_parameters(high, out->high, u) < 0) {
        out->high = high;
        out->high_closed = false;
    }
    return has_length(out, u);
}

// The parameters of g (into `out`) strictly within the metric's distance of the frame's
// edge e: for the square metric the grown box in front of e; otherwise the part alongside e
// (its band over its extent, front only for the projection metric or a non-material face),
// widened for the euclidean metric by the disks at e's ends. False when no part is near;
// `u` set where a decision was too close to call in float64.
bool within_distance(const ReferenceFrame* f, Segment g, int metric, Segment e, int e_faces, Interval* out, bool* u) {
    const LinearCoordinates c = coordinates_in(f, g);
    if (metric == METRIC_SQUARE) {
        *out = whole_segment();
        return clip_to_extended_extent(out, &c, f, u) && clip_to_band(out, &c, f, u) && clip_to_front(out, &c, f, u) &&
               has_length(out, u);
    }
    const bool front_only = metric == METRIC_PROJECTION || e_faces != FACES_MATERIAL;
    Interval alongside = whole_segment();
    const bool has_alongside = clip_to_extent(&alongside, &c, f, u) && clip_to_band(&alongside, &c, f, u) &&
                               (!front_only || clip_to_front(&alongside, &c, f, u)) && has_length(&alongside, u);
    *out = alongside;
    if (metric == METRIC_PROJECTION) {
        return has_alongside;
    }
    // A disk's part lies inside [0, 1] and only ever widens `out`: when the part alongside
    // already is the whole closed carrier, neither disk can change it, and their (mostly
    // irrational) crossings are not needed.
    if (has_alongside && alongside.low.exact && alongside.low.numerator == 0 && alongside.low_closed &&
        alongside.high.exact && alongside.high.numerator == alongside.high.denominator && alongside.high_closed) {
        return true;
    }
    bool found = has_alongside;
    for (int which = 0; which < 2; ++which) {
        const Point end = which == 0 ? e.start : e.end;
        Interval disk;
        if (!inside_disk(g, end, f->d, &disk, u)) {
            continue;
        }
        if (!found) {
            *out = disk;
            found = true;
            continue;
        }
        if (compare_parameters(disk.low, out->low, u) < 0) {
            out->low = disk.low;
            out->low_closed = disk.low_closed;
        }
        if (compare_parameters(disk.high, out->high, u) > 0) {
            out->high = disk.high;
            out->high_closed = disk.high_closed;
        }
    }
    return found;
}

// ------------------------------------------------------------------ the near part

// Whether g's points ON e's line make a zero-distance pair under `mode` (the zero-distance
// option): always, never, a collinear overlap of length (overlapping), any collinear
// contact (collinear touching), or for touching also one end of g on e's extent, unless the
// two edges only chain end to start.
bool line_points_count(int mode, Segment e, Segment g, const ReferenceFrame* f, long start_across, long end_across) {
    if (mode == ZD_ALWAYS) {
        return true;
    }
    if (mode == ZD_NEVER) {
        return false;
    }
    const long along_start = dot(vector_between(f->start, g.start), f->u);
    const long along_end = dot(vector_between(f->start, g.end), f->u);
    if (start_across == 0 && end_across == 0) {
        const long lo = min(along_start, along_end);
        const long hi = max(along_start, along_end);
        const long overlap_lo = max(lo, 0L);
        const long overlap_hi = min(hi, f->length_squared);
        return mode == ZD_OVERLAPPING ? overlap_lo < overlap_hi : overlap_lo <= overlap_hi;
    }
    if (mode != ZD_TOUCHING || (start_across != 0 && end_across != 0)) {
        return false;
    }
    const long along_on_line = start_across == 0 ? along_start : along_end;
    if (along_on_line < 0 || along_on_line > f->length_squared) {
        return false;
    }
    return !same_point(e.start, g.end) && !same_point(e.end, g.start);
}

// The part of g (into `out`) that is near e at zero distance, g touching e's line: the one
// end on the line when only one is (if within the metric's along reach), else -- g on the
// line -- its overlap with e's extent (projection) or with the extent grown by d.
bool zero_distance_part(const ReferenceFrame* f, Segment g, int metric, long start_across, long end_across,
                        Interval* out, bool* u) {
    *out = whole_segment();
    const LinearCoordinates c = coordinates_in(f, g);
    if (start_across != 0 || end_across != 0) {
        const bool at_start = start_across == 0;
        out->low = at_start ? exact_parameter(0, 1) : exact_parameter(1, 1);
        out->high = out->low;
        return along_within(at_start ? c.along_start : c.along_start + c.along_slope, metric, f);
    }
    if (metric == METRIC_PROJECTION) {
        return clip_to_extent(out, &c, f, u) && has_length(out, u);
    }
    return clip_to_extended_extent(out, &c, f, u) && holds_a_point(out, u);
}

typedef struct {
    Segment carrier;
    Interval span;
} NearPart;
// (A near part: the parameters `span` of the segment `carrier` -- g, or the part of g on
// e's front side.)

// The projection metric's near part of a g perpendicular to e: the one point where g meets
// (or ends on) e's line, when g reaches that line and starts over e's extent.
bool perpendicular_projection_part(Segment e, Segment g, const ReferenceFrame* f, long start_across, long end_across,
                                   NearPart* out, bool* u) {
    if (start_across > 0 && end_across > 0) {
        return false;
    }
    const long along = dot(vector_between(f->start, g.start), f->u);
    if (along < 0 || along > f->length_squared) {
        return false;
    }
    Point on_line = g.start;
    if (end_across == 0) {
        on_line = g.end;
    } else if (start_across != 0) {
        const Vec dg = direction_of(g);
        on_line = point_at(e, exact_parameter(cross(vector_between(e.start, g.start), dg), cross(f->u, dg)), u);
    }
    out->carrier.start = on_line;
    out->carrier.end = on_line;
    out->span = start_point_only();
    return true;
}

// THE NEAR PART of g seen from e under the query: g cut to e's front side, then the part of
// it within the metric's distance (within_distance), or -- g touching e's line -- the
// zero-distance part the query admits. False when no part of g is near e; `u` set where a
// float64 decision was too close to call (the subject goes back to the CPU).
bool near_part(Segment e, int e_faces, Segment g, const Query* q, NearPart* out, bool* u) {
    const Vec dir = direction_of(e);
    const long start_across = cross(vector_between(e.start, g.start), dir);
    const long end_across = cross(vector_between(e.start, g.end), dir);
    if (start_across < 0 && end_across < 0) {
        return false;
    }
    const ReferenceFrame f = frame_of(e, q->distance);
    if (q->metric == METRIC_PROJECTION && dot(direction_of(g), dir) == 0 && (start_across > 0 || end_across > 0)) {
        return perpendicular_projection_part(e, g, &f, start_across, end_across, out, u);
    }
    if (start_across > 0 || end_across > 0) {
        Segment carrier = g;
        if (start_across < 0 || end_across < 0) {
            const Vec dg = direction_of(g);
            const Point crossing =
                point_at(e, exact_parameter(cross(vector_between(e.start, g.start), dg), cross(dir, dg)), u);
            if (start_across < 0) {
                carrier.start = crossing;
            } else {
                carrier.end = crossing;
            }
        }
        out->carrier = carrier;
        if (same_point(carrier.start, carrier.end)) {
            out->span = start_point_only();
            return point_within(carrier.start, q->metric, &f);
        }
        return within_distance(&f, carrier, q->metric, e, e_faces, &out->span, u);
    }
    if ((start_across != 0 && end_across != 0) ||
        !line_points_count(q->zero_distance, e, g, &f, start_across, end_across)) {
        return false;
    }
    out->carrier = g;
    return zero_distance_part(&f, g, q->metric, start_across, end_across, &out->span, u);
}

// The near part of g seen from a point edge at `center`: the parameters of g strictly
// inside the disk of radius d (g itself when it is a point inside it).
bool near_part_of_point(Point center, Segment g, long d, NearPart* out, bool* u) {
    out->carrier = g;
    if (same_point(g.start, g.end)) {
        const Vec v = vector_between(center, g.start);
        out->span = start_point_only();
        return dot(v, v) < d * d;
    }
    return inside_disk(g, center, d, &out->span, u);
}

// The near part of a point edge g seen from e: g's point, when it lies closer than d to e
// (e a point too: the disk test).
bool near_part_beside_point(Segment g, Segment e, long d, NearPart* out, bool* u) {
    if (same_point(e.start, e.end)) {
        return near_part_of_point(e.start, g, d, out, u);
    }
    out->carrier = g;
    out->span = start_point_only();
    return point_near_segment(g.start, e, d);
}

// A near part as the marker edge it reports: its two ends rounded to the grid, in the
// stored edge's direction.
Edge reported_part(const NearPart* part, int faces, bool* u) {
    Segment rounded;
    rounded.start = point_at(part->carrier, part->span.low, u);
    rounded.end = point_at(part->carrier, part->span.high, u);
    return in_source_direction(rounded, faces);
}

// ------------------------------------------------------------------ admission

// Whether two edge directions a, b pass the pair rules' angle test `test` (ANGLE_*): exact
// for the limits 0, 45, 90, 135 and 180 degrees, by the cosine against `cosine_limit`
// otherwise (`u` set when the cosine lies within 1e-13 of it).
bool angle_admits(int test, double cosine_limit, Vec a, Vec b, bool* u) {
    const long ab = dot(a, b);
    switch (test) {
    case ANGLE_NEVER:
        return false;
    case ANGLE_90:
        return ab < 0;
    case ANGLE_180:
        return !(cross(a, b) == 0 && ab > 0);
    case ANGLE_45:
        return ab < 0 && compare_products(2 * ab, ab, dot(a, a), dot(b, b)) > 0;
    case ANGLE_135:
        return ab <= 0 || compare_products(2 * ab, ab, dot(a, a), dot(b, b)) < 0;
    default:
        break;
    }
    const double norms = sqrt((double)dot(a, a)) * sqrt((double)dot(b, b));
    const double cosine = -(double)ab / norms;
    if (fabs(cosine - cosine_limit) <= 1e-13) {
        *u = true;
    }
    return cosine > cosine_limit;
}

// Whether both ends of g lie strictly behind the line through e_start along dir.
bool wholly_behind(Segment g, Vec dir, Point e_start) {
    return cross(vector_between(e_start, g.start), dir) < 0 && cross(vector_between(e_start, g.end), dir) < 0;
}

// Whether parallel segments a and b lie closer than d apart, their gap rounded to the
// nearest dbu: |gap| < d - 1/2, exactly.
bool parallel_gap_admits(Segment a, Segment b, long d) {
    if (d <= 0) {
        return false;
    }
    const Vec dir = direction_of(a);
    const long x = cross(vector_between(a.start, b.start), dir);
    const long rule = 2 * d - 1;
    return compare_products(2 * x, 2 * x, rule * rule, dot(dir, dir)) < 0;
}

// Whether an edge's covered projection, rounded, is at least `limit`: (2 covered)^2 >=
// (2 limit - 1)^2 |e|^2. The host clamps `limit` to at most 1,518,500,249 (driver.cpp,
// kProjectionCeiling), where (2 limit - 1)^2 still fits 64 bits and no edge in the window
// is that long.
bool rounded_at_least(long covered, long length_squared, long limit) {
    if (limit <= 0) {
        return true;
    }
    if (covered <= 0) {
        return false;
    }
    const long rule = 2 * limit - 1;
    return compare_products(2 * covered, 2 * covered, rule * rule, length_squared) >= 0;
}

// How much of x the projection of y onto x's line covers, in x's dot-product units (|x|
// times the length), with |x|^2 into `length_squared`; 0 for a point x.
long covered_projection(Segment x, Segment y, long* length_squared) {
    const Vec dir = direction_of(x);
    *length_squared = dot(dir, dir);
    if (*length_squared == 0) {
        return 0;
    }
    const long t1 = dot(vector_between(x.start, y.start), dir);
    const long t2 = dot(vector_between(x.start, y.end), dir);
    const long lo = max(min(t1, t2), 0L);
    const long hi = min(max(t1, t2), *length_squared);
    return hi > lo ? hi - lo : 0;
}

// Whether y's projection onto x, rounded, lies in the projection window: at least `low`
// and below `high` (an open upper end when high < 0). A point x: only for a window that
// admits length 0.
bool projection_in_window(Segment x, Segment y, long low, long high) {
    long length_squared = 0;
    const long covered = covered_projection(x, y, &length_squared);
    if (length_squared == 0) {
        return low <= 0 && (high < 0 || high > 0);
    }
    const bool above_low = rounded_at_least(covered, length_squared, low);
    const bool below_high = high < 0 || !rounded_at_least(covered, length_squared, high);
    return above_low && below_high;
}

// Whether the pair passes the projection window, projected either way.
bool window_admits(Edge a, Edge b, long low, long high) {
    const Segment x = segment_of(a);
    const Segment y = segment_of(b);
    return projection_in_window(x, y, low, high) || projection_in_window(y, x, low, high);
}

// ------------------------------------------------------------------ the pair decision

// THE PAIR RULES' GENERAL DECISION for edges first and second (as segments a and b): each
// edge's near part seen from the other (a point edge by the disk test), the projection
// window, then the marker -- the two near parts rounded to the grid, or the whole edges.
// False when the pair makes no marker; `u` set when a float64 step was too close to call.
bool measure_pair(const Query* q, Edge first, Edge second, Segment a, Segment b, Marker* marker, bool* u) {
    // Sloped Euclidean endpoints combine unbounded disk roots before the
    // carrier clip. Keep these subjects on the CPU until that composition
    // has an exact device implementation; unsure subjects are recomputed whole.
    if (q->metric == METRIC_EUCLIDEAN &&
        ((first.x1 != first.x2 && first.y1 != first.y2) ||
         (second.x1 != second.x2 && second.y1 != second.y2))) {
        *u = true;
        return false;
    }
    const bool a_is_point = same_point(a.start, a.end);
    const bool b_is_point = same_point(b.start, b.end);
    NearPart part_of_a, part_of_b;
    if (a_is_point || b_is_point) {
        if (a_is_point && b_is_point && same_point(a.start, b.start) && q->zero_distance != ZD_TOUCHING &&
            q->zero_distance != ZD_ALWAYS) {
            return false;
        }
        if (!near_part_beside_point(a, b, q->distance, &part_of_a, u) ||
            !near_part_beside_point(b, a, q->distance, &part_of_b, u)) {
            return false;
        }
    } else if (!near_part(b, q->second_faces, a, q, &part_of_a, u) ||
               !near_part(a, q->first_faces, b, q, &part_of_b, u)) {
        return false;
    }
    const Edge reported_a = reported_part(&part_of_a, q->first_faces, u);
    const Edge reported_b = reported_part(&part_of_b, q->second_faces, u);
    if (q->min_projection > 0 || q->max_projection >= 0) {
        if (!window_admits(first, second, q->min_projection, q->max_projection)) {
            return false;
        }
    }
    if (q->whole_edges) {
        marker->first = first;
        marker->second = second;
    } else {
        marker->first = reported_a;
        marker->second = reported_b;
    }
    return true;
}

// ------------------------------------------------------------------ the axis-parallel pair
//
// THE COMMON CASE, DECIDED IN 64-BIT INTEGERS. Most layout edges are horizontal or
// vertical, and a check with the 90-degree angle limit and the euclidean metric reports
// such a pair only when the two edges run in opposite directions on two parallel lines,
// each in front of the other, closer than d. For that configuration the general rules
// above reduce to a closed form in one coordinate: with e spanning [0, L] along its own
// axis, g at perpendicular gap h and its start at axis coordinate `delta` (g runs toward
// smaller coordinates), the part of g near e is the part with coordinate in
// (-r, L + r), r = sqrt(n), n = d*d - h*h -- the stretch alongside e and the two open disks
// around its ends. Its end points round r half away from zero, and that is exact in
// integers: with m = floor(sqrt(n)), r rounds to m + 1 exactly when n >= m*m + m + 1
// (r = m + 1/2 would need n = m*m + m + 1/4, never an integer, so no tie occurs). The
// float64 roots, the 128-bit products and the hand-backs of the general path are not
// needed; the answer is the same point for point (the equality tests hold it to the CPU
// rules). Collinear, sloped, point-like and every other configuration take the general
// rules.

// Whether a nonzero direction is horizontal or vertical (a point is neither).
bool is_axis_parallel(Vec v) { return (v.x == 0) != (v.y == 0); }

// |v| (v above the most negative long).
long absolute(long v) { return v < 0 ? -v : v; }

// The part of g near e (both axis-parallel, opposite directions, g in front of e), as a
// segment of g; `n` = d*d - h*h > 0 and `rounded_root` = sqrt(n) rounded half away from
// zero. False when no stretch of g of positive length is nearer than d.
bool axis_parallel_near_part(Segment e, Segment g, long n, long rounded_root, Segment* part) {
    const Vec de = direction_of(e);
    const Vec dg = direction_of(g);
    const bool along_x = de.x != 0;
    const long length = along_x ? absolute(de.x) : absolute(de.y);
    const long g_length = along_x ? absolute(dg.x) : absolute(dg.y);
    // g's start on e's axis, e.start at 0 and e.end at `length`
    const long delta = along_x ? (g.start.x - e.start.x) * (de.x > 0 ? 1 : -1)
                               : (g.start.y - e.start.y) * (de.y > 0 ? 1 : -1);
    // g covers [delta - g_length, delta]: near when it meets (-r, length + r) with positive length
    const long past_end = delta - g_length - length;
    const bool reaches_back = delta >= 0 || delta * delta < n;
    const bool reaches_front = past_end <= 0 || past_end * past_end < n;
    if (!(reaches_back && reaches_front)) {
        return false;
    }
    const Vec unit = {sign_of(dg.x), sign_of(dg.y)};
    // the near part's start: where g first comes within r of e's end, or g's own start
    const long before_end = delta - length;
    if (before_end <= 0 || before_end * before_end <= n) {
        part->start = g.start;
    } else {
        const long offset = before_end - rounded_root;
        part->start = point_xy(g.start.x + unit.x * offset, g.start.y + unit.y * offset);
    }
    // its end: where g leaves r of e's start, or g's own end
    const long to_end = g_length - delta;
    if (to_end <= 0 || to_end * to_end <= n) {
        part->end = g.end;
    } else {
        const long offset = delta + rounded_root;
        part->end = point_xy(g.start.x + unit.x * offset, g.start.y + unit.y * offset);
    }
    return true;
}

// find_marker for two axis-parallel edges under the 90-degree limit and the euclidean
// metric: 1 with the marker, 0 when the pair is not reported, -1 when the pair is not
// that case (collinear, sloped or a point) and the general rules decide it.
int axis_parallel_marker(const Query* q, Edge first, Edge second, Segment a, Segment b, Marker* marker) {
    const Vec da = direction_of(a);
    const Vec db = direction_of(b);
    if (!is_axis_parallel(da) || !is_axis_parallel(db)) {
        return -1;
    }
    if (dot(da, db) >= 0) {
        return 0;  // the 90-degree limit admits only opposite directions
    }
    // the two edges lie on parallel lines; a in front of b's line exactly when b is in front
    // of a's (opposite directions), so one side test settles both
    const long side = cross(vector_between(b.start, a.start), db);
    if (side == 0) {
        return -1;  // one line: the zero-distance rules decide
    }
    if (side < 0) {
        return 0;  // wholly behind
    }
    const long gap = db.x != 0 ? absolute(a.start.y - b.start.y) : absolute(a.start.x - b.start.x);
    const long d = q->distance;
    if (2 * gap >= 2 * d - 1) {
        return 0;  // the parallel gap rule: gap < d - 1/2
    }
    const long n = d * d - gap * gap;
    const long m = (long)root_of((ulong)n);
    const long rounded_root = m + (n >= m * m + m + 1 ? 1 : 0);
    Segment near_a, near_b;
    if (!axis_parallel_near_part(b, a, n, rounded_root, &near_a) ||
        !axis_parallel_near_part(a, b, n, rounded_root, &near_b)) {
        return 0;
    }
    if ((q->min_projection > 0 || q->max_projection >= 0) &&
        !window_admits(first, second, q->min_projection, q->max_projection)) {
        return 0;
    }
    if (q->whole_edges) {
        marker->first = first;
        marker->second = second;
    } else {
        marker->first = in_source_direction(near_a, q->first_faces);
        marker->second = in_source_direction(near_b, q->second_faces);
    }
    return 1;
}

// Whether the pair (first, second) is reported, and its marker (pair_rules.hpp's
// find_marker); `u` set when a float64 decision lay inside its margin.
bool find_marker(const Query* q, Edge first, Edge second, Marker* marker, bool* u) {
    const Segment a = in_facing_orientation(first, q->first_faces);
    const Segment b = in_facing_orientation(second, q->second_faces);
    if (q->angle_test == ANGLE_90 && q->metric == METRIC_EUCLIDEAN) {
        const int decided = axis_parallel_marker(q, first, second, a, b, marker);
        if (decided >= 0) {
            return decided == 1;
        }
    }
    if (!same_point(a.start, a.end) && !same_point(b.start, b.end)) {
        const Vec da = direction_of(a);
        const Vec db = direction_of(b);
        if (!angle_admits(q->angle_test, q->cosine_limit, da, db, u)) {
            return false;
        }
        if (wholly_behind(a, db, b.start) || wholly_behind(b, da, a.start)) {
            return false;
        }
        if (cross(da, db) == 0 && !parallel_gap_admits(a, b, q->distance)) {
            return false;
        }
    }
    return measure_pair(q, first, second, a, b, marker, u);
}

// ------------------------------------------------------------------ shielding

// 1, 0 or -1 as r lies left of, on or right of the line p -> q. Exact.
int orientation(Point p, Point q, Point r) { return sign_of(cross(vector_between(p, q), vector_between(p, r))); }

// Whether r lies in the closed box spanned by p and q.
bool within_box(Point p, Point q, Point r) {
    return min(p.x, q.x) <= r.x && r.x <= max(p.x, q.x) && min(p.y, q.y) <= r.y && r.y <= max(p.y, q.y);
}

// Twice the signed area of the quadrilateral p q r s (each term below 2^58: exact).
long twice_signed_area(Point p, Point q, Point r, Point s) {
    return (p.x * q.y - q.x * p.y) + (q.x * r.y - r.x * q.y) + (r.x * s.y - s.x * r.y) + (s.x * p.y - p.x * s.y);
}

// The two connectors that close a marker's two edges f and s into one loop (c1 from f's
// end to s's start, c2 from s's end to f's start), the edges first oriented so the loop
// does not cross itself and runs clockwise (a collinear or degenerate marker by its
// edges' directions and sides).
void marker_connectors(Segment f, Segment s, Segment* c1, Segment* c2) {
    const long as_given = twice_signed_area(f.start, f.end, s.start, s.end);
    const long s_turned = twice_signed_area(f.start, f.end, s.end, s.start);
    long loop_area = as_given;
    if (magnitude_of(s_turned) > magnitude_of(as_given)) {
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
    c1->start = f.end;
    c1->end = s.start;
    c2->start = s.end;
    c2->end = f.start;
}

// Whether segments q and c share a point, and one such point (into `at`, rounded to the
// grid where the crossing is not a grid point): their crossing, or for collinear segments
// the first shared point along q.
bool meeting_point(Segment q, Segment c, Point* at, bool* u) {
    const int o1 = orientation(q.start, q.end, c.start);
    const int o2 = orientation(q.start, q.end, c.end);
    const int o3 = orientation(c.start, c.end, q.start);
    const int o4 = orientation(c.start, c.end, q.end);
    if (o1 * o2 > 0 || o3 * o4 > 0) {
        return false;
    }
    const Vec qd = direction_of(q);
    const Vec cd = direction_of(c);
    const long denominator = cross(qd, cd);
    if (denominator != 0) {
        *at = point_at(q, exact_parameter(cross(vector_between(q.start, c.start), cd), denominator), u);
        return true;
    }
    if (o1 != 0 || o2 != 0 || o3 != 0 || o4 != 0) {
        return false;
    }
    if (same_point(c.start, c.end)) {
        if (!within_box(q.start, q.end, c.start)) {
            return false;
        }
        *at = c.start;
        return true;
    }
    if (same_point(q.start, q.end)) {
        if (!within_box(c.start, c.end, q.start)) {
            return false;
        }
        *at = q.start;
        return true;
    }
    const long length_squared = dot(qd, qd);
    const long t_start = dot(vector_between(q.start, c.start), qd);
    const long t_end = dot(vector_between(q.start, c.end), qd);
    const long lo = max(min(t_start, t_end), 0L);
    const long hi = min(max(t_start, t_end), length_squared);
    if (lo > hi) {
        return false;
    }
    *at = lo == 0 ? q.start : (lo == t_start ? c.start : c.end);
    return true;
}

// Whether c lies on q's line, shares a stretch of length with q and reaches past one of
// q's ends.
bool extends_along(Segment q, Segment c) {
    if (same_point(q.start, q.end) || same_point(c.start, c.end) || orientation(q.start, q.end, c.start) != 0 ||
        orientation(q.start, q.end, c.end) != 0) {
        return false;
    }
    const Vec qd = direction_of(q);
    const long length_squared = dot(qd, qd);
    const long t_start = dot(vector_between(q.start, c.start), qd);
    const long t_end = dot(vector_between(q.start, c.end), qd);
    const long lo = min(t_start, t_end);
    const long hi = max(t_start, t_end);
    const bool shares_length = min(hi, length_squared) > max(lo, 0L);
    return shares_length && (lo > 0 || hi < length_squared);
}

// Whether p lies on c's line (on c's point when c has no length).
bool on_line_of(Point p, Segment c) {
    if (same_point(c.start, c.end)) {
        return same_point(p, c.start);
    }
    return orientation(c.start, c.end, p) == 0;
}

// shields_marker of pair_rules.hpp.
bool shields_marker(const Marker* marker, Edge shield, bool* u) {
    const Segment f = segment_of(marker->first);
    const Segment s = segment_of(marker->second);
    Segment c1, c2;
    marker_connectors(f, s, &c1, &c2);
    const Segment q = segment_of(shield);
    Point meets_c1, meets_c2;
    if (!meeting_point(q, c1, &meets_c1, u) || !meeting_point(q, c2, &meets_c2, u)) {
        return false;
    }
    if (!same_point(meets_c1, meets_c2) || extends_along(q, f) || extends_along(q, s)) {
        return true;
    }
    return !on_line_of(q.start, c2) && !on_line_of(q.end, c1);
}

#define SHIELD_NONE 0
#define SHIELD_ALWAYS 1
#define SHIELD_AS_GIVEN 2
#define SHIELD_SWAPPED 3

// shielding_of of pair_rules.hpp.
int shielding_of(const Marker* marker, Edge shield, bool* u) {
    const Segment f = segment_of(marker->first);
    const Segment s = segment_of(marker->second);
    Segment c1, c2;
    marker_connectors(f, s, &c1, &c2);
    const Segment q = segment_of(shield);
    Point meets_c1, meets_c2;
    if (!meeting_point(q, c1, &meets_c1, u) || !meeting_point(q, c2, &meets_c2, u)) {
        return SHIELD_NONE;
    }
    if (!same_point(meets_c1, meets_c2) || extends_along(q, f) || extends_along(q, s)) {
        return SHIELD_ALWAYS;
    }
    const bool hides_as_given = shields_marker(marker, shield, u);
    Marker turned;
    turned.first = marker->second;
    turned.second = marker->first;
    const bool hides_swapped = shields_marker(&turned, shield, u);
    if (hides_as_given == hides_swapped) {
        return hides_as_given ? SHIELD_ALWAYS : SHIELD_NONE;
    }
    return hides_as_given ? SHIELD_AS_GIVEN : SHIELD_SWAPPED;
}

// ------------------------------------------------------------------ the grid

// An uploaded int32 edge row (x1, y1, x2, y2) as an edge.
Edge edge_of(int4 r) { Edge e; e.x1 = r.x; e.y1 = r.y; e.x2 = r.z; e.y2 = r.w; return e; }

// The pair rules' query, read from the launch parameters.
Query query_of(const LaneParams* P) {
    Query q;
    q.first_faces = (int)P->first_faces;
    q.second_faces = (int)P->second_faces;
    q.metric = (int)P->metric;
    q.zero_distance = (int)P->zero_distance;
    q.angle_test = (int)P->angle_test;
    q.distance = P->distance;
    q.min_projection = P->min_projection;
    q.max_projection = P->max_projection;
    q.whole_edges = P->whole_edges != 0;
    q.cosine_limit = P->cosine_limit;
    return q;
}

// ------------------------------------------------------------------ the kernels

// The polygon of every edge: the last polygon whose first edge is at or before it.
__kernel void lane_owners(__global const int* offsets, __global int* owner, const LaneParams P) {
    const long i = get_global_id(0);
    if (i >= P.n_edges) {
        return;
    }
    long lo = 0, hi = P.n_polys;
    while (hi - lo > 1) {
        const long mid = (lo + hi) / 2;
        if (offsets[mid] <= i) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    owner[i] = (int)lo;
}

// Pass 0, one work-item per edge `i` (the subject edge): every edge j whose grid cells
// meet i's box grown by d, met once (in the first cell the two share), counted as the
// CPU pipeline counts a self-pool pair (an intra pair through its lower edge, a pair of
// two polygons through the lower polygon), boxes closer than d, then the pair rules. A
// marker goes to `records` (8 marker coordinates, subject edge, partner edge, two retained edge indices); an unsure
// pair sends the subject polygon to the CPU.
__kernel void lane_pairs(__global const int4* edges, __global const int* owner, __global const int* cell_counts,
                         __global const int* cell_items, __global uchar* host_subjects, __global int* records,
                         __global counter_t* record_count, const LaneParams P) {
    const long gi = get_global_id(0);
    if (gi >= P.n_edges) {
        return;
    }
    const int i = (int)gi;
    const Query q = query_of(&P);
    const int4 ra = edges[i];
    const Edge a = edge_of(ra);
    const int pa = owner[i];
    const int d = (int)P.distance;
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int axlo = min(ra.x, ra.z), axhi = max(ra.x, ra.z);
    const int aylo = min(ra.y, ra.w), ayhi = max(ra.y, ra.w);
    const int cx1 = cell_of((long)axlo - d, P.gx0, cs, nx), cx2 = cell_of((long)axhi + d, P.gx0, cs, nx);
    const int cy1 = cell_of((long)aylo - d, P.gy0, cs, ny), cy2 = cell_of((long)ayhi + d, P.gy0, cs, ny);
    const bool different_polygons = P.different_polygons != 0;
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            const int cell = cy * nx + cx;
            const int end = cell_counts[cell + 1];
            for (int k = cell_counts[cell]; k < end; ++k) {
                const int j = cell_items[k];
                if (j == i) {
                    continue;
                }
                const int pb = owner[j];
                if (pb < pa || (pb == pa && (j < i || different_polygons))) {
                    continue;
                }
                const int4 rb = edges[j];
                const int bxlo = min(rb.x, rb.z), bylo = min(rb.y, rb.w);
                if (cx != max(cx1, cell_of(bxlo, P.gx0, cs, nx)) || cy != max(cy1, cell_of(bylo, P.gy0, cs, ny))) {
                    continue;  // met again in another shared cell
                }
                const int dx = max(max(bxlo - axhi, axlo - max(rb.x, rb.z)), 0);
                const int dy = max(max(bylo - ayhi, aylo - max(rb.y, rb.w)), 0);
                if (max(dx, dy) >= d) {
                    continue;
                }
                Marker m;
                bool unsure = false;
                const bool hit = find_marker(&q, a, edge_of(rb), &m, &unsure);
                if (unsure) {
                    host_subjects[pa] = 1;
                    continue;
                }
                if (!hit) {
                    continue;
                }
                const counter_t slot = COUNTER_NEXT(record_count);
                if ((long)slot >= P.capacity) {
                    continue;  // counted: the host re-runs with room for every record
                }
                __global int* r = records + 12 * (long)slot;
                r[0] = (int)m.first.x1; r[1] = (int)m.first.y1; r[2] = (int)m.first.x2; r[3] = (int)m.first.y2;
                r[4] = (int)m.second.x1; r[5] = (int)m.second.y1; r[6] = (int)m.second.x2; r[7] = (int)m.second.y2;
                r[8] = i;
                r[9] = j;
                r[10] = i;
                r[11] = j;
            }
        }
    }
}

// ------------------------------------------------------------------ which part leads
//
// A shield verdict that depends on the ORDER of a marker's two parts, for a pair of two
// edges of ONE polygon, is settled the way the CPU pipeline settles it (pipeline.cpp, "the
// order of a marker's parts"), here in the layout's own frame: the host sends the lane only
// problems whose one order frame IS the layout's (distance_checks.cpp; a cell placed once
// turned or mirrored is ordered in its placement's frame, on the CPU). With the subject's
// SCAN SET -- its own edges and every
// edge of a neighbouring polygon (box closer than the rule value r) that touches its box
// grown by r -- of at most 100 edges, the edge earlier in the polygon's order leads;
// above that the edge whose box starts further right leads, the polygon's order on a tie.
// The polygon's order: the outer contour before the holes, holes by edge count then by
// their lowest (then leftmost) vertex, each contour from its lowest (then leftmost)
// vertex onward.

#define SCAN_SET_IN_ORDER 100

// Whether (ax, ay) comes before (bx, by): lower, or as low and further left.
bool lower_then_left(long ax, long ay, long bx, long by) { return ay < by || (ay == by && ax < bx); }

// Whether edge e (not a point) touches the closed box [lox, hix] x [loy, hiy]: its own box
// meets it and, for a sloped edge, not all four corners lie strictly on one side of its
// line (each product below 2^62: exact).
bool edge_touches_box(int4 e, long lox, long loy, long hix, long hiy) {
    if (min(e.x, e.z) > hix || max(e.x, e.z) < lox || min(e.y, e.w) > hiy || max(e.y, e.w) < loy) {
        return false;
    }
    if (e.x == e.z || e.y == e.w) {
        return true;
    }
    const long dx = (long)e.z - e.x, dy = (long)e.w - e.y;
    int below = 0, above = 0;
    for (int corner = 0; corner < 4; ++corner) {
        const long x = (corner & 1) ? hix : lox;
        const long y = (corner & 2) ? hiy : loy;
        const long side = dx * (y - e.y) - dy * (x - e.x);
        below += side < 0;
        above += side > 0;
    }
    return below < 4 && above < 4;
}

// The size of polygon p's scan set, counted only as far as SCAN_SET_IN_ORDER + 1 (beyond
// that the exact value changes nothing): its own edges that are not points, then the
// neighbours' edges from the edge grid, each met once (in the first grid cell its box
// shares with the grown box).
int scan_set_size(int p, __global const int4* edges, __global const int* owner, __global const int* offsets,
                  __global const int4* boxes, __global const int* cell_counts, __global const int* cell_items,
                  const LaneParams* P) {
    const int cap = SCAN_SET_IN_ORDER + 1;
    int count = 0;
    for (int k = offsets[p]; k < offsets[p + 1] && count < cap; ++k) {
        const int4 e = edges[k];
        count += (e.x != e.z || e.y != e.w) ? 1 : 0;
    }
    if (count >= cap) {
        return count;
    }
    const int4 s = boxes[p];
    const long r = P->rule_reach;
    const long lox = s.x - r, loy = s.y - r, hix = s.z + r, hiy = s.w + r;
    const int cs = (int)P->cs, nx = (int)P->nx, ny = (int)P->ny;
    const int cx1 = cell_of(lox, P->gx0, cs, nx), cx2 = cell_of(hix, P->gx0, cs, nx);
    const int cy1 = cell_of(loy, P->gy0, cs, ny), cy2 = cell_of(hiy, P->gy0, cs, ny);
    for (int cy = cy1; cy <= cy2 && count < cap; ++cy) {
        for (int cx = cx1; cx <= cx2 && count < cap; ++cx) {
            const int cell = cy * nx + cx;
            const int end = cell_counts[cell + 1];
            for (int k = cell_counts[cell]; k < end && count < cap; ++k) {
                const int j = cell_items[k];
                const int q = owner[j];
                if (q == p) {
                    continue;
                }
                const int4 e = edges[j];
                if (cx != max(cx1, cell_of(min(e.x, e.z), P->gx0, cs, nx)) ||
                    cy != max(cy1, cell_of(min(e.y, e.w), P->gy0, cs, ny))) {
                    continue;
                }
                const int4 b = boxes[q];
                const bool neighbour = max((long)b.x - s.z, (long)s.x - b.z) < r && max((long)b.y - s.w, (long)s.y - b.w) < r;
                if (!neighbour || (e.x == e.z && e.y == e.w)) {
                    continue;
                }
                count += edge_touches_box(e, lox, loy, hix, hiy) ? 1 : 0;
            }
        }
    }
    return count;
}

// The contour of a polygon's edge i (polygon edges at [base, base + n)): its run [lo, hi)
// of chained edges, the edge it starts with (from its lowest, then leftmost, vertex), that
// vertex, and whether it is a hole (the turn at that vertex is to the left).
typedef struct {
    int lo, hi, first;
    long sx, sy;
    bool hole;
} ContourPlace;

// Whether edge k + 1 continues edge k (starts where k ends): the two lie on one contour.
bool chained(__global const int4* edges, int k) {
    const int4 a = edges[k], b = edges[k + 1];
    return a.z == b.x && a.w == b.y;
}

// The contour of polygon edge i (local index; the polygon's n edges from `base`): its edge
// range [lo, hi), its first edge in the polygon's order (the one leaving the contour's
// lowest, then leftmost, vertex), that vertex, and whether the contour is a hole (it turns
// left there). O(contour edges).
ContourPlace contour_of(__global const int4* edges, int base, int n, int i) {
    ContourPlace c;
    c.lo = i;
    while (c.lo > 0 && chained(edges, base + c.lo - 1)) {
        --c.lo;
    }
    c.hi = i + 1;
    while (c.hi < n && chained(edges, base + c.hi - 1)) {
        ++c.hi;
    }
    int lowest = c.lo;
    for (int k = c.lo + 1; k < c.hi; ++k) {
        const int4 e = edges[base + k], m = edges[base + lowest];
        if (lower_then_left(e.x, e.y, m.x, m.y)) {
            lowest = k;
        }
    }
    const int4 in = edges[base + (lowest == c.lo ? c.hi - 1 : lowest - 1)];
    const int4 out = edges[base + lowest];
    const long turn = ((long)in.z - in.x) * ((long)out.w - out.y) - ((long)in.w - in.y) * ((long)out.z - out.x);
    c.hole = turn > 0;
    c.sx = edges[base + lowest].x;
    c.sy = edges[base + lowest].y;
    c.first = lowest;
    return c;
}

// Whether polygon edge i comes before edge j in the polygon's order (local indices).
bool earlier_in_polygon(__global const int4* edges, int base, int n, int i, int j) {
    const ContourPlace a = contour_of(edges, base, n, i);
    const ContourPlace b = contour_of(edges, base, n, j);
    if (a.lo != b.lo) {
        if (a.hole != b.hole) {
            return !a.hole;  // the outer contour first
        }
        const int size_a = a.hi - a.lo, size_b = b.hi - b.lo;
        if (size_a != size_b) {
            return size_a < size_b;
        }
        return lower_then_left(a.sx, a.sy, b.sx, b.sy);
    }
    const int size = a.hi - a.lo;
    return (i - a.first + size) % size < (j - a.first + size) % size;
}

// Whether polygon edge i leads polygon edge j (local indices) for a subject whose scan set
// has `scan_set` edges.
bool subject_edge_leads(__global const int4* edges, int base, int n, int i, int j, int scan_set) {
    if (scan_set > SCAN_SET_IN_ORDER) {
        const int4 ei = edges[base + i], ej = edges[base + j];
        const int left_i = min(ei.x, ei.z), left_j = min(ej.x, ej.z);
        if (left_i != left_j) {
            return left_i > left_j;
        }
    }
    return earlier_in_polygon(edges, base, n, i, j);
}

// Shielding, one work-item per record: the shields the CPU pipeline offers a marker of
// subject polygon P -- every edge of P's pool (P's own edges and those of every polygon
// whose box lies closer than d to P's box) whose box meets the marker's box, the pair's
// own two edges apart -- each met once (in the first grid cell it shares with the
// marker's box). A pair of two polygons is dropped when some shield hides it in either
// order or two shields one order each; a pair of one polygon when some shield hides it in
// both orders, or in the one order whose part leads (above). An unsure verdict sends the
// subject to the CPU. The record leaves with its subject and partner POLYGONS in place of
// the two edges; columns 10 and 11 retain the original edge indices.
__kernel void lane_shields(__global const int4* edges, __global const int* owner, __global const int* offsets,
                           __global const int4* boxes, __global const int* cell_counts,
                           __global const int* cell_items, __global uchar* host_subjects, __global int* records,
                           __global uchar* keep, __global uint* ordered, const LaneParams P) {
    const long r = get_global_id(0);
    if (r >= P.n_records) {
        return;
    }
    __global int* rec = records + 12 * r;
    const int ei = rec[8], lj = rec[9];
    const int pa = owner[ei], pb = owner[lj];
    rec[8] = pa;
    rec[9] = pb;
    if (P.with_shielding == 0) {
        keep[r] = 1;
        return;
    }
    Marker m;
    m.first.x1 = rec[0]; m.first.y1 = rec[1]; m.first.x2 = rec[2]; m.first.y2 = rec[3];
    m.second.x1 = rec[4]; m.second.y1 = rec[5]; m.second.x2 = rec[6]; m.second.y2 = rec[7];
    const bool two_polygons = pa != pb;
    const int d = (int)P.distance;
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int bxlo = min(min(rec[0], rec[2]), min(rec[4], rec[6]));
    const int bylo = min(min(rec[1], rec[3]), min(rec[5], rec[7]));
    const int bxhi = max(max(rec[0], rec[2]), max(rec[4], rec[6]));
    const int byhi = max(max(rec[1], rec[3]), max(rec[5], rec[7]));
    const int4 sb = boxes[pa];
    const int cx1 = cell_of(bxlo, P.gx0, cs, nx), cx2 = cell_of(bxhi, P.gx0, cs, nx);
    const int cy1 = cell_of(bylo, P.gy0, cs, ny), cy2 = cell_of(byhi, P.gy0, cs, ny);
    bool always = false, as_given = false, swapped = false, unsure = false;
    for (int cy = cy1; cy <= cy2 && !always; ++cy) {
        for (int cx = cx1; cx <= cx2 && !always; ++cx) {
            const int cell = cy * nx + cx;
            const int end = cell_counts[cell + 1];
            for (int k = cell_counts[cell]; k < end; ++k) {
                const int j = cell_items[k];
                if (j == ei || j == lj) {
                    continue;
                }
                const int4 re = edges[j];
                const int exlo = min(re.x, re.z), eylo = min(re.y, re.w);
                const int exhi = max(re.x, re.z), eyhi = max(re.y, re.w);
                if (exlo > bxhi || exhi < bxlo || eylo > byhi || eyhi < bylo) {
                    continue;  // misses the marker's box: no shield
                }
                if (cx != max(cx1, cell_of(exlo, P.gx0, cs, nx)) || cy != max(cy1, cell_of(eylo, P.gy0, cs, ny))) {
                    continue;
                }
                const int pq = owner[j];
                if (pq != pa) {
                    // in the subject's pool only when the edge meets the subject's box grown by d
                    // and its polygon's box lies closer than d to the subject's
                    if (exlo > sb.z + d || exhi < sb.x - d || eylo > sb.w + d || eyhi < sb.y - d) {
                        continue;
                    }
                    const int4 qb = boxes[pq];
                    const int dx = max(max(qb.x - sb.z, sb.x - qb.z), 0);
                    const int dy = max(max(qb.y - sb.w, sb.y - qb.w), 0);
                    if (max(dx, dy) >= d) {
                        continue;
                    }
                }
                const int verdict = shielding_of(&m, edge_of(re), &unsure);
                if (verdict == SHIELD_ALWAYS) {
                    always = true;
                    break;
                }
                as_given = as_given || verdict == SHIELD_AS_GIVEN;
                swapped = swapped || verdict == SHIELD_SWAPPED;
            }
        }
    }
    if (unsure) {
        host_subjects[pa] = 1;
        keep[r] = 0;
        return;
    }
    if (always) {
        keep[r] = 0;
        return;
    }
    if (two_polygons) {
        keep[r] = (as_given && swapped) ? 0 : 1;
        return;
    }
    if (as_given || swapped) {
        // one polygon, an order-dependent verdict: dropped when a shield hides the marker in
        // the order whose part leads
        const int base = offsets[pa];
        const int n = offsets[pa + 1] - base;
        const int scan_set = scan_set_size(pa, edges, owner, offsets, boxes, cell_counts, cell_items, &P);
        const bool subject_leads = subject_edge_leads(edges, base, n, ei - base, lj - base, scan_set);
        keep[r] = ((as_given && subject_leads) || (swapped && !subject_leads)) ? 0 : 1;
        atomic_inc(ordered);  // counted for the debug lines and the tests
        return;
    }
    keep[r] = 1;
}

// The rows the host takes, packed: one work-item per record, a record kept by the shields
// and whose subject polygon is not handed back is copied to `rows` (12 int32, the polygons
// in place of the edges). The work-group counts its kept records with a scan in local
// memory (`ranks`, one int per work-item) and reserves their slots with ONE atomic add;
// the rows of a group stay in record order, the groups land in the order they finish.
__kernel void lane_compact(__global const int* records, __global const uchar* keep,
                           __global const uchar* host_subjects, __global int* rows, __global counter_t* row_count,
                           __local int* ranks, const LaneParams P) {
    const long r = get_global_id(0);
    const int lid = (int)get_local_id(0);
    const int size = (int)get_local_size(0);
    __global const int* rec = records + 12 * r;
    const int wanted = (r < P.n_records && keep[r] != 0 && host_subjects[rec[8]] == 0) ? 1 : 0;
    ranks[lid] = wanted;
    barrier(CLK_LOCAL_MEM_FENCE);
    // inclusive scan of the group's flags (Hillis-Steele: log2(size) steps)
    for (int offset = 1; offset < size; offset <<= 1) {
        const int below = lid >= offset ? ranks[lid - offset] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        ranks[lid] += below;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __local long base;
    if (lid == size - 1) {
#if LANE_COUNTER64
        base = (long)atom_add((volatile __global ulong*)row_count, (ulong)ranks[lid]);
#else
        base = (long)atomic_add((volatile __global uint*)row_count, (uint)ranks[lid]);
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wanted) {
        __global int* out = rows + 12 * (base + ranks[lid] - 1);
        for (int k = 0; k < 12; ++k) {
            out[k] = rec[k];
        }
    }
}

// ------------------------------------------------------------------ the edge grid
//
// THE EDGE GRID IS BUILT ON THE DEVICE, as a CSR over cells at least d wide (the host
// chooses origin, cell size and dimensions from the polygon boxes): every edge is binned
// in each cell its box meets. Three steps: count per cell (atomics), an inclusive scan of
// the counts (work-group scans, one work-group over the block sums, then the block
// offsets added), and the fill (each edge takes the next slot of its cells with an atomic).
// The order of the edges within a cell is the order the atomics land in; nothing reads
// it (a pair is met once, in the first cell the two share, whatever the order).

// The cells edge i's box meets, counted into counts[cell + 1] (counts[0] stays 0).
__kernel void lane_grid_count(__global const int4* edges, __global int* counts, const LaneParams P) {
    const long i = get_global_id(0);
    if (i >= P.n_edges) {
        return;
    }
    const int4 e = edges[i];
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(min(e.x, e.z), P.gx0, cs, nx), cx2 = cell_of(max(e.x, e.z), P.gx0, cs, nx);
    const int cy1 = cell_of(min(e.y, e.w), P.gy0, cs, ny), cy2 = cell_of(max(e.y, e.w), P.gy0, cs, ny);
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            atomic_inc(counts + cy * nx + cx + 1);
        }
    }
}

// Edge i written into each of its cells, at the cell's start plus the next slot of `fill`.
__kernel void lane_grid_fill(__global const int4* edges, __global const int* starts, __global int* fill,
                             __global int* items, const LaneParams P) {
    const long i = get_global_id(0);
    if (i >= P.n_edges) {
        return;
    }
    const int4 e = edges[i];
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(min(e.x, e.z), P.gx0, cs, nx), cx2 = cell_of(max(e.x, e.z), P.gx0, cs, nx);
    const int cy1 = cell_of(min(e.y, e.w), P.gy0, cs, ny), cy2 = cell_of(max(e.y, e.w), P.gy0, cs, ny);
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            const int cell = cy * nx + cx;
            items[starts[cell] + atomic_inc(fill + cell)] = (int)i;
        }
    }
}

// Test switch (DAVINCI_LANE_HAND_BACK=n): hands back every n-th subject polygon as well.
__kernel void lane_hand_back_every(__global uchar* host_subjects, const long every, const LaneParams P) {
    const long p = get_global_id(0) * every;
    if (p < P.n_polys) {
        host_subjects[p] = 1;
    }
}
)LANE";

}  // namespace davinci::checks::lane
