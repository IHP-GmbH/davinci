/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/checked_math.hpp"
#include "common/log.hpp"
#include "common/types.hpp"

// The run-wide coordinate width. EITHER int32 OR int64 -- never per row, never
// per batch. One dtype for every tensor in the run means no mixed-dtype
// kernels and no per-batch dispatch.
//
// The width is chosen at load from what the probe could see, and it may be
// PROMOTED from int32 to int64 exactly once if a coordinate later turns out
// not to fit. It is never demoted. The invariant is therefore not "the width
// never changes" but the one that actually matters:
//
//     at every instant, EVERY column in the run has the SAME width.
//
// Promotion is a single all-columns operation, which is why it lives on the
// database and why the arrays expose promote() rather than a setter.
//
// WHY A PROMOTION PATH EXISTS AT ALL. The load-time choice is a guess, and it
// cannot be made a guarantee cheaply. A probe reads anchors; the extent is an
// anchor PLUS a shape's own size, plus an array lattice, plus placement
// composition through the hierarchy. Measured on real files, the probe's
// maximum is exact for GDS polygons but short for OASIS by up to 12%, and an
// array anchored near the origin can reach arbitrarily far past its anchor --
// so no fixed safety factor is a bound. The factor below buys the common case;
// promotion is what makes the run CORRECT.
//
// THE BOUND IS 2^29, and it is arithmetic rather than physical. The worst
// expression is a cross product `dx1*dy2 - dx2*dy1`: a DIFFERENCE of two
// products, which costs one bit more than a bare product. At 2^30 that fills
// int64 with zero spare bits; at 2^29 there are two, which covers the
// distance pre-filter and the rebased shoelace without re-deriving the bound
// at each call site.
//
// dbu does not move the bound -- it only says what the bound means
// physically: 2^29 database units is 107 cm at dbu 1000, 10.7 cm at 10000.

namespace davinci::common {

enum class CoordWidth : uint8_t {
    Int32,
    Int64,
};

inline constexpr int64_t kNarrowCoordLimit = int64_t{1} << 29;

[[nodiscard]] inline const char* coord_width_name(CoordWidth width) noexcept {
    return width == CoordWidth::Int32 ? "int32" : "int64";
}

// How much bigger than the probed maximum the real extent is assumed to be.
// A probe sees anchors, not extents; this covers a shape or lattice reaching
// as far again past its anchor as the anchor is from the origin. It is a
// HEURISTIC, not a bound -- see the header comment. When it is wrong, the
// coordinate that does not fit triggers a promotion instead of a wrong answer.
inline constexpr int64_t kProbeExtentSafetyFactor = 2;

// Pick the starting width from what the probe could see. A probed maximum of
// zero -- which is what a cheap OASIS probe returns, because it reads no
// geometry at all -- starts narrow and relies on promotion.
[[nodiscard]] inline CoordWidth select_coord_width(int64_t max_abs_coord) noexcept {
    // Saturate rather than wrap: a probe maximum near INT64_MAX is nonsense,
    // but multiplying it must not produce a small number and a narrow width.
    if (max_abs_coord > INT64_MAX / kProbeExtentSafetyFactor) {
        return CoordWidth::Int64;
    }
    return (max_abs_coord * kProbeExtentSafetyFactor) <= kNarrowCoordLimit
               ? CoordWidth::Int32
               : CoordWidth::Int64;
}

// Thrown by CoordColumn::push when a value does not fit the current width.
// Carries the value so the promotion path can log what forced it.
class CoordOverflow : public std::runtime_error {
public:
    explicit CoordOverflow(int64_t value)
        : std::runtime_error("coordinate " + std::to_string(value) +
                             " does not fit the int32 run width (+-2^29)"),
          m_value(value) {}

    [[nodiscard]] int64_t value() const noexcept { return m_value; }

private:
    int64_t m_value;
};

// What the run logs about its own width decision. Shared so the GDS and OASIS
// paths cannot drift into reporting the same decision two different ways -- and
// so the safety factor is VISIBLE. Reporting only the probed maximum against
// the limit would let a reader recompute the decision and get a different
// answer than the code made.
[[nodiscard]] inline std::string coord_width_decision(CoordWidth chosen,
                                                      int64_t probed_max,
                                                      int64_t dbu) {
    const bool saturated = probed_max > INT64_MAX / kProbeExtentSafetyFactor;
    const int64_t assumed =
        saturated ? INT64_MAX : probed_max * kProbeExtentSafetyFactor;
    const int64_t unit = dbu > 0 ? dbu : 1;
    std::string line = std::string("coordinates: ") + coord_width_name(chosen) +
        " for the whole run (probed |coord| " +
        log::count(static_cast<uint64_t>(probed_max)) + ", assumed " +
        log::count(static_cast<uint64_t>(assumed)) + " at x" +
        std::to_string(kProbeExtentSafetyFactor) + ", limit " +
        log::count(static_cast<uint64_t>(kNarrowCoordLimit)) + " = " +
        log::count(static_cast<uint64_t>(kNarrowCoordLimit / unit)) +
        " microns)";
    if (probed_max == 0) {
        // A cheap OASIS probe reads no geometry, so it has no extent to
        // report. Say so: the run is starting narrow on no evidence and is
        // relying on promotion, and that should never be silent.
        line += " -- probe supplied NO extent; starting narrow, will promote "
                "to int64 if a coordinate does not fit";
    }
    return line;
}

[[nodiscard]] inline int64_t max_abs_coord(const BBox& box) noexcept {
    if (box.is_empty()) return 0;
    // |v| saturated at INT64_MAX: -2^63 has no int64 negation.
    const auto mag = [](int64_t v) {
        return static_cast<int64_t>(std::min<uint64_t>(
            magnitude(v), static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
    };
    int64_t widest = mag(box.min_x);
    widest = std::max(widest, mag(box.max_x));
    widest = std::max(widest, mag(box.min_y));
    widest = std::max(widest, mag(box.max_y));
    return widest;
}

// One coordinate column, stored at the run's width. Exactly one vector is
// ever populated. This is the shape a numpy array wraps without a copy,
// which is the point of choosing a single width for the run.
struct CoordColumn {
    CoordWidth width = CoordWidth::Int32;
    std::vector<int32_t> v32;
    std::vector<int64_t> v64;
    // The narrow buffer a promotion replaced, KEPT rather than freed. A
    // column hands its buffer out as a zero-copy view (numpy, and the
    // memoryviews the kernels take of it), and nothing records who still
    // holds one: a
    // layer read before a promotion keeps its views for the whole run, and
    // so does everything derived from them. Freeing the buffer left those
    // views reading released memory -- a one-square layer read back as the
    // next allocation's bytes (its overlap with a later layer lost, no
    // error), a large one with the heap's free-list pointers over its first
    // values (a few polygons thrown ~1e9 dbu away). The values
    // never change under a
    // promotion, so the old view stays exactly right as long as its
    // memory lives. It lives as long as the column: released with the
    // layer (forget) or the database. Costs 4 B per value of the columns
    // that existed at the promotion, on a run that promotes; empty, and
    // never allocated, on one that does not.
    std::vector<int32_t> retired32;

    [[nodiscard]] size_t size() const noexcept {
        return width == CoordWidth::Int32 ? v32.size() : v64.size();
    }

    void reserve(size_t n) {
        if (width == CoordWidth::Int32) v32.reserve(n); else v64.reserve(n);
    }

    // Numpy and a narrowing cast both WRAP silently on overflow, so a value that
    // does not fit the chosen width must be caught here rather than discovered
    // as a wrong DRC result (R3: hard error, never silent wrap).
    void push(int64_t value) {
        if (width == CoordWidth::Int32) {
            if (value > kNarrowCoordLimit || value < -kNarrowCoordLimit) {
                throw CoordOverflow(value);
            }
            v32.push_back(static_cast<int32_t>(value));
        } else {
            v64.push_back(value);
        }
    }

    // Widen this column in place. Monotone: int32 -> int64 only, and calling
    // it on a column that is already wide does nothing. Every value survives
    // exactly, because every int32 is an int64 -- so a promoted run and a run
    // that started wide produce identical numbers (R6 determinism). The
    // narrow buffer moves to `retired32` (see there): v32 is left empty,
    // and every view taken of it before keeps reading the same values. An
    // EMPTY column is released instead -- no view of it exists (an empty
    // column is handed out as a fresh empty array), and the layer whose
    // read overflowed is cleared to size 0 before the promotion, so keeping
    // its capacity would hold the abandoned attempt for the whole run.
    void promote() {
        if (width == CoordWidth::Int64) return;
        v64.assign(v32.begin(), v32.end());
        if (!v32.empty()) retired32 = std::move(v32);
        std::vector<int32_t>().swap(v32);   // release, do not just clear
        width = CoordWidth::Int64;
    }

    // Drop back to `n` rows. Used to roll a partially-appended layer out of
    // the design tables when a coordinate overflows part way through, so the
    // retry starts from exactly the state before the layer.
    void truncate(size_t n) {
        if (width == CoordWidth::Int32) v32.resize(n); else v64.resize(n);
    }

    [[nodiscard]] int64_t at(size_t i) const noexcept {
        return width == CoordWidth::Int32 ? v32[i] : v64[i];
    }
};

// Integer division ROUNDED TO NEAREST -- quotient and remainder computed in
// int, the remainder decides the direction, no value ever passes through a
// double. C++ '/' alone truncates toward zero, which silently shortens a
// lattice step; casting through double rounds correctly but is lossy past
// 2^53 and puts a float where R7 says none belongs.
//
// TEMPLATED ON THE COORDINATE TYPE, deliberately: it lives beside CoordWidth
// because the caller instantiates it at the run's own width -- an int32 run
// divides in int32 and never pays 64-bit arithmetic for it. The comparison
// is written subtraction-side to stay overflow-free (|r| < |b| always
// holds), so no wider intermediate is ever needed.
template <typename Int>
[[nodiscard]] inline Int div_round_nearest(Int a, Int b) noexcept {
    const Int q = a / b;
    const Int r = a % b;
    if (r == 0) return q;
    const Int rr = r < 0 ? -r : r;
    const Int bb = b < 0 ? -b : b;
    if (rr >= bb - rr) {                     // |2r| >= |b|: nearer neighbour
        return q + (((a < 0) == (b < 0)) ? Int {1} : Int {-1});
    }
    return q;
}

} // namespace davinci::common
