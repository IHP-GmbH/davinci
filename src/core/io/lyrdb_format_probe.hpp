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
#include "../common/region_failure.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace davinci::io::detail {
// Format a database-unit coordinate as microns WITHOUT floating point. dbu is
// an integer, so quotient and remainder are exact and the decimal expansion is
// just those two printed side by side -- no rounding, and no float anywhere
// near a coordinate on its way into a report (R1). `compact` drops fractional
// trailing zeros but never a significant digit, producing the same rational.
//
// WRITTEN BACKWARDS INTO A STACK BUFFER, then appended once. Three things
// that cost more than the arithmetic are gone:
//
//   std::to_string built and destroyed a std::string for the whole part of
//   every coordinate -- two per vertex, and a polygon report holds millions.
//
//   The fractional loop recomputed 10^scale with an inner multiply loop for
//   each digit, so a dbu of 1000 multiplied to reach a power it had just
//   passed. Dividing by ten as it walks right to left needs none of them.
//
//   Every character went in through push_back, a capacity check apiece. One
//   append per coordinate replaces up to twenty-two of them.
//
// The magnitude is taken in UNSIGNED, so the most negative int64 negates
// without the undefined behaviour that -value would have had.
inline void append_micron(std::string& out, int64_t value, int64_t dbu, int digits,
                   bool compact = false) {
    const uint64_t magnitude = value < 0
        ? (~static_cast<uint64_t>(value) + 1u)
        : static_cast<uint64_t>(value);
    const uint64_t unit = static_cast<uint64_t>(dbu);

    // 20 digits of whole part, a point, 18 of fraction (the most a dbu that
    // fits int64 can ask for) and a sign -- 40. 48 leaves the check to the
    // reader rather than to the run.
    char buffer[48];
    char* const end = buffer + sizeof(buffer);
    char* value_end = end;
    char* p = end;

    if (digits > 0) {
        // THE REMAINDER IS A FRACTION OF ONE DATABASE UNIT, NOT A DECIMAL ONE.
        // At dbu 0.005 there are 200 units to the micron, so a remainder of
        // 186 means 186/200 = .930, not .186. Peeling decimal digits off the
        // remainder directly is only correct when the unit IS a power of ten,
        // which is why a corpus that is almost entirely dbu 0.001 hid this:
        // 5186 units printed as -25.186 where the layout says -25.93.
        //
        // Long division instead, one digit at a time and left to right, so it
        // stays exact and stays integer (R1). The digits are written forward
        // into the space reserved for them; everything else still builds
        // backwards from the end of the buffer.
        p = end - digits;
        char* digit = p;
        uint64_t remainder = magnitude % unit;
        for (int i = 0; i < digits; ++i) {
            remainder *= 10u;
            *digit++ = static_cast<char>('0' + remainder / unit);
            remainder %= unit;
        }
        if (compact) {
            while (value_end > p && value_end[-1] == '0') --value_end;
            if (value_end == p) p = value_end = end;
        }
        if (!compact || value_end != p) *--p = '.';
    }
    uint64_t whole = magnitude / unit;
    do {
        *--p = static_cast<char>('0' + whole % 10u);
        whole /= 10u;
    } while (whole != 0u);
    if (value < 0) *--p = '-';

    out.append(p, static_cast<size_t>(value_end - p));
}

// One representative four-edge marker for the adaptive formatter probe.
// It deliberately uses the production XML escaper and integer coordinate
// formatter; only the geometry source is synthetic and bounded.
inline void append_probe_item(std::string& out, size_t row) {
    out += "  <item>\n   <tags/>\n   <category>calibration</category>\n"
           "   <cell>CALIBRATION</cell>\n   <visited>false</visited>\n"
           "   <multiplicity>1</multiplicity>\n   <comment/>\n"
           "   <image/>\n   <values>\n    <value>polygon: (";
    const int64_t x = static_cast<int64_t>(row % 4096u) * 97;
    const int64_t y = static_cast<int64_t>(row / 4096u) * 89;
    append_micron(out, x, 1000, 3, true);
    out += ',';
    append_micron(out, y, 1000, 3, true);
    out += ';';
    append_micron(out, x, 1000, 3, true);
    out += ',';
    append_micron(out, y + 311, 1000, 3, true);
    out += ';';
    append_micron(out, x + 503, 1000, 3, true);
    out += ',';
    append_micron(out, y + 311, 1000, 3, true);
    out += ';';
    append_micron(out, x + 503, 1000, 3, true);
    out += ',';
    append_micron(out, y, 1000, 3, true);
    out += ")</value>\n   </values>\n  </item>\n";
}

[[nodiscard]] inline std::pair<int64_t, uint64_t> measure_lyrdb_format(int threads, size_t items) {
    if (threads < 1 || items < 1 || items > (size_t(1) << 20)) {
        throw std::invalid_argument(
            "lyrdb formatter probe needs positive threads and 1..2^20 items");
    }
    const size_t target = static_cast<size_t>(threads) * 8u;
    const size_t chunk = std::max<size_t>(256u,
        (items + target - 1u) / target);
    const size_t chunks = (items + chunk - 1u) / chunk;
    std::vector<std::string> formatted(chunks);
    const int64_t count = static_cast<int64_t>(chunks);
    const auto started = std::chrono::steady_clock::now();
    common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if(count > 1)
    for (int64_t c = 0; c < count; ++c) {
        failure.guard([&] {
            const size_t begin = static_cast<size_t>(c) * chunk;
            const size_t stop = std::min(begin + chunk, items);
            std::string& out = formatted[static_cast<size_t>(c)];
            out.reserve((stop - begin) * 256u);
            for (size_t row = begin; row < stop; ++row) {
                append_probe_item(out, row);
            }
        });
    }
    failure.rethrow();
    uint64_t bytes = 0;
    for (const std::string& part : formatted) bytes += part.size();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count();
    return {elapsed, bytes};
}

} // namespace davinci::io::detail
