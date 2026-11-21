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

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// COORDINATE ARITHMETIC THAT CANNOT WRAP. A layout file states coordinates,
// steps and counts as integers of any size, and the reader adds and multiplies
// them into int64. Past int64 the sum is undefined behaviour and, in practice,
// a wrapped coordinate on the far side of the plane -- a wrong answer at best,
// and a span or table size computed from it at worst. These helpers either
// return the exact int64 result or throw std::overflow_error naming what was
// being computed (Python sees an OverflowError): such a file is refused, not
// read wrongly. Each costs one compare-and-branch on the hot path.
namespace davinci::common {

// The exception every helper below throws: "<what> does not fit int64".
[[noreturn]] inline void throw_coordinate_overflow(const char* what) {
    throw std::overflow_error(std::string(what) + " does not fit int64 -- the layout's coordinates "
                              "are beyond what a 64-bit reader can hold");
}

// a + b, exactly, or throws naming `what`.
[[nodiscard]] inline int64_t checked_add(int64_t a, int64_t b, const char* what) {
    int64_t sum = 0;
    if (__builtin_add_overflow(a, b, &sum)) throw_coordinate_overflow(what);
    return sum;
}

// a - b, exactly, or throws naming `what`.
[[nodiscard]] inline int64_t checked_sub(int64_t a, int64_t b, const char* what) {
    int64_t difference = 0;
    if (__builtin_sub_overflow(a, b, &difference)) throw_coordinate_overflow(what);
    return difference;
}

// a * b, exactly, or throws naming `what`.
[[nodiscard]] inline int64_t checked_mul(int64_t a, int64_t b, const char* what) {
    int64_t product = 0;
    if (__builtin_mul_overflow(a, b, &product)) throw_coordinate_overflow(what);
    return product;
}

// An already-rounded double as int64, or throws naming `what` when it is NaN or
// outside [-2^63, 2^63) -- the range where the conversion is defined.
[[nodiscard]] inline int64_t checked_from_double(double value, const char* what) {
    constexpr double kTwoTo63 = 9223372036854775808.0;
    if (!(value >= -kTwoTo63 && value < kTwoTo63)) throw_coordinate_overflow(what);
    return static_cast<int64_t>(value);
}

// |value| as uint64: defined for every int64, INT64_MIN included (2^63).
[[nodiscard]] inline uint64_t magnitude(int64_t value) {
    return value < 0 ? uint64_t{0} - static_cast<uint64_t>(value) : static_cast<uint64_t>(value);
}

// Throws naming `what` unless |value| <= limit. Used where a few terms of at
// most `limit` each are then added in plain int64: three terms of 2^61 stay
// below 2^63, so one check up front proves every sum after it.
inline void require_magnitude_at_most(int64_t value, uint64_t limit, const char* what) {
    if (magnitude(value) > limit) throw_coordinate_overflow(what);
}

}  // namespace davinci::common
