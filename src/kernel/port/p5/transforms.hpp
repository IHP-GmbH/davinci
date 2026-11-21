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
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

// The placement reader and the geometry kernel are separate extension products.
// Keep their transform arithmetic in one header without a link dependency.
namespace davinci::port::p5::transform {
inline double remainder_360(double angle) {
    double mod = std::fmod(angle, 360.0);
    if (mod != 0.0 && mod < 0.0) mod += 360.0;
    return mod;
}
template <class Linear>
Linear compose(const Linear& base, const Linear& then) {
    return {remainder_360(then.angle_degrees + (then.mirror ? -base.angle_degrees : base.angle_degrees)),
            base.magnification * then.magnification, base.mirror != then.mirror};
}
template <class Linear>
bool orthogonal(const Linear& part) {
    return std::fmod(part.angle_degrees, 90.0) == 0.0 && part.magnification == 1.0;
}
template <class Linear>
std::array<double, 4> entries(const Linear& part) {
    const double radians = part.angle_degrees * (M_PI / 180);
    const double sign = 1.0 - 2.0 * (part.mirror ? 1.0 : 0.0);
    const double cosine = std::cos(radians) * part.magnification;
    const double sine = std::sin(radians) * part.magnification;
    return {cosine, -sine * sign, sine, cosine * sign};
}
template <class Transform>
void settle_orthogonal(Transform& t) {
    const int64_t turns = static_cast<int64_t>(std::floor(t.linear.angle_degrees / 90.0));
    const int quarter = static_cast<int>(((turns % 4) + 4) % 4);
    const int8_t s = t.linear.mirror ? -1 : 1;
    switch (quarter) {
        case 0: t.m00 = 1;  t.m01 = 0;  t.m10 = 0;  t.m11 = s;  break;
        case 1: t.m00 = 0;  t.m01 = static_cast<int8_t>(-s); t.m10 = 1;  t.m11 = 0;  break;
        case 2: t.m00 = -1; t.m01 = 0;  t.m10 = 0;  t.m11 = static_cast<int8_t>(-s); break;
        default: t.m00 = 0; t.m01 = s;  t.m10 = -1; t.m11 = 0;  break;
    }
}
template <class T>
uint64_t widen(T value) { return static_cast<uint64_t>(static_cast<int64_t>(value)); }
template <class T>
T wrap(uint64_t value) { return static_cast<T>(static_cast<std::make_signed_t<uint64_t>>(value)); }
inline double round_half_away(double value) {
    return std::trunc(value + (value >= 0.0 ? 0.5 : -0.5));
}
// The reader already disables FMA in its build. Its shared kernel form
// needs the same individual products and sum even on a target with FMA.
#if defined(__GNUC__) && !defined(__clang__)
#define P5_TRANSFORM_NO_FMA __attribute__((optimize("fp-contract=off")))
#else
#define P5_TRANSFORM_NO_FMA
#endif
template <class Transform, class T>
P5_TRANSFORM_NO_FMA void apply(const Transform& t, T px, T py, T& qx, T& qy) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (t.orthogonal) {
        qx = wrap<T>(widen<int64_t>(t.m00)*widen(px) + widen<int64_t>(t.m01)*widen(py) + widen(t.dx));
        qy = wrap<T>(widen<int64_t>(t.m10)*widen(px) + widen<int64_t>(t.m11)*widen(py) + widen(t.dy));
        return;
    }
    const double fx = static_cast<double>(px), fy = static_cast<double>(py);
    const double ax = t.entries.a*fx, by = t.entries.b*fy;
    const double cx = t.entries.c*fx, dy = t.entries.d*fy;
    const T rx = static_cast<T>(round_half_away(ax + by));
    const T ry = static_cast<T>(round_half_away(cx + dy));
    qx = wrap<T>(widen(rx) + widen(t.dx));
    qy = wrap<T>(widen(ry) + widen(t.dy));
}
#undef P5_TRANSFORM_NO_FMA
}  // namespace davinci::port::p5::transform
