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

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace davinci::api::detail {

enum class AnglePreset : int32_t {
    Ortho = 1,
    Diagonal = 2,
    DiagonalOnly = 3,
};

enum class AngleSelectorKind : int32_t {
    Range = 0,
    Exact = 1,
    Preset = 2,
};

struct AngleSelector {
    AngleSelectorKind kind = AngleSelectorKind::Range;
    double min_deg = 0.0;
    double max_deg = 0.0;
    bool absolute = false;
    AnglePreset preset = AnglePreset::Ortho;
};

constexpr double kAngleEpsilonDeg = 1e-9;
constexpr double kPi = 3.14159265358979323846264338327950288;

inline bool almost_equal_deg(double a, double b) {
    return std::abs(a - b) <= kAngleEpsilonDeg;
}

inline void validate_angle_selector(const AngleSelector& selector) {
    auto ensure_domain = [](double value, const char* label) {
        if (!std::isfinite(value)) {
            throw std::runtime_error(std::string("with_angle expects finite ") + label);
        }
        if (value < -90.0 || value > 90.0) {
            throw std::runtime_error("with_angle expects angles in [-90, 90]");
        }
    };

    switch (selector.kind) {
        case AngleSelectorKind::Range:
            ensure_domain(selector.min_deg, "min angle");
            ensure_domain(selector.max_deg, "max angle");
            if (selector.min_deg > selector.max_deg) {
                throw std::runtime_error("with_angle expects min <= max");
            }
            break;
        case AngleSelectorKind::Exact:
            ensure_domain(selector.min_deg, "angle value");
            break;
        case AngleSelectorKind::Preset:
            if (selector.preset != AnglePreset::Ortho &&
                selector.preset != AnglePreset::Diagonal &&
                selector.preset != AnglePreset::DiagonalOnly) {
                throw std::runtime_error("with_angle expects a valid preset");
            }
            break;
    }
}

inline double compute_edge_angle_degrees(int32_t x1,
                                         int32_t y1,
                                         int32_t x2,
                                         int32_t y2,
                                         bool absolute) {
    int64_t dx = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    int64_t dy = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);
    if (dx == 0 && dy == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    // Directionless edge canonicalization:
    // keep left-to-right orientation; vertical keeps upward direction.
    if (dx < 0 || (dx == 0 && dy < 0)) {
        dx = -dx;
        dy = -dy;
    }

    double angle = std::atan2(static_cast<double>(dy), static_cast<double>(dx)) * (180.0 / kPi);
    if (angle <= -90.0) {
        angle += 180.0;
    } else if (angle > 90.0) {
        angle -= 180.0;
    }

    if (almost_equal_deg(angle, 0.0)) {
        angle = 0.0;
    } else if (almost_equal_deg(angle, 90.0)) {
        angle = 90.0;
    } else if (almost_equal_deg(angle, -90.0)) {
        angle = -90.0;
    }

    if (absolute && angle < 0.0) {
        angle = -angle;
    }

    return angle;
}

inline bool angle_matches_selector(double angle, const AngleSelector& selector) {
    switch (selector.kind) {
        case AngleSelectorKind::Range:
            return angle >= (selector.min_deg - kAngleEpsilonDeg) &&
                   angle < (selector.max_deg - kAngleEpsilonDeg);
        case AngleSelectorKind::Exact:
            return almost_equal_deg(angle, selector.min_deg);
        case AngleSelectorKind::Preset:
            if (selector.preset == AnglePreset::Ortho) {
                return almost_equal_deg(angle, 0.0) || almost_equal_deg(angle, 90.0);
            }
            if (selector.preset == AnglePreset::DiagonalOnly) {
                return almost_equal_deg(angle, 45.0) || almost_equal_deg(angle, -45.0);
            }
            // Diagonal: ortho + diagonal_only.
            return almost_equal_deg(angle, 0.0) ||
                   almost_equal_deg(angle, 90.0) ||
                   almost_equal_deg(angle, 45.0) ||
                   almost_equal_deg(angle, -45.0);
    }

    return false;
}

inline bool edge_matches_angle(int32_t x1,
                               int32_t y1,
                               int32_t x2,
                               int32_t y2,
                               const AngleSelector& selector) {
    if (selector.kind == AngleSelectorKind::Preset) {
        const int64_t dx = static_cast<int64_t>(x2) - x1;
        const int64_t dy = static_cast<int64_t>(y2) - y1;
        if (dx == 0 && dy == 0) return false;
        const bool ortho = dx == 0 || dy == 0;
        const bool diagonal = std::abs(dx) == std::abs(dy);
        if (selector.preset == AnglePreset::Ortho) return ortho;
        if (selector.preset == AnglePreset::DiagonalOnly) return diagonal;
        return ortho || diagonal;
    }
    const double angle = compute_edge_angle_degrees(x1, y1, x2, y2, selector.absolute);
    if (!std::isfinite(angle)) {
        return false;
    }
    return angle_matches_selector(angle, selector);
}

}  // namespace davinci::api::detail

