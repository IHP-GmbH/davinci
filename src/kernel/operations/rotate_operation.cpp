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

#include "operations/rotate_operation.hpp"

#include <clipper2/clipper.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t kEdgeRotateChunkEdges = 262144;
constexpr long double kPi = 3.141592653589793238462643383279502884L;
constexpr long double kAngleSnapEps = 1e-12L;

enum class RotationKind : uint8_t {
    Zero,
    Ninety,
    OneEighty,
    TwoSeventy,
    Generic,
};

struct RotationParams {
    RotationKind kind = RotationKind::Zero;
    long double cos_value = 1.0L;
    long double sin_value = 0.0L;
};

bool near_angle(long double value, long double target) {
    return std::fabs(value - target) <= kAngleSnapEps;
}

RotationParams parse_rotation(double angle_deg) {
    if (!std::isfinite(angle_deg)) {
        throw std::runtime_error("rotate expects a finite angle");
    }

    long double normalized = std::fmod(static_cast<long double>(angle_deg), 360.0L);
    if (normalized < 0.0L) {
        normalized += 360.0L;
    }

    if (near_angle(normalized, 0.0L) || near_angle(normalized, 360.0L)) {
        return {};
    }
    if (near_angle(normalized, 90.0L)) {
        return {RotationKind::Ninety, 0.0L, 1.0L};
    }
    if (near_angle(normalized, 180.0L)) {
        return {RotationKind::OneEighty, -1.0L, 0.0L};
    }
    if (near_angle(normalized, 270.0L)) {
        return {RotationKind::TwoSeventy, 0.0L, -1.0L};
    }

    const long double radians = normalized * kPi / 180.0L;
    return {RotationKind::Generic, std::cos(radians), std::sin(radians)};
}

int64_t negate_int64_checked(int64_t value, const char* axis) {
    if (value == std::numeric_limits<int64_t>::min()) {
        throw std::runtime_error(std::string("rotate caused int64 overflow on ") + axis + " coordinate");
    }
    return -value;
}

int32_t narrow_int64_to_int32_checked(int64_t value, const char* axis) {
    if (value < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        value > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(std::string("rotate caused int32 overflow on ") + axis + " coordinate");
    }
    return static_cast<int32_t>(value);
}

int64_t round_long_double_to_int64_checked(long double value, const char* axis) {
    constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
    constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
    if (value < kInt64Min - 0.5L || value > kInt64Max + 0.5L) {
        throw std::runtime_error(std::string("rotate caused int64 overflow on ") + axis + " coordinate");
    }
    return static_cast<int64_t>(std::llround(value));
}

void rotate_xy_in_place(int64_t& x, int64_t& y, const RotationParams& params) {
    switch (params.kind) {
        case RotationKind::Zero:
            return;
        case RotationKind::Ninety: {
            const int64_t new_x = negate_int64_checked(y, "x");
            const int64_t new_y = x;
            x = new_x;
            y = new_y;
            return;
        }
        case RotationKind::OneEighty:
            x = negate_int64_checked(x, "x");
            y = negate_int64_checked(y, "y");
            return;
        case RotationKind::TwoSeventy: {
            const int64_t new_x = y;
            const int64_t new_y = negate_int64_checked(x, "y");
            x = new_x;
            y = new_y;
            return;
        }
        case RotationKind::Generic: {
            const long double dx = static_cast<long double>(x);
            const long double dy = static_cast<long double>(y);
            const int64_t new_x = round_long_double_to_int64_checked(
                dx * params.cos_value - dy * params.sin_value,
                "x"
            );
            const int64_t new_y = round_long_double_to_int64_checked(
                dx * params.sin_value + dy * params.cos_value,
                "y"
            );
            x = new_x;
            y = new_y;
            return;
        }
    }
}

void rotate_point_in_place(Clipper2Lib::Point64& point, const RotationParams& params) {
    rotate_xy_in_place(point.x, point.y, params);
}

void rotate_path_in_place(Clipper2Lib::Path64& path, const RotationParams& params) {
    for (auto& point : path) {
        rotate_point_in_place(point, params);
    }
}

} // namespace

namespace davinci::operations {

void rotate_loaded_polygons_in_place(geometry::LayerPolygons& data,
                                     double angle_deg) {
    const RotationParams params = parse_rotation(angle_deg);
    if (params.kind == RotationKind::Zero || data.paths.empty()) {
        return;
    }

    for (auto& path : data.paths) {
        rotate_path_in_place(path, params);
    }
}

void rotate_edge_cache_in_place(const std::string& cache_path,
                                size_t expected_count,
                                double angle_deg) {
    const RotationParams params = parse_rotation(angle_deg);
    if (params.kind == RotationKind::Zero) {
        return;
    }

    std::fstream io(cache_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!io) {
        throw std::runtime_error("rotate failed to open edge cache for updating");
    }

    std::vector<int32_t> coords(kEdgeRotateChunkEdges * 4u, 0);
    size_t processed = 0;

    while (processed < expected_count) {
        const size_t edges_this_chunk = std::min(kEdgeRotateChunkEdges, expected_count - processed);
        const std::streamsize chunk_bytes =
            static_cast<std::streamsize>(edges_this_chunk * 4u * sizeof(int32_t));
        const std::streamoff chunk_pos = io.tellg();
        if (!io.read(reinterpret_cast<char*>(coords.data()), chunk_bytes)) {
            throw std::runtime_error("rotate encountered truncated edge cache");
        }

        const size_t coord_count = edges_this_chunk * 4u;
        for (size_t i = 0; i < coord_count; i += 4u) {
            int64_t x1 = coords[i];
            int64_t y1 = coords[i + 1u];
            int64_t x2 = coords[i + 2u];
            int64_t y2 = coords[i + 3u];
            rotate_xy_in_place(x1, y1, params);
            rotate_xy_in_place(x2, y2, params);
            coords[i] = narrow_int64_to_int32_checked(x1, "x");
            coords[i + 1u] = narrow_int64_to_int32_checked(y1, "y");
            coords[i + 2u] = narrow_int64_to_int32_checked(x2, "x");
            coords[i + 3u] = narrow_int64_to_int32_checked(y2, "y");
        }

        io.seekp(chunk_pos);
        io.write(reinterpret_cast<const char*>(coords.data()), chunk_bytes);
        if (!io) {
            throw std::runtime_error("rotate failed while updating edge cache");
        }

        processed += edges_this_chunk;
        const std::streamoff next_pos = chunk_pos + chunk_bytes;
        io.seekg(next_pos);
    }
}

} // namespace davinci::operations
