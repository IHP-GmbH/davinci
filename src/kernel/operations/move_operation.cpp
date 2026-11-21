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

#include "operations/move_operation.hpp"

#include <clipper2/clipper.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t kEdgeMoveChunkEdges = 262144;

int64_t round_to_int64_checked(double value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("move expects finite dx and dy");
    }

    constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
    constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
    const long double wide = static_cast<long double>(value);
    if (wide < kInt64Min || wide > kInt64Max) {
        throw std::runtime_error("move shift is out of int64 range");
    }
    return static_cast<int64_t>(std::llround(value));
}

int64_t checked_add_int64(int64_t value, int64_t delta, const char* axis) {
    int64_t result = 0;
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_add_overflow(value, delta, &result)) {
        throw std::runtime_error(std::string("move caused int64 overflow on ") + axis + " coordinate");
    }
    return result;
#else
    if (delta >= 0) {
        if (value > std::numeric_limits<int64_t>::max() - delta) {
            throw std::runtime_error(std::string("move caused int64 overflow on ") + axis + " coordinate");
        }
    } else if (delta == std::numeric_limits<int64_t>::min()) {
        if (value >= 0) {
            throw std::runtime_error(std::string("move caused int64 overflow on ") + axis + " coordinate");
        }
    } else if (value < std::numeric_limits<int64_t>::min() - delta) {
        throw std::runtime_error(std::string("move caused int64 overflow on ") + axis + " coordinate");
    }
    return value + delta;
#endif
}

int32_t checked_add_int32(int32_t value, int64_t delta, const char* axis) {
    const int64_t wide = static_cast<int64_t>(value) + delta;
    if (wide < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        wide > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(std::string("move caused int32 overflow on ") + axis + " coordinate");
    }
    return static_cast<int32_t>(wide);
}

void translate_path_in_place(Clipper2Lib::Path64& path, int64_t dx, int64_t dy) {
    for (auto& point : path) {
        point.x = checked_add_int64(point.x, dx, "x");
        point.y = checked_add_int64(point.y, dy, "y");
    }
}

} // namespace

namespace davinci::operations {

void translate_loaded_polygons_in_place(geometry::LayerPolygons& data,
                                        double dx_dbu,
                                        double dy_dbu) {
    const int64_t dx = round_to_int64_checked(dx_dbu);
    const int64_t dy = round_to_int64_checked(dy_dbu);
    if ((dx == 0 && dy == 0) || data.paths.empty()) {
        return;
    }

    for (auto& path : data.paths) {
        translate_path_in_place(path, dx, dy);
    }
}

void translate_edge_cache_in_place(const std::string& cache_path,
                                   size_t expected_count,
                                   double dx_dbu,
                                   double dy_dbu) {
    const int64_t dx = round_to_int64_checked(dx_dbu);
    const int64_t dy = round_to_int64_checked(dy_dbu);
    if (dx == 0 && dy == 0) {
        return;
    }

    std::fstream io(cache_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!io) {
        throw std::runtime_error("move failed to open edge cache for updating");
    }

    std::vector<int32_t> coords(kEdgeMoveChunkEdges * 4u, 0);
    size_t processed = 0;

    while (processed < expected_count) {
        const size_t edges_this_chunk = std::min(kEdgeMoveChunkEdges, expected_count - processed);
        const std::streamsize chunk_bytes =
            static_cast<std::streamsize>(edges_this_chunk * 4u * sizeof(int32_t));
        const std::streamoff chunk_pos = io.tellg();
        if (!io.read(reinterpret_cast<char*>(coords.data()), chunk_bytes)) {
            throw std::runtime_error("move encountered truncated edge cache");
        }

        const size_t coord_count = edges_this_chunk * 4u;
        for (size_t i = 0; i < coord_count; i += 4u) {
            coords[i] = checked_add_int32(coords[i], dx, "x");
            coords[i + 1u] = checked_add_int32(coords[i + 1u], dy, "y");
            coords[i + 2u] = checked_add_int32(coords[i + 2u], dx, "x");
            coords[i + 3u] = checked_add_int32(coords[i + 3u], dy, "y");
        }

        io.seekp(chunk_pos);
        io.write(reinterpret_cast<const char*>(coords.data()), chunk_bytes);
        if (!io) {
            throw std::runtime_error("move failed while updating edge cache");
        }

        processed += edges_this_chunk;
        const std::streamoff next_pos = chunk_pos + chunk_bytes;
        io.seekg(next_pos);
    }
}

} // namespace davinci::operations
