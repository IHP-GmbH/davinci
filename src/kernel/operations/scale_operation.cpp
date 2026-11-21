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

#include "operations/scale_operation.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t kEdgeScaleChunkEdges = 262144;

int32_t scale_coord_checked(int32_t value, long double factor, const char* axis) {
    const long double scaled = static_cast<long double>(value) * factor;
    constexpr long double kInt32Min = static_cast<long double>(std::numeric_limits<int32_t>::min());
    constexpr long double kInt32Max = static_cast<long double>(std::numeric_limits<int32_t>::max());
    if (scaled < kInt32Min - 0.5L || scaled > kInt32Max + 0.5L) {
        throw std::runtime_error(std::string("scale caused int32 overflow on ") + axis + " coordinate");
    }
    return static_cast<int32_t>(std::llround(scaled));
}

} // namespace

namespace davinci::operations {

void scale_edge_cache_in_place(const std::string& cache_path,
                               size_t expected_count,
                               double factor) {
    if (!std::isfinite(factor) || factor <= 0.0) {
        throw std::runtime_error("scale expects a finite factor > 0");
    }

    if (factor == 1.0 || expected_count == 0) {
        return;
    }

    std::fstream io(cache_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!io) {
        throw std::runtime_error("scale failed to open edge cache for updating");
    }

    const long double factor_ld = static_cast<long double>(factor);
    std::vector<int32_t> coords(kEdgeScaleChunkEdges * 4u, 0);
    size_t processed = 0;

    while (processed < expected_count) {
        const size_t edges_this_chunk = std::min(kEdgeScaleChunkEdges, expected_count - processed);
        const std::streamsize chunk_bytes =
            static_cast<std::streamsize>(edges_this_chunk * 4u * sizeof(int32_t));
        const std::streamoff chunk_pos = io.tellg();
        if (!io.read(reinterpret_cast<char*>(coords.data()), chunk_bytes)) {
            throw std::runtime_error("scale encountered truncated edge cache");
        }

        const size_t coord_count = edges_this_chunk * 4u;
        for (size_t i = 0; i < coord_count; i += 4u) {
            coords[i] = scale_coord_checked(coords[i], factor_ld, "x");
            coords[i + 1u] = scale_coord_checked(coords[i + 1u], factor_ld, "y");
            coords[i + 2u] = scale_coord_checked(coords[i + 2u], factor_ld, "x");
            coords[i + 3u] = scale_coord_checked(coords[i + 3u], factor_ld, "y");
        }

        io.seekp(chunk_pos);
        io.write(reinterpret_cast<const char*>(coords.data()), chunk_bytes);
        if (!io) {
            throw std::runtime_error("scale failed while updating edge cache");
        }

        processed += edges_this_chunk;
        io.seekg(chunk_pos + chunk_bytes);
    }
}

} // namespace davinci::operations
