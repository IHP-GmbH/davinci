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

#include "port/p4/measures.hpp"
#include "port/ring_measures.hpp"
#include "machine/column_ops.hpp"
#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace davinci::port::p4 {
namespace {
using I = std::int64_t;
using W = __int128_t;
using U = __uint128_t;
}
std::vector<double> measure(const I* x, const I* y, const I* sizes, const I* offsets,
                            I n, const std::string& key, I dbu) {
    if (key != "area" && key != "perimeter" && key != "holes" && key != "bbox.width" && key != "bbox.height")
        throw std::invalid_argument("unsupported shape measurement");
    if (dbu <= 0) throw std::invalid_argument("database units must be positive");
    std::vector<double> out(n, 0);
    if (key == "perimeter") {
        // Every row at once (port/ring_measures.hpp): the rows' vertices as one stream, gathered
        // only when the given offsets leave gaps between rows.
        std::vector<I> off(static_cast<std::size_t>(n) + 1, 0);
        bool contiguous = n == 0 || offsets[0] == 0;
        for (I r = 0; r < n; ++r) {
            if (sizes[r] < 0) throw std::invalid_argument("negative row size");
            off[r + 1] = off[r] + sizes[r];
            contiguous = contiguous && offsets[r] == off[r];
        }
        std::vector<I> gx, gy;
        const I* sx = x;
        const I* sy = y;
        if (!contiguous) {
            gx.resize(static_cast<std::size_t>(off[n])); gy.resize(gx.size());
#pragma omp parallel for schedule(dynamic, 1024)
            for (I r = 0; r < n; ++r) {
                std::copy(x + offsets[r], x + offsets[r] + sizes[r], gx.begin() + off[r]);
                std::copy(y + offsets[r], y + offsets[r] + sizes[r], gy.begin() + off[r]);
            }
            sx = gx.data(); sy = gy.data();
        }
        machine::math::ColumnOps ops;
        const auto perimeters = ring_perimeters(ops, sx, sy, off);
#pragma omp parallel for schedule(static)
        for (I r = 0; r < n; ++r) out[r] = static_cast<double>(perimeters[r]) / dbu;
        return out;
    }
    std::vector<std::exception_ptr> errors(n);
#pragma omp parallel for schedule(static)
    for (I r = 0; r < n; ++r) try {
        const I count = sizes[r], off = offsets[r];
        if (!count || key == "holes") continue;
        if (key == "area") {
            W area = 0;
            const I ox = x[off], oy = y[off];
            for (I j = 0; j < count; ++j) {
                const I k = (j + 1) % count;
                area += (W(x[off+j]) - ox) * (W(y[off+k]) - oy) -
                        (W(x[off+k]) - ox) * (W(y[off+j]) - oy);
            }
            if (area < 0) area = -area;
            if (area > std::numeric_limits<I>::max()) throw std::overflow_error("shape area exceeds int64");
            out[r] = static_cast<double>(area) / (2.0 * dbu * dbu);
        } else {
            const I* values = key == "bbox.width" ? x : y;
            const auto bounds = std::minmax_element(values + off, values + off + count);
            const W span = W(*bounds.second) - *bounds.first;
            if (span > std::numeric_limits<I>::max()) throw std::overflow_error("shape extent exceeds int64");
            out[r] = static_cast<double>(span) / dbu;
        }
    } catch (...) { errors[r] = std::current_exception(); }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    return out;
}
}
