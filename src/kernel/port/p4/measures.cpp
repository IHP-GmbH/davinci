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
std::vector<double> measure(p5::ColumnView x, p5::ColumnView y, p5::ColumnView sizes, p5::ColumnView offsets,
                            I n, const std::string& key, I dbu) {
    if (key != "area" && key != "perimeter" && key != "holes" && key != "bbox.width" && key != "bbox.height")
        throw std::invalid_argument("unsupported shape measurement");
    if (dbu <= 0) throw std::invalid_argument("database units must be positive");
    if (n < 0 || static_cast<size_t>(n) > sizes.size() || static_cast<size_t>(n) > offsets.size())
        throw std::out_of_range("shape measurement row out of range");
    const auto vertices = key == "bbox.width" ? x.size() :
                          key == "bbox.height" ? y.size() : std::min(x.size(), y.size());
    auto check_window = [vertices](I offset, I count) {
        if (count < 0 || offset < 0 || static_cast<size_t>(offset) > vertices ||
            static_cast<size_t>(count) > vertices - offset)
            throw std::out_of_range("shape measurement vertex out of range");
    };
    std::vector<double> out(n, 0);
    if (key == "perimeter") {
        // Every row at once (port/ring_measures.hpp): the rows' vertices as one stream, gathered
        // only when the given offsets leave gaps between rows.
        std::vector<I> off(static_cast<std::size_t>(n) + 1, 0);
        bool contiguous = n == 0 || offsets[0] == 0;
        for (I r = 0; r < n; ++r) {
            if (sizes[r] < 0) throw std::invalid_argument("negative row size");
            if (sizes[r]) check_window(offsets[r], sizes[r]);
            if (__builtin_add_overflow(off[r], sizes[r], &off[r + 1]))
                throw std::overflow_error("shape measurement vertex count overflow");
            contiguous = contiguous && offsets[r] == off[r];
        }
        std::vector<I> gx, gy;
        const I* sx = nullptr;
        const I* sy = nullptr;
        if (contiguous && !x.narrow() && !y.narrow()) {
            sx = x.data();
            sy = y.data();
        } else {
            // The perimeter kernel consumes int64. Widen only its selected vertices.
            gx.resize(static_cast<size_t>(off[n]));
            gy.resize(gx.size());
#pragma omp parallel for schedule(static)
            for (I r = 0; r < n; ++r) {
                for (I k = 0; k < sizes[r]; ++k) {
                    gx[off[r] + k] = x[offsets[r] + k];
                    gy[off[r] + k] = y[offsets[r] + k];
                }
            }
            sx = gx.data();
            sy = gy.data();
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
        if (!count || key == "holes" || (count < 0 && key == "area")) continue;
        check_window(off, count);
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
            const auto& values = key == "bbox.width" ? x : y;
            const auto bounds = std::minmax_element(values.begin() + off, values.begin() + off + count);
            const W span = W(*bounds.second) - *bounds.first;
            if (span > std::numeric_limits<I>::max()) throw std::overflow_error("shape extent exceeds int64");
            out[r] = static_cast<double>(span) / dbu;
        }
    } catch (...) { errors[r] = std::current_exception(); }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    return out;
}
}
