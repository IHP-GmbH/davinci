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

#include "port/p7/frames.hpp"
#include "bridge/rings.hpp"
#include "api/polygon_set.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace davinci::port::p7 {
namespace {
using wide = __int128;
i64 coordinate(const void* p, bool is_wide, i64 i) {
    return is_wide ? static_cast<const i64*>(p)[i] : static_cast<const std::int32_t*>(p)[i];
}
double translated(const FrameView& v, const void* column, i64 i, i64 first) {
    const i64 a = coordinate(column, v.wide, i), b = coordinate(column, v.wide, first);
    if (v.wide) return static_cast<i64>(std::uint64_t(a)-std::uint64_t(b));
    return static_cast<std::int32_t>(std::uint32_t(a)-std::uint32_t(b));
}
void validate(const FrameView& v) {
    if (v.vertices < 0 || v.rows < 0) throw std::invalid_argument("negative frame column size");
    for (i64 r = 0; r < v.rows; ++r)
        if (v.first[r] < 0 || v.sizes[r] < 0 || wide(v.first[r])+v.sizes[r] > v.vertices)
            throw std::invalid_argument("frame ring outside vertex columns");
}
i64 checked(wide x) {
    if (x < 0 || x > std::numeric_limits<i64>::max())
        throw std::overflow_error("frame stream size outside int64");
    return static_cast<i64>(x);
}
FrameView result_view(const FrameResult& r) {
    return {r.x.data(), r.y.data(), r.first.data(), r.sizes.data(), r.owner.data(),
            static_cast<i64>(r.x.size()), static_cast<i64>(r.sizes.size()), true};
}
}

std::vector<u8> counter_clockwise(const FrameView& v) {
    validate(v);
    std::vector<u8> out(v.rows);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < v.rows; ++r) {
        const i64 first = v.first[r], size = v.sizes[r];
        if (!size) continue;
        double sum = 0;
        for (i64 k = 0; k < size; ++k) {
            const i64 i = first+k, j = first+(k+1)%size;
            // Preserve the reference's int64 differences followed by its
            // translated float64 shoelace at the input width. Only the orientation is read.
            const double dx = translated(v, v.x, i, first), dy = translated(v, v.y, i, first);
            const double ex = translated(v, v.x, j, first), ey = translated(v, v.y, j, first);
            sum += dx*ey-ex*dy;
        }
        out[r] = sum > 0;
    }
    return out;
}

FrameResult merge_frames(const FrameView& v, const i64* picked, const i64* cells,
                          i64 n, i64 gap, i64 limit) {
    validate(v);
    if (n < 0 || gap <= 0 || limit < 0) throw std::invalid_argument("invalid frame band settings");
    FrameResult out;
    if (!n) return out;
    struct Band { i64 first, low, high, start, shift; };
    std::map<i64, Band> bands;
    std::vector<i64> first(n), lows(n), highs(n);
    i64 total = 0;
    for (i64 k = 0; k < n; ++k) {
        const i64 row = picked[k];
        if (row < 0 || row >= v.rows || v.sizes[row] <= 0)
            throw std::invalid_argument("picked frame ring must contain vertices");
        first[k] = total; total = checked(wide(total)+v.sizes[row]);
        bands.try_emplace(cells[k], Band{k, std::numeric_limits<i64>::max(),
                                        std::numeric_limits<i64>::min(), 0, 0});
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < n; ++k) {
        const i64 row = picked[k], begin = v.first[row];
        i64 lo = coordinate(v.x, v.wide, begin), hi = lo;
        for (i64 i = begin+1; i < begin+v.sizes[row]; ++i) {
            const auto x = coordinate(v.x, v.wide, i);
            lo = std::min(lo, x); hi = std::max(hi, x);
        }
        lows[k] = lo; highs[k] = hi;
    }
    for (i64 k = 0; k < n; ++k) {
        auto& b = bands.at(cells[k]);
        b.low = std::min(b.low, lows[k]); b.high = std::max(b.high, highs[k]);
    }
    wide span = 0;
    std::vector<i64> borders, shifts, variants;
    for (auto& [cell, b] : bands) {
        b.start = checked(span);
        const wide shift = span-b.low;
        span += wide(b.high)-b.low+gap;
        if (span > limit || shift < std::numeric_limits<i64>::min() || shift > std::numeric_limits<i64>::max())
            return out;
        b.shift = static_cast<i64>(shift);
        borders.push_back(b.start); shifts.push_back(b.shift); variants.push_back(v.owner[picked[b.first]]);
    }
    std::vector<i64> px(total), py(total), sizes(n), offsets(n);
    for (i64 k = 0; k < n; ++k) offsets[k] = bands.at(cells[k]).shift;
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < n; ++k) {
        const i64 row = picked[k]; sizes[k] = v.sizes[row];
        for (i64 j = 0; j < sizes[k]; ++j) {
            px[first[k]+j] = static_cast<i64>(wide(coordinate(v.x, v.wide, v.first[row]+j))+offsets[k]);
            py[first[k]+j] = coordinate(v.y, v.wide, v.first[row]+j);
        }
    }
    auto merged = bridge::polygon_set_from_rings(0, px.data(), py.data(), sizes.data(), n, true);
    std::vector<i64>().swap(px); std::vector<i64>().swap(py);
    if (!bridge::rings_exportable(*merged)) {
        merged = bridge::with_stranded_holes_placed(*merged);
        if (!merged || !bridge::rings_exportable(*merged)) return out;
    }
    bridge::RingStream rings;
    bridge::hull_and_hole_rings_from_polygon_set(*merged, rings);
    merged.reset();
    out.x = std::move(rings.x); out.y = std::move(rings.y); out.sizes = std::move(rings.sizes);
    out.first = starts(out.sizes.data(), out.sizes.size());
    out.owner.resize(out.sizes.size());
    std::vector<i64> ring_band(out.sizes.size());
    for (i64 k = 0; k < static_cast<i64>(out.sizes.size()); ++k) {
        const auto at = std::upper_bound(borders.begin(), borders.end(), out.x[out.first[k]]);
        if (at == borders.begin()) throw std::runtime_error("merged ring outside frame bands");
        ring_band[k] = at-borders.begin()-1;
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < static_cast<i64>(out.sizes.size()); ++k) {
        const i64 band = ring_band[k]; out.owner[k] = variants[band];
        for (i64 j = out.first[k]; j < out.first[k]+out.sizes[k]; ++j)
            out.x[j] -= shifts[band];
    }
    out.hole = counter_clockwise(result_view(out));
    out.changed = true;
    return out;
}

FrameResult resolve_frames(const FrameView& v, const u8* chosen, i64 nc,
                            const i64* cell_of, i64 nv, i64 gap, i64 limit) {
    validate(v);
    if (nc < 0 || nv < 0) throw std::invalid_argument("negative frame mapping size");
    std::vector<i64> picked, cells, kept;
    for (i64 row = 0; row < v.rows; ++row) {
        const i64 variant = v.owner[row];
        if (variant < 0 || variant >= nv || cell_of[variant] < 0 || cell_of[variant] >= nc)
            throw std::invalid_argument("frame variant or cell outside mapping");
        if (chosen[cell_of[variant]] && v.sizes[row] > 0) {
            picked.push_back(row); cells.push_back(cell_of[variant]);
        } else kept.push_back(row);
    }
    auto merged = merge_frames(v, picked.data(), cells.data(), picked.size(), gap, limit);
    if (!merged.changed) return {};
    FrameResult out;
    const i64 total = checked(wide(v.vertices)+merged.x.size());
    out.x.resize(total); out.y.resize(total);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < v.vertices; ++i) {
        out.x[i] = coordinate(v.x, v.wide, i); out.y[i] = coordinate(v.y, v.wide, i);
    }
    std::copy(merged.x.begin(), merged.x.end(), out.x.begin()+v.vertices);
    std::copy(merged.y.begin(), merged.y.end(), out.y.begin()+v.vertices);
    const i64 nr = checked(wide(kept.size())+merged.sizes.size());
    out.first.resize(nr); out.sizes.resize(nr); out.owner.resize(nr); out.hole.resize(nr);
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < static_cast<i64>(kept.size()); ++k) {
        const i64 row = kept[k];
        out.first[k] = v.first[row]; out.sizes[k] = v.sizes[row]; out.owner[k] = v.owner[row];
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < static_cast<i64>(merged.sizes.size()); ++k) {
        const auto at = kept.size()+k;
        out.first[at] = v.vertices+merged.first[k]; out.sizes[at] = merged.sizes[k];
        out.owner[at] = merged.owner[k]; out.hole[at] = merged.hole[k];
    }
    out.changed = true;
    return out;
}
}  // namespace davinci::port::p7
