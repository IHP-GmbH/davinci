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

#include "port/p7/rows.hpp"
#include "bridge/row_unique.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace davinci::port::p7 {
namespace {
using wide = __int128;
using word = std::uint64_t;
wide floor_div(wide a, wide b) { return a / b - (a % b < 0); }
wide ceil_div(wide a, wide b) { return a / b + (a % b > 0); }
}

std::vector<i64> classified_boxes(const i64* x, const i64* y, i64 nv,
                                  const i64* sizes, i64 n, bool sloped,
                                  i64 vertices, i64 hollow) {
    auto boxes = ring_boxes(x, y, nv, sizes, n); // also validates sizes
    auto offsets = starts(sizes, n);
    std::vector<u8> keep(n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r) {
        word sum = 0;
        bool has_slope = false;
        const i64 first = offsets[r], end = first + sizes[r];
        for (i64 i = first; i < end; ++i) {
            const i64 j = i + 1 == end ? first : i + 1;
            has_slope |= x[i] != x[j] && y[i] != y[j];
            sum += word(x[i]) * word(y[j]) - word(x[j]) * word(y[i]);
        }
        // The prior int64 array reductions wrap modulo 2^64, including
        // abs(INT64_MIN). Unsigned arithmetic preserves that oracle exactly.
        const word area = static_cast<i64>(sum) < 0 ? word(0) - sum : sum;
        const i64* b = boxes.data() + 4 * r;
        const word box_area = (word(b[2]) - word(b[0])) * (word(b[3]) - word(b[1]));
        keep[r] = sloped ? has_slope : sizes[r] > vertices ||
            static_cast<i64>(2 * box_area) > static_cast<i64>(word(hollow) * area);
    }
    std::vector<i64> out;
    for (i64 r = 0; r < n; ++r)
        if (keep[r]) out.insert(out.end(), boxes.begin() + 4*r, boxes.begin() + 4*r + 4);
    return out;
}

Zone::Zone(const i64* boxes, i64 n, i64 grow, i64 grid_side) {
    if (n < 0 || grow < 0 || grid_side <= 0)
        throw std::invalid_argument("painted zone: invalid count, margin or grid side");
    if (!n) return;
    x0_ = wide(boxes[0]) - grow;
    y0_ = wide(boxes[1]) - grow;
    wide x1 = wide(boxes[2]) + grow, y1 = wide(boxes[3]) + grow;
    for (i64 i = 0; i < n; ++i) {
        const i64* b = boxes + 4*i;
        if (b[0] > b[2] || b[1] > b[3])
            throw std::invalid_argument("painted zone: reversed box");
        x0_ = std::min(x0_, wide(b[0]) - grow);
        y0_ = std::min(y0_, wide(b[1]) - grow);
        x1 = std::max(x1, wide(b[2]) + grow);
        y1 = std::max(y1, wide(b[3]) + grow);
    }
    side_ = std::max({wide(1), wide(grow), ceil_div(x1-x0_+1, grid_side),
                      ceil_div(y1-y0_+1, grid_side)});
    nx_ = static_cast<i64>((x1-x0_) / side_ + 1);
    ny_ = static_cast<i64>((y1-y0_) / side_ + 1);
    const wide count = (wide(nx_) + 1) * (wide(ny_) + 1);
    if (count > wide(std::vector<i64>().max_size()))
        throw std::length_error("painted zone: grid is too large");
    const i64 stride = nx_ + 1;
    std::vector<i64> cover(static_cast<std::size_t>(count));
    for (i64 i = 0; i < n; ++i) {
        const i64* b = boxes + 4*i;
        const i64 x = static_cast<i64>((wide(b[0])-grow-x0_) / side_);
        const i64 y = static_cast<i64>((wide(b[1])-grow-y0_) / side_);
        const i64 u = static_cast<i64>((wide(b[2])+grow-x0_) / side_ + 1);
        const i64 v = static_cast<i64>((wide(b[3])+grow-y0_) / side_ + 1);
        ++cover[y*stride+x]; --cover[y*stride+u];
        --cover[v*stride+x]; ++cover[v*stride+u];
    }
    #pragma omp parallel for schedule(static)
    for (i64 y = 0; y <= ny_; ++y)
        for (i64 x = 1; x <= nx_; ++x) cover[y*stride+x] += cover[y*stride+x-1];
    #pragma omp parallel for schedule(static)
    for (i64 x = 0; x <= nx_; ++x)
        for (i64 y = 1; y <= ny_; ++y) cover[y*stride+x] += cover[(y-1)*stride+x];
    table_.resize(static_cast<std::size_t>(count));
    #pragma omp parallel for schedule(static)
    for (i64 y = 1; y <= ny_; ++y)
        for (i64 x = 1; x <= nx_; ++x)
            table_[y*stride+x] = (cover[(y-1)*stride+x-1] > 0) + table_[y*stride+x-1];
    #pragma omp parallel for schedule(static)
    for (i64 x = 0; x <= nx_; ++x)
        for (i64 y = 1; y <= ny_; ++y) table_[y*stride+x] += table_[(y-1)*stride+x];
}

bool Zone::hit(const i64* b) const {
    if (table_.empty()) return false;
    wide x = floor_div(wide(b[0])-x0_, side_), y = floor_div(wide(b[1])-y0_, side_);
    wide u = floor_div(wide(b[2])-x0_, side_), v = floor_div(wide(b[3])-y0_, side_);
    if (u < 0 || v < 0 || x >= nx_ || y >= ny_) return false;
    auto clamp = [](wide a, i64 n) { return static_cast<i64>(std::clamp(a, wide(0), wide(n-1))); };
    const i64 x0 = clamp(x, nx_), y0 = clamp(y, ny_);
    const i64 x1 = clamp(u, nx_) + 1, y1 = clamp(v, ny_) + 1, s = nx_+1;
    return table_[y1*s+x1] - table_[y0*s+x1] - table_[y1*s+x0] + table_[y0*s+x0] > 0;
}

std::vector<u8> Zone::meets(const i64* boxes, i64 n) const {
    std::vector<u8> out(n);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) out[i] = hit(boxes + 4*i);
    return out;
}

Stream Zone::select(const i64* x, const i64* y, i64 nv, const i64* sizes,
                    i64 n, const Zone* also) const {
    // Only one fixed-size box per ring is held, never an array of per-vertex
    // masks. Both zones read the same immutable boxes before stable gathering.
    auto boxes = ring_boxes(x, y, nv, sizes, n);
    auto offsets = starts(sizes, n);
    std::vector<u8> keep(n);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const i64* b = boxes.data() + 4*i;
        keep[i] = hit(b) || (also && also->hit(b));
    }
    Stream out;
    for (i64 r = 0; r < n; ++r) {
        if (!keep[r]) continue;
        out.sizes.push_back(sizes[r]);
        out.x.insert(out.x.end(), x + offsets[r], x + offsets[r] + sizes[r]);
        out.y.insert(out.y.end(), y + offsets[r], y + offsets[r] + sizes[r]);
    }
    return out;
}

std::vector<i64> unique_records(const std::vector<const i64*>& columns, i64 n) {
    if (n < 0 || columns.empty()) throw std::invalid_argument("placement records: invalid table");
    std::vector<i64> order(n);
    std::iota(order.begin(), order.end(), 0);
    auto less = [&](i64 a, i64 b) {
        for (const auto* c : columns) if (c[a] != c[b]) return c[a] < c[b];
        return a < b; // first occurrence of each record wins
    };
    auto equal = [&](i64 a, i64 b) {
        for (const auto* c : columns) if (c[a] != c[b]) return false;
        return true;
    };
    std::sort(order.begin(), order.end(), less);
    order.erase(std::unique(order.begin(), order.end(), equal), order.end());
    std::sort(order.begin(), order.end());
    return order;
}
std::vector<i64> pack_columns(const std::vector<const i64*>& columns, i64 n) {
    const i64 width = columns.size();
    if (n < 0 || !width || wide(n) * width > wide(std::vector<i64>().max_size()))
        throw std::invalid_argument("column packing: invalid dimensions");
    std::vector<i64> out(n * width);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r)
        for (i64 c = 0; c < width; ++c) out[r*width+c] = columns[c][r];
    return out;
}
std::vector<i64> concatenate(const std::vector<const i64*>& columns, const std::vector<i64>& sizes) {
    if (columns.size() != sizes.size()) throw std::invalid_argument("column concatenation: counts differ");
    auto offsets = starts(sizes.data(), sizes.size());
    wide count = 0;
    for (auto n : sizes) count += n;
    if (count > wide(std::vector<i64>().max_size())) throw std::length_error("column concatenation: too large");
    std::vector<i64> out(static_cast<std::size_t>(count));
    #pragma omp parallel for schedule(static)
    for (i64 c = 0; c < static_cast<i64>(columns.size()); ++c)
        if (sizes[c]) std::copy_n(columns[c], sizes[c], out.data() + offsets[c]);
    return out;
}
std::vector<i64> union_rows(const i64* a, i64 na, const i64* b, i64 nb) {
    std::vector<i64> out;
    if (na) out.insert(out.end(), a, a + na);
    if (nb) out.insert(out.end(), b, b + nb);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
PairTables owned_pairs(const i64* first, const i64* second, i64 n, const i64* tile) {
    std::vector<u8> keep(n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r) {
        // Preserve the original int64 column addition before comparing to
        // doubled, scalar tile bounds. No signed-overflow arithmetic.
        const i64 x = static_cast<i64>(word(first[4*r]) + word(first[4*r+2]));
        const i64 y = static_cast<i64>(word(first[4*r+1]) + word(first[4*r+3]));
        keep[r] = wide(x) >= 2*wide(tile[0]) && wide(x) < 2*wide(tile[2]) &&
                  wide(y) >= 2*wide(tile[1]) && wide(y) < 2*wide(tile[3]);
    }
    PairTables out;
    for (i64 r = 0; r < n; ++r) if (keep[r]) {
        out.first.insert(out.first.end(), first+4*r, first+4*r+4);
        out.second.insert(out.second.end(), second+4*r, second+4*r+4);
    }
    return out;
}
std::vector<i64> pair_result(const i64* first, const i64* second, i64 n) {
    std::vector<i64> out(8*n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r)
        for (i64 c = 0; c < 4; ++c) {
            out[c*n+r] = first[4*r+c];
            out[(c+4)*n+r] = second[4*r+c];
        }
    return out;
}
std::vector<i64> near_boxes(const i64* boxes, i64 nb, const i64* rows, i64 n,
                            const i64* tile, i64 halo) {
    for (i64 r = 0; r < n; ++r)
        if (rows[r] < 0 || rows[r] >= nb) throw std::out_of_range("near boxes: row outside table");
    std::vector<u8> keep(n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r) {
        const i64* b = boxes + 4*rows[r];
        keep[r] = wide(b[0]) <= wide(tile[2])+halo && wide(b[2]) >= wide(tile[0])-halo &&
                  wide(b[1]) <= wide(tile[3])+halo && wide(b[3]) >= wide(tile[1])-halo;
    }
    return choose(rows, n, keep.data(), false);
}
i64 owned_box_count(const i64* boxes, i64 n, const i64* tile) {
    std::vector<i64> owned;
    for (i64 r = 0; r < n; ++r) {
        const i64* b = boxes + 4*r;
        if (b[0] >= tile[0] && b[0] < tile[2] && b[1] >= tile[1] && b[1] < tile[3])
            owned.insert(owned.end(), b, b+4);
    }
    // Reuse the existing exact box-row primitive for twins and tied copies.
    return bridge::unique_sorted_rows4(owned.data(), owned.size()/4, owned.data());
}
std::vector<i64> grown_boxes(const i64* boxes, i64 n, i64 grow) {
    std::vector<i64> out(4*n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r)
        for (i64 c = 0; c < 4; ++c)
            out[4*r+c] = static_cast<i64>(word(boxes[4*r+c]) + (c < 2 ? word(0)-word(grow) : word(grow)));
    return out;
}
}  // namespace davinci::port::p7
