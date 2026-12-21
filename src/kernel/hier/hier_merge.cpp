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

#include "hier/hier_merge_detail.hpp"

namespace davinci::hier {

HierMerge::HierMerge(const HierarchyView& h, const RowsView& rows, uint32_t layer_key, int threads,
                     SharedPlacements placements, i64 memo_bytes)
    : layer_key_(layer_key),
      threads_(threads > 0 ? threads : omp_get_max_threads()),
      memo_bytes_(memo_bytes > 0 ? memo_bytes : 0) {
    stats_.stored_rows = rows.n;
    auto t0 = Clock::now();
    merge_cells(rows);
    stats_.t_merge = seconds_since(t0);
    t0 = Clock::now();
    const RowsView hulls{hx_.data(), hy_.data(), true, hsizes_.data(), hcell_.data(),
                         static_cast<i64>(hsizes_.size())};
    index_ = std::make_shared<Index>(h, std::vector<RowsView>{hulls}, 0, false, std::move(placements));
    stats_.t_index = seconds_since(t0);
    t0 = Clock::now();
    auto found = std::make_unique<Found>();
    search(*found);
    stats_.t_search = seconds_since(t0);
    t0 = Clock::now();
    resolve(*found);
    stats_.t_resolve = seconds_since(t0) - stats_.t_union;
}

HierMerge::~HierMerge() = default;

// Merge every cell's own rows in the cell's frame; the answers are kept
// cell after cell, hulls and holes apart, holes grouped by polygon.
void HierMerge::merge_cells(const RowsView& rows) {
    const i64 n = rows.n;
    auto vx = [&](i64 v) {
        return rows.coords64 ? static_cast<const i64*>(rows.x)[v] : static_cast<i64>(static_cast<const i32*>(rows.x)[v]);
    };
    auto vy = [&](i64 v) {
        return rows.coords64 ? static_cast<const i64*>(rows.y)[v] : static_cast<i64>(static_cast<const i32*>(rows.y)[v]);
    };
    std::vector<i64> voff(static_cast<std::size_t>(n) + 1, 0);
    for (i64 r = 0; r < n; ++r) voff[static_cast<std::size_t>(r) + 1] = voff[static_cast<std::size_t>(r)] + rows.sizes[r];
    // the rows of each cell, in row order
    i64 cell_max = -1;
    for (i64 r = 0; r < n; ++r) cell_max = std::max(cell_max, rows.cell[r]);
    const std::size_t nc = static_cast<std::size_t>(cell_max + 1);
    std::vector<i64> off(nc + 1, 0), verts(nc, 0);
    for (i64 r = 0; r < n; ++r) {
        ++off[static_cast<std::size_t>(rows.cell[r]) + 1];
        verts[static_cast<std::size_t>(rows.cell[r])] += rows.sizes[r];
    }
    for (std::size_t c = 0; c < nc; ++c) off[c + 1] += off[c];
    std::vector<i64> by_cell(static_cast<std::size_t>(n));
    {
        std::vector<i64> fill(off.begin(), off.end() - 1);
        for (i64 r = 0; r < n; ++r) by_cell[static_cast<std::size_t>(fill[static_cast<std::size_t>(rows.cell[r])]++)] = r;
    }
    std::vector<i64> cells;
    for (std::size_t c = 0; c < nc; ++c) {
        if (off[c + 1] > off[c]) cells.push_back(static_cast<i64>(c));
    }
    stats_.carrying_cells = static_cast<i64>(cells.size());
    // biggest first
    std::sort(cells.begin(), cells.end(), [&](i64 a, i64 b) {
        return verts[static_cast<std::size_t>(a)] != verts[static_cast<std::size_t>(b)]
                   ? verts[static_cast<std::size_t>(a)] > verts[static_cast<std::size_t>(b)]
                   : a < b;
    });
    std::vector<bridge::RingStream> merged(cells.size());
    auto merge_one = [&](std::size_t k) {
        const std::size_t c = static_cast<std::size_t>(cells[k]);
        std::vector<i64> x, y, sizes;
        x.reserve(static_cast<std::size_t>(verts[c]));
        y.reserve(static_cast<std::size_t>(verts[c]));
        for (i64 t = off[c]; t < off[c + 1]; ++t) {
            const i64 r = by_cell[static_cast<std::size_t>(t)];
            for (i64 v = voff[static_cast<std::size_t>(r)]; v < voff[static_cast<std::size_t>(r) + 1]; ++v) {
                x.push_back(vx(v));
                y.push_back(vy(v));
            }
            sizes.push_back(rows.sizes[r]);
        }
        bridge::RingSpans<int64_t> spans;
        spans.x = x.data();
        spans.y = y.data();
        spans.sizes = sizes.data();
        spans.ring_count = sizes.size();
        spans.vertex_count = x.size();
        spans.clockwise = false;
        api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key_));
        bridge::hull_and_hole_rings_from_polygon_set(set, merged[k]);
    };
    std::size_t first_shared = 0;
    while (first_shared < cells.size() && verts[static_cast<std::size_t>(cells[first_shared])] > kAloneVertices) {
        merge_one(first_shared++);
    }
    std::exception_ptr failure;
    std::mutex failure_lock;
    const std::ptrdiff_t ns = static_cast<std::ptrdiff_t>(cells.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_)
    for (std::ptrdiff_t k = static_cast<std::ptrdiff_t>(first_shared); k < ns; ++k) {
        try {
            merge_one(static_cast<std::size_t>(k));
        } catch (...) {
            std::lock_guard<std::mutex> hold(failure_lock);
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    // kept in cell order: hulls with their cell, holes with their polygon
    std::vector<std::size_t> by_id(cells.size());
    for (std::size_t k = 0; k < cells.size(); ++k) by_id[k] = k;
    std::sort(by_id.begin(), by_id.end(), [&](std::size_t a, std::size_t b) { return cells[a] < cells[b]; });
    hvoff_.assign(1, 0);
    ovoff_.assign(1, 0);
    hole_off_.assign(1, 0);
    for (std::size_t k : by_id) {
        bridge::RingStream& rs = merged[k];
        std::size_t v = 0;
        for (std::size_t r = 0; r < rs.sizes.size(); ++r) {
            const std::size_t len = static_cast<std::size_t>(rs.sizes[r]);
            // hulls come clockwise (negative area), holes counter-clockwise
            const bool hull = doubled_area(rs.x.data() + v, rs.y.data() + v, len) < 0;
            if (hull) {
                if (!hcell_.empty()) hole_off_.push_back(static_cast<i64>(osizes_.size()));
                hx_.insert(hx_.end(), rs.x.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.x.begin() + static_cast<std::ptrdiff_t>(v + len));
                hy_.insert(hy_.end(), rs.y.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.y.begin() + static_cast<std::ptrdiff_t>(v + len));
                hsizes_.push_back(static_cast<i64>(len));
                hcell_.push_back(cells[k]);
                hvoff_.push_back(static_cast<i64>(hx_.size()));
            } else {
                if (hcell_.empty()) throw std::logic_error("hier merge: a hole before any hull");
                ox_.insert(ox_.end(), rs.x.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.x.begin() + static_cast<std::ptrdiff_t>(v + len));
                oy_.insert(oy_.end(), rs.y.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.y.begin() + static_cast<std::ptrdiff_t>(v + len));
                osizes_.push_back(static_cast<i64>(len));
                oowner_.push_back(static_cast<i64>(hcell_.size()) - 1);
                ovoff_.push_back(static_cast<i64>(ox_.size()));
            }
            v += len;
        }
        std::vector<i64>().swap(rs.x);
        std::vector<i64>().swap(rs.y);
        std::vector<i64>().swap(rs.sizes);
    }
    if (!hcell_.empty()) hole_off_.push_back(static_cast<i64>(osizes_.size()));
    stats_.merged_polygons = static_cast<i64>(hsizes_.size());
    stats_.merged_holes = static_cast<i64>(osizes_.size());
    if (stats_.merged_polygons > std::numeric_limits<i32>::max()) {
        throw std::invalid_argument("hier merge: too many merged polygons");
    }
}

}  // namespace davinci::hier
