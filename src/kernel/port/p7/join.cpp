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

#include "port/p7/join.hpp"
#include "bridge/rings.hpp"
#include "bridge/row_unique.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace davinci::port::p7 {
namespace {
i64 sum(i64 a, i64 b) {
    if (b < 0 || a > std::numeric_limits<i64>::max()-b)
        throw std::overflow_error("join row count outside int64");
    return a+b;
}
void unique(std::vector<i64>& boxes) {
    boxes.resize(4*bridge::unique_sorted_rows4(boxes.data(), boxes.size()/4, boxes.data()));
}
void append(std::vector<i64>& dest, const std::vector<i64>& src) {
    const auto start = dest.size();
    if (src.size() > dest.max_size()-start) throw std::length_error("join stream too large");
    dest.resize(start+src.size());
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < static_cast<i64>(src.size()); ++i) dest[start+i] = src[i];
}
}

NearJoin::NearJoin(hier::MergeAudit& audit, const u8* keep, i64 nk, i64 images,
                   api::PolygonSet& partner, uint32_t key, i64 reach, i64 sloped_reach,
                   i64 cap, bool cells, i64 cell_halos, i64 cell_grid, i64 zone_grid)
    : audit_(audit), partner_(partner), key_(key), reach_(reach), sloped_reach_(sloped_reach),
      grid_(zone_grid), every_(images) {
    if (reach < 0 || sloped_reach < 0 || images < 0 || nk < 0 ||
        nk != static_cast<i64>(audit.row_boxes().size()))
        throw std::invalid_argument("join: invalid reach, count or keep column");
    if (nk) keep_.assign(keep, keep+nk);
    bridge::RingStream rings;
    bridge::rings_from_polygon_set(partner, rings);
    auto boxes = ring_boxes(rings.x.data(), rings.y.data(), rings.x.size(),
                            rings.sizes.data(), rings.sizes.size());
    const i64 grow = std::max(reach, sloped_reach);
    zone_ = std::make_unique<Zone>(boxes.data(), boxes.size()/4, grow, grid_);
    TileCursor cursor(audit, keep, nk, images, boxes.data(), boxes.size()/4, true,
                      grow, cap, cells, grow, cell_halos, cell_grid);
    near_ = cursor.gather();
}

void NearJoin::add(const i64* x, const i64* y, i64 nv, const i64* sizes, i64 n) {
    if (phase_ != 0 && phase_ != 2) throw std::invalid_argument("join is not accepting operands");
    // Validate and select before updating state, so malformed streams do not
    // change the row budget or leave partially appended coordinate columns.
    auto selected = zone_->select(x, y, nv, sizes, n, slopes_.get());
    const auto every = phase_ == 0 ? sum(every_, n) : every_;
    const auto operands = sum(operands_, selected.sizes.size());
    append(stream_.x, selected.x); append(stream_.y, selected.y);
    append(stream_.sizes, selected.sizes);
    every_ = every; operands_ = operands;
}

void NearJoin::assemble() {
    const i64 n = near_.size()/4;
    auto boxes = box_rings(near_.data(), n);
    std::vector<i64> x(boxes.begin(), boxes.begin()+4*n), y(boxes.begin()+4*n, boxes.end());
    append(stream_.x, x); append(stream_.y, y);
    append(stream_.sizes, std::vector<i64>(n, 4));
    held_ = bridge::polygon_set_from_rings(key_, stream_.x.data(), stream_.y.data(),
                                          stream_.sizes.data(), stream_.sizes.size(), false);
    stream_ = {};
}

int NearJoin::prepare() {
    if (phase_ != 0) throw std::invalid_argument("join already prepared");
    assemble();
    reached_ = bridge::rows_in_reach(*held_, partner_, reach_, every_/2, false, sloped_reach_);
    if (static_cast<__int128>(2)*reached_.size() > every_) {
        held_.reset(); phase_ = -1;
        return 0;
    }
    auto picked = bridge::select_polygons(*held_, reached_.data(), reached_.size());
    bridge::RingStream rings;
    bridge::rings_from_polygon_set(*picked, rings);
    auto boxes = classified_boxes(rings.x.data(), rings.y.data(), rings.x.size(),
                                   rings.sizes.data(), rings.sizes.size(), true, 0, 0);
    if (boxes.empty()) { phase_ = 1; return 1; }
    std::vector<hier::Box> queries(boxes.size()/4);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < static_cast<i64>(queries.size()); ++i)
        queries[i] = {boxes[4*i], boxes[4*i+1], boxes[4*i+2], boxes[4*i+3]};
    const auto crossing = audit_.placed_rows_touching(queries, keep_.data(),
                                                      std::numeric_limits<i64>::max()-1);
    const auto offset = near_.size();
    near_.resize(offset+4*crossing.size());
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < static_cast<i64>(crossing.size()); ++i) {
        near_[offset+4*i] = crossing[i].x0; near_[offset+4*i+1] = crossing[i].y0;
        near_[offset+4*i+2] = crossing[i].x1; near_[offset+4*i+3] = crossing[i].y1;
    }
    if (!crossing.empty()) unique(near_);
    slopes_ = std::make_unique<Zone>(boxes.data(), boxes.size()/4, 0, grid_);
    held_.reset(); reached_.clear(); operands_ = 0; phase_ = 2;
    return 2;
}

JoinCarrier NearJoin::finish() {
    if (phase_ != 1 && phase_ != 2) throw std::invalid_argument("join is not ready");
    if (phase_ == 2) {
        assemble();
        reached_ = bridge::rows_in_reach(*held_, partner_, reach_, -1, false, sloped_reach_);
    }
    JoinCarrier result;
    result.rows = bridge::select_polygons(*held_, reached_.data(), reached_.size());
    result.merged = bridge::merged_exact(*result.rows);
    result.images = near_.size()/4; result.operands = operands_;
    held_.reset(); near_.clear(); reached_.clear(); phase_ = 3;
    return result;
}
}  // namespace davinci::port::p7
