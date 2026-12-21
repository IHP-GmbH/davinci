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

#include "port/p7/tiles.hpp"
#include "port/p7/command_columns.hpp"
#include "port/layout/placement_columns.hpp"
#include "port/stream/result_column.hpp"
#include "bridge/row_unique.hpp"
#include "bridge/rings.hpp"
#include "api/polygon_set.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace davinci::port::p7 {
namespace {
using wide = __int128;
i64 checked(wide v) {
    if (v < std::numeric_limits<i64>::min() || v > std::numeric_limits<i64>::max())
        throw std::overflow_error("tile coordinate outside int64");
    return static_cast<i64>(v);
}
void unique(std::vector<i64>& boxes) {
    boxes.resize(4 * bridge::unique_sorted_rows4(boxes.data(), boxes.size()/4, boxes.data()));
}
PairTables check_pairs(api::PolygonSet& subject, api::PolygonSet& partner,
                       const checks::CheckOptions& options, bool wide_output) {
    bridge::PairColumns columns;
    bridge::region_distance_pairs(subject, &partner, checks::CompareOp::Lt, options, wide_output, columns);
    const i64 rows = columns.rows();
    PairTables packed;
    packed.first.resize(4*rows); packed.second.resize(4*rows);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < rows; ++r)
        for (i64 c = 0; c < 4; ++c) {
            packed.first[4*r+c] = wide_output ? static_cast<const i64*>(columns.data())[c*rows+r]
                                             : static_cast<const std::int32_t*>(columns.data())[c*rows+r];
            packed.second[4*r+c] = wide_output ? static_cast<const i64*>(columns.data())[(c+4)*rows+r]
                                              : static_cast<const std::int32_t*>(columns.data())[(c+4)*rows+r];
        }
    return packed;
}

}

void FrameColumns::bind(const void* const* fields, const i64* lengths, bool is_wide, bool has_owner) {
    if (lengths[2] != lengths[3] || (has_owner && lengths[4] != lengths[3]))
        throw std::invalid_argument("frame ring column counts differ");
    wide = is_wide;
    for (size_t i = 0; i < columns_.size(); ++i) {
        const size_t width = i < 2 && !wide ? sizeof(int32_t) : sizeof(i64);
        columns_[i] = {static_cast<const unsigned char*>(fields[i]), lengths[i],
                       static_cast<ptrdiff_t>(width), width};
    }
}

FrameView FrameColumns::read(std::array<stream::StreamBuffer, 5>& aligned) const {
    // A later external converter may have edited a borrowed unaligned column.
    // Align it at the point of use. Each worker owns its temporary storage.
    std::array<const void*, 5> fields;
    for (size_t i = 0; i < fields.size(); ++i) {
        aligned[i].assign(columns_[i], columns_[i].width);
        fields[i] = aligned[i].data();
    }
    return {fields[0], fields[1], static_cast<const i64*>(fields[2]),
            static_cast<const i64*>(fields[3]), static_cast<const i64*>(fields[4]),
            columns_[0].count, columns_[3].count, wide};
}

FrameResult merge_columns(const FrameColumns& columns, const i64* picked, const i64* cells,
                          i64 count, i64 gap, i64 limit) {
    std::array<stream::StreamBuffer, 5> aligned;
    return merge_frames(columns.read(aligned), picked, cells, count, gap, limit);
}

FrameResult resolve_columns(const FrameColumns& columns, const u8* chosen, i64 nc,
                            const i64* cells, i64 nv, i64 gap, i64 limit) {
    std::array<stream::StreamBuffer, 5> aligned;
    return resolve_frames(columns.read(aligned), chosen, nc, cells, nv, gap, limit);
}

std::vector<u8> orient_columns(const FrameColumns& columns) {
    std::array<stream::StreamBuffer, 5> aligned;
    return counter_clockwise(columns.read(aligned));
}

hierarchy::TypedSpan frame_owners(const std::vector<i64>& owners) {
    auto converted = layout::cast_column<uint32_t>(owners);
    return stream::take_result(converted);
}

void export_frame_owners(const std::vector<i64>& owners, uint32_t* destination) {
    std::copy(owners.begin(), owners.end(), destination);
}

void SignedRegions::bind(std::vector<region_build::Region> owners, std::vector<i64> signs) {
    owners_ = std::move(owners);
    signs_ = std::move(signs);
    regions_.resize(owners_.size());
    std::transform(owners_.begin(), owners_.end(), regions_.begin(),
                   [](const auto& region) { return region.get(); });
}

std::string SignedRegions::area() const {
    return signed_area(regions_, signs_);
}

bool SignedRegions::windows(const bridge::WindowGrid& grid, std::vector<i64>& out) const {
    return signed_windows(regions_, signs_, grid, out);
}

TileCursor::TileCursor(hier::MergeAudit& audit, const u8* keep, i64 nk, i64 images,
                       const i64* partners, i64 np, bool partnered, i64 halo,
                       i64 cap, bool cells, i64 grow, i64 cell_halos, i64 grid_side)
    : audit_(audit), partnered_(partnered), cells_(partnered && cells),
      halo_(halo), cap_(cap), grow_(grow), cell_halos_(cell_halos), grid_side_(grid_side) {
    if (nk < 0 || nk != static_cast<i64>(audit.box_span().size()))
        throw std::invalid_argument("tile cursor: one keep value per row");
    if (images < 0 || halo < 0 || cap <= 0 || cap == std::numeric_limits<i64>::max() ||
        grow < 0 || cell_halos < 0 || grid_side <= 0 || np < 0)
        throw std::invalid_argument("invalid tile settings");
    for (i64 i = 0; i < np; ++i)
        if (partners[4*i] > partners[4*i+2] || partners[4*i+1] > partners[4*i+3])
            throw std::invalid_argument("reversed partner box");
    if (nk) keep_.assign(keep, keep+nk);
    if (np) partners_.assign(partners, partners+4*np);
    if (images && nk) {
        const auto box = audit_.image_box();
        if (!box.empty()) grid(box, images);
    }
}

void TileCursor::grid(const hier::Box& box, i64 images) {
    const wide width = wide(box.x1)+1-box.x0, height = wide(box.y1)+1-box.y0;
    const i64 want = std::max(i64(1), checked((2*wide(images)+cap_-1)/cap_));
    // Preserve the reference's floating square root and ties-to-even rounding
    // for grid shape only. Tile borders and all geometric tests stay integer.
    const double root = std::sqrt(static_cast<double>(wide(want)*width) / static_cast<double>(height));
    const double base = std::floor(root), fraction = root-base;
    const double rounded = base + (fraction > .5 || (fraction == .5 && std::fmod(base, 2.) != 0.));
    const i64 nx = std::max(i64(1), rounded >= want ? want : static_cast<i64>(rounded));
    const i64 ny = checked((wide(want)+nx-1)/nx);
    const i64 size = checked(wide(nx)*ny);
    // Check endpoint conversion before parallel work (exceptions cannot cross OpenMP).
    checked(wide(box.x1)+1); checked(wide(box.y1)+1);
    std::vector<i64> xs(checked(wide(nx)+1)), ys(checked(wide(ny)+1));
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i <= nx; ++i) xs[i] = static_cast<i64>(box.x0 + width*i/nx);
    #pragma omp parallel for schedule(static)
    for (i64 j = 0; j <= ny; ++j) ys[j] = static_cast<i64>(box.y0 + height*j/ny);
    Tiles buckets;
    if (partnered_) buckets = boxes_by_tile(partners_.data(), partners_.size()/4,
                                             xs.data(), xs.size(), ys.data(), ys.size(), halo_);
    stack_.resize(size);
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < size; ++k) {
        const i64 i = k/ny, j = k%ny;
        auto& state = stack_[k];
        state.bounds = {xs[i], ys[j], xs[i+1], ys[j+1]};
        if (partnered_)
            state.near.assign(buckets.ids.begin()+buckets.offsets[k],
                              buckets.ids.begin()+buckets.offsets[k+1]);
    }
    std::erase_if(stack_, [](const State& s) {
        return s.bounds[0] >= s.bounds[2] || s.bounds[1] >= s.bounds[3];
    });
}

bool TileCursor::next(TileBatch& out) {
    out = {};
    while (!stack_.empty()) {
        State state = std::move(stack_.back()); stack_.pop_back();
        const auto t = state.bounds;
        if (partnered_) {
            state.near = near_boxes(partners_.data(), partners_.size()/4,
                                    state.near.data(), state.near.size(), t.data(), halo_);
            if (state.near.empty()) continue;
        }
        // Match the former int64 query conversion; never wrap a query boundary.
        std::vector<i64> query{checked(wide(t[0])-halo_), checked(wide(t[1])-halo_),
                                checked(wide(t[2])+halo_), checked(wide(t[3])+halo_)};
        if (cells_) {
            std::vector<i64> near(4*state.near.size());
            #pragma omp parallel for schedule(static)
            for (i64 i = 0; i < static_cast<i64>(state.near.size()); ++i)
                std::copy_n(partners_.data()+4*state.near[i], 4, near.data()+4*i);
            // The existing grid kernel uses int64 differences and products.
            // Validate that its arithmetic fits before passing widened bounds.
            const wide spanx = wide(query[2])-query[0], spany = wide(query[3])-query[1];
            checked(spanx+grid_side_); checked(spany+grid_side_);
            checked(wide(cell_halos_)*halo_);
            for (i64 c = 0; c < static_cast<i64>(near.size()); ++c)
                checked(wide(near[c]) + (c%4 < 2 ? -wide(grow_) : wide(grow_)));
            query = reached_cells(near.data(), state.near.size(), t.data(), halo_, grow_, cell_halos_, grid_side_);
        }
        std::vector<hier::Box> queries(query.size()/4);
        #pragma omp parallel for schedule(static)
        for (i64 i = 0; i < static_cast<i64>(queries.size()); ++i)
            queries[i] = {query[4*i], query[4*i+1], query[4*i+2], query[4*i+3]};
        auto found = audit_.placed_rows_touching(queries, keep_.data(), cap_);
        if (found.size() > static_cast<std::size_t>(cap_)) {
            const wide width = wide(t[2])-t[0], height = wide(t[3])-t[1];
            if (std::max(width, height) > 4*wide(halo_)+2) {
                State first = state, second = std::move(state);
                if (width >= height) {
                    const i64 mid = static_cast<i64>(wide(t[0])+width/2);
                    first.bounds[2] = mid; second.bounds[0] = mid;
                } else {
                    const i64 mid = static_cast<i64>(wide(t[1])+height/2);
                    first.bounds[3] = mid; second.bounds[1] = mid;
                }
                stack_.push_back(std::move(first)); stack_.push_back(std::move(second));
                continue;
            }
            found = audit_.placed_rows_touching(queries, keep_.data(), std::numeric_limits<i64>::max()-1);
        }
        if (found.empty()) continue;
        out.bounds.assign(t.begin(), t.end());
        out.boxes.resize(4*found.size());
        #pragma omp parallel for schedule(static)
        for (i64 i = 0; i < static_cast<i64>(found.size()); ++i) {
            out.boxes[4*i] = found[i].x0; out.boxes[4*i+1] = found[i].y0;
            out.boxes[4*i+2] = found[i].x1; out.boxes[4*i+3] = found[i].y1;
        }
        if (queries.size() != 1) unique(out.boxes);
        out.near = std::move(state.near);
        return true;
    }
    return false;
}

std::vector<i64> TileCursor::gather() {
    TileBatch batch;
    std::vector<i64> boxes;
    while (next(batch)) boxes.insert(boxes.end(), batch.boxes.begin(), batch.boxes.end());
    unique(boxes);
    return boxes;
}

i64 TileCursor::count() {
    TileBatch batch;
    i64 result = 0;
    while (next(batch)) result = checked(wide(result)+owned_box_count(batch.boxes.data(), batch.boxes.size()/4,
                                                                   batch.bounds.data()));
    return result;
}

TilePairs TileCursor::check(api::PolygonSet& partner, std::uint32_t key,
                           const checks::CheckOptions& options, bool by_rows,
                           i64 reach, i64 sloped_reach, i64 few_partners, bool wide_output,
                           api::PolygonSet* negative_part) {
    if (options.pool != checks::POOL_TWO_LAYER || options.net_match != checks::NetMatch::Any ||
        reach < 0 || sloped_reach < 0 || few_partners < 0)
        throw std::invalid_argument("invalid tiled check settings");
    if (negative_part && !options.negative)
        throw std::invalid_argument("whole flat part is for negative checks");
    if (options.negative && partnered_)
        throw std::invalid_argument("negative checks require every subject tile");
    if (by_rows && (!partnered_ || partners_.size()/4 != bridge::polygon_count(partner)))
        throw std::invalid_argument("one partner box per polygon required");
    const bool near_only = !options.rect_modes && !options.negative && !options.whole_edges &&
                           options.min_proj_dbu == 0 && options.max_proj_dbu < 0;
    TilePairs result;
    TileBatch batch;
    std::unique_ptr<bridge::PolygonRows> partner_rows;
    if (by_rows) partner_rows = std::make_unique<bridge::PolygonRows>(partner);
    while (next(batch)) {
        ++result.tiles;
        std::unique_ptr<api::PolygonSet> selected_partner;
        auto* theirs = &partner;
        if (by_rows && batch.near.size() != partners_.size()/4) {
            selected_partner = partner_rows->select(batch.near.data(), batch.near.size());
            theirs = selected_partner.get();
        }
        // The former _ReachedRows receiver always asked for reached rows,
        // merged those when at most half, otherwise merged the whole tile.
        const i64 n = batch.boxes.size()/4;
        auto rings = box_rings(batch.boxes.data(), n);
        std::vector<i64> sizes(n, 4);
        auto carrier = bridge::polygon_set_from_rings(key, rings.data(), rings.data()+4*n,
                                                     sizes.data(), n, false);
        std::vector<i64> reached;
        if (!options.negative)
            reached = bridge::rows_in_reach(*carrier, *theirs, reach, n/2, !near_only, sloped_reach);
        std::unique_ptr<api::PolygonSet> mine, near;
        if (!options.negative && 2*wide(reached.size()) <= n) {
            auto selection = bridge::select_polygons(*carrier, reached.data(), reached.size());
            mine = bridge::merged_exact(*selection);
        } else {
            mine = bridge::merged_exact(*carrier);
            const auto vertices = bridge::vertex_count(*mine);
            if (!options.negative && wide(bridge::vertex_count(*theirs))*few_partners <= vertices)
                near = bridge::polygons_near_partner_edges(*mine, *theirs, reach, sloped_reach, vertices/4);
        }
        auto packed = check_pairs(near ? *near : *mine, *theirs, options, wide_output);
        const i64 rows = packed.first.size()/4;
        auto owned = owned_pairs(packed.first.data(), packed.second.data(), rows, batch.bounds.data());
        result.pairs.first.insert(result.pairs.first.end(), owned.first.begin(), owned.first.end());
        result.pairs.second.insert(result.pairs.second.end(), owned.second.begin(), owned.second.end());
    }
    if (negative_part) {
        auto part = check_pairs(*negative_part, partner, options, wide_output);
        result.pairs.first.insert(result.pairs.first.end(), part.first.begin(), part.first.end());
        result.pairs.second.insert(result.pairs.second.end(), part.second.begin(), part.second.end());
    }
    return result;
}
}  // namespace davinci::port::p7
