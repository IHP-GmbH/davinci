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

#pragma once

#include "port/p7/cover.hpp"
#include "port/p7/frames.hpp"
#include "port/p7/measures.hpp"
#include "port/stream/region_build.hpp"

namespace davinci::port::p7 {

// Published cover results own their allocations independently of the cut state.
struct RingColumns {
    hierarchy::TypedSpan x, y, sizes, first, cell, owner;
};
RingColumns take_ring_columns(Rings& rings, bool wide);

class FrameColumns {
public:
    void bind(const void* const* fields, const i64* lengths, bool is_wide, bool has_owner);
    FrameView read(std::array<stream::StreamBuffer, 5>& aligned) const;
    bool wide = false;
private:
    std::array<stream::StreamColumn, 5> columns_{};
};

FrameResult merge_columns(const FrameColumns& columns, const i64* picked, const i64* cells,
                          i64 count, i64 gap, i64 limit);
FrameResult resolve_columns(const FrameColumns& columns, const u8* chosen, i64 nc,
                            const i64* cells, i64 nv, i64 gap, i64 limit);
std::vector<u8> orient_columns(const FrameColumns& columns);
hierarchy::TypedSpan frame_owners(const std::vector<i64>& owners);
void export_frame_owners(const std::vector<i64>& owners, uint32_t* destination);

class SignedRegions {
public:
    void bind(std::vector<region_build::Region> owners, std::vector<i64> signs);
    std::string area() const;
    bool windows(const bridge::WindowGrid& grid, std::vector<i64>& out) const;
private:
    std::vector<region_build::Region> owners_;
    std::vector<api::PolygonSet*> regions_;
    std::vector<i64> signs_;
};

}  // namespace davinci::port::p7
