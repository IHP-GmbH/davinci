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

#include "bridge/rings.hpp"
#include "port/p2/owned_column.hpp"
#include "connectivity/net_components.hpp"
#include "port/p2/labelled_merge.hpp"
#include "port/p2/row_columns.hpp"

namespace davinci::port::p2 {

void projection_columns(api::PolygonSet& region, int64_t variant, bridge::RingStream& rings,
                        std::vector<int64_t>& starts, std::vector<uint32_t>& owners);

bool rows_sloped(const connectivity::RingSpan& stream, size_t available);

LabelledMerge labelled_merge(uint32_t key, const connectivity::RingSpan& stream,
                             RowSpan frames, RowSpan rows, RowSpan labels, int threads, bool immutable_metadata);

bool take_resolved_coordinate(std::vector<int64_t>& values, bool narrow, hierarchy::TypedSpan& out);

struct GeneratedColumns {
    hierarchy::TypedSpan x, y, sizes, counts, variants, offsets;
};

GeneratedColumns finish_labelled_rows(const hierarchy::TypedSpan& x, const hierarchy::TypedSpan& y,
                                      const hierarchy::TypedSpan& sizes, RowSpan ident,
                                      const hierarchy::TypedSpan& frames, bool narrow, int threads);

}  // namespace davinci::port::p2
