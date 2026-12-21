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

#include "bridge/exact_detail.hpp"

namespace davinci::bridge {

using namespace exact_detail;

bool exact_split_spans_by_reach(const RingSpans<int32_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline, geometry::LayerPolygons* within_rows) {
    return split_spans_by_reach(rings, partner, most_reached, layer_key, far_rows, reached, by_outline,
                                within_rows);
}

bool exact_split_spans_by_reach(const RingSpans<int64_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline, geometry::LayerPolygons* within_rows) {
    return split_spans_by_reach(rings, partner, most_reached, layer_key, far_rows, reached, by_outline,
                                within_rows);
}

}  // namespace davinci::bridge
