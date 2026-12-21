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

#include "hierarchy/opened_layout.hpp"

namespace davinci::hierarchy {

inline TypedSpan coord_span(const OwnerToken& owner, common::CoordColumn& column) {
    return column.width == common::CoordWidth::Int32
        ? TypedSpan::from_column(owner, column.v32)
        : TypedSpan::from_column(owner, column.v64);
}

enum class DesignTable { Instances, Arrays, Edges };

struct DesignColumns {
    TypedSpan columns[11];
};

struct ReadLabels {
    uint32_t lay_id;
    bool promoted;
    TypedSpan variants, x, y;
    TextColumn words;
};

DesignColumns design_columns(OpenedLayout& layout, DesignTable table);
ReadLabels read_label_columns(LayoutDatabase& db, int layer, int texttype);

} // namespace davinci::hierarchy
