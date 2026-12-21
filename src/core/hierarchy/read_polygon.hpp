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

#include "hierarchy/layout_database.hpp"

namespace davinci::hierarchy {

struct ReadPolygon {
    uint32_t lay_id;
    bool promoted;
    TypedSpan x, y, sizes, variants, offsets;
    std::shared_ptr<ReadPromotion> promotion;
};

struct ReleaseRead {
    int layer;
    int datatype;
    LayerType type;

    uint32_t owner_id(const LayoutDatabase& db) const {
        return db.geometry().layers.find(static_cast<uint16_t>(layer),
                                         static_cast<uint16_t>(datatype), type);
    }

    bool release(const LayoutDatabase& db, std::shared_ptr<LayerTables>* retained) const {
        const auto key = (static_cast<uint32_t>(layer) << 16) | static_cast<uint32_t>(datatype);
        if (!retained) return db.forget_layer(key, type);
        *retained = db.detach_layer(key, type);
        return static_cast<bool>(*retained);
    }
};

ReadPolygon read_polygon_columns(LayoutDatabase&, int layer, int datatype);

} // namespace davinci::hierarchy
