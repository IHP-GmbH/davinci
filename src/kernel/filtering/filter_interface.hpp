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
#include "filtering/types.hpp"
#include "geometry/types.hpp"
#include <memory>
#include <functional>

namespace davinci::filtering {

    class PolygonFilter {
    protected:
        NumericCondition m_condition;
        uint32_t m_target_layer = 0;

    public:
        virtual ~PolygonFilter() = default;
        
        void configure(uint32_t layer, const NumericCondition& cond) {
            m_target_layer = layer;
            m_condition = cond;
        }

        /**
         * @brief Filters the input polygons, keeping only those that match the condition.
         * @param input The full set of polygons for a specific layer.
         * @return A new LayerPolygons object containing ONLY the matching shapes.
         */
        virtual geometry::LayerPolygons apply(const geometry::LayerPolygons& input) = 0;

        // Factory creator type signature for the Engine registry
        using Creator = std::function<std::unique_ptr<PolygonFilter>()>;
    };
}