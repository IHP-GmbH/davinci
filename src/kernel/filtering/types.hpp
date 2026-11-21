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
#include <string>
#include <cstdint>
#include <limits>

namespace davinci::filtering {

    struct NumericCondition {
        double min_val = std::numeric_limits<double>::lowest();
        double max_val = std::numeric_limits<double>::max();
        bool max_inclusive = false;
        
        // Check if value passes the condition
        bool matches(double value) const {
            if (value < min_val) {
                return false;
            }
            return max_inclusive ? value <= max_val : value < max_val;
        }
    };

    struct FilterDefinition {
        std::string type;       // e.g., "area", "perimeter", "bbox_width"
        uint32_t target_layer;
        NumericCondition condition; 
    };
}
