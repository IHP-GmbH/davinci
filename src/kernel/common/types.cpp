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

#include "common/types.hpp"

namespace davinci::common {
    void BBox::update(int64_t x, int64_t y) {
        if (x < min_x) min_x = x;
        if (y < min_y) min_y = y;
        if (x > max_x) max_x = x;
        if (y > max_y) max_y = y;
    }

    void BBox::merge(const BBox& other) {
        if (other.is_empty()) return;
        if (other.min_x < min_x) min_x = other.min_x;
        if (other.min_y < min_y) min_y = other.min_y;
        if (other.max_x > max_x) max_x = other.max_x;
        if (other.max_y > max_y) max_y = other.max_y;
    }

    bool BBox::is_empty() const {
        return min_x > max_x || min_y > max_y;
    }
}