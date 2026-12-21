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
#include "port/arrays/label_boxes.hpp"
#include "bridge/ring_tidy.hpp"

namespace davinci::port::arrays {

void CheckedLabelBoxes::build(p8::Column x, p8::Column y, int64_t left, int64_t bottom,
                              int64_t right, int64_t top) {
    corners = p8::point_boxes(x, y, left, bottom, right, top);
}

void CheckedLabelBoxes::tidy(bool narrow, hier::command::Coordinates& result) {
    const auto rings = corners[2]->size;
    const auto* sizes = corners[2]->words.data();
    if (narrow) {
        // Narrow only after all four generated sides have passed their window.
        for (auto axis : {0, 1})
            corners[axis] = p8::convert(p8::buffer_column(*corners[axis]), p8::I32, {}, false);
        bridge::tidy_rings(static_cast<const int32_t*>(corners[0]->data()),
                           static_cast<const int32_t*>(corners[1]->data()), sizes, rings,
                           true, true, 0, result.x32, result.y32, result.sizes);
    } else {
        bridge::tidy_rings(corners[0]->words.data(), corners[1]->words.data(), sizes, rings,
                           true, true, 0, result.x64, result.y64, result.sizes);
    }
    corners.clear();
}

}  // namespace davinci::port::arrays
