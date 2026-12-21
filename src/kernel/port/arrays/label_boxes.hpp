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

#include "hier/command_columns.hpp"
#include "port/p8/columns.hpp"

namespace davinci::port::arrays {

class CheckedLabelBoxes {
public:
    void build(p8::Column x, p8::Column y, int64_t left, int64_t bottom,
               int64_t right, int64_t top);
    void tidy(bool narrow, hier::command::Coordinates& result);
    p8::Buffers corners;
};

}  // namespace davinci::port::arrays
