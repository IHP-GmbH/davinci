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
#include "port/p8/columns.hpp"

namespace davinci::port::p8 {
// Exact decimal/fraction parsing; returned digits do not have a machine-width limit.
std::string length_dbu(const std::string& text, const std::string& dbu);
Buffers attributed_rows(Column sizes, Column variants, int64_t top, bool generated);
Buffers generated_rows(Column x, Column y, Column sizes, Column ident, Column frames, int threads);
}
