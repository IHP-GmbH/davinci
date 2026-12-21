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

namespace davinci::bridge {

std::unique_ptr<api::EdgeSet> edge_set_from_rows(
    uint32_t layer_key, const int32_t* rows, size_t edge_count, bool reverse);

std::unique_ptr<api::EdgeSet> select_edge_rows(
    api::EdgeSet& set, const int64_t* rows, size_t count);

}  // namespace davinci::bridge
