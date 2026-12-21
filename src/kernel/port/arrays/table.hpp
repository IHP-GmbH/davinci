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

#include "../owners/store_payload.hpp"
#include "../p8/columns.hpp"

namespace davinci::port::arrays {

using owners::StoreColumn;

void bind_buffer(StoreColumn& target, const std::shared_ptr<p8::Buffer>& buffer);
p8::Column stored_view(const StoreColumn& col);

struct EdgeField {
    bool same_rows;
    int type;
};

enum class EdgeIssue { Valid, Length, PolygonId, Coordinates };
EdgeIssue edge_schema(const EdgeField* fields) noexcept;

// The public inspector converts even floating and unsigned coordinates to Python integers.
struct BoxScalar {
    int type = p8::I64;
    int64_t integer = 0;
    uint64_t positive = 0;
    double real = 0;
};

struct BoxRow {
    bool present = false;
    BoxScalar corners[4];
};

// A non-scalar index or foreign slot uses the public object's indexing protocol.
bool bbox_at(const owners::StoredTable& table, int64_t index, BoxRow& box);
bool bbox_at(const p8::Column* columns, int64_t index, BoxRow& box);

}  // namespace davinci::port::arrays
