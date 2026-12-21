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

namespace davinci::port::commands {

// The identity variant of the settled top cell: ident[top], indexed like a NumPy column
// (a negative index counts from the end; out of range throws std::out_of_range).
int64_t top_variant(p8::Column ident, int64_t top);

// Row sizes and the variant each row's frame belongs to, both int64. A generated layer's rows
// are all in the top's frame (variants unused). A column already int64 is not copied: its entry
// is left null (cast_* false). Every row is checked before the parallel pass. Returns no columns when a stored variant column
// does not match the rows one for one.
p8::Buffers attributed_columns(p8::Column sizes, p8::Column variants, p8::Column ident, int64_t top,
                               bool generated, bool cast_sizes, bool cast_variants);

// Ring sizes and variants as uint32 columns (a value outside uint32 throws std::overflow_error naming
// its column, variants first), the pair an owner's polygon array holds: {variants, counts}, null where cast_* is false.
p8::Buffers owner_columns(p8::Column sizes, p8::Column variants, bool cast_sizes, bool cast_variants);

// The edges of polygon rings as drawn: one per stored vertex, edge j ENDING at vertex j and starting at the
// ring's previous vertex (its last, for the first). Returns {owner (int64), x1, y1, x2, y2}; the owner is the
// ring's row, or index_ref[row] when has_ref. Coordinates keep the input width.
p8::Buffers drawn_edges(p8::Column x, p8::Column y, p8::Column sizes, p8::Column index_ref, bool has_ref);

}  // namespace davinci::port::commands
