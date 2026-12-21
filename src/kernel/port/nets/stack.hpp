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

#include "port/p5/graph.hpp"
#include "port/p8/columns.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace davinci::port::nets {

// True for the column types the casts below read: bool and every integer type
// (a float column is not one).
bool is_integer_column(int type) noexcept;

// One int64 column holding every value of an integer column, in one typed
// whole-column pass (a team past the shared grain). An unsigned 64 bit value
// past int64 throws std::overflow_error after the pass, which only flags it.
// The type is validated before the pass; a column that is not an integer one
// throws std::invalid_argument and nothing is allocated.
std::shared_ptr<p8::Buffer> widen_int64(p8::Column column);

// The same pass narrowing to uint32: a value outside uint32 (negative, or past
// 2**32 - 1) throws std::overflow_error after the pass. Always a new column.
std::shared_ptr<p8::Buffer> narrow_uint32(p8::Column column);

// What rows_and_forks answers for a whole stack. Per layer: use_labels says
// the layer is answered by its copy labels (no source, or a torn row);
// otherwise stored[k] is the net per stored row. torn holds one flag per
// stored row of the stack, in layer order.
struct StackRows {
    std::vector<p5::Column> stored;
    std::vector<uint8_t> use_labels;
    std::vector<uint8_t> torn;
};

// p5::stack_rows for every layer in order, into one torn column. Layer k reads
// labels[k] and, when has_source[k], sources[k]; counts[k] are its stored rows
// (not negative: the caller admits them); force[k] marks every row torn. The
// first layer to refuse throws what p5::stack_rows throws, as a layer-by-layer
// loop would.
StackRows stack_rows_all(const std::vector<p5::ColumnView>& labels,
                         const std::vector<p5::ColumnView>& sources,
                         const std::vector<uint8_t>& has_source,
                         const std::vector<int64_t>& counts,
                         const std::vector<uint8_t>& force);

// The rank of each of `groups` merged components when they are numbered in the
// order of their first ring: the earlier nets' rings come first (position i is
// roots[i]), the new copies' rings after them (position roots.size() + i is
// new_roots[i]), and a component no ring names comes last, in index order.
// One scan for the first position of each component and one scan that hands
// out ranks in position order: O(rings + groups), no sort. Refuses as
// p5::first_ring_order does: a negative count, then the first component id
// outside [0, groups) in roots, then in new_roots.
p5::Column first_ring_rank(p5::ColumnView roots, p5::ColumnView new_roots, int64_t groups);

// p5::carry_totals for every column against ONE remap, in column order. The
// remap is read once; the columns are summed side by side (one team pass over
// the columns, each column's sum in its own row order). Refuses what a
// column-by-column loop would, with the same first refusal: a negative net
// count or a length that differs from the remap's (std::invalid_argument) at
// the first column it applies to, then within the columns before it the first
// of a sum past int64 (std::overflow_error) and a net id outside [0, nets)
// (std::invalid_argument), whichever comes first in row order. No column is
// summed after a refused one.
std::vector<p5::Column> carry_totals_all(const std::vector<p5::ColumnView>& values,
                                         p5::ColumnView remap, int64_t nets);

// p5::gather of every index column from one value column, in column order; the
// first column holding an index outside the values throws what p5::gather throws.
std::vector<p5::Column> gather_all(p5::ColumnView values, const std::vector<p5::ColumnView>& indices);

// What relabel_all answers for a whole extended stack, per layer in order.
// use_labels: the layer is answered by its copy labels (the caller's slice);
// otherwise columns[k] is its net per stored row (renamed, or stored from the
// copies). torn_layer: the layer has a source and a stored row of it is torn.
// torn holds one flag per stored row of the stack, in layer order.
struct Relabelled {
    std::vector<p5::Column> columns;
    std::vector<uint8_t> use_labels;
    std::vector<uint8_t> torn_layer;
    std::vector<uint8_t> torn;
};

// The labels of every layer after an extension, in one call and in layer order.
// A layer with renamed[k] set is an earlier layer whose rows stayed whole:
// labels[k] holds its earlier net per stored row and the answer is
// p5::gather(net_of_old, labels[k]); its flags are all clear. Any other layer
// is answered as stack_rows_all answers it (labels[k] its copy labels,
// sources[k] when has_source[k], force[k] marks every row torn). counts[k] are
// the layer's stored rows (not negative: the caller admits them). The first
// layer to refuse throws what its kernel throws, as a layer-by-layer loop would.
Relabelled relabel_all(p5::ColumnView net_of_old,
                       const std::vector<p5::ColumnView>& labels,
                       const std::vector<p5::ColumnView>& sources,
                       const std::vector<uint8_t>& renamed,
                       const std::vector<uint8_t>& has_source,
                       const std::vector<int64_t>& counts,
                       const std::vector<uint8_t>& force);

}  // namespace davinci::port::nets
