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

// THE DEEP MERGE OF A LABELLED LAYER (a net column riding on the rows), kept in
// the cells its groups resolve in.
//
// The caller resolves the layer's rows at halo zero first (every ring that
// touches a ring of another cell lifted into a common frame), so whatever one
// merged polygon joins is already in one frame. Each frame is merged on its own,
// and every merged polygon takes the label of the lowest source ring that
// interacts with it (touching counts) in the same frame -- the rule the flat
// labelled merge applies over the whole layer, applied frame by frame. Rings
// that touch are one net by construction, so any contributor would give the
// same label; the lowest one makes the answer independent of thread count.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace davinci::port::p2 {

// The answer: one merged ring stream (int64, product convention: clockwise
// outers, holes keyholed in), and per ring its frame (ascending) and its label.
// `refusal` is non-zero (the sizer's refusal code) when a frame's merge was
// refused; the columns are empty then.
struct LabelledMerge {
    std::vector<std::int64_t> x, y, sizes, frame, label;
    std::int32_t refusal = 0;
};

// Merge `source_rings` rings (vertices `x`/`y`, `vertex_count` in all,
// `sizes` per ring) frame by frame (`ring_frame` per ring) and label every
// merged ring from its contributors: `ring_row[r]` names the row of `row_label`
// (`row_count` entries) that source ring r came from.
//
// Throws std::invalid_argument when the sizes do not tile the columns or a
// ring names a row outside `row_label`, std::runtime_error when a merged ring
// has no contributing source ring in its frame, std::overflow_error when one
// frame holds more rings than an int32 index can name.
// Work: the per-frame merge (as the deep merge), then per frame one interaction
// pass of its merged polygons against its source rings (one spatial index per
// frame); frames spread over the threads, a frame holding more than its share
// of the rings run on its own with the threads inside it.
// Memory: the answer (16 bytes per vertex, 24 per ring), plus per frame being
// labelled one 16-bytes-per-vertex copy of its source and merged rings.
template <class W>
LabelledMerge labelled_merge_per_frame(std::uint32_t layer_key, const W* x, const W* y,
                                       const std::int64_t* sizes, std::size_t source_rings,
                                       std::uint64_t vertex_count, const std::int64_t* ring_frame,
                                       const std::int64_t* ring_row, const std::int64_t* row_label,
                                       std::size_t row_count, int threads);

extern template LabelledMerge labelled_merge_per_frame<std::int32_t>(
    std::uint32_t, const std::int32_t*, const std::int32_t*, const std::int64_t*, std::size_t, std::uint64_t,
    const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, int);
extern template LabelledMerge labelled_merge_per_frame<std::int64_t>(
    std::uint32_t, const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, std::uint64_t,
    const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, int);

}  // namespace davinci::port::p2
