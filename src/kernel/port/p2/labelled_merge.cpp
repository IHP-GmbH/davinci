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

#include "port/p2/labelled_merge.hpp"

#include "bridge/sizer.hpp"
#include "filtering/polygon_relation.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

#include <omp.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

namespace davinci::port::p2 {
namespace {

// One frame's slice of the source stream: the source ring indices it holds,
// ascending (the stable sort below keeps stream order inside a frame).
struct FrameSlice {
    std::int64_t frame = 0;
    std::size_t first = 0;   // position in the frame-sorted ring order
    std::size_t count = 0;   // rings of this frame
};

// Append one product-convention ring (clockwise outer, holes keyholed in) to
// `polygons` as the geometry core holds a polygon: reversed to its winding,
// then turned positive if its signed area still says otherwise (a ring placed
// through a mirror keeps its vertex order, so its winding is not to be
// trusted). Coordinates are widened to int64 exactly.
template <class X>
void append_ring(const X* x, const X* y, std::uint64_t start, std::int64_t count,
                 geometry::LayerPolygons& polygons) {
    Clipper2Lib::Path64 path(static_cast<std::size_t>(count));
    for (std::int64_t v = 0; v < count; ++v) {
        const std::uint64_t at = start + static_cast<std::uint64_t>(count - 1 - v);
        path[static_cast<std::size_t>(v)] =
            Clipper2Lib::Point64(static_cast<std::int64_t>(x[at]), static_cast<std::int64_t>(y[at]));
    }
    if (Clipper2Lib::Area(path) < 0) std::reverse(path.begin(), path.end());
    polygons.paths.push_back(std::move(path));
}

// Label every merged ring of one frame: the label of the lowest source ring
// of the frame that interacts with it (touching counts).
//
// `order[first .. first+count)` are the frame's source rings; `merged` is the
// frame's merged answer; `ring_start` gives each source ring's first vertex.
// Rings of fewer than three vertices draw no area and contribute nothing.
// Writes `labels` (one per merged ring). Throws std::runtime_error for a
// merged ring nothing contributes to, std::overflow_error past int32 indices.
// Work: one spatial index over the merged polygons and one streamed
// interaction pass of the source rings against it.
template <class W>
void label_one_frame(std::uint32_t layer_key, const W* x, const W* y, const std::int64_t* sizes,
                     const std::vector<std::uint64_t>& ring_start, const std::size_t* order,
                     std::size_t count, const bridge::RingStream& merged, const std::int64_t* ring_row,
                     const std::int64_t* row_label, std::vector<std::int64_t>& labels) {
    const std::size_t merged_rings = merged.sizes.size();
    labels.assign(merged_rings, 0);
    if (merged_rings == 0) return;
    if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        merged_rings > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("labelled merge: one frame holds more rings than an int32 index names");
    }
    geometry::LayerPolygons pieces;
    pieces.layer_key = layer_key;
    pieces.paths.reserve(merged_rings);
    std::uint64_t at = 0;
    for (std::size_t r = 0; r < merged_rings; ++r) {
        if (merged.sizes[r] < 3) {
            throw std::runtime_error("labelled merge: a merged ring has fewer than three vertices");
        }
        append_ring(merged.x.data(), merged.y.data(), at, merged.sizes[r], pieces);
        at += static_cast<std::uint64_t>(merged.sizes[r]);
    }
    geometry::topology::assign_self_topology(pieces);

    // The frame's area-bearing source rings, and which stream ring each is.
    geometry::LayerPolygons sources;
    sources.layer_key = layer_key;
    std::vector<std::size_t> stream_ring;
    stream_ring.reserve(count);
    sources.paths.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t r = order[k];
        if (sizes[r] < 3) continue;
        append_ring(x, y, ring_start[r], sizes[r], sources);
        stream_ring.push_back(r);
    }
    geometry::topology::assign_self_topology(sources);

    // Every path is its own polygon and has three or more vertices, so the
    // relation's group g is merged ring g and its argument row s is source s.
    const auto contacts = filtering::interacting_polygon_groups(pieces, sources);
    if (contacts.size() != merged_rings) {
        throw std::runtime_error("labelled merge: merged polygons and their groups disagree");
    }
    for (std::size_t g = 0; g < merged_rings; ++g) {
        if (contacts[g].empty()) {
            throw std::runtime_error("labelled merge: a merged polygon has no contributing source ring");
        }
        std::size_t lowest = std::numeric_limits<std::size_t>::max();
        for (std::int32_t s : contacts[g]) lowest = std::min(lowest, stream_ring[static_cast<std::size_t>(s)]);
        labels[g] = row_label[ring_row[lowest]];
    }
}

}  // namespace

template <class W>
LabelledMerge labelled_merge_per_frame(std::uint32_t layer_key, const W* x, const W* y,
                                       const std::int64_t* sizes, std::size_t source_rings,
                                       std::uint64_t vertex_count, const std::int64_t* ring_frame,
                                       const std::int64_t* ring_row, const std::int64_t* row_label,
                                       std::size_t row_count, int threads) {
    LabelledMerge out;
    // Every ring's row is checked before any work, so the labelling below
    // can index without a test. (The sizer checks that the sizes tile.)
    for (std::size_t r = 0; r < source_rings; ++r) {
        if (ring_row[r] < 0 || static_cast<std::uint64_t>(ring_row[r]) >= row_count) {
            throw std::invalid_argument("labelled merge: a ring names a row outside the label column");
        }
    }
    std::vector<bridge::RingStream> answers;
    std::vector<std::int64_t> answer_frames;
    out.refusal = bridge::sized_rings_per_frame(layer_key, x, y, sizes, source_rings, vertex_count,
                                                ring_frame, 0, 0, 0, answers, answer_frames);
    if (out.refusal != 0) return out;

    std::vector<std::uint64_t> ring_start(source_rings + 1, 0);
    for (std::size_t r = 0; r < source_rings; ++r)
        ring_start[r + 1] = ring_start[r] + static_cast<std::uint64_t>(sizes[r]);

    // The source rings by frame, stream order kept inside a frame; the slices
    // line up with the sizer's answers, whose frames ascend the same way.
    std::vector<std::size_t> order(source_rings);
    for (std::size_t r = 0; r < source_rings; ++r) order[r] = r;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return ring_frame[a] < ring_frame[b]; });
    std::vector<FrameSlice> slices;
    for (std::size_t k = 0; k < source_rings; ++k) {
        if (slices.empty() || slices.back().frame != ring_frame[order[k]])
            slices.push_back(FrameSlice{ring_frame[order[k]], k, 0});
        ++slices.back().count;
    }
    if (slices.size() != answers.size()) {
        throw std::runtime_error("labelled merge: the per-frame merge answered a different frame count");
    }
    for (std::size_t f = 0; f < slices.size(); ++f) {
        if (slices[f].frame != answer_frames[f]) {
            throw std::runtime_error("labelled merge: the per-frame merge answered frames out of order");
        }
    }

    // A frame holding more than its share of the rings is labelled alone with
    // the threads inside its interaction pass; the rest side by side, a frame
    // per thread. The share comes from this run's own rings and threads.
    const int workers = threads > 0 ? threads : omp_get_max_threads();
    const std::size_t share = std::max<std::size_t>(1, source_rings / static_cast<std::size_t>(std::max(1, workers)));
    std::vector<std::vector<std::int64_t>> labels(slices.size());
    auto label_frame = [&](std::size_t f) {
        label_one_frame(layer_key, x, y, sizes, ring_start, order.data() + slices[f].first, slices[f].count,
                        answers[f], ring_row, row_label, labels[f]);
    };
    std::vector<std::size_t> side_by_side;
    for (std::size_t f = 0; f < slices.size(); ++f) {
        if (slices[f].count > share) label_frame(f);
        else side_by_side.push_back(f);
    }
    std::exception_ptr failure;
    const auto n_small = static_cast<std::int64_t>(side_by_side.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if (n_small > 1)
    for (std::int64_t i = 0; i < n_small; ++i) {
        try {
            label_frame(side_by_side[static_cast<std::size_t>(i)]);
        } catch (...) {
#pragma omp critical(davinci_port_p2_labelled_merge_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);

    // One stream, frame after frame; each frame's answer freed once copied,
    // so the answer never exists twice whole.
    std::size_t n_vertices = 0, n_rings = 0;
    for (const auto& answer : answers) {
        n_vertices += answer.x.size();
        n_rings += answer.sizes.size();
    }
    out.x.reserve(n_vertices);
    out.y.reserve(n_vertices);
    out.sizes.reserve(n_rings);
    out.frame.reserve(n_rings);
    out.label.reserve(n_rings);
    for (std::size_t f = 0; f < answers.size(); ++f) {
        auto& answer = answers[f];
        out.x.insert(out.x.end(), answer.x.begin(), answer.x.end());
        out.y.insert(out.y.end(), answer.y.begin(), answer.y.end());
        out.sizes.insert(out.sizes.end(), answer.sizes.begin(), answer.sizes.end());
        out.frame.insert(out.frame.end(), answer.sizes.size(), answer_frames[f]);
        out.label.insert(out.label.end(), labels[f].begin(), labels[f].end());
        answer = bridge::RingStream{};
        std::vector<std::int64_t>().swap(labels[f]);
    }
    return out;
}

template LabelledMerge labelled_merge_per_frame<std::int32_t>(
    std::uint32_t, const std::int32_t*, const std::int32_t*, const std::int64_t*, std::size_t, std::uint64_t,
    const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, int);
template LabelledMerge labelled_merge_per_frame<std::int64_t>(
    std::uint32_t, const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, std::uint64_t,
    const std::int64_t*, const std::int64_t*, const std::int64_t*, std::size_t, int);

}  // namespace davinci::port::p2
