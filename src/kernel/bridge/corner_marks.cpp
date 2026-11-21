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

#include "bridge/corner_marks.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

#include "bridge/exact.hpp"

namespace davinci::bridge {

namespace {

using i128 = __int128;

// A frame: its cell, and its rings as a run of the frame-sorted ring order.
struct FrameRun {
    int64_t frame = 0;
    size_t first = 0;
    size_t count = 0;
};

// A frame holding more rings than this is taken alone (its merge spreads
// over the threads); smaller frames go side by side, one per thread.
constexpr size_t kFrameAlone = 2048;

// The turn's code: which of the nine exact turns (-180 .. 180 by 45, bit k
// for the k-th) it is, or -1 for none. `cross` and `dot` are in the
// product's winding. As `compute.shapes.turn_equals`, including that a
// vertex with a zero edge (cross and dot both zero) is no turn.
int turn_code(i128 cross, i128 dot) {
    if (cross == 0 && dot == 0) return -1;
    if (cross == 0) return dot < 0 ? 0 : 4;  // 180 (bit 0, also bit 8) or straight
    if (dot == 0) return cross < 0 ? 2 : 6;  // -90 / 90
    if (cross == dot) return cross < 0 ? 1 : 5;  // -135 / 45
    if (cross == -dot) return cross < 0 ? 3 : 7;  // -45 / 135
    return -1;
}

// Whether the code is wanted: -180 and 180 are one turn (bits 0 and 8), and
// a straight joint (code 4) is never a corner, whatever is asked.
bool wanted_code(int code, uint32_t wanted) {
    if (code < 0 || code == 4) return false;
    if (code == 0) return (wanted & ((1u << 0) | (1u << 8))) != 0;
    return (wanted & (1u << code)) != 0;
}

// One frame's markers: merge, classify, box, merge the boxes.
template <typename Coord>
void marks_one_frame(const RingSpans<Coord>& stream, const std::vector<uint64_t>& ring_start,
                     const size_t* rings, size_t count, uint32_t layer_key, uint32_t wanted, int64_t half,
                     RingStream& answer) {
    std::vector<Coord> gx, gy;
    std::vector<int64_t> gs;
    uint64_t vertices = 0;
    for (size_t k = 0; k < count; ++k) vertices += static_cast<uint64_t>(stream.sizes[rings[k]]);
    gx.reserve(vertices);
    gy.reserve(vertices);
    gs.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        const uint64_t from = ring_start[rings[k]], to = ring_start[rings[k] + 1];
        gx.insert(gx.end(), stream.x + from, stream.x + to);
        gy.insert(gy.end(), stream.y + from, stream.y + to);
        gs.push_back(stream.sizes[rings[k]]);
    }
    RingSpans<Coord> spans;
    spans.x = gx.data();
    spans.y = gy.data();
    spans.sizes = gs.data();
    spans.ring_count = count;
    spans.vertex_count = vertices;
    spans.clockwise = false;
    const geometry::LayerPolygons merged = exact_merge_spans(spans, layer_key);
    std::vector<Coord>().swap(gx);
    std::vector<Coord>().swap(gy);
    // THE KEPT VERTICES' BOXES, clockwise (the product's ring convention)
    std::vector<int64_t> bx, by, bs;
    for (const auto& path : merged.paths) {
        const size_t n = path.size();
        if (n < 3) continue;
        for (size_t i = 0; i < n; ++i) {
            const auto& p = path[(i + n - 1) % n];
            const auto& c = path[i];
            const auto& q = path[(i + 1) % n];
            const i128 ax = static_cast<i128>(c.x) - p.x, ay = static_cast<i128>(c.y) - p.y;
            const i128 qx = static_cast<i128>(q.x) - c.x, qy = static_cast<i128>(q.y) - c.y;
            // the merge walks against the product's winding: negate the cross
            const i128 cross = -(ax * qy - qx * ay);
            const i128 dot = ax * qx + ay * qy;
            if (!wanted_code(turn_code(cross, dot), wanted)) continue;
            const int64_t x0 = c.x - half, x1 = c.x + half, y0 = c.y - half, y1 = c.y + half;
            bx.insert(bx.end(), {x0, x0, x1, x1});
            by.insert(by.end(), {y0, y1, y1, y0});
            bs.push_back(4);
        }
    }
    answer = RingStream{};
    if (bs.empty()) return;
    RingSpans<int64_t> boxes;
    boxes.x = bx.data();
    boxes.y = by.data();
    boxes.sizes = bs.data();
    boxes.ring_count = bs.size();
    boxes.vertex_count = bx.size();
    boxes.clockwise = true;
    const geometry::LayerPolygons marks = exact_merge_spans(boxes, layer_key);
    rings_from_layer_polygons(marks, answer);
}

template <typename Coord>
void marks_per_frame(uint32_t layer_key, const Coord* x, const Coord* y, const int64_t* sizes,
                     size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame, uint32_t wanted,
                     int64_t half, std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames) {
    answers.clear();
    answer_frames.clear();
    std::vector<uint64_t> ring_start(ring_count + 1, 0);
    for (size_t r = 0; r < ring_count; ++r) {
        if (sizes[r] < 0 || static_cast<uint64_t>(sizes[r]) > vertex_count - ring_start[r]) {
            throw std::invalid_argument("corners per frame: the ring sizes overrun the vertex columns");
        }
        ring_start[r + 1] = ring_start[r] + static_cast<uint64_t>(sizes[r]);
    }
    if (ring_start[ring_count] != vertex_count) {
        throw std::invalid_argument("corners per frame: the ring sizes do not add up to the vertex count");
    }
    RingSpans<Coord> stream;
    stream.x = x;
    stream.y = y;
    stream.sizes = sizes;
    stream.ring_count = ring_count;
    stream.vertex_count = vertex_count;
    std::vector<size_t> order(ring_count);
    for (size_t r = 0; r < ring_count; ++r) order[r] = r;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return ring_frame[a] < ring_frame[b]; });
    std::vector<FrameRun> frames;
    for (size_t k = 0; k < ring_count; ++k) {
        if (frames.empty() || frames.back().frame != ring_frame[order[k]]) {
            frames.push_back(FrameRun{ring_frame[order[k]], k, 0});
        }
        ++frames.back().count;
    }
    answers.resize(frames.size());
    auto one = [&](size_t f) {
        marks_one_frame(stream, ring_start, order.data() + frames[f].first, frames[f].count, layer_key,
                        wanted, half, answers[f]);
    };
    std::vector<size_t> small;
    for (size_t f = 0; f < frames.size(); ++f) {
        if (frames[f].count > kFrameAlone) {
            one(f);
        } else {
            small.push_back(f);
        }
    }
    std::exception_ptr failure;
    const auto n_small = static_cast<int64_t>(small.size());
#pragma omp parallel for schedule(dynamic, 1) if (n_small > 1)
    for (int64_t i = 0; i < n_small; ++i) {
        try {
            one(small[static_cast<size_t>(i)]);
        } catch (...) {
#pragma omp critical(davinci_bridge_corner_marks_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    answer_frames.reserve(frames.size());
    for (const FrameRun& run : frames) answer_frames.push_back(run.frame);
}

}  // namespace

void corner_marks_per_frame(uint32_t layer_key, const int32_t* x, const int32_t* y, const int64_t* sizes,
                            size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame,
                            uint32_t wanted, int64_t half, std::vector<RingStream>& answers,
                            std::vector<int64_t>& answer_frames) {
    marks_per_frame(layer_key, x, y, sizes, ring_count, vertex_count, ring_frame, wanted, half, answers,
                    answer_frames);
}

void corner_marks_per_frame(uint32_t layer_key, const int64_t* x, const int64_t* y, const int64_t* sizes,
                            size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame,
                            uint32_t wanted, int64_t half, std::vector<RingStream>& answers,
                            std::vector<int64_t>& answer_frames) {
    marks_per_frame(layer_key, x, y, sizes, ring_count, vertex_count, ring_frame, wanted, half, answers,
                    answer_frames);
}

}  // namespace davinci::bridge
