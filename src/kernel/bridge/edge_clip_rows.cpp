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

#include "bridge/edge_clip_detail.hpp"

namespace davinci::bridge {

// The kept points less those at an end of a kept segment: line_cutters keeps a raw vertex that
// nothing covers ON ITS LINE, but a segment on its other line may end there (two boxes abutting:
// their shared side's segment ends at the corners their tops leave on the outline), and the
// segment's own test cuts there. A segment the near filter dropped meets no subject edge's box,
// so neither can its ends. Points and segment ends keyed (8 B each) and sorted; O(n log n).
void drop_points_at_segment_ends(std::vector<int32_t>& points, const std::vector<int32_t>& segments) {
    const size_t count = points.size() / 2, ends = segments.size() / 2;
    if (count == 0 || ends == 0) return;
    const auto key_of = [](int64_t x, int64_t y) { return y * (int64_t{1} << 32) + (x + (int64_t{1} << 31)); };
    std::vector<int64_t> at(ends);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(ends); ++i)
        at[static_cast<size_t>(i)] = key_of(segments[2 * static_cast<size_t>(i)], segments[2 * static_cast<size_t>(i) + 1]);
    sort_keys_in_place(at);
    at.erase(std::unique(at.begin(), at.end()), at.end());
    size_t kept = 0;
    for (size_t i = 0; i < count; ++i) {
        const int32_t x = points[2 * i], y = points[2 * i + 1];
        if (std::binary_search(at.begin(), at.end(), key_of(x, y))) continue;
        points[2 * kept] = x;
        points[2 * kept + 1] = y;
        ++kept;
    }
    points.resize(2 * kept);
    points.shrink_to_fit();
}

// The cuts a boundary-preserving clip prepares before it reads the region: the endpoint and
// raw-vertex cuts first (their sorted key columns are gone before any index is built), then
// the raw rings' segments off the outline, the only crossings they add. After this the raw
// ring stream is not read again. The subject edges are walked through `source`: a prepared
// clip reads them from their edge set a block at a time, so nothing here holds a copy of them.
// Given `pending` (a prepared clip), the kept segments are left there and their crossings are
// found when the clip runs, after its caller has freed the ring stream: their grid (about 56 B
// per segment) is then never held beside the stream.
static void prepare_cuts(const EdgeRowSource& source, const geometry::LayerPolygons& region, bool allow_scan,
                         bool preserve, const connectivity::RingSpan* raw, std::unique_ptr<SubjectCuts>& subjects,
                         std::vector<int32_t>* pending = nullptr, std::vector<int32_t>* pending_points = nullptr,
                         bool whole = false) {
    if (source.size() == 0) return;
    // the raw rings' segments off the outline, and the raw vertices no segment or merged vertex
    // stands for -- the only raw vertices that can add a cut -- found first, so the points join
    // the endpoints' column
    std::vector<int32_t> kept, points;
    if (raw != nullptr) {
        // the segments and points near a subject edge only, kept as each band makes them: the
        // others are never held (a point in a cell a segment's end marks keeps that segment, so
        // dropping against the kept segments' ends drops what all of theirs would)
        const SubjectCells cells(source);
        uint64_t raw_edges = 0;
        kept = raw->wide ? interior_cutters<int64_t>(*raw, region, raw_edges, points, &cells, whole)
                         : interior_cutters<int32_t>(*raw, region, raw_edges, points, &cells, whole);
        cutter_raw_edges.fetch_add(raw_edges, std::memory_order_relaxed);
        cutter_segments.fetch_add(kept.size() / 4, std::memory_order_relaxed);
        drop_points_at_segment_ends(points, kept);
        cutter_points.fetch_add(points.size() / 2, std::memory_order_relaxed);
    }
    if (pending != nullptr) {
        // A PREPARED CLIP keeps the segments and the points, and finds every cut they and the
        // subject's own endpoints make when it runs (run_prepared_cuts), after its caller has
        // freed the ring stream: the endpoints' key column is never held beside the stream
        *pending = std::move(kept);
        if (pending_points != nullptr) *pending_points = std::move(points);
        return;
    }
    if (preserve) {
        subjects = std::make_unique<SubjectCuts>(source, raw != nullptr ? &points : nullptr);
        subject_cut_hits.fetch_add(subjects->count(), std::memory_order_relaxed);
    }
    std::vector<int32_t>().swap(points);
    // the segments' cuts found beside the points' and the segments released: no segment index
    // is held while the clip cuts
    if (raw != nullptr) subjects->add_crossings(source, std::move(kept), allow_scan);
}

// A prepared clip's cuts, when it runs: the endpoints' and the kept points' (SubjectCuts), then
// the kept segments' crossings; the segments and points are released.
static std::unique_ptr<SubjectCuts> run_prepared_cuts(const EdgeRowSource& source, std::vector<int32_t>& segments,
                                                      std::vector<int32_t>& points, bool allow_scan, bool outline) {
    if (source.size() == 0) return nullptr;
    auto subjects = std::make_unique<SubjectCuts>(source, &points, outline);
    subject_cut_hits.fetch_add(subjects->count(), std::memory_order_relaxed);
    std::vector<int32_t>().swap(points);
    if (!segments.empty()) subjects->add_crossings(source, std::move(segments), allow_scan);
    std::vector<int32_t>().swap(segments);
    return subjects;
}

static void clip_prepared_rows(const EdgeRowSource& source, const geometry::LayerPolygons& region, EdgeClipKeep keep,
                               std::vector<int32_t>& out, bool allow_scan, const geometry::LayerPolygons* cutters,
                               const SubjectCuts* subjects);

static void clip_edge_rows_impl(const int32_t* rows, size_t n, const geometry::LayerPolygons& region, EdgeClipKeep keep,
                                std::vector<int32_t>& out, bool allow_scan,
                                const geometry::LayerPolygons* cutters = nullptr,
                                const connectivity::RingSpan* raw = nullptr) {
    std::unique_ptr<SubjectCuts> subjects;
    const EdgeRowSource source(rows, n);
    prepare_cuts(source, region, allow_scan, cutters != nullptr || raw != nullptr, raw, subjects);
    clip_prepared_rows(source, region, keep, out, allow_scan, cutters, subjects.get());
}

// The clip itself, with the cuts prepared: the region's index (and the cutting rings' own
// index when they are given as `cutters`), then every subject edge cut and classified. Each
// thread reads its own block of the subject edges from `source`.
static void clip_prepared_rows(const EdgeRowSource& source, const geometry::LayerPolygons& region, EdgeClipKeep keep,
                               std::vector<int32_t>& out, bool allow_scan, const geometry::LayerPolygons* cutters,
                               const SubjectCuts* subjects) {
    const size_t n = source.size();
    if (n == 0) return;
    const RegionIndex index(region, allow_scan);
    const auto cut_index = cutters ? std::make_unique<RegionIndex>(*cutters, allow_scan) : nullptr;
    // the walk's form chosen once: the index's form and the cut sources given are tested here, not per edge
    const ClipBlock clip = clip_block_for(index.indexed, cut_index != nullptr, subjects != nullptr);
    const size_t blocks = (n + kEdgesPerBlock - 1) / kEdgesPerBlock;
    std::vector<std::vector<int32_t>> parts(blocks);
    const auto block_count = static_cast<int64_t>(blocks);
    // An exception may not leave an OpenMP region (it would end the process):
    // the first one thrown in a block (an allocation failure) is kept, the
    // blocks not yet started are skipped, and it is thrown again below, so
    // the caller sees it as any other failure.
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
#pragma omp parallel
    {
        EdgeScratch scratch;
        std::vector<int32_t> block_rows;  // a block's rows, copied from an edge set's in-memory buffer
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < block_count; ++blk) {
            if (failed.load(std::memory_order_relaxed)) continue;
            try {
                const size_t lo = static_cast<size_t>(blk) * kEdgesPerBlock;
                const size_t hi = std::min(n, lo + kEdgesPerBlock);
                std::vector<int32_t>& part = parts[static_cast<size_t>(blk)];
                const int32_t* rows = source.range(lo, hi - lo, block_rows);
                clip(index, rows, lo, hi, keep, scratch, part, cut_index.get(), subjects);
            } catch (...) {
#pragma omp critical(edge_clip_failure)
                if (!failure) failure = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    size_t total = out.size();
    for (const auto& part : parts) total += part.size();
    out.reserve(total);
    for (auto& part : parts) {
        out.insert(out.end(), part.begin(), part.end());
        std::vector<int32_t>().swap(part);
    }
}

void clip_edge_rows(const int32_t* rows, size_t n, const geometry::LayerPolygons& region,
                    EdgeClipKeep keep, std::vector<int32_t>& out) {
    clip_edge_rows_impl(rows, n, region, keep, out, false);
}

std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep) {
    return clip_edges_to_region(edges, region, keep, false);
}

std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep, bool allow_scan) {
    return clip_edges_to_region(edges, region, keep, allow_scan, nullptr);
}

std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep, bool allow_scan,
                                                   const geometry::LayerPolygons* cutters) {
    std::vector<int32_t> rows;
    edges_from_edge_set(edges, true, rows);  // the product's direction
    subject_rows_copied.fetch_add(rows.size() / 4u, std::memory_order_relaxed);
    std::vector<int32_t> pieces;
    clip_edge_rows_impl(rows.data(), rows.size() / 4u, region.get_data(), keep, pieces, allow_scan, cutters);
    std::vector<int32_t>().swap(rows);
    // back to the geometry core's direction, as every edge set stores its edges
    const size_t count = pieces.size() / 4u;
    for (size_t e = 0; e < count; ++e) {
        std::swap(pieces[4 * e], pieces[4 * e + 2]);
        std::swap(pieces[4 * e + 1], pieces[4 * e + 3]);
    }
    auto set = std::make_unique<api::EdgeSet>(edges.layer_key());
    if (count) set->append_raw_edges(pieces.data(), count);
    set->finalize_writes();
    return set;
}

std::vector<uint64_t> edge_clip_stats(bool reset) {
    if (reset)
        return {subject_cut_points.exchange(0), subject_cut_hits.exchange(0), subject_cut_work.exchange(0),
                cutter_raw_edges.exchange(0), cutter_segments.exchange(0), cutter_segments_considered.exchange(0),
                segment_cut_hits.exchange(0), subject_rows_copied.exchange(0), cutter_bands.exchange(0),
                cutter_points.exchange(0), crossing_edges_tested.exchange(0), crossing_edges_queried.exchange(0),
                outline_clips.exchange(0), cutter_points_tested.exchange(0), outline_intervals_kept.exchange(0)};
    return {subject_cut_points.load(), subject_cut_hits.load(), subject_cut_work.load(), cutter_raw_edges.load(),
            cutter_segments.load(), cutter_segments_considered.load(), segment_cut_hits.load(),
            subject_rows_copied.load(), cutter_bands.load(), cutter_points.load(), crossing_edges_tested.load(),
            crossing_edges_queried.load(), outline_clips.load(), cutter_points_tested.load(),
            outline_intervals_kept.load()};
}

struct PreparedEdgeClip::State {
    api::EdgeSet* edges = nullptr;  // the subject edges, read again when the clip runs
    uint32_t layer_key = 0;
    EdgeClipKeep keep = EdgeClipKeep::StrictlyInside;
    bool allow_scan = true;
    std::unique_ptr<SubjectCuts> subjects;  // every cut but the region's, found when run() starts
    std::vector<int32_t> pending;           // the kept segments, whose cuts run() finds first
    std::vector<int32_t> points;            // the kept raw vertices ((x, y) pairs), likewise
    bool outline = false;                   // the subject is a merged polygon set's edges (SubjectCuts)
};

PreparedEdgeClip::PreparedEdgeClip(std::unique_ptr<State> state) : state_(std::move(state)) {}

PreparedEdgeClip::~PreparedEdgeClip() = default;

std::unique_ptr<api::EdgeSet> PreparedEdgeClip::run(api::PolygonSet& material) {
    State& s = *state_;
    std::vector<int32_t> pieces;
    {
        // the subject rows read by the clip's threads a block each from the edge set's in-memory
        // buffer: no second copy of all of them
        const EdgeRowSource source(*s.edges);
        // the segments' cuts first: their grid comes and goes before the region's index is built
        // the subject's endpoints, the kept points and the kept segments cut first: their key
        // column and grid come and go before the region's index is built
        s.subjects = run_prepared_cuts(source, s.pending, s.points, s.allow_scan, s.outline);
        clip_prepared_rows(source, material.get_data(), s.keep, pieces, s.allow_scan, nullptr, s.subjects.get());
    }
    // what the pieces were cut with goes before the answer's set is written
    s.subjects.reset();
    const size_t count = pieces.size() / 4u;
    for (size_t e = 0; e < count; ++e) {
        std::swap(pieces[4 * e], pieces[4 * e + 2]);
        std::swap(pieces[4 * e + 1], pieces[4 * e + 3]);
    }
    auto set = std::make_unique<api::EdgeSet>(s.layer_key);
    if (count) set->append_raw_edges(pieces.data(), count);
    set->finalize_writes();
    return set;
}

// The segments are int32 rows: a wide stream must hold only int32 coordinates. O(vertices).
static bool stream_fits_int32(const connectivity::RingSpan& raw) {
    if (!raw.wide) return true;
    const auto* xs = static_cast<const int64_t*>(raw.x);
    const auto* ys = static_cast<const int64_t*>(raw.y);
    const auto count = static_cast<int64_t>(raw.vertices);
    int fits = 1;
#pragma omp parallel for reduction(& : fits) schedule(static)
    for (int64_t i = 0; i < count; ++i)
        fits &= xs[i] >= std::numeric_limits<int32_t>::min() && xs[i] <= std::numeric_limits<int32_t>::max() &&
                ys[i] >= std::numeric_limits<int32_t>::min() && ys[i] <= std::numeric_limits<int32_t>::max();
    return fits != 0;
}

std::unique_ptr<PreparedEdgeClip> prepare_edge_clip(api::EdgeSet& edges, api::PolygonSet& material, EdgeClipKeep keep,
                                                    bool allow_scan, const connectivity::RingSpan& raw,
                                                    bool outline, bool whole) {
    if (!stream_fits_int32(raw)) return nullptr;
    auto state = std::make_unique<PreparedEdgeClip::State>();
    state->edges = &edges;
    state->layer_key = edges.layer_key();
    state->keep = keep;
    state->allow_scan = allow_scan;
    state->outline = outline;
    // the edges read a block at a time: no copy of them is held beside the stream
    prepare_cuts(EdgeRowSource(edges), material.get_data(), allow_scan, true, &raw, state->subjects, &state->pending,
                 &state->points, whole);
    return std::make_unique<PreparedEdgeClip>(std::move(state));
}

std::unique_ptr<ClipCutters> clip_cutters(api::PolygonSet& material, const connectivity::RingSpan& raw) {
    if (!stream_fits_int32(raw)) return nullptr;
    auto out = std::make_unique<ClipCutters>();
    uint64_t raw_edges = 0;
    // no near filter, and the stream is all of the material's rows (whole): every cutter is found
    out->segments = raw.wide ? interior_cutters<int64_t>(raw, material.get_data(), raw_edges, out->points, nullptr, true)
                             : interior_cutters<int32_t>(raw, material.get_data(), raw_edges, out->points, nullptr, true);
    cutter_raw_edges.fetch_add(raw_edges, std::memory_order_relaxed);
    out->segments.shrink_to_fit();
    out->points.shrink_to_fit();
    return out;
}

std::unique_ptr<PreparedEdgeClip> prepare_edge_clip_held(api::EdgeSet& edges, const ClipCutters& cutters,
                                                         EdgeClipKeep keep, bool allow_scan, bool outline) {
    auto state = std::make_unique<PreparedEdgeClip::State>();
    state->edges = &edges;
    state->layer_key = edges.layer_key();
    state->keep = keep;
    state->allow_scan = allow_scan;
    state->outline = outline;
    const EdgeRowSource source(edges);
    if (source.size() == 0) return std::make_unique<PreparedEdgeClip>(std::move(state));
    // the cutters near a subject edge, by the test prepare_cuts applies as each band makes them;
    // then the points at a kept segment's end dropped, as there
    const SubjectCells cells(source);
    std::vector<int32_t>& kept = state->pending;
    std::vector<int32_t>& points = state->points;
    for (size_t s = 0; s < cutters.segments.size() / 4; ++s) {
        const int32_t* g = cutters.segments.data() + 4 * s;
        if (cells.segment_near(g)) kept.insert(kept.end(), g, g + 4);
    }
    for (size_t p = 0; p < cutters.points.size() / 2; ++p) {
        const int32_t* v = cutters.points.data() + 2 * p;
        if (cells.point_near(v[0], v[1])) points.insert(points.end(), v, v + 2);
    }
    cutter_segments.fetch_add(kept.size() / 4, std::memory_order_relaxed);
    drop_points_at_segment_ends(points, kept);
    cutter_points.fetch_add(points.size() / 2, std::memory_order_relaxed);
    return std::make_unique<PreparedEdgeClip>(std::move(state));
}

std::unique_ptr<api::EdgeSet> clip_edges_with_ring_cutters(api::EdgeSet& edges, api::PolygonSet& material,
                                                           EdgeClipKeep keep, bool allow_scan,
                                                           const connectivity::RingSpan& raw, bool outline) {
    auto prepared = prepare_edge_clip(edges, material, keep, allow_scan, raw, outline);
    return prepared ? prepared->run(material) : nullptr;
}

}  // namespace davinci::bridge
