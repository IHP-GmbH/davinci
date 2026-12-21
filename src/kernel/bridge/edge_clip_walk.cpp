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

namespace edge_clip_detail {

void SubjectCuts::add_crossings(const EdgeRowSource& source, std::vector<int32_t> segments, bool allow_scan) {
    if (segments.empty() || source.size() == 0) return;
    const CellMarks marks(segments);
    const SegmentIndex index(std::move(segments), allow_scan);
    std::vector<std::vector<Hit>> found(static_cast<size_t>(omp_get_max_threads()));
    uint64_t tested = 0, queried = 0;
    source.each([&](const int32_t* rows, size_t first, size_t count) {
        const auto block = static_cast<int64_t>(count);
#pragma omp parallel reduction(+ : tested, queried)
        {
            std::vector<Hit>& mine = found[static_cast<size_t>(omp_get_thread_num())];
            std::vector<Cut> cuts;
#pragma omp for schedule(dynamic, 4096)
            for (int64_t i = 0; i < block; ++i) {
                const int32_t* r = rows + 4 * i;
                const Point64 a(r[0], r[1]), b(r[2], r[3]);
                if (a == b) continue;
                const GridBox box{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
                ++tested;
                if (!marks.may_meet(box.x0, box.y0, box.x1, box.y1)) continue;
                ++queried;
                const __int128 dx = static_cast<__int128>(b.x) - a.x, dy = static_cast<__int128>(b.y) - a.y;
                const __int128 span = dx * dx + dy * dy;
                cuts.clear();
                index.for_each_near(box, [&](const Point64& u, const Point64& v) {
                    const __int128 cu = dx * (static_cast<__int128>(u.y) - a.y) - dy * (static_cast<__int128>(u.x) - a.x);
                    const __int128 cv = dx * (static_cast<__int128>(v.y) - a.y) - dy * (static_cast<__int128>(v.x) - a.x);
                    add_cuts(a, b, dx, dy, span, u, v, cu, cv, cuts);
                    // a segment's far end too: segments are pieces of united raw lines, not ring
                    // edges, so no next segment starts there -- and a raw vertex no other cut
                    // stands for may be one (interior_cutters)
                    if (cv == 0) {
                        const __int128 along = (static_cast<__int128>(v.x) - a.x) * dx + (static_cast<__int128>(v.y) - a.y) * dy;
                        if (along > 0 && along < span) cuts.push_back(Cut{along, v.x, v.y, 0});
                    }
                });
                const auto e = static_cast<uint32_t>(first + static_cast<size_t>(i));
                for (const Cut& c : cuts)
                    mine.push_back({e, static_cast<int32_t>(c.x), static_cast<int32_t>(c.y), c.kind});
            }
        }
    });
    crossing_edges_tested.fetch_add(tested, std::memory_order_relaxed);
    crossing_edges_queried.fetch_add(queried, std::memory_order_relaxed);
    size_t crossings = 0;
    for (auto& part : found) {
        crossings += part.size();
        hits_.insert(hits_.end(), part.begin(), part.end());
        std::vector<Hit>().swap(part);
    }
    segment_cut_hits.fetch_add(crossings, std::memory_order_relaxed);
    std::sort(hits_.begin(), hits_.end(), [](const Hit& l, const Hit& r) {
        return std::tie(l.edge, l.x, l.y, l.kind) < std::tie(r.edge, r.x, r.y, r.kind);
    });
}

namespace {

// The range [first, last) of the pieces whose doubled midpoint position
// along the edge lies in [lo, hi]; the positions never fall along the edge
// (the cuts are sorted by it). O(log pieces).
std::pair<size_t, size_t> along_range(const std::vector<__int128>& mid_along, __int128 lo, __int128 hi) {
    const auto begin = mid_along.begin();
    const auto first = std::partition_point(begin, mid_along.end(), [&](const __int128& w) { return w < lo; });
    const auto last = std::partition_point(first, mid_along.end(), [&](const __int128& w) { return w <= hi; });
    return {static_cast<size_t>(first - begin), static_cast<size_t>(last - begin)};
}

// Marks what region edge u-v does to the pieces of the current edge: the
// midpoints it holds are on the outline, and the parity flips between two
// neighbouring pieces when it crosses the nudged way between their
// midpoints. Only the midpoints and ways within the region edge's reach
// along the subject (reach_along) are tested -- or, where that cannot be
// computed exactly, those whose box meets the region edge's. Both are index
// ranges: the midpoints are ordered along the edge, and monotone in x and in
// y (rounding keeps the cuts' order). O(log pieces + the midpoints and ways
// within reach) -- O(log pieces) for a transversal crossing, however long
// the region edge. PINNED INLINE into clip_one_edge's walk, as add_cuts is (see there).
#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline void mark_region_edge(EdgeScratch& s, const SubjectLine& line, const Point64& u, const Point64& v) {
    const size_t pieces = s.mid_x.size();
    // the ways meeting a range of midpoints: way k runs from midpoint k
    // through cut k + 1 to midpoint k + 1, between the two midpoints both
    // along the edge and on each axis (the cut lies between them), so those
    // are the ways from the one entering the range to the one leaving it
    auto ways = [&](size_t first, size_t last) {
        return std::pair<size_t, size_t>{first == 0 ? 0 : first - 1, std::min(last, pieces - 1)};
    };
    size_t mid_first = 0, mid_last = 0, way_first = 0, way_last = 0;
    __int128 lo = 0, hi = 0;
    const Reach reach = reach_along(line, u, v, lo, hi);
    if (reach == Reach::None) return;
    if (reach == Reach::Stretch) {
        std::tie(mid_first, mid_last) = along_range(s.mid_along, lo, hi);
        std::tie(way_first, way_last) = ways(mid_first, mid_last);
    } else {
        const __int128 x_lo = 2 * static_cast<__int128>(std::min(u.x, v.x));
        const __int128 x_hi = 2 * static_cast<__int128>(std::max(u.x, v.x));
        const __int128 y_lo = 2 * static_cast<__int128>(std::min(u.y, v.y));
        const __int128 y_hi = 2 * static_cast<__int128>(std::max(u.y, v.y));
        const auto [xa, xb] = monotone_range(s.mid_x, line.dx >= 0, x_lo, x_hi);
        const auto [ya, yb] = monotone_range(s.mid_y, line.dy >= 0, y_lo, y_hi);
        const auto [wxa, wxb] = ways(xa, xb);
        const auto [wya, wyb] = ways(ya, yb);
        mid_first = std::max(xa, ya);
        mid_last = std::min(xb, yb);
        way_first = std::max(wxa, wya);
        way_last = std::min(wxb, wyb);
    }
    for (size_t k = mid_first; k < mid_last; ++k) {
        if (!s.on[k] && edge_holds(u, v, s.mid_x[k], s.mid_y[k])) s.on[k] = 1;
    }
    for (size_t k = way_first; k < way_last; ++k) {
        const __int128 cx = 2 * static_cast<__int128>(s.ends[k + 1].x);
        const __int128 cy = 2 * static_cast<__int128>(s.ends[k + 1].y);
        const bool first_half = crosses_nudged_segment(u, v, s.mid_x[k], s.mid_y[k], cx, cy);
        const bool second_half = crosses_nudged_segment(u, v, cx, cy, s.mid_x[k + 1], s.mid_y[k + 1]);
        if (first_half != second_half) s.flip[k] ^= 1;
    }
}

// Cuts the subject edge a-b against the region and appends the kept pieces
// to `out`, from a to b, using the thread's scratch `s`. A zero-length edge
// yields nothing. The region edges are read once, for the cuts and the
// walk; one piece is located (the first off the outline), and the rest
// follow along the walk.
// O(rings near the edge + their edges near it + cuts log cuts + one
// location + per region edge kept log pieces and the midpoints and ways
// within its reach along the edge).
// `Indexed`: the region index's form; `Cutters` / `Subjects`: whether `cutters` / `subjects` are
// given -- all three fixed by the block's caller (clip_block), so the walk tests none per edge.
template <bool Indexed, bool Cutters, bool Subjects>
void clip_one_edge(const RegionIndex& index, size_t edge, const Point64& a, const Point64& b, EdgeClipKeep keep,
                   EdgeScratch& s, std::vector<int32_t>& out, const RegionIndex* cutters,
                   const SubjectCuts* subjects) {
    if (a == b) return;
    const __int128 dx = static_cast<__int128>(b.x) - a.x;
    const __int128 dy = static_cast<__int128>(b.y) - a.y;
    const __int128 span = dx * dx + dy * dy;
    const GridBox box{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
    s.cuts.clear();
    if constexpr (Subjects) subjects->add(edge, a, dx, dy, s.cuts);
    s.met.clear();
    // a region edge whose two ends lie on one side of the edge's line, each
    // at least |dx| + |dy| >= |b - a| away in cross product (one unit or more
    // in distance), cannot reach the walk
    const __int128 far = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    index.meeting<Indexed>(box, [&](uint32_t r) {
        index.probe.for_each_edge_near(r, box, [&](const Point64& u, const Point64& v) {
            // d x (w - a) for both region ends: the side and the distance
            // (times |d|) of each from the edge's line
            const __int128 cu = dx * (static_cast<__int128>(u.y) - a.y) - dy * (static_cast<__int128>(u.x) - a.x);
            const __int128 cv = dx * (static_cast<__int128>(v.y) - a.y) - dy * (static_cast<__int128>(v.x) - a.x);
            add_cuts(a, b, dx, dy, span, u, v, cu, cv, s.cuts);
            if (!((cu >= far && cv >= far) || (cu <= -far && cv <= -far))) s.met.emplace_back(u, v);
            return true;
        });
        return true;
    });
    if constexpr (Cutters) cutters->for_each_meeting(box, [&](uint32_t r) {
        cutters->probe.for_each_edge_near(r, box, [&](const Point64& u, const Point64& v) {
            const __int128 cu = dx * (static_cast<__int128>(u.y) - a.y) - dy * (static_cast<__int128>(u.x) - a.x);
            const __int128 cv = dx * (static_cast<__int128>(v.y) - a.y) - dy * (static_cast<__int128>(v.x) - a.x);
            add_cuts(a, b, dx, dy, span, u, v, cu, cv, s.cuts);
            return true;
        });
        return true;
    });
    std::sort(s.cuts.begin(), s.cuts.end(), [](const Cut& l, const Cut& r) {
        if (l.along != r.along) return l.along < r.along;
        if (l.kind != r.kind) return l.kind < r.kind;
        return l.x != r.x ? l.x < r.x : l.y < r.y;
    });
    // the pieces: between consecutive distinct points (a repeated cut would
    // be a zero-length piece)
    s.ends.assign(1, a);
    for (const Cut& c : s.cuts) {
        const Point64 p(c.x, c.y);
        if (!(p == s.ends.back())) s.ends.push_back(p);
    }
    if (!(b == s.ends.back())) s.ends.push_back(b);
    const size_t pieces = s.ends.size() - 1;
    // the pieces' band: the cut points' cross products (a's and b's are 0),
    // widened by one
    SubjectLine line{a, dx, dy, 0, 0};
    for (const Point64& p : s.ends) {
        const __int128 c = line.cross(p);
        line.band_lo = std::min(line.band_lo, c);
        line.band_hi = std::max(line.band_hi, c);
    }
    line.band_lo -= 1;
    line.band_hi += 1;
    s.mid_x.resize(pieces);
    s.mid_y.resize(pieces);
    s.mid_along.resize(pieces);
    __int128 along_start = 0;  // ends[0] is a
    for (size_t k = 0; k < pieces; ++k) {
        const __int128 along_end = line.along(s.ends[k + 1]);
        s.mid_x[k] = s.ends[k].x + s.ends[k + 1].x;
        s.mid_y[k] = s.ends[k].y + s.ends[k + 1].y;
        s.mid_along[k] = along_start + along_end;
        along_start = along_end;
    }
    s.on.assign(pieces, 0);
    s.flip.assign(pieces, 0);
    for (const auto& [u, v] : s.met) mark_region_edge(s, line, u, v);
    // locate the first piece off the outline; flip[k] then becomes piece
    // k's own parity, walking forward from it and back from it
    size_t first = 0;
    int parity = 0;
    for (; first < pieces; ++first) {
        if (s.on[first]) continue;
        parity = locate_in_region<Indexed>(index, s.mid_x[first], s.mid_y[first]);
        if (parity >= 0) break;
        s.on[first] = 1;  // the probe saw the outline the marks did not: trust it
    }
    if (first < pieces) {
        // back: piece k's parity is piece k + 1's (already stored, or the
        // located one) changed by flip[k]
        for (size_t k = first; k-- > 0;) {
            const uint8_t next = k + 1 == first ? static_cast<uint8_t>(parity) : s.flip[k + 1];
            s.flip[k] = static_cast<uint8_t>(s.flip[k] ^ next);
        }
        // forward: each piece takes the running parity, then its change
        uint8_t state = static_cast<uint8_t>(parity);
        for (size_t k = first; k < pieces; ++k) {
            const uint8_t change = s.flip[k];
            s.flip[k] = state;
            state ^= change;
        }
    }
    for (size_t k = 0; k < pieces; ++k) {
        if (!keeps(keep, s.on[k] != 0, s.flip[k] != 0)) continue;
        const Point64& from = s.ends[k];
        const Point64& to = s.ends[k + 1];
        out.insert(out.end(), {static_cast<int32_t>(from.x), static_cast<int32_t>(from.y),
                               static_cast<int32_t>(to.x), static_cast<int32_t>(to.y)});
    }
}

// One block of subject edges (`rows`, edges lo..hi) clipped by the form of clip_one_edge its
// caller chose. O(the block's edges' walks).
template <bool Indexed, bool Cutters, bool Subjects>
void clip_block(const RegionIndex& index, const int32_t* rows, size_t lo, size_t hi, EdgeClipKeep keep,
                EdgeScratch& s, std::vector<int32_t>& out, const RegionIndex* cutters, const SubjectCuts* subjects) {
    for (size_t e = lo; e < hi; ++e) {
        const int32_t* r = rows + 4 * (e - lo);
        clip_one_edge<Indexed, Cutters, Subjects>(index, e, Point64(r[0], r[1]), Point64(r[2], r[3]), keep, s, out,
                                                  cutters, subjects);
    }
}

}  // namespace

// The block clip for an index's form and the cut sources given: chosen once per clip.
ClipBlock clip_block_for(bool indexed, bool cutters, bool subjects) {
    static constexpr ClipBlock forms[8] = {
        clip_block<false, false, false>, clip_block<false, false, true>, clip_block<false, true, false>,
        clip_block<false, true, true>,   clip_block<true, false, false>, clip_block<true, false, true>,
        clip_block<true, true, false>,   clip_block<true, true, true>};
    return forms[(indexed ? 4 : 0) + (cutters ? 2 : 0) + (subjects ? 1 : 0)];
}

}  // namespace edge_clip_detail

}  // namespace davinci::bridge
