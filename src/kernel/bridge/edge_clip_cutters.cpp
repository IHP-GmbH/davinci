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

namespace {

// Append the segment of interval [lo, hi] on line c of `kind`.
void append_segment(int kind, int64_t c, int64_t lo, int64_t hi, std::vector<int32_t>& out) {
    int64_t p[4];
    switch (kind) {
        case 0: p[0] = lo; p[1] = c; p[2] = hi; p[3] = c; break;
        case 1: p[0] = c; p[1] = lo; p[2] = c; p[3] = hi; break;
        case 2: p[0] = lo; p[1] = lo - c; p[2] = hi; p[3] = hi - c; break;
        default: p[0] = lo; p[1] = c - lo; p[2] = hi; p[3] = c - hi; break;
    }
    out.insert(out.end(), {static_cast<int32_t>(p[0]), static_cast<int32_t>(p[1]), static_cast<int32_t>(p[2]),
                           static_cast<int32_t>(p[3])});
}

// The point (x, y) at coordinate p along line c of `kind`, appended to `out`.
void append_point(int kind, int64_t c, int64_t p, std::vector<int32_t>& out) {
    int64_t x, y;
    switch (kind) {
        case 0: x = p; y = c; break;
        case 1: x = c; y = p; break;
        case 2: x = p; y = p - c; break;
        default: x = p; y = c - p; break;
    }
    out.insert(out.end(), {static_cast<int32_t>(x), static_cast<int32_t>(y)});
}

// One line's cutters: `raw` and `outline` are its intervals (one constant c), each sorted by
// start. The segments are the united raw intervals less the united outline ones (subtract);
// the points are the raw intervals' ends that are neither an end of one of those segments nor
// an end of an outline edge on the line -- the raw vertices no other cut stands for: an
// outline edge's end is a vertex of the merge, which the merged index cuts at, and a
// segment's end is cut at by the segment's own test (add_crossings).
struct LineScratch {
    std::vector<Interval> raw_united, outline_united;
    std::vector<int32_t> ends, raw_ends;
};

// `from` (one line's intervals, sorted by start) united into `to`: those that overlap or touch
// joined.
void unite_line(const Interval* from, size_t n, std::vector<Interval>& to) {
    to.clear();
    for (size_t i = 0; i < n; ++i) {
        if (!to.empty() && from[i].lo <= to.back().hi)
            to.back().hi = std::max(to.back().hi, from[i].hi);
        else
            to.push_back(from[i]);
    }
}

void line_cutters(int kind, const Interval* raw, size_t nr, const Interval* outline, size_t no,
                  std::vector<int32_t>& segments, std::vector<int32_t>& points, LineScratch& s) {
    const int64_t c = raw[0].c;
    unite_line(raw, nr, s.raw_united);
    unite_line(outline, no, s.outline_united);
    const std::vector<Interval>& u = s.raw_united;
    const std::vector<Interval>& o = s.outline_united;
    s.ends.clear();
    const auto emit = [&](int64_t lo, int64_t hi) {
        append_segment(kind, c, lo, hi, segments);
        s.ends.push_back(static_cast<int32_t>(lo));
        s.ends.push_back(static_cast<int32_t>(hi));
    };
    // the united raw intervals less the united outline ones (as subtract)
    size_t j = 0;
    for (const Interval& r : u) {
        while (j < o.size() && o[j].hi <= r.lo) ++j;
        int64_t start = r.lo;
        for (size_t k = j; k < o.size() && o[k].lo < r.hi; ++k) {
            if (o[k].lo > start) emit(start, o[k].lo);
            start = std::max<int64_t>(start, o[k].hi);
        }
        if (start < r.hi) emit(start, r.hi);
    }
    for (size_t k = 0; k < no; ++k) {
        s.ends.push_back(outline[k].lo);
        s.ends.push_back(outline[k].hi);
    }
    std::sort(s.ends.begin(), s.ends.end());
    // the raw ends, each once, that no segment end or outline edge end stands for
    s.raw_ends.clear();
    for (size_t i = 0; i < nr; ++i) {
        s.raw_ends.push_back(raw[i].lo);
        s.raw_ends.push_back(raw[i].hi);
    }
    std::sort(s.raw_ends.begin(), s.raw_ends.end());
    s.raw_ends.erase(std::unique(s.raw_ends.begin(), s.raw_ends.end()), s.raw_ends.end());
    for (const int32_t p : s.raw_ends)
        if (!std::binary_search(s.ends.begin(), s.ends.end(), p)) append_point(kind, c, p, points);
}

// Intervals ordered by line, then start, then end: equal ones are the same value, so the order
// among them is not seen (the sort need not be stable).
bool interval_before(const Interval& a, const Interval& b) {
    return a.c != b.c ? a.c < b.c : (a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi);
}

void sort_intervals(std::vector<Interval>& v) {
#if defined(__GLIBCXX__)
    __gnu_parallel::sort(v.begin(), v.end(), interval_before, __gnu_parallel::balanced_quicksort_tag());
#else
    std::sort(v.begin(), v.end(), interval_before);
#endif
}

}  // namespace

// One band's cutters: `mine` (raw) and `theirs` (outline) sorted, then their lines cut in
// parallel -- the band split at line boundaries into pieces, each piece's segments and points
// gathered on its own, kept only near a subject edge (`cells`, when given; counted before), and
// appended in piece order: only the near ones are ever held.
void band_cutters(int kind, std::vector<Interval>& mine, std::vector<Interval>& theirs, std::vector<int32_t>& out,
                  std::vector<int32_t>& points, const SubjectCells* cells) {
    sort_intervals(mine);
    sort_intervals(theirs);
    const size_t n = mine.size();
    if (n == 0) return;
    const auto pieces = static_cast<size_t>(4 * omp_get_max_threads());
    std::vector<size_t> bound(pieces + 1, n);
    bound[0] = 0;
    for (size_t t = 1; t < pieces; ++t) {
        size_t i = std::max(bound[t - 1], n * t / pieces);
        while (i < n && i > 0 && mine[i].c == mine[i - 1].c) ++i;
        bound[t] = i;
    }
    std::vector<std::vector<int32_t>> seg_parts(pieces), point_parts(pieces);
#pragma omp parallel
    {
        LineScratch s;
#pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < static_cast<int64_t>(pieces); ++t) {
            const auto piece = static_cast<size_t>(t);
            size_t i = bound[piece];
            const size_t end = bound[piece + 1];
            auto o = std::lower_bound(theirs.begin(), theirs.end(), i < end ? mine[i].c : 0,
                                      [](const Interval& v, int64_t c) { return v.c < c; });
            while (i < end) {
                const int64_t c = mine[i].c;
                size_t i2 = i;
                while (i2 < end && mine[i2].c == c) ++i2;
                while (o != theirs.end() && o->c < c) ++o;
                auto o2 = o;
                while (o2 != theirs.end() && o2->c == c) ++o2;
                line_cutters(kind, mine.data() + i, i2 - i, theirs.data() + (o - theirs.begin()),
                             static_cast<size_t>(o2 - o), seg_parts[piece], point_parts[piece], s);
                o = o2;
                i = i2;
            }
            cutter_segments_considered.fetch_add(seg_parts[piece].size() / 4, std::memory_order_relaxed);
            cutter_points_tested.fetch_add(point_parts[piece].size() / 2, std::memory_order_relaxed);
            if (cells != nullptr) cells->keep_near(seg_parts[piece], point_parts[piece]);
        }
    }
    for (auto& part : seg_parts) {
        out.insert(out.end(), part.begin(), part.end());
        std::vector<int32_t>().swap(part);
    }
    for (auto& part : point_parts) {
        points.insert(points.end(), part.begin(), part.end());
        std::vector<int32_t>().swap(part);
    }
}

}  // namespace edge_clip_detail

}  // namespace davinci::bridge
