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

// What the parts of edge_clip.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: edge_clip.cpp, edge_clip_cutters.cpp, edge_clip_walk.cpp, edge_clip_rows.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "bridge/edge_clip.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <fcntl.h>
#include <omp.h>
#include <unistd.h>

#if defined(__GLIBCXX__)
#include <parallel/algorithm>
#endif

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "bridge/box_grid.hpp"
#include "bridge/region_probe.hpp"
#include "bridge/rings.hpp"
#include "connectivity/net_components.hpp"

namespace davinci::bridge {

namespace edge_clip_detail {}
using namespace edge_clip_detail;

namespace edge_clip_detail {

using Clipper2Lib::Point64;

// edge_clip_stats: distinct subject endpoints keyed, endpoint cuts found, lookup work (binary
// searches plus keys walked).
inline std::atomic<uint64_t> subject_cut_points{0};

inline std::atomic<uint64_t> subject_cut_hits{0};

inline std::atomic<uint64_t> subject_cut_work{0};

// ... and, for a clip given the cutting rings as a stream: their non-degenerate edges, and the
// segments kept off the outline (the only ones indexed).
inline std::atomic<uint64_t> cutter_raw_edges{0};

inline std::atomic<uint64_t> cutter_segments{0};

inline std::atomic<uint64_t> cutter_segments_considered{0};  // off the outline, before the near filter (SubjectCells)

inline std::atomic<uint64_t> segment_cut_hits{0};            // cuts the kept segments made (add_crossings)

// ... and the subject edges copied whole into memory (a clip's rows), counted in edges.
inline std::atomic<uint64_t> subject_rows_copied{0};

// ... and the bands interior_cutters took its lines in, summed over the line kinds it read.
inline std::atomic<uint64_t> cutter_bands{0};

// ... and the raw vertices it kept as cut points (no segment end or merged vertex at them), after
// the near filter and the segment ends; and those it found before them (the points tested).
inline std::atomic<uint64_t> cutter_points{0};

inline std::atomic<uint64_t> cutter_points_tested{0};

// ... and the clips whose subject endpoints were not keyed (a merged axis-parallel outline).
inline std::atomic<uint64_t> outline_clips{0};

// ... and the material's outline intervals interior_cutters gathered (near the stream, on a raw line).
inline std::atomic<uint64_t> outline_intervals_kept{0};

// ... and the crossing pass's: subject edges it tested against the kept segments' cells, and those
// it queried the segments' grid for (a cell of theirs holds a segment).
inline std::atomic<uint64_t> crossing_edges_tested{0};

inline std::atomic<uint64_t> crossing_edges_queried{0};

// The subject edges as a clip reads them, in the product's direction: rows held in memory, or
// an edge set's own buffer read by offset a range at a time. That buffer is the set's in-memory
// cache (io/memory_cache: a memfd, RAM, never a disk file); a range is copied out of it, so a
// clip given the set holds no second copy of all its edges: the preparation's passes read
// kSourceBlock edges (16 B each) at a time, in order (each()), and the clip's threads read
// their own blocks (range()).
class EdgeRowSource {
public:
    EdgeRowSource(const int32_t* rows, size_t n) : rows_(rows), n_(n) {}
    // Throws std::runtime_error when the set's in-memory buffer cannot be opened.
    explicit EdgeRowSource(api::EdgeSet& set) : set_(&set), n_(set.size()) {
        if (n_ == 0) return;
        set.finalize_writes();
        fd_ = ::open(set.path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("edge clip: cannot open edge cache " + set.path());
    }
    ~EdgeRowSource() {
        if (fd_ >= 0) ::close(fd_);
    }
    EdgeRowSource(const EdgeRowSource&) = delete;
    EdgeRowSource& operator=(const EdgeRowSource&) = delete;

    size_t size() const { return n_; }

    // Edges first .. first + count: a pointer into the held rows, or `scratch` copied from the
    // set's in-memory buffer at that offset. Thread-safe (positioned reads, no shared file
    // offset). Throws std::runtime_error on a short read.
    const int32_t* range(size_t first, size_t count, std::vector<int32_t>& scratch) const {
        if (set_ == nullptr) return rows_ + 4 * first;
        scratch.resize(4 * count);
        auto* bytes = reinterpret_cast<char*>(scratch.data());
        const size_t want = 4 * count * sizeof(int32_t);
        size_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd_, bytes + got, want - got,
                                      static_cast<off_t>(first * 4 * sizeof(int32_t) + got));
            if (r <= 0) throw std::runtime_error("edge clip: short read from edge cache " + set_->path());
            got += static_cast<size_t>(r);
        }
        // the set holds the geometry core's direction: reversed, as edges_from_edge_set reads it
        for (size_t e = 0; e < count; ++e) {
            std::swap(scratch[4 * e], scratch[4 * e + 2]);
            std::swap(scratch[4 * e + 1], scratch[4 * e + 3]);
        }
        return scratch.data();
    }

    // visit(rows, first, count) per block, in order: edges first .. first + count, rows[4 i ..
    // 4 i + 4) the i-th.
    template <typename Visit>
    void each(Visit&& visit) const {
        if (n_ == 0) return;
        if (set_ == nullptr) {
            visit(rows_, size_t{0}, n_);
            return;
        }
        std::vector<int32_t> block;
        for (size_t first = 0; first < n_; first += kSourceBlock) {
            const size_t count = std::min(kSourceBlock, n_ - first);
            visit(range(first, count, block), first, count);
        }
    }

private:
    static constexpr size_t kSourceBlock = size_t{1} << 20;
    const int32_t* rows_ = nullptr;
    api::EdgeSet* set_ = nullptr;
    size_t n_ = 0;
    int fd_ = -1;
};

// A key column sorted in place, in parallel: a quicksort holds no buffer beside the column,
// where the sorted runs' pairwise merges hold one of up to half of it (inplace_merge). The
// quicksort is not stable, and need not be: the column holds bare int64 values, so two equal keys
// are the same value and no order between them can be seen -- the sorted column is the same
// sequence whichever way ties fall, and its repeats are dropped (unique) before any lookup.
inline void sort_keys_in_place(std::vector<int64_t>& keys) {
#if defined(__GLIBCXX__)
    __gnu_parallel::sort(keys.begin(), keys.end(), __gnu_parallel::balanced_quicksort_tag());
#else
    std::sort(keys.begin(), keys.end());
#endif
}

// Edges cut per parallel block: large enough that a block's bookkeeping is
// noise, small enough that the blocks spread over the threads.
constexpr size_t kEdgesPerBlock = 8192;

// One cut of a subject edge: its position along the edge ((p - a) . d, which
// orders the cuts), the point, and whether it is a region vertex (0) or a
// rounded crossing (1) -- vertices first among equal positions.
struct Cut {
    __int128 along;
    int64_t x, y;
    int kind;
};

// The sign of the cross product (b - a) x (c - a): which side of the line a-b
// the point c lies on. 128-bit, exact. O(1).
inline int side_of(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return (v > 0) - (v < 0);
}

// The integer nearest to num / den, a tie (a fraction of exactly one half)
// going to the smaller integer. Written through the floor quotient q and its
// remainder r (0 <= r < den): the answer is q + 1 exactly when r exceeds
// den - r, so nothing is doubled and num may use all 127 bits. Precondition:
// den > 0. O(1).
inline __int128 round_half_down(__int128 num, __int128 den) {
    __int128 q = num / den;  // truncated toward zero
    __int128 r = num % den;  // the sign of num
    if (r < 0) {
        q -= 1;
        r += den;
    }
    return r > den - r ? q + 1 : q;
}

// The cuts the region edge u-v makes on the subject edge a-b (direction
// (dx, dy), squared length `span`), appended to `cuts`: u itself when it lies
// strictly inside a-b, and the crossing point when the two cross
// transversally (strictly opposite sides, both ways) and its rounded point
// stays strictly inside a-b. Shared endpoints, T-junctions and collinear
// overlaps put their transitions on region VERTICES, which the vertex test
// of the neighbouring region edge already finds.
//
// The crossing: on the line a + t (b - a), the point where the line u-v is
// met solves t (d x e) = (u - a) x e with d = b - a, e = v - u (both sides
// crossed with e, which removes u-v's own parameter). So t = num / den with
// den = d x e and num = (u - a) x e, and the exact crossing is
// a + d num / den. Each coordinate is that rational rounded to the nearest
// integer, halves toward minus infinity; as a is a grid point, rounding the
// offset d num / den gives the same integer. Magnitudes: subject coordinates
// are int32 and region ones within +-2^60, so |den| < 2^95, |num| <= |den|
// (0 < t < 1 for a proper crossing) and |d num| < 2^127.
// `cu` and `cv` are d x (u - a) and d x (v - a), which the caller has
// already computed: their signs say which side of a-b each region end lies
// on. O(1).
//
// PINNED INLINE (as mark_region_edge): it runs once per (subject edge, region
// edge near it) in every clip, with eight 128-bit / point arguments. When this
// file grew by the raw-cut machinery GCC stopped inlining it on its own (unit
// and function growth limits), and the plain region clip every deck runs
// took 9 % longer on the same inputs. Code added to this file must not unpin it.
#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline void add_cuts(const Point64& a, const Point64& b, __int128 dx, __int128 dy, __int128 span, const Point64& u,
                     const Point64& v, __int128 cu, __int128 cv, std::vector<Cut>& cuts) {
    const __int128 ux = static_cast<__int128>(u.x) - a.x;
    const __int128 uy = static_cast<__int128>(u.y) - a.y;
    if (cu == 0) {
        const __int128 along = ux * dx + uy * dy;
        if (along > 0 && along < span) cuts.push_back(Cut{along, u.x, u.y, 0});
    }
    if (std::max(a.x, b.x) < std::min(u.x, v.x) || std::max(u.x, v.x) < std::min(a.x, b.x) ||
        std::max(a.y, b.y) < std::min(u.y, v.y) || std::max(u.y, v.y) < std::min(a.y, b.y)) {
        return;
    }
    if ((cu > 0) == (cv > 0) || cu == 0 || cv == 0) return;  // u and v not strictly apart
    const int sa = side_of(u.x, u.y, v.x, v.y, a.x, a.y);
    const int sb = side_of(u.x, u.y, v.x, v.y, b.x, b.y);
    if (sa * sb >= 0) return;
    const __int128 ex = static_cast<__int128>(v.x) - u.x;
    const __int128 ey = static_cast<__int128>(v.y) - u.y;
    __int128 den = dx * ey - dy * ex;  // nonzero: the edges cross transversally
    __int128 num = ux * ey - uy * ex;
    if (den < 0) {
        den = -den;
        num = -num;
    }
    const int64_t px = a.x + static_cast<int64_t>(round_half_down(dx * num, den));
    const int64_t py = a.y + static_cast<int64_t>(round_half_down(dy * num, den));
    const __int128 along = (static_cast<__int128>(px) - a.x) * dx + (static_cast<__int128>(py) - a.y) * dy;
    if (along > 0 && along < span) cuts.push_back(Cut{along, px, py, 1});
}

// Everything a clip reads of the region: its rings' boxes in a grid, an edge
// index per big ring, and the probe over both. Built once, then read by
// every thread.
struct RegionIndex {
    const geometry::LayerPolygons& region;
    PolygonGroups rings;  // empty: every path is a ring of its own
    std::vector<std::unique_ptr<EdgeIndex>> indexes;
    std::vector<GridBox> boxes;
    bool indexed;
    BoxGrid grid;
    PolygonProbe probe;

    // Indexes `set`'s paths. Throws std::length_error past one grid's
    // capacity. O(vertices).
    explicit RegionIndex(const geometry::LayerPolygons& set, bool allow_scan)
        : region(set), indexes(set.paths.size()), boxes(ring_boxes(set, allow_scan)),
          indexed(box_grid_fits(boxes.size())), grid(indexed ? std::move(boxes) : std::vector<GridBox>{}),
          probe(set, rings, indexes, grid) {
        for (size_t k = 0; k < set.paths.size(); ++k) {
            if (!index_polygon_edges(set, rings, static_cast<uint32_t>(k), indexes[k]) && !allow_scan) {
                throw std::length_error("edge clip: a region ring has more edges than one box grid indexes");
            }
        }
    }

    // The box of every path, by path number. Throws std::length_error past
    // one grid's capacity. O(vertices).
    static std::vector<GridBox> ring_boxes(const geometry::LayerPolygons& set, bool allow_scan) {
        if (set.paths.size() > std::numeric_limits<uint32_t>::max() ||
            (!allow_scan && !box_grid_fits(set.paths.size()))) {
            throw std::length_error("edge clip: the region has more rings than one box grid indexes");
        }
        std::vector<GridBox> boxes(set.paths.size());
        for (size_t k = 0; k < set.paths.size(); ++k) boxes[k] = box_of_path(set.paths[k]);
        return boxes;
    }
    const GridBox& box(size_t r) const { return indexed ? box_in<true>(r) : box_in<false>(r); }

    // The same candidate visitor, with a contiguous box scan when stamps
    // cannot be represented. No global limits or caller state are changed.
    template <typename Visit>
    bool for_each_meeting(const GridBox& query, Visit&& visit) const {
        return indexed ? meeting<true>(query, visit) : meeting<false>(query, visit);
    }

    // Reuse the probe's exact half-grid ray test without needing a ring grid.
    int locate(uint32_t r, __int128 X, __int128 Y) const {
        return indexed ? locate_in<true>(r, X, Y) : locate_in<false>(r, X, Y);
    }

    // THE SAME THREE WITH THE FORM FIXED (`Indexed` must equal `indexed`): the clip chooses once
    // per block of subject edges, so its per-edge walk tests no form -- the walk over the ring
    // grid is then the one the index had before the scan form existed.
    template <bool Indexed>
    const GridBox& box_in(size_t r) const {
        if constexpr (Indexed) return grid.box(r);
        else return boxes[r];
    }

    template <bool Indexed, typename Visit>
    bool meeting(const GridBox& query, Visit&& visit) const {
        if constexpr (Indexed) {
            return grid.for_each_meeting(query, visit);
        } else {
            for (size_t r = 0; r < boxes.size(); ++r)
                if (grid_boxes_meet(boxes[r], query) && !visit(static_cast<uint32_t>(r))) return false;
            return true;
        }
    }

    template <bool Indexed>
    int locate_in(uint32_t r, __int128 X, __int128 Y) const {
        if constexpr (Indexed) {
            return probe.locate_doubled_shortest(r, X, Y);
        } else {
            const auto px = static_cast<int64_t>(X >> 1), py = static_cast<int64_t>(Y >> 1);
            const GridBox ray{px, py, std::max(boxes[r].x1, px + 1), py + 1};
            int parity = 0;
            bool on = false;
            probe.for_each_edge_near(r, ray, [&](const Point64& a, const Point64& b) {
                const int where = crosses_rightward_ray(a, b, X, Y);
                on = on || where < 0;
                parity ^= where > 0;
                return true;
            });
            return on ? -1 : parity;
        }
    }

};

// Where the point (X / 2, Y / 2) -- doubled coordinates -- lies against the
// merged region: -1 on its outline, 1 in its material (inside an odd number
// of its rings), 0 outside. Only the rings the ring grid reports for the
// point's own cell box can hold it; each is read along its shortest axis
// ray (PolygonProbe::locate_doubled_shortest). O(rings in the point's grid
// cell + the wide list + their edges near those rays).
// `Indexed`: the index's form (RegionIndex::indexed), fixed by the caller.
template <bool Indexed>
int locate_in_region(const RegionIndex& index, __int128 X, __int128 Y) {
    bool on = false;
    int parity = 0;
    const GridBox cell{static_cast<int64_t>(X >> 1), static_cast<int64_t>(Y >> 1),
                       static_cast<int64_t>((X + 1) >> 1), static_cast<int64_t>((Y + 1) >> 1)};
    index.meeting<Indexed>(cell, [&](uint32_t r) {
        const GridBox& box = index.box_in<Indexed>(r);
        if (X < 2 * static_cast<__int128>(box.x0) || X > 2 * static_cast<__int128>(box.x1) ||
            Y < 2 * static_cast<__int128>(box.y0) || Y > 2 * static_cast<__int128>(box.y1)) {
            return true;  // the box meets the point's cell but not the point
        }
        const int where = index.locate_in<Indexed>(r, X, Y);
        if (where < 0) {
            on = true;
            return false;
        }
        parity ^= where;
        return true;
    });
    return on ? -1 : parity;
}

// Whether `keep` keeps a piece that lies on the outline (`on`) or else in
// the material (`inside`) or outside it. O(1).
inline bool keeps(EdgeClipKeep keep, bool on, bool inside) {
    inside = inside && !on;
    switch (keep) {
        case EdgeClipKeep::StrictlyInside: return inside;
        case EdgeClipKeep::NotStrictlyInside: return !inside;
        case EdgeClipKeep::InsideOrOn: return on || inside;
        case EdgeClipKeep::Outside: return !on && !inside;
    }
    return false;
}

bool crosses_nudged_segment(const Point64& u, const Point64& v, __int128 PX, __int128 PY, __int128 QX,
                            __int128 QY);

// Whether the closed region edge u-v holds the point (X / 2, Y / 2). O(1).
inline bool edge_holds(const Point64& u, const Point64& v, __int128 X, __int128 Y) {
    const __int128 ux = 2 * static_cast<__int128>(u.x), uy = 2 * static_cast<__int128>(u.y);
    const __int128 vx = 2 * static_cast<__int128>(v.x), vy = 2 * static_cast<__int128>(v.y);
    if (X < std::min(ux, vx) || X > std::max(ux, vx) || Y < std::min(uy, vy) || Y > std::max(uy, vy)) return false;
    return (vx - ux) * (Y - uy) == (vy - uy) * (X - ux);
}

// The range [first, last) of the entries of `values` that lie in [lo, hi].
// `values` is monotone: rising when `rising`, else falling (equal neighbours
// allowed). O(log n).
inline std::pair<size_t, size_t> monotone_range(const std::vector<int64_t>& values, bool rising, __int128 lo,
                                         __int128 hi) {
    const auto begin = values.begin();
    if (rising) {
        const auto first = std::partition_point(begin, values.end(), [&](int64_t w) { return w < lo; });
        const auto last = std::partition_point(first, values.end(), [&](int64_t w) { return w <= hi; });
        return {static_cast<size_t>(first - begin), static_cast<size_t>(last - begin)};
    }
    const auto first = std::partition_point(begin, values.end(), [&](int64_t w) { return w > hi; });
    const auto last = std::partition_point(first, values.end(), [&](int64_t w) { return w >= lo; });
    return {static_cast<size_t>(first - begin), static_cast<size_t>(last - begin)};
}

// The subject edge being cut, as the walk reads it: its start, its
// direction d = (dx, dy), and the BAND of cross products d x (p - a) that its
// pieces occupy: [band_lo, band_hi] holds the cross product of every cut
// point widened by one, so every midpoint and every point of a nudged way
// lies strictly inside it (each is a convex combination of cut points, moved
// by an infinitesimal). On an axis-parallel edge every cut lies on the line
// (a crossing is rounded along it), and the band is [-1, 1]; a rounded cut
// off a sloped line widens it to at most about 0.71 |d|.
struct SubjectLine {
    Point64 a;
    __int128 dx, dy, band_lo, band_hi;

    // The position along the edge of the grid point p, (p - a) . d, which
    // orders the cuts. 128-bit, exact for int32 subjects and region points
    // within +-2^60. O(1).
    __int128 along(const Point64& p) const {
        return (static_cast<__int128>(p.x) - a.x) * dx + (static_cast<__int128>(p.y) - a.y) * dy;
    }

    // d x (p - a): the side of the line the point p lies on, and its
    // distance from it times |d|. O(1).
    __int128 cross(const Point64& p) const {
        return dx * (static_cast<__int128>(p.y) - a.y) - dy * (static_cast<__int128>(p.x) - a.x);
    }
};

// What reach_along found: the stretch, no point of the region edge in the
// pieces' band (it can touch no piece), or no exact answer (use the box).
enum class Reach { Stretch, None, Unknown };

Reach reach_along(const SubjectLine& line, const Point64& u, const Point64& v, __int128& lo, __int128& hi);

// One thread's scratch, reused from edge to edge: the cuts; the points that
// bound the pieces (the edge's start, the distinct cuts, its end); the
// region edges met while cutting that reach the edge's line; and per piece
// its doubled midpoint, its doubled position along the edge, whether it lies
// on the outline, and its parity -- first as the change to the next piece's,
// then as its own. Grows to the largest edge's needs (48 B per cut, 32 B per
// region edge kept, 50 B per piece with its end point).
struct EdgeScratch {
    std::vector<Cut> cuts;
    std::vector<Point64> ends;
    std::vector<std::pair<Point64, Point64>> met;
    std::vector<int64_t> mid_x, mid_y;
    std::vector<__int128> mid_along;
    std::vector<uint8_t> on, flip;
};

// Collinear receiver rows retain multiplicity, but every endpoint divides
// all rows covering it. This is independent of the region's cut boundaries.
//
// THE ENDPOINTS ON AN EDGE, FOUND BEFORE THE CLIP IN SORTED WHOLE-LAYER
// PASSES. An endpoint can divide an edge only if it lies on the edge's line
// strictly between its ends. The distinct endpoints are packed into one int64
// key column and sorted in place (sort_keys_in_place) by the coordinate constant
// along each kind of line in turn -- (y, x) for horizontal edges, (x, y) for
// vertical ones, and, only when the subject holds such edges, (x - y, x) and
// (x + y, x) for the two diagonals -- the same column re-keyed and sorted
// again for each pass, so one order is alive at a time. An edge of a kind
// takes the run of keys strictly between its ends (two binary searches); an
// edge of any other slope looks up each lattice point strictly inside it
// (gcd(|dx|, |dy|) - 1 of them) in the (x, y) pass. What every edge finds goes
// to a list of (edge, point) sorted by edge, which the clip reads by binary
// search: the key column is gone before the clip runs.
// Memory while built: 8 B per endpoint (the key column) plus the hits;
// afterwards 12 B per hit (endpoints inside another edge: T-junctions, rare).
// Work: one sort per pass (O(n log n)), then per edge O(log n + its hits).
class SubjectCuts {
public:
    // Throws std::length_error past 2^32 edges.
    // `points` ((x, y) int32 pairs), when given, are cut points too: the cutting layer's vertices
    // no other cut stands for (interior_cutters), which divide a subject edge they lie strictly
    // inside. Only the ones inside the subject's box can; those join the endpoints' column, so
    // one set of passes finds both.
    //
    // `outline`: the caller knows the subject is the edges of a MERGED polygon set (its
    // provenance). When every subject edge is also axis-parallel -- checked here, in the pass
    // that reads them anyway -- no subject endpoint can lie strictly inside another subject
    // edge: a merge on the integer grid without a sloped edge rounds no crossing, and it splits
    // an edge where another polygon's corner touches it. The endpoints' column is then not
    // built; the points alone are keyed. Otherwise every endpoint is, as without it.
    explicit SubjectCuts(const EdgeRowSource& source, const std::vector<int32_t>* points = nullptr,
                         bool outline = false) {
        if (source.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("edge clip: more subject edges than one index numbers");
        const auto edges = static_cast<int64_t>(source.size());
        int diagonal = 0, small = 1, axis = 1;
        int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = x0, x1 = std::numeric_limits<int64_t>::min(), y1 = x1;
        source.each([&](const int32_t* rows, size_t, size_t count) {
            const auto block = static_cast<int64_t>(count);
#pragma omp parallel for reduction(| : diagonal) reduction(& : small, axis) reduction(min : x0, y0) \
    reduction(max : x1, y1) schedule(static)
            for (int64_t e = 0; e < block; ++e) {
                const int32_t* r = rows + 4 * e;
                const int64_t dx = int64_t{r[2]} - r[0], dy = int64_t{r[3]} - r[1];
                diagonal |= dx != 0 && (dx == dy || dx == -dy);
                axis &= dx == 0 || dy == 0;
                for (int k = 0; k < 4; ++k) small &= r[k] >= -kHalfRange && r[k] < kHalfRange;
                x0 = std::min({x0, int64_t{r[0]}, int64_t{r[2]}});
                x1 = std::max({x1, int64_t{r[0]}, int64_t{r[2]}});
                y0 = std::min({y0, int64_t{r[1]}, int64_t{r[3]}});
                y1 = std::max({y1, int64_t{r[1]}, int64_t{r[3]}});
            }
        });
        // past +-2^30 a diagonal key would not fit: diagonals then look up their lattice points
        lattice_diagonals_ = diagonal && !small;
        // the points in the subject's box, keyed and sorted on their own, then merged into the
        // endpoints' column (room for them reserved with it; a merge buffer of their size)
        std::vector<int64_t> extra;
        if (points != nullptr && edges != 0) {
            const size_t count = points->size() / 2;
            for (size_t i = 0; i < count; ++i) {
                const int64_t px = (*points)[2 * i], py = (*points)[2 * i + 1];
                if (px >= x0 && px <= x1 && py >= y0 && py <= y1) extra.push_back(key(Line::Horizontal, px, py));
            }
            std::sort(extra.begin(), extra.end());
        }
        if (outline && axis) {
            outline_clips.fetch_add(1, std::memory_order_relaxed);
            extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
            if (!extra.empty()) run(source, extra, false, true);
            std::vector<int64_t>().swap(extra);
            std::sort(hits_.begin(), hits_.end(), [](const Hit& l, const Hit& r) {
                return std::tie(l.edge, l.x, l.y, l.kind) < std::tie(r.edge, r.x, r.y, r.kind);
            });
            return;
        }
        bool distinct = false;
        std::vector<int64_t> keys = endpoint_keys(source, distinct, extra.size());
        if (!extra.empty()) {
            if (distinct) {
                const auto middle = static_cast<std::ptrdiff_t>(keys.size());
                keys.insert(keys.end(), extra.begin(), extra.end());
                std::inplace_merge(keys.begin(), keys.begin() + middle, keys.end());
                keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            } else {
                keys.insert(keys.end(), extra.begin(), extra.end());
            }
        }
        run(source, keys, diagonal && small, distinct);
        std::sort(hits_.begin(), hits_.end(), [](const Hit& l, const Hit& r) {
            return std::tie(l.edge, l.x, l.y, l.kind) < std::tie(r.edge, r.x, r.y, r.kind);
        });
    }

    // The cuts the cutting segments make on every subject edge (their crossings, and their
    // start points on it: add_cuts), found now -- one query of a grid over the segments per
    // subject edge -- and kept with the points' cuts; the segments and their grid are released
    // here, so no segment index is held while the clip runs. The cuts are those the clip would
    // have made reading the segments itself. Memory while it runs: the grid (about 56 B per
    // segment); afterwards 16 B per cut found. (Defined after SegmentIndex.)
    void add_crossings(const EdgeRowSource& source, std::vector<int32_t> segments, bool allow_scan);

    // Append a cut for every endpoint strictly inside edge `e`, a -> b.
    void add(size_t e, const Point64& a, __int128 dx, __int128 dy, std::vector<Cut>& cuts) const {
        auto it = std::lower_bound(hits_.begin(), hits_.end(), static_cast<uint32_t>(e),
                                   [](const Hit& h, uint32_t edge) { return h.edge < edge; });
        for (; it != hits_.end() && it->edge == e; ++it) {
            const __int128 along = (static_cast<__int128>(it->x) - a.x) * dx + (static_cast<__int128>(it->y) - a.y) * dy;
            cuts.push_back({along, it->x, it->y, it->kind});
        }
    }

    // The (edge, endpoint) pairs found: every endpoint strictly inside an edge.
    size_t count() const { return hits_.size(); }

private:
    // Coordinates within +-2^30 let a diagonal key (x -+ y, x) fit one int64.
    static constexpr int64_t kHalfRange = int64_t{1} << 30;

    // One point column's passes: `keys` (horizontal keys, unsorted) sorted and made distinct,
    // every edge looked up in it per line kind, re-keyed between the passes; freed at the end.
    // `distinct`: the column is sorted and its repeats dropped already.
    void run(const EdgeRowSource& source, std::vector<int64_t>& keys, bool diagonal_passes, bool distinct = false) {
        if (!distinct) {
            sort_keys_in_place(keys);
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        }
        subject_cut_points.fetch_add(keys.size(), std::memory_order_relaxed);
        pass(source, keys, Line::Horizontal);
        rekey(keys, Line::Horizontal, Line::Vertical);
        pass(source, keys, Line::Vertical);
        if (diagonal_passes) {
            rekey(keys, Line::Vertical, Line::Down);
            pass(source, keys, Line::Down);
            rekey(keys, Line::Down, Line::Up);
            pass(source, keys, Line::Up);
        }
        std::vector<int64_t>().swap(keys);
    }

    // The ends of one block's edges that are no start in `starts` (sorted): counted per fixed
    // chunk, then written from `out[at]` on when `out` is given. Returns how many.
    static size_t ends_missing(const int32_t* rows, int64_t count, const int64_t* starts, size_t start_count,
                               int64_t* out) {
        constexpr int64_t kChunk = int64_t{1} << 16;
        const int64_t chunks = (count + kChunk - 1) / kChunk;
        // an end that is a neighbouring edge's start is in the column (every start is): on edges
        // cut from rings -- in either direction, so the next edge's or the previous one's -- that
        // is every end but each ring's closing one, which alone is looked up
        const auto missing = [&](int64_t e) {
            const int32_t ex = rows[4 * e + 2], ey = rows[4 * e + 3];
            if (e + 1 < count && ex == rows[4 * e + 4] && ey == rows[4 * e + 5]) return false;
            if (e > 0 && ex == rows[4 * e - 4] && ey == rows[4 * e - 3]) return false;
            return !std::binary_search(starts, starts + start_count,
                                       key(Line::Horizontal, rows[4 * e + 2], rows[4 * e + 3]));
        };
        std::vector<int64_t> at(static_cast<size_t>(chunks) + 1, 0);
#pragma omp parallel for schedule(dynamic, 16)
        for (int64_t c = 0; c < chunks; ++c) {
            int64_t mine = 0;
            for (int64_t e = c * kChunk, end = std::min(count, e + kChunk); e < end; ++e) mine += missing(e);
            at[static_cast<size_t>(c) + 1] = mine;
        }
        std::partial_sum(at.begin(), at.end(), at.begin());
        if (out != nullptr && at.back() != 0) {
#pragma omp parallel for schedule(dynamic, 16)
            for (int64_t c = 0; c < chunks; ++c) {
                auto k = static_cast<size_t>(at[static_cast<size_t>(c)]);
                for (int64_t e = c * kChunk, end = std::min(count, e + kChunk); e < end; ++e)
                    if (missing(e)) out[k++] = key(Line::Horizontal, rows[4 * e + 2], rows[4 * e + 3]);
            }
        }
        return static_cast<size_t>(at.back());
    }

    // The distinct endpoints' horizontal keys, sorted: the starts first, then only the ends that
    // are no start -- on edges cut from rings every end is the next edge's start, so the column
    // holds about n keys while it is built, not 2n. `distinct` says whether the column is already
    // sorted and distinct (no end was missing). O(n log n).
    static std::vector<int64_t> endpoint_keys(const EdgeRowSource& source, bool& distinct, size_t room = 0) {
        const auto edges = static_cast<int64_t>(source.size());
        std::vector<int64_t> keys;
        keys.reserve(static_cast<size_t>(edges) + room);  // `room`: keys the caller adds after
        keys.resize(static_cast<size_t>(edges));
        source.each([&](const int32_t* rows, size_t first, size_t count) {
            const auto block = static_cast<int64_t>(count);
            int64_t* out = keys.data() + first;
#pragma omp parallel for schedule(static)
            for (int64_t e = 0; e < block; ++e) out[e] = key(Line::Horizontal, rows[4 * e], rows[4 * e + 1]);
        });
        sort_keys_in_place(keys);
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        const size_t starts = keys.size();
        size_t extra = 0;
        source.each([&](const int32_t* rows, size_t, size_t count) {
            extra += ends_missing(rows, static_cast<int64_t>(count), keys.data(), starts, nullptr);
        });
        distinct = extra == 0;
        if (distinct) return keys;
        keys.resize(starts + extra);
        size_t written = starts;
        source.each([&](const int32_t* rows, size_t, size_t count) {
            written += ends_missing(rows, static_cast<int64_t>(count), keys.data(), starts, keys.data() + written);
        });
        return keys;  // run() sorts the whole column again and drops the repeats
    }


    enum class Line { Horizontal, Vertical, Down, Up };

    struct Hit {
        uint32_t edge;
        int32_t x, y;
        int32_t kind;  // the Cut's: 0 a point on the edge, 1 a rounded crossing
    };

    // The key of point (x, y) for one kind of line: the line's constant above, x or y below.
    static int64_t key(Line line, int64_t x, int64_t y) {
        switch (line) {
            case Line::Horizontal: return y * (int64_t{1} << 32) + (x + (int64_t{1} << 31));
            case Line::Vertical: return x * (int64_t{1} << 32) + (y + (int64_t{1} << 31));
            case Line::Down: return (x - y) * (int64_t{1} << 32) + (x + (int64_t{1} << 31));
            default: return (x + y) * (int64_t{1} << 32) + (x + (int64_t{1} << 31));
        }
    }

    // The point of a key: the low half and the line's constant give x and y.
    static std::pair<int64_t, int64_t> point(Line line, int64_t k) {
        const int64_t high = k >> 32, low = (k & 0xffffffffLL) - (int64_t{1} << 31);
        switch (line) {
            case Line::Horizontal: return {low, high};
            case Line::Vertical: return {high, low};
            case Line::Down: return {low, low - high};
            default: return {low, high - low};
        }
    }

    // Which pass an edge belongs to: the kind of its line. Vertical also takes every other slope
    // -- and the diagonals, when their own passes cannot be keyed (lattice_diagonals_).
    bool takes(Line line, int64_t dx, int64_t dy) const {
        const bool diagonal = dx != 0 && (dx == dy || dx == -dy);
        // any other slope goes to the pass whose order holds its NARROWER strip as one run
        const bool sloped = dx != 0 && dy != 0 && (!diagonal || lattice_diagonals_);
        const bool narrow_x = (dx < 0 ? -dx : dx) <= (dy < 0 ? -dy : dy);
        switch (line) {
            case Line::Horizontal: return (dy == 0 && dx != 0) || (sloped && !narrow_x);
            case Line::Vertical: return (dx == 0 && dy != 0) || (sloped && narrow_x);
            case Line::Down: return dx != 0 && dx == dy && !lattice_diagonals_;
            default: return dx != 0 && dx == -dy && !lattice_diagonals_;
        }
    }

    // One pass: every edge of `line`'s kind looked up in the distinct endpoints, keyed and
    // sorted for that line. Counts the lookups and the keys walked (edge_clip_stats).
    void pass(const EdgeRowSource& source, const std::vector<int64_t>& keys, Line line) {
        std::vector<std::vector<Hit>> found(static_cast<size_t>(omp_get_max_threads()));
        uint64_t work = 0;
        source.each([&](const int32_t* rows, size_t first, size_t count) {
            const auto block = static_cast<int64_t>(count);
#pragma omp parallel reduction(+ : work)
            {
                std::vector<Hit>& mine = found[static_cast<size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 4096)
                for (int64_t e = 0; e < block; ++e) {
                    const int32_t* r = rows + 4 * e;
                    const int64_t dx = int64_t{r[2]} - r[0], dy = int64_t{r[3]} - r[1];
                    if (takes(line, dx, dy))
                        work += find(line, keys, static_cast<uint32_t>(first + static_cast<size_t>(e)), r, dx, dy, mine);
                }
            }
        });
        subject_cut_work.fetch_add(work, std::memory_order_relaxed);
        for (auto& part : found) hits_.insert(hits_.end(), part.begin(), part.end());
    }

    // Re-key the column in place from one line's keys to another's, and sort it.
    static void rekey(std::vector<int64_t>& keys, Line from, Line to) {
        const auto count = static_cast<int64_t>(keys.size());
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < count; ++i) {
            const auto [x, y] = point(from, keys[i]);
            keys[i] = key(to, x, y);
        }
        sort_keys_in_place(keys);
    }

    // The endpoints strictly inside edge e (rows r, direction dx, dy) found in this pass's keys.
    // Returns the work done: binary searches plus keys walked.
    static uint64_t find(Line line, const std::vector<int64_t>& keys, uint32_t e, const int32_t* r, int64_t dx,
                         int64_t dy, std::vector<Hit>& out) {
        const int64_t ax = r[0], ay = r[1], bx = r[2], by = r[3];
        const bool on_line = dy == 0 || dx == 0 || line == Line::Down || line == Line::Up;
        if (on_line) {
            // the run of keys strictly between the ends, which share the line's constant
            const int64_t lo = std::min(key(line, ax, ay), key(line, bx, by));
            const int64_t hi = std::max(key(line, ax, ay), key(line, bx, by));
            auto it = std::upper_bound(keys.begin(), keys.end(), lo);
            uint64_t walked = 0;
            for (; it != keys.end() && *it < hi; ++it, ++walked) {
                const auto [x, y] = point(line, *it);
                out.push_back({e, static_cast<int32_t>(x), static_cast<int32_t>(y)});
            }
            return 1 + walked;
        }
        // any other slope: the cheaper of the strip run and the lattice lookups. The keys whose
        // major coordinate (y in the (y, x) order, x in the (x, y) one) lies in the edge's range
        // are one run, its length found by two binary searches.
        constexpr int64_t kLow = std::numeric_limits<int32_t>::min(), kHigh = std::numeric_limits<int32_t>::max();
        const bool by_y = line == Line::Horizontal;
        const int64_t m0 = by_y ? std::min(ay, by) : std::min(ax, bx), m1 = by_y ? std::max(ay, by) : std::max(ax, bx);
        const auto first = std::lower_bound(keys.begin(), keys.end(), by_y ? key(line, kLow, m0) : key(line, m0, kLow));
        const auto last = std::upper_bound(first, keys.end(), by_y ? key(line, kHigh, m1) : key(line, m1, kHigh));
        const auto run = static_cast<uint64_t>(last - first);
        const int64_t g = std::gcd(dx < 0 ? -dx : dx, dy < 0 ? -dy : dy);
        const __int128 span = static_cast<__int128>(dx) * dx + static_cast<__int128>(dy) * dy;
        if (run < static_cast<uint64_t>(g - 1)) {
            // the strip: the keys on the edge's line strictly between its ends (the old test)
            for (auto it = first; it != last; ++it) {
                const auto [x, y] = point(line, *it);
                const __int128 along = static_cast<__int128>(x - ax) * dx + static_cast<__int128>(y - ay) * dy;
                if (along > 0 && along < span && side_of(ax, ay, bx, by, x, y) == 0)
                    out.push_back({e, static_cast<int32_t>(x), static_cast<int32_t>(y)});
            }
            return 2 + run;
        }
        // the lattice points strictly inside, each looked up
        const int64_t sx = dx / g, sy = dy / g;
        for (int64_t k = 1; k < g; ++k) {
            const int64_t x = ax + k * sx, y = ay + k * sy;
            if (std::binary_search(keys.begin(), keys.end(), key(line, x, y)))
                out.push_back({e, static_cast<int32_t>(x), static_cast<int32_t>(y)});
        }
        return 2 + static_cast<uint64_t>(g - 1);
    }

    std::vector<Hit> hits_;
    bool lattice_diagonals_ = false;
};

// THE CUTTING LAYER'S SEGMENTS THAT CAN CROSS A SUBJECT EDGE WHERE ITS MERGE
// CANNOT, AND THE RAW VERTICES NOTHING ELSE CUTS AT. A raw ring's edge divides
// a subject edge where it crosses it, and its vertices where they lie strictly
// inside it. A crossing with a portion of a raw edge that lies along the
// merged outline is the outline's own crossing (one line, one rounded point),
// which the merged index already cuts; so the only crossings the raw edges add
// are those of their portions off the outline, inside the material. For the
// raw edges on axis and diagonal lines those portions are found per line by
// one sort: the raw edges' intervals on the line, united, less the outline
// edges' intervals there, united. Every raw vertex is an end of a raw
// interval on each line through it, and on each such line it is an end of an
// outline edge (a vertex of the merge, which the merged index cuts at), an end
// of one of the segments (cut at by the segment's own test, at both ends:
// add_crossings), or neither -- and it is kept as a point for SubjectCuts when
// it is neither on a line (line_cutters), then dropped again when a kept
// segment ends at it (drop_points_at_segment_ends). So a vertex nothing else
// cuts at is always kept; one that something does may be kept too (an outline
// end on its other line), a repeated cut that changes no piece. A raw edge of any other slope is
// kept whole, its ends as a segment's. Done one line kind at a time, and its
// lines a band at a time, the band's lines in parallel; memory 16 B per raw and
// outline edge of that band while it runs, then 16 B per kept segment and 8 B
// per kept point.
struct Interval {
    int64_t c;
    int32_t lo, hi;
};

// The line kind of an edge: 0 horizontal, 1 vertical, 2 along x = y, 3 along
// x = -y, -1 any other slope, -2 a point.
inline int line_kind(int64_t dx, int64_t dy) {
    if (dx == 0 && dy == 0) return -2;
    if (dy == 0) return 0;
    if (dx == 0) return 1;
    if (dx == dy) return 2;
    if (dx == -dy) return 3;
    return -1;
}

// An edge as an interval on its line: the line's constant and the range of
// the coordinate along it (y on a vertical line, x on the others).
inline Interval interval_of(int kind, int64_t ax, int64_t ay, int64_t bx, int64_t by) {
    switch (kind) {
        case 0: return {ay, static_cast<int32_t>(std::min(ax, bx)), static_cast<int32_t>(std::max(ax, bx))};
        case 1: return {ax, static_cast<int32_t>(std::min(ay, by)), static_cast<int32_t>(std::max(ay, by))};
        case 2: return {ax - ay, static_cast<int32_t>(std::min(ax, bx)), static_cast<int32_t>(std::max(ax, bx))};
        default: return {ax + ay, static_cast<int32_t>(std::min(ax, bx)), static_cast<int32_t>(std::max(ax, bx))};
    }
}

// The intervals one band of interior_cutters may hold (16 B each), from the stream in hand: half
// the bytes of an int32 stream (8 B per vertex), i.e. vertices / 4 intervals, so a band's transient
// stays below the input already resident -- never below kBandFloor, so a small stream cannot be cut
// into thousands of bands. The segments found are the same for any band count. (A free-memory
// term, min'd with this cap as 1.2.0's batches were, joins through compute.common.host_budget.)
constexpr uint64_t kBandFloor = uint64_t{1} << 16;

inline uint64_t band_intervals(const connectivity::RingSpan& raw) {
    return std::max<uint64_t>(kBandFloor, static_cast<uint64_t>(raw.vertices) / 4);
}

// Rings (or outline paths) per chunk of interior_cutters' parallel gathers.
constexpr int64_t kGatherChunk = 4096;

// The hashed bitset of a line kind's raw lines (interior_cutters): 2^24 bits, 2 MB. A fixed-cost
// structure, not a threshold: its size only sets how often two lines share a bit, and a shared
// bit only keeps an outline edge that changes nothing.
constexpr int kLineLog = 24;

constexpr uint64_t kLineBits = uint64_t{1} << kLineLog;

// WHERE A CUT CAN FALL: a cutting segment cuts a subject edge only where it crosses it, inside
// the edge's box, and a point only inside the edge's box too; so a segment whose box meets no
// subject edge's box, or a point in none, is never read. The subject's boxes mark the cells of a
// coarse grid over their extent (a bitset of at most 2^26 cells, 8 MB); a segment is near when
// its box covers a marked cell, a point when its cell is marked -- every segment or point meeting
// an edge's box shares a cell with it, so the near ones include every one the clip reads.
// O(cells the boxes cover).
class SubjectCells {
public:
    explicit SubjectCells(const EdgeRowSource& source) {
        const auto edges = static_cast<int64_t>(source.size());
        int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = x0, x1 = std::numeric_limits<int64_t>::min(), y1 = x1;
        source.each([&](const int32_t* rows, size_t, size_t count) {
            const auto block = static_cast<int64_t>(count);
#pragma omp parallel for reduction(min : x0, y0) reduction(max : x1, y1) schedule(static)
            for (int64_t e = 0; e < block; ++e) {
                const int32_t* r = rows + 4 * e;
                x0 = std::min({x0, int64_t{r[0]}, int64_t{r[2]}});
                x1 = std::max({x1, int64_t{r[0]}, int64_t{r[2]}});
                y0 = std::min({y0, int64_t{r[1]}, int64_t{r[3]}});
                y1 = std::max({y1, int64_t{r[1]}, int64_t{r[3]}});
            }
        });
        if (edges == 0) return;
        x0_ = x0;
        y0_ = y0;
        x1_ = x1;
        y1_ = y1;
        const auto cells = std::clamp<int64_t>(4 * edges, int64_t{1} << 16, int64_t{1} << 26);
        const int64_t width = x1 - x0 + 1, height = y1 - y0 + 1;
        nx_ = std::clamp<int64_t>(static_cast<int64_t>(std::sqrt(static_cast<double>(cells) * width / height)), 1,
                                  cells);
        ny_ = std::max<int64_t>(1, cells / nx_);
        cw_ = (width + nx_ - 1) / nx_;
        ch_ = (height + ny_ - 1) / ny_;
        marked_.assign(static_cast<size_t>((nx_ * ny_ + 63) / 64), 0);
        source.each([&](const int32_t* rows, size_t, size_t count) {
            const auto block = static_cast<int64_t>(count);
#pragma omp parallel for schedule(dynamic, 4096)
            for (int64_t e = 0; e < block; ++e) {
                const int32_t* r = rows + 4 * e;
                for (int64_t i = column(std::min(r[0], r[2])); i <= column(std::max(r[0], r[2])); ++i)
                    for (int64_t j = row(std::min(r[1], r[3])); j <= row(std::max(r[1], r[3])); ++j) {
                        const int64_t cell = i * ny_ + j;
                        __atomic_fetch_or(&marked_[static_cast<size_t>(cell >> 6)], uint64_t{1} << (cell & 63),
                                          __ATOMIC_RELAXED);
                    }
            }
        });
    }

    // A segment (x0, y0, x1, y1 int32) whose box covers a marked cell.
    bool segment_near(const int32_t* g) const {
        const int64_t sx0 = std::min(g[0], g[2]), sx1 = std::max(g[0], g[2]);
        const int64_t sy0 = std::min(g[1], g[3]), sy1 = std::max(g[1], g[3]);
        if (marked_.empty() || sx1 < x0_ || sx0 > x1_ || sy1 < y0_ || sy0 > y1_) return false;
        for (int64_t i = column(sx0); i <= column(sx1); ++i)
            for (int64_t j = row(sy0); j <= row(sy1); ++j)
                if (marked(i * ny_ + j)) return true;
        return false;
    }

    // A point in a marked cell.
    bool point_near(int64_t x, int64_t y) const {
        if (marked_.empty() || x < x0_ || x > x1_ || y < y0_ || y > y1_) return false;
        return marked(column(x) * ny_ + row(y));
    }

    // `segments` (4 int32 each) and `points` (2 each) less those near no subject edge, in place.
    void keep_near(std::vector<int32_t>& segments, std::vector<int32_t>& points) const {
        size_t kept = 0;
        for (size_t s = 0; s < segments.size() / 4; ++s) {
            if (!segment_near(segments.data() + 4 * s)) continue;
            std::copy_n(segments.begin() + static_cast<std::ptrdiff_t>(4 * s), 4,
                        segments.begin() + static_cast<std::ptrdiff_t>(4 * kept));
            ++kept;
        }
        segments.resize(4 * kept);
        kept = 0;
        for (size_t p = 0; p < points.size() / 2; ++p) {
            if (!point_near(points[2 * p], points[2 * p + 1])) continue;
            points[2 * kept] = points[2 * p];
            points[2 * kept + 1] = points[2 * p + 1];
            ++kept;
        }
        points.resize(2 * kept);
    }

private:
    bool marked(int64_t cell) const { return (marked_[static_cast<size_t>(cell >> 6)] >> (cell & 63)) & 1; }
    int64_t column(int64_t x) const { return std::clamp<int64_t>((x - x0_) / cw_, 0, nx_ - 1); }
    int64_t row(int64_t y) const { return std::clamp<int64_t>((y - y0_) / ch_, 0, ny_ - 1); }
    int64_t x0_ = 0, y0_ = 0, x1_ = -1, y1_ = -1, nx_ = 1, ny_ = 1, cw_ = 1, ch_ = 1;
    std::vector<uint64_t> marked_;
};

void band_cutters(int kind, std::vector<Interval>& mine, std::vector<Interval>& theirs, std::vector<int32_t>& out,
                  std::vector<int32_t>& points, const SubjectCells* cells);

// The cutting segments of ring stream `raw` against its merged `material`
// (above), and the count of its non-degenerate edges; `points` gets the raw
// vertices no segment or merged vertex stands for (line_cutters); with `cells`,
// only those near a subject edge are kept. Coordinates must fit int32 (the
// caller checks). The material's outline edges are read only where they meet
// the stream's box: one that does not meets no raw interval, and only raw
// intervals' lines and spans are read (a near projection's stream is a corner
// of the chip, its material the whole of it). O(bands x edges + edges log edges).
template <typename W>
std::vector<int32_t> interior_cutters(const connectivity::RingSpan& raw, const geometry::LayerPolygons& material,
                                      uint64_t& raw_edges, std::vector<int32_t>& points,
                                      const SubjectCells* cells = nullptr, bool whole = false) {
    const W* xs = static_cast<const W*>(raw.x);
    const W* ys = static_cast<const W*>(raw.y);
    const auto rings = static_cast<int64_t>(raw.rings);
    std::vector<int64_t> start(static_cast<size_t>(rings) + 1, 0);
    for (int64_t r = 0; r < rings; ++r) start[static_cast<size_t>(r) + 1] = start[static_cast<size_t>(r)] + raw.sizes[r];
    // edge i of ring r: vertex start[r] + i to the next one, the last closing the ring
    const auto each_edge = [&](int64_t r, auto&& visit) {
        const int64_t s = start[static_cast<size_t>(r)], n = raw.sizes[r];
        for (int64_t i = 0; i < n; ++i) {
            const int64_t a = s + i, b = s + (i + 1 == n ? 0 : i + 1);
            visit(int64_t{xs[a]}, int64_t{ys[a]}, int64_t{xs[b]}, int64_t{ys[b]});
        }
    };
    std::vector<int32_t> out;
    uint64_t edges = 0, of0 = 0, of1 = 0, of2 = 0, of3 = 0, sloped_seen = 0;
    int64_t rx0 = std::numeric_limits<int64_t>::max(), ry0 = rx0, rx1 = std::numeric_limits<int64_t>::min(), ry1 = rx1;
    std::vector<std::vector<int32_t>> sloped(static_cast<size_t>(omp_get_max_threads()));
#pragma omp parallel reduction(+ : edges, of0, of1, of2, of3, sloped_seen) reduction(min : rx0, ry0) \
    reduction(max : rx1, ry1)
    {
        std::vector<int32_t>& mine = sloped[static_cast<size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 4096)
        for (int64_t r = 0; r < rings; ++r) {
            each_edge(r, [&](int64_t ax, int64_t ay, int64_t bx, int64_t by) {
                const int kind = line_kind(bx - ax, by - ay);
                edges += kind != -2;
                of0 += kind == 0;
                of1 += kind == 1;
                of2 += kind == 2;
                of3 += kind == 3;
                rx0 = std::min(rx0, ax);
                rx1 = std::max(rx1, ax);
                ry0 = std::min(ry0, ay);
                ry1 = std::max(ry1, ay);
                if (kind == -1) {
                    const int32_t g[4] = {static_cast<int32_t>(ax), static_cast<int32_t>(ay), static_cast<int32_t>(bx),
                                          static_cast<int32_t>(by)};
                    ++sloped_seen;
                    if (cells == nullptr || cells->segment_near(g)) mine.insert(mine.end(), g, g + 4);
                }
            });
        }
    }
    raw_edges = edges;
    cutter_segments_considered.fetch_add(sloped_seen, std::memory_order_relaxed);
    for (auto& part : sloped) {
        out.insert(out.end(), part.begin(), part.end());
        std::vector<int32_t>().swap(part);
    }
    // an outline edge whose box misses the stream's (every raw vertex in it) meets no raw interval;
    // a WHOLE stream (all the rows the material merges) covers every one, and is not tested
    const auto meets_stream = [&](const Point64& a, const Point64& b) {
        return whole || (std::max(a.x, b.x) >= rx0 && std::min(a.x, b.x) <= rx1 && std::max(a.y, b.y) >= ry0 &&
                         std::min(a.y, b.y) <= ry1);
    };
    const uint64_t of_kind[4] = {of0, of1, of2, of3};
    // the outline paths whose box meets the stream's, found once: only theirs are read below (all
    // of them for a whole stream, without reading a path's box)
    std::vector<int64_t> near_paths;
    if (whole) {
        near_paths.resize(material.paths.size());
        std::iota(near_paths.begin(), near_paths.end(), int64_t{0});
    } else {
        const auto all = static_cast<int64_t>(material.paths.size());
        std::vector<uint8_t> near(static_cast<size_t>(all), 0);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t p = 0; p < all; ++p) {
            const auto& path = material.paths[static_cast<size_t>(p)];
            if (path.empty()) continue;
            int64_t px0 = path[0].x, px1 = px0, py0 = path[0].y, py1 = py0;
            for (const Point64& v : path) {
                px0 = std::min(px0, v.x);
                px1 = std::max(px1, v.x);
                py0 = std::min(py0, v.y);
                py1 = std::max(py1, v.y);
            }
            near[static_cast<size_t>(p)] = px1 >= rx0 && px0 <= rx1 && py1 >= ry0 && py0 <= ry1;
        }
        for (int64_t p = 0; p < all; ++p)
            if (near[static_cast<size_t>(p)]) near_paths.push_back(p);
    }
    const auto paths = static_cast<int64_t>(near_paths.size());
    // THE RAW LINES, per kind: line_cutters reads outline intervals only on a line that holds a raw
    // interval, so an outline edge on any other line changes no segment, point or cut. The raw
    // lines' constants are marked in a hashed bitset (kLineBits bits, a fixed 2 MB); an outline
    // edge is gathered only when its line's bit is set -- a collision keeps an extra edge, never
    // drops one. A near projection's few rows, spread over the chip, then gather the outline of
    // their own lines, not the whole material's.
    std::vector<uint64_t> raw_lines(static_cast<size_t>(kLineBits / 64));
    const auto line_bit = [](int64_t c) { return static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ull >> (64 - kLineLog); };
    for (int kind = 0; kind < 4; ++kind) {
        if (of_kind[kind] == 0) continue;
        std::fill(raw_lines.begin(), raw_lines.end(), 0);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t r = 0; r < rings; ++r)
            each_edge(r, [&](int64_t ax, int64_t ay, int64_t bx, int64_t by) {
                if (line_kind(bx - ax, by - ay) != kind) return;
                const uint64_t bit = line_bit(interval_of(kind, ax, ay, bx, by).c);
                __atomic_fetch_or(&raw_lines[bit >> 6], uint64_t{1} << (bit & 63), __ATOMIC_RELAXED);
            });
        const auto on_raw_line = [&](const Point64& a, const Point64& b) {
            const uint64_t bit = line_bit(interval_of(kind, a.x, a.y, b.x, b.y).c);
            return (raw_lines[bit >> 6] >> (bit & 63)) & 1;
        };
        const auto outline_edges = [&](int64_t p, auto&& visit) {
            const auto& path = material.paths[static_cast<size_t>(near_paths[static_cast<size_t>(p)])];
            for (size_t i = 0; i < path.size(); ++i) {
                const Point64& a = path[i];
                const Point64& b = path[i + 1 == path.size() ? 0 : i + 1];
                if (line_kind(b.x - a.x, b.y - a.y) == kind && meets_stream(a, b) && on_raw_line(a, b)) visit(a, b);
            }
        };
        uint64_t on_kind = 0;
#pragma omp parallel for reduction(+ : on_kind) schedule(dynamic, 4096)
        for (int64_t p = 0; p < paths; ++p) outline_edges(p, [&](const Point64&, const Point64&) { ++on_kind; });
        outline_intervals_kept.fetch_add(on_kind, std::memory_order_relaxed);
        // THE LINES IN BANDS: a line's intervals all go to the band of its constant (c mod bands),
        // so each band is united and subtracted alone and only one band's intervals are held at
        // a time -- about band_intervals(raw) of them, not every raw and outline edge of the kind
        // (16 B each). Every band reads the stream and the outline again.
        const uint64_t per_band = band_intervals(raw);
        const uint64_t bands = std::max<uint64_t>(1, (of_kind[kind] + on_kind + per_band - 1) / per_band);
        cutter_bands.fetch_add(bands, std::memory_order_relaxed);
        const auto band_of = [&](int64_t c) { return static_cast<uint64_t>(c) % bands; };
        // where each chunk of rings (and of paths) writes its intervals in each band: counted
        // once, in parallel, so every band is then gathered in parallel at exact offsets
        const int64_t ring_chunks = (rings + kGatherChunk - 1) / kGatherChunk;
        const int64_t path_chunks = (paths + kGatherChunk - 1) / kGatherChunk;
        std::vector<uint64_t> mine_at(static_cast<size_t>(ring_chunks * static_cast<int64_t>(bands)) + 1, 0);
        std::vector<uint64_t> theirs_at(static_cast<size_t>(path_chunks * static_cast<int64_t>(bands)) + 1, 0);
        const auto slot = [&](int64_t chunk, uint64_t band) {
            return static_cast<size_t>(chunk * static_cast<int64_t>(bands) + static_cast<int64_t>(band)) + 1;
        };
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t ch = 0; ch < ring_chunks; ++ch)
            for (int64_t r = ch * kGatherChunk, end = std::min(rings, r + kGatherChunk); r < end; ++r)
                each_edge(r, [&](int64_t ax, int64_t ay, int64_t bx, int64_t by) {
                    if (line_kind(bx - ax, by - ay) == kind) ++mine_at[slot(ch, band_of(interval_of(kind, ax, ay, bx, by).c))];
                });
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t ch = 0; ch < path_chunks; ++ch)
            for (int64_t p = ch * kGatherChunk, end = std::min(paths, p + kGatherChunk); p < end; ++p)
                outline_edges(p, [&](const Point64& a, const Point64& b) {
                    ++theirs_at[slot(ch, band_of(interval_of(kind, a.x, a.y, b.x, b.y).c))];
                });
        for (uint64_t band = 0; band < bands; ++band) {
            // this band's offsets: chunk by chunk, from the counts above
            std::vector<uint64_t> mine_from(static_cast<size_t>(ring_chunks) + 1, 0);
            std::vector<uint64_t> theirs_from(static_cast<size_t>(path_chunks) + 1, 0);
            for (int64_t ch = 0; ch < ring_chunks; ++ch)
                mine_from[static_cast<size_t>(ch) + 1] = mine_from[static_cast<size_t>(ch)] + mine_at[slot(ch, band)];
            for (int64_t ch = 0; ch < path_chunks; ++ch)
                theirs_from[static_cast<size_t>(ch) + 1] = theirs_from[static_cast<size_t>(ch)] + theirs_at[slot(ch, band)];
            std::vector<Interval> mine(mine_from.back()), theirs(theirs_from.back());
#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t ch = 0; ch < ring_chunks; ++ch) {
                auto k = mine_from[static_cast<size_t>(ch)];
                for (int64_t r = ch * kGatherChunk, end = std::min(rings, r + kGatherChunk); r < end; ++r)
                    each_edge(r, [&](int64_t ax, int64_t ay, int64_t bx, int64_t by) {
                        if (line_kind(bx - ax, by - ay) != kind) return;
                        const Interval v = interval_of(kind, ax, ay, bx, by);
                        if (band_of(v.c) == band) mine[k++] = v;
                    });
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int64_t ch = 0; ch < path_chunks; ++ch) {
                auto k = theirs_from[static_cast<size_t>(ch)];
                for (int64_t p = ch * kGatherChunk, end = std::min(paths, p + kGatherChunk); p < end; ++p)
                    outline_edges(p, [&](const Point64& a, const Point64& b) {
                        const Interval v = interval_of(kind, a.x, a.y, b.x, b.y);
                        if (band_of(v.c) == band) theirs[k++] = v;
                    });
            }
            band_cutters(kind, mine, theirs, out, points, cells);
        }
    }
    return out;
}


// The cutting segments, in a box grid (or scanned past its capacity).
class SegmentIndex {
public:
    // Throws std::length_error past the grid's capacity unless `allow_scan`.
    SegmentIndex(std::vector<int32_t> segments, bool allow_scan)
        : segments_(std::move(segments)), indexed_(box_grid_fits(count())),
          grid_(indexed_ ? boxes() : std::vector<GridBox>{}), scan_(indexed_ ? std::vector<GridBox>{} : boxes()) {
        if (!indexed_ && !allow_scan)
            throw std::length_error("edge clip: more cutting segments than one box grid indexes");
    }

    size_t count() const { return segments_.size() / 4; }

    // Calls visit(u, v) for every segment whose box meets `query`.
    template <typename Visit>
    void for_each_near(const GridBox& query, Visit&& visit) const {
        const auto at = [&](uint32_t s) {
            const int32_t* r = segments_.data() + 4 * static_cast<size_t>(s);
            visit(Point64(r[0], r[1]), Point64(r[2], r[3]));
            return true;
        };
        if (indexed_) {
            grid_.for_each_meeting(query, at);
            return;
        }
        for (size_t s = 0; s < scan_.size(); ++s)
            if (grid_boxes_meet(scan_[s], query)) at(static_cast<uint32_t>(s));
    }

private:
    std::vector<GridBox> boxes() const {
        std::vector<GridBox> out(count());
        for (size_t s = 0; s < out.size(); ++s) {
            const int32_t* r = segments_.data() + 4 * s;
            out[s] = {std::min(r[0], r[2]), std::min(r[1], r[3]), std::max(r[0], r[2]), std::max(r[1], r[3])};
        }
        return out;
    }

    std::vector<int32_t> segments_;
    bool indexed_;
    BoxGrid grid_;
    std::vector<GridBox> scan_;
};

// The cells of a grid over the segments' extent that a segment's box covers, one bit each (at
// most 2^28 cells: 32 MB; about 4 per segment): a box that covers no marked cell meets no
// segment's box, so an edge there is not looked up. Conservative only -- a marked cell sends
// the edge to the grid as before.
class CellMarks {
public:
    explicit CellMarks(const std::vector<int32_t>& segments) {
        const auto count = static_cast<int64_t>(segments.size() / 4);
        if (count == 0) return;
        int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = x0, x1 = std::numeric_limits<int64_t>::min(), y1 = x1;
#pragma omp parallel for reduction(min : x0, y0) reduction(max : x1, y1) schedule(static)
        for (int64_t s = 0; s < count; ++s) {
            const int32_t* g = segments.data() + 4 * s;
            x0 = std::min({x0, int64_t{g[0]}, int64_t{g[2]}});
            x1 = std::max({x1, int64_t{g[0]}, int64_t{g[2]}});
            y0 = std::min({y0, int64_t{g[1]}, int64_t{g[3]}});
            y1 = std::max({y1, int64_t{g[1]}, int64_t{g[3]}});
        }
        x0_ = x0;
        y0_ = y0;
        x1_ = x1;
        y1_ = y1;
        const auto cells = std::clamp<int64_t>(4 * count, int64_t{1} << 16, int64_t{1} << 28);
        const int64_t width = x1 - x0 + 1, height = y1 - y0 + 1;
        nx_ = std::clamp<int64_t>(static_cast<int64_t>(std::sqrt(static_cast<double>(cells) * width / height)), 1, cells);
        ny_ = std::max<int64_t>(1, cells / nx_);
        cw_ = (width + nx_ - 1) / nx_;
        ch_ = (height + ny_ - 1) / ny_;
        bits_.assign(static_cast<size_t>((nx_ * ny_ + 63) / 64), 0);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int64_t s = 0; s < count; ++s) {
            const int32_t* g = segments.data() + 4 * s;
            for (int64_t i = column(std::min(g[0], g[2])); i <= column(std::max(g[0], g[2])); ++i)
                for (int64_t j = row(std::min(g[1], g[3])); j <= row(std::max(g[1], g[3])); ++j) {
                    const int64_t cell = i * ny_ + j;
                    __atomic_fetch_or(&bits_[static_cast<size_t>(cell >> 6)], uint64_t{1} << (cell & 63),
                                      __ATOMIC_RELAXED);
                }
        }
    }

    // Whether the closed box [bx0, bx1] x [by0, by1] may meet a segment's box: it covers a marked
    // cell, or more cells than are worth testing one by one.
    bool may_meet(int64_t bx0, int64_t by0, int64_t bx1, int64_t by1) const {
        if (bits_.empty() || bx1 < x0_ || bx0 > x1_ || by1 < y0_ || by0 > y1_) return false;
        const int64_t i0 = column(bx0), i1 = column(bx1), j0 = row(by0), j1 = row(by1);
        if ((i1 - i0 + 1) * (j1 - j0 + 1) > kMostCells) return true;
        for (int64_t i = i0; i <= i1; ++i)
            for (int64_t j = j0; j <= j1; ++j) {
                const int64_t cell = i * ny_ + j;
                if ((bits_[static_cast<size_t>(cell >> 6)] >> (cell & 63)) & 1) return true;
            }
        return false;
    }

private:
    static constexpr int64_t kMostCells = 64;
    int64_t column(int64_t x) const { return std::clamp<int64_t>((x - x0_) / cw_, 0, nx_ - 1); }
    int64_t row(int64_t y) const { return std::clamp<int64_t>((y - y0_) / ch_, 0, ny_ - 1); }
    int64_t x0_ = 0, y0_ = 0, x1_ = -1, y1_ = -1, nx_ = 1, ny_ = 1, cw_ = 1, ch_ = 1;
    std::vector<uint64_t> bits_;
};

using ClipBlock = void (*)(const RegionIndex&, const int32_t*, size_t, size_t, EdgeClipKeep, EdgeScratch&,
                           std::vector<int32_t>&, const RegionIndex*, const SubjectCuts*);

ClipBlock clip_block_for(bool indexed, bool cutters, bool subjects);

}  // namespace edge_clip_detail

}  // namespace davinci::bridge
