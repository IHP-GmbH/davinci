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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <clipper2/clipper.h>

namespace davinci::geometry {

// THE DISTINCT VERTICES OF A SET OF RINGS, INDEXED TO ASK WHICH LIE ON AN EDGE.
// A grid over the vertices' box, of square cells whose side is a power of
// two (a cell is found by shifts), about one vertex a cell, the vertices
// themselves stored cell after cell, column-major, each cell's sorted by
// (x, y). An edge visits only the cells it passes through, one column at a
// time, and in a column the rows it passes through are one contiguous run
// of vertices. So the work per edge is bounded by the cells it crosses and
// the vertices in them, never by every vertex in its x range (a slab that,
// for 8,000 parallel sloped stripes, held every stripe's vertices), and the
// rings' edges, taken in path order, read neighbouring cells.
//
// A CROWDED CELL HAS A GRID OF ITS OWN. Sized to one vertex a cell on
// average, a uniform grid puts a cluster of vertices in a box much larger
// than the cluster -- a comb, fill or a logo joined to a chip's frame -- into
// one cell, and every edge through that cell would read the whole cluster:
// measured on a 100,000-vertex comb joined to a 1 cm frame, 23,183 vertices
// read an edge, against 192 for the same comb alone. So a cell holding more
// than kCrowded distinct vertices is refined: its vertices get a grid of
// their own over THEIR box, sized the same way, its cells refined in turn
// where they are still crowded, at most kDeepest grids deep. Every cell of
// a refined grid holds fewer vertices than the crowded cell (more than
// kCrowded vertices in their own box always span two columns or rows of it),
// so the refinement ends. An edge that reaches a crowded cell asks that
// cell's grid instead, so no cell an edge reads holds more than kCrowded
// vertices (but at the deepest level, where a cell is binary-searched), and
// the work per edge follows the density of the vertices near it, not how far
// the rings' box exceeds its dense part.
//
// No sort of all the vertices: they are placed by a counting sort, and
// each cell's few are sorted on their own, which also finds a vertex
// visited twice (the same point twice in a cell) and keeps one of each; a
// refined grid's counting sort is stable, so its cells stay sorted.
// A vertex is kept as its offset from the box's low corner, in `Offset`:
// uint32_t wherever the box is narrower than 2^32 dbu both ways (every
// layout; 8 B a vertex), else uint64_t (16 B). with_vertex_index() picks it.
//
// Two users: the merge's split pass (every edge split where a vertex lies
// inside it) and the point-touch stitch's search for a vertex lying inside
// a sloped edge of another ring.
//
// Built in O(V) for V vertices, plus the cells' own sorts and O(V) per
// level of refinement over the vertices refined. Memory: 8 B a vertex, 4 B
// a cell (at most 3 n + 1 cells for a grid of n vertices, about one a
// vertex where they are spread evenly), about 0.2 B a cell to find a
// refined cell's grid in O(1), 1-2 B a vertex for the probe filter, and per
// refined cell its grid (~80 B) and 4 B, plus ~4 B for each vertex of a
// refined cell per level it is refined. Measured as the capacity of every
// member: 15-16.5 B a vertex on real designs, 18-24 B where dense clusters
// sit in a wide frame (refined grids hold ~2 cells a vertex there, and the
// cell starts grow by resize with up to ~1.8x slack); while building, one
// copy of the largest refined cell's vertices and 16 B a refined cell.
template <typename Offset>
class VertexIndex {
public:
    using Point64 = Clipper2Lib::Point64;
    using Paths64 = Clipper2Lib::Paths64;

    // The box the indexed vertices lie in, inclusive.
    struct Box {
        int64_t x0, y0, x1, y1;
    };

    // Indexes the `vertices` vertices of `paths` (at least one), whose box
    // is `box`; `shared` receives the points visited more than once, each
    // once, in no order.
    VertexIndex(const Paths64& paths, size_t vertices, const Box& box, std::vector<Point64>& shared)
        : x0_(box.x0), y0_(box.y0) {
        // Vertex positions are counted in 32 bits.
        if (vertices > std::numeric_limits<uint32_t>::max() / 4) {
            throw std::length_error("VertexIndex: more than 2^30 vertices in one answer");
        }
        const uint64_t width = static_cast<uint64_t>(box.x1) - static_cast<uint64_t>(box.x0) + 1;
        const uint64_t height = static_cast<uint64_t>(box.y1) - static_cast<uint64_t>(box.y0) + 1;
        const Grid top = grid_over(0, 0, width, height, vertices);
        grids_.push_back(top);
        const size_t cells = static_cast<size_t>(top.columns * top.rows);
        // Counting sort of the vertices into their cells.
        cell_start_.assign(cells + 1, 0);
        auto top_cell = [&](const Point64& v) {
            return top.cell_of(static_cast<uint64_t>(v.x - x0_), static_cast<uint64_t>(v.y - y0_));
        };
        for (const auto& p : paths) {
            for (const auto& v : p) ++cell_start_[top_cell(v) + 1];
        }
        for (size_t c = 1; c <= cells; ++c) cell_start_[c] += cell_start_[c - 1];
        points_.resize(vertices);
        for (const auto& p : paths) {
            for (const auto& v : p) {
                points_[cell_start_[top_cell(v)]++] = Stored{static_cast<Offset>(v.x - x0_), static_cast<Offset>(v.y - y0_)};
            }
        }
        for (size_t c = cells; c > 0; --c) cell_start_[c] = cell_start_[c - 1];
        cell_start_[0] = 0;
        // Each cell sorted, a point met twice noted and kept once, and the
        // cell refined if it is still crowded; the cells are compacted
        // towards the front as they go (a write never passes the point being
        // read), and a refined grid appends its cells after the top grid's.
        shared.clear();
        std::vector<Stored> scratch;
        uint32_t kept = 0;
        for (size_t c = 0; c < cells; ++c) {
            const uint32_t from = cell_start_[c], to = cell_start_[c + 1];
            cell_start_[c] = kept;
            sort_cell(points_.data() + from, points_.data() + to);
            for (uint32_t j = from; j < to; ++j) {
                if (j > from && points_[j].x == points_[j - 1].x && points_[j].y == points_[j - 1].y) {
                    const Point64 twice = point_of(points_[j]);
                    if (shared.empty() || shared.back() != twice) shared.push_back(twice);
                    continue;
                }
                points_[kept++] = points_[j];
            }
            if (kept - cell_start_[c] > kCrowded) refine(c, cell_start_[c], kept, 1, scratch);
        }
        cell_start_[cells] = kept;
        points_.resize(kept);
        link_refined_cells();
        build_filter();
    }

    // The vertices lying strictly inside the edge a -> b (a != b), appended
    // to `hits` in order from a. Exact: a candidate is on the edge when its
    // 128-bit cross product with the edge is zero.
    void inside(const Point64& a, const Point64& b, std::vector<Point64>& hits) const {
        const size_t first = hits.size();
        const int64_t ax = a.x - x0_, ay = a.y - y0_, bx = b.x - x0_, by = b.y - y0_;
        if (ax == bx) {
            const int64_t lo = std::min(ay, by), hi = std::max(ay, by);
            if (hi - lo >= 2) on_vertical(grids_[0], ax, lo, hi, hits);
        } else {
            on_sloped(ax, ay, bx, by, hits);
        }
        // Collinear with a -> b, so the taxicab distance from a orders them.
        if (hits.size() - first > 1) {
            std::sort(hits.begin() + static_cast<std::ptrdiff_t>(first), hits.end(),
                      [&a](const Point64& u, const Point64& v) {
                          return std::abs(u.x - a.x) + std::abs(u.y - a.y) < std::abs(v.x - a.x) + std::abs(v.y - a.y);
                      });
        }
    }

private:
    // A cell holding more distinct vertices than this is refined.
    static constexpr uint32_t kCrowded = 32;
    // Grids are refined at most this many deep, the top grid counted.
    static constexpr int kDeepest = 16;
    // A non-vertical edge with at most this many lattice points looks each
    // up rather than reading the cells it crosses.
    static constexpr int64_t kFewLatticePoints = 8;

    // A vertex as its offset from the box's low corner.
    struct Stored {
        Offset x, y;
    };

    // One grid: the top one over the whole box, or a crowded cell's over
    // that cell's vertices. Coordinates are offsets from the index's box
    // corner. Its cells' starts are cell_start_[first_cell, first_cell +
    // columns * rows], the last one where its last cell ends.
    struct Grid {
        int64_t x0, y0;          // its low corner
        int64_t x_last, y_last;  // its last column and row of dbu, inclusive
        unsigned shift;          // a cell's side is 2^shift
        uint64_t columns, rows;
        size_t first_cell;
        size_t first_word = 0;   // where its cells' refined bits start in refined_bits_
        size_t first_child = 0;  // where its refined cells' grids start in children_

        // The cell, counted within this grid, of a point inside it.
        uint64_t cell_of(uint64_t x, uint64_t y) const {
            return ((x - static_cast<uint64_t>(x0)) >> shift) * rows + ((y - static_cast<uint64_t>(y0)) >> shift);
        }
    };

    // An edge that is not vertical, from its left end (lx, ly) to its right
    // end (rx, ry), as offsets.
    struct Line {
        int64_t lx, ly, rx, ry;
        __int128 dx, dy;  // rx - lx (> 0), ry - ly
        double slope;     // dy / dx
    };

    static bool stored_before(const Stored& u, const Stored& v) { return u.x != v.x ? u.x < v.x : u.y < v.y; }

    Point64 point_of(const Stored& s) const {
        return Point64{x0_ + static_cast<int64_t>(s.x), y0_ + static_cast<int64_t>(s.y)};
    }
    Point64 point_of(int64_t x, int64_t y) const { return Point64{x0_ + x, y0_ + y}; }

    // The grid over the box of `width` x `height` dbu whose low corner is
    // (x0, y0), for `vertices` vertices: about one vertex a cell and never
    // more cells in a row or a column than vertices, the side then rounded
    // up to a power of two -- at most 3 n + 1 cells for n vertices whatever
    // the box's shape. Its cells will start where cell_start_ ends now.
    Grid grid_over(uint64_t x0, uint64_t y0, uint64_t width, uint64_t height, size_t vertices) const {
        const double n = static_cast<double>(vertices);
        const double side = std::max({std::sqrt(static_cast<double>(width) * static_cast<double>(height) / n),
                                      static_cast<double>(width) / n, static_cast<double>(height) / n, 1.0});
        unsigned shift = 0;
        while (shift < 62 && static_cast<double>(uint64_t{1} << shift) < side) ++shift;
        return Grid{static_cast<int64_t>(x0), static_cast<int64_t>(y0), static_cast<int64_t>(x0 + width - 1),
                    static_cast<int64_t>(y0 + height - 1), shift, ((width - 1) >> shift) + 1,
                    ((height - 1) >> shift) + 1, cell_start_.size()};
    }

    // Gives the crowded cell `cell` (an index into cell_start_), whose
    // distinct vertices points_[from, to) are sorted by (x, y), a grid of
    // its own over their box, `depth` grids below the top one: the vertices
    // are placed into its cells by a stable counting sort (so each cell
    // stays sorted), the cells' starts appended to cell_start_, and each
    // cell still crowded refined in turn. A cell at kDeepest is left as it
    // is, sorted. O(to - from) here; `scratch` is reused.
    void refine(size_t cell, uint32_t from, uint32_t to, int depth, std::vector<Stored>& scratch) {
        if (depth >= kDeepest) return;
        // Their box; sorted by x, so x runs from the first to the last.
        uint64_t y_low = std::numeric_limits<uint64_t>::max(), y_high = 0;
        for (uint32_t j = from; j < to; ++j) {
            y_low = std::min<uint64_t>(y_low, points_[j].y);
            y_high = std::max<uint64_t>(y_high, points_[j].y);
        }
        const uint64_t x_low = points_[from].x, x_high = points_[to - 1].x;
        const Grid grid = grid_over(x_low, y_low, x_high - x_low + 1, y_high - y_low + 1, to - from);
        const size_t base = grid.first_cell;
        const size_t cells = static_cast<size_t>(grid.columns * grid.rows);
        cell_start_.resize(base + cells + 1, 0);
        for (uint32_t j = from; j < to; ++j) ++cell_start_[base + grid.cell_of(points_[j].x, points_[j].y) + 1];
        cell_start_[base] = from;
        for (size_t c = 1; c <= cells; ++c) cell_start_[base + c] += cell_start_[base + c - 1];
        scratch.assign(points_.begin() + from, points_.begin() + to);
        for (const Stored& s : scratch) points_[cell_start_[base + grid.cell_of(s.x, s.y)]++] = s;
        for (size_t c = cells; c > 0; --c) cell_start_[base + c] = cell_start_[base + c - 1];
        cell_start_[base] = from;
        refined_.emplace_back(cell, static_cast<uint32_t>(grids_.size()));
        grids_.push_back(grid);
        for (size_t c = 0; c < cells; ++c) {
            const uint32_t start = cell_start_[base + c], end = cell_start_[base + c + 1];
            if (end - start > kCrowded) refine(base + c, start, end, depth + 1, scratch);
        }
    }

    // Once every grid is built, the refined cells (refined_, in the order
    // they were refined) are filed for a lookup in O(1): one bit a cell of
    // every grid (refined_bits_), the bits set before each 64-bit word of a
    // grid (refined_rank_), and the refined cells' grids in cell order per
    // grid (children_), so the k-th refined cell of a grid -- its rank among
    // the grid's set bits -- has its grid at children_[first_child + k].
    // The grids were made in the order their cells were appended, so sorting
    // the refined cells by cell lists them grid after grid. Memory: about
    // 0.2 B a cell and 4 B a refined cell; refined_ is freed.
    void link_refined_cells() {
        std::sort(refined_.begin(), refined_.end());
        size_t words = 0;
        for (Grid& g : grids_) {
            g.first_word = words;
            words += static_cast<size_t>((g.columns * g.rows + 63) / 64);
        }
        refined_bits_.assign(words, 0);
        refined_rank_.assign(words, 0);
        children_.resize(refined_.size());
        size_t at = 0;
        for (Grid& g : grids_) {
            const size_t end = g.first_cell + static_cast<size_t>(g.columns * g.rows);
            g.first_child = at;
            for (; at < refined_.size() && refined_[at].first < end; ++at) {
                const size_t local = refined_[at].first - g.first_cell;
                refined_bits_[g.first_word + (local >> 6)] |= uint64_t{1} << (local & 63);
                children_[at] = refined_[at].second;
            }
            uint32_t before = 0;
            for (size_t w = g.first_word; w < g.first_word + (static_cast<size_t>(g.columns * g.rows) + 63) / 64; ++w) {
                refined_rank_[w] = before;
                before += static_cast<uint32_t>(__builtin_popcountll(refined_bits_[w]));
            }
        }
        std::vector<std::pair<size_t, uint32_t>>().swap(refined_);
    }

    // THE PROBE FILTER: a Bloom filter of the distinct vertices, two bits
    // of one 64-bit word each, at least 8 bits a vertex (a power of two
    // words). A lattice point a probe asks about is nearly never a vertex
    // (measured on the UBC framework: 8.2 M probes, the index's largest
    // share of its work), and the filter turns those away from one word of a
    // table small enough to stay in cache, where the cell lookup reads two
    // scattered places. A point it lets through is looked up exactly, so it
    // only saves work. About 1-2 B a vertex.
    static uint64_t point_hash(uint64_t x, uint64_t y) {
        uint64_t h = x * 0x9E3779B97F4A7C15ULL ^ (y + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL;
        return h ^ (h >> 31);
    }
    void build_filter() {
        size_t words = 1;
        while (words * 64 < points_.size() * 8) words *= 2;
        filter_.assign(words, 0);
        filter_mask_ = words - 1;
        for (const Stored& s : points_) {
            const uint64_t h = point_hash(s.x, s.y);
            filter_[(h >> 12) & filter_mask_] |= (uint64_t{1} << (h & 63)) | (uint64_t{1} << ((h >> 6) & 63));
        }
    }
    // False only if (x, y) (offsets) is certainly not a vertex.
    bool maybe_vertex(uint64_t x, uint64_t y) const {
        const uint64_t h = point_hash(x, y);
        const uint64_t bits = (uint64_t{1} << (h & 63)) | (uint64_t{1} << ((h >> 6) & 63));
        return (filter_[(h >> 12) & filter_mask_] & bits) == bits;
    }

    // The grid the crowded cell `cell` of `grid` was refined into; null for
    // a cell that was not refined (one left at the deepest level). O(1).
    const Grid* refined_grid(const Grid& grid, size_t cell) const {
        const size_t local = cell - grid.first_cell;
        const size_t w = grid.first_word + (local >> 6);
        const uint64_t bit = uint64_t{1} << (local & 63);
        if ((refined_bits_[w] & bit) == 0) return nullptr;
        const size_t k = grid.first_child + refined_rank_[w] +
                         static_cast<size_t>(__builtin_popcountll(refined_bits_[w] & (bit - 1)));
        return &grids_[children_[k]];
    }

    // The cells cell_start_[first .. last] -- one column's run of rows in
    // `grid` -- handed out: `leaf(from, to)` for vertices to read,
    // `refined(grid)` for a crowded cell's own grid. A run holding at most
    // kCrowded vertices in all is read as one block (no cell of it can be
    // crowded); otherwise cell by cell.
    template <typename Leaf, typename Refined>
    void visit_run(const Grid& grid, size_t first, size_t last, const Leaf& leaf, const Refined& refined) const {
        if (cell_start_[last + 1] - cell_start_[first] <= kCrowded) {
            leaf(cell_start_[first], cell_start_[last + 1]);
            return;
        }
        for (size_t c = first; c <= last; ++c) {
            const uint32_t from = cell_start_[c], to = cell_start_[c + 1];
            if (to - from > kCrowded) {
                if (const Grid* child = refined_grid(grid, c)) {
                    refined(*child);
                    continue;
                }
            }
            leaf(from, to);
        }
    }

    // The vertices strictly inside the vertical edge at x from y = lo to
    // y = hi (offsets, hi - lo >= 2) that `grid` holds, appended to `hits`:
    // the rows of x's column from just above lo to just below hi. A cell
    // left crowded at the deepest level is binary-searched for x's run.
    void on_vertical(const Grid& grid, int64_t x, int64_t lo, int64_t hi, std::vector<Point64>& hits) const {
        if (x < grid.x0 || x > grid.x_last) return;
        const int64_t y_first = std::max(lo + 1, grid.y0), y_last = std::min(hi - 1, grid.y_last);
        if (y_first > y_last) return;
        const size_t column = grid.first_cell + (static_cast<uint64_t>(x - grid.x0) >> grid.shift) * grid.rows;
        visit_run(
            grid, column + (static_cast<uint64_t>(y_first - grid.y0) >> grid.shift),
            column + (static_cast<uint64_t>(y_last - grid.y0) >> grid.shift),
            [&](uint32_t from, uint32_t to) {
                const Stored* p = points_.data() + from;
                const Stored* end = points_.data() + to;
                if (to - from > kCrowded) {
                    p = std::lower_bound(p, end, Stored{static_cast<Offset>(x), static_cast<Offset>(lo + 1)},
                                         stored_before);
                }
                for (; p != end; ++p) {
                    const int64_t px = static_cast<int64_t>(p->x), py = static_cast<int64_t>(p->y);
                    if (px == x && py > lo && py < hi) {
                        hits.push_back(point_of(px, py));
                    } else if (to - from > kCrowded && (px != x || py >= hi)) {
                        break;
                    }
                }
            },
            [&](const Grid& refined) { on_vertical(refined, x, lo, hi, hits); });
    }

    // inside() for an edge that is not vertical, given by its ends'
    // offsets. A lattice point lies strictly inside it only at
    // l + k (dx, dy) / g, 0 < k < g, for g the gcd of |dx| and |dy|: so an
    // edge with g = 1 -- most short sloped edges -- holds none and reads
    // nothing, and one with a few such points looks up each (holds()). A
    // longer one reads the cells it passes through (in_columns()).
    void on_sloped(int64_t ax, int64_t ay, int64_t bx, int64_t by, std::vector<Point64>& hits) const {
        const bool a_left = ax < bx;
        Line line{a_left ? ax : bx, a_left ? ay : by, a_left ? bx : ax, a_left ? by : ay, 0, 0, 0.0};
        // A step of one dbu either way leaves no lattice point inside: no gcd needed.
        if (line.rx - line.lx == 1 || line.ry - line.ly == 1 || line.ly - line.ry == 1) return;
        const int64_t g = std::gcd(line.rx - line.lx, std::abs(line.ry - line.ly));
        if (g < 2) return;
        if (g <= kFewLatticePoints) {
            const int64_t step_x = (line.rx - line.lx) / g, step_y = (line.ry - line.ly) / g;
            for (int64_t k = 1; k < g; ++k) {
                const int64_t qx = line.lx + k * step_x, qy = line.ly + k * step_y;
                if (holds(qx, qy)) hits.push_back(point_of(qx, qy));
            }
            return;
        }
        line.dx = line.rx - line.lx;
        line.dy = static_cast<__int128>(line.ry) - line.ly;
        line.slope = static_cast<double>(line.dy) / static_cast<double>(line.dx);
        in_columns(grids_[0], line, hits);
    }

    // Whether (qx, qy), as offsets, is one of the vertices: first the
    // filter (most probed lattice points are not vertices, and it answers
    // those from a few cache-resident words), then looked up in its cell,
    // through the grids of crowded cells; a cell left crowded at the deepest
    // level is binary-searched.
    bool holds(int64_t qx, int64_t qy) const {
        if (!maybe_vertex(static_cast<uint64_t>(qx), static_cast<uint64_t>(qy))) return false;
        const Grid* grid = &grids_[0];
        for (;;) {
            if (qx < grid->x0 || qx > grid->x_last || qy < grid->y0 || qy > grid->y_last) return false;
            const size_t cell = grid->first_cell + grid->cell_of(static_cast<uint64_t>(qx), static_cast<uint64_t>(qy));
            const uint32_t from = cell_start_[cell], to = cell_start_[cell + 1];
            if (to - from > kCrowded) {
                if (const Grid* refined = refined_grid(*grid, cell)) {
                    grid = refined;
                    continue;
                }
                return std::binary_search(points_.data() + from, points_.data() + to,
                                          Stored{static_cast<Offset>(qx), static_cast<Offset>(qy)}, stored_before);
            }
            for (uint32_t j = from; j < to; ++j) {
                if (static_cast<int64_t>(points_[j].x) == qx && static_cast<int64_t>(points_[j].y) == qy) return true;
            }
            return false;
        }
    }

    // The rows of `grid` that `line` passes through over x in [xs, xe], as
    // the y offsets [y_low, y_high] clipped to the grid; false if it passes
    // through none. A straight line's y over the span lies between its
    // values at the span's two ends. With 32-bit offsets (a box narrower
    // than 2^32 dbu) those are taken in double and widened by a dbu, which
    // covers the rounding there many times over; with 64-bit offsets they
    // are exact (128-bit floor and ceiling), so the rows are never too few
    // whatever the box.
    bool rows_crossed(const Line& line, int64_t xs, int64_t xe, const Grid& grid, int64_t& y_low,
                      int64_t& y_high) const {
        if constexpr (sizeof(Offset) == 4) {
            const double ys = static_cast<double>(line.ly) + static_cast<double>(xs - line.lx) * line.slope;
            const double ye = static_cast<double>(line.ly) + static_cast<double>(xe - line.lx) * line.slope;
            const double low = std::floor(std::min(ys, ye)) - 1.0, high = std::ceil(std::max(ys, ye)) + 1.0;
            if (high < static_cast<double>(grid.y0) || low > static_cast<double>(grid.y_last)) return false;
            y_low = low <= static_cast<double>(grid.y0) ? grid.y0 : static_cast<int64_t>(low);
            y_high = high >= static_cast<double>(grid.y_last) ? grid.y_last : static_cast<int64_t>(high);
        } else {
            // ly + (x - lx) dy / dx, rounded down and up.
            auto rounded = [&](int64_t x, bool up) {
                const __int128 num = static_cast<__int128>(x - line.lx) * line.dy;
                __int128 q = num / line.dx;
                const __int128 r = num % line.dx;
                if (r != 0 && (num < 0) != up) q += up ? 1 : -1;
                return static_cast<__int128>(line.ly) + q;
            };
            const __int128 low = std::min(rounded(xs, false), rounded(xe, false));
            const __int128 high = std::max(rounded(xs, true), rounded(xe, true));
            if (high < grid.y0 || low > grid.y_last) return false;
            y_low = low <= grid.y0 ? grid.y0 : static_cast<int64_t>(low);
            y_high = high >= grid.y_last ? grid.y_last : static_cast<int64_t>(high);
        }
        return true;
    }

    // The vertices strictly inside `line` (an edge of more than
    // kFewLatticePoints lattice points) that `grid` holds, appended to
    // `hits`: per column of cells its x range spans, the rows it passes
    // through over that column, their vertices tested exactly (128-bit).
    void in_columns(const Grid& grid, const Line& line, std::vector<Point64>& hits) const {
        const int64_t x_first = std::max(line.lx + 1, grid.x0), x_last = std::min(line.rx - 1, grid.x_last);
        if (x_first > x_last) return;
        const uint64_t first_column = static_cast<uint64_t>(x_first - grid.x0) >> grid.shift;
        const uint64_t last_column = static_cast<uint64_t>(x_last - grid.x0) >> grid.shift;
        for (uint64_t c = first_column; c <= last_column; ++c) {
            const int64_t column_x0 = grid.x0 + static_cast<int64_t>(c << grid.shift);
            const int64_t xs = std::max(x_first, column_x0);
            const int64_t xe = std::min(x_last, column_x0 + (int64_t{1} << grid.shift) - 1);
            int64_t y_low = 0, y_high = 0;
            if (!rows_crossed(line, xs, xe, grid, y_low, y_high)) continue;
            const size_t column = grid.first_cell + c * grid.rows;
            visit_run(
                grid, column + (static_cast<uint64_t>(y_low - grid.y0) >> grid.shift),
                column + (static_cast<uint64_t>(y_high - grid.y0) >> grid.shift),
                [&](uint32_t from, uint32_t to) {
                    for (uint32_t j = from; j < to; ++j) {
                        const int64_t px = static_cast<int64_t>(points_[j].x), py = static_cast<int64_t>(points_[j].y);
                        if (px <= line.lx || px >= line.rx) continue;
                        if (line.dx * (static_cast<__int128>(py) - line.ly) !=
                            line.dy * (static_cast<__int128>(px) - line.lx)) {
                            continue;
                        }
                        hits.push_back(point_of(px, py));
                    }
                },
                [&](const Grid& refined) { in_columns(refined, line, hits); });
        }
    }

    // One cell's vertices sorted by (x, y): by insertion when they are few,
    // as they nearly always are.
    static void sort_cell(Stored* first, Stored* last) {
        if (last - first > 16) {
            std::sort(first, last, stored_before);
            return;
        }
        for (Stored* i = first + 1; i < last; ++i) {
            const Stored moving = *i;
            Stored* j = i;
            for (; j > first && stored_before(moving, *(j - 1)); --j) *j = *(j - 1);
            *j = moving;
        }
    }

    std::vector<Stored> points_;        // the distinct vertices, cell after cell of each grid (column-major)
    std::vector<uint32_t> cell_start_;  // per cell of every grid, where its vertices start in points_; each
                                        // grid's run ends with where its last cell ends
    std::vector<Grid> grids_;           // [0] the top grid, then the crowded cells' grids
    std::vector<std::pair<size_t, uint32_t>> refined_;  // while building: (crowded cell, its grid in grids_)
    std::vector<uint64_t> refined_bits_;  // one bit a cell of every grid: refined
    std::vector<uint32_t> refined_rank_;  // per word of refined_bits_, the grid's bits set before it
    std::vector<uint32_t> children_;      // the refined cells' grids, grid after grid, in cell order
    std::vector<uint64_t> filter_;        // the probe filter (build_filter)
    uint64_t filter_mask_ = 0;
    int64_t x0_ = 0, y0_ = 0;           // the box's low corner
};

// Builds the VertexIndex of every vertex of `paths` and hands it to
// `use(index)`; `shared` receives the points the paths visit more than
// once, each once, in no order. The offsets are 32-bit where the vertices'
// box is narrower than 2^32 dbu both ways, else 64-bit. Nothing is built
// and `shared` is emptied when the paths hold no vertex. O(V) besides the
// index's own build.
template <typename Use>
void with_vertex_index(const Clipper2Lib::Paths64& paths, std::vector<Clipper2Lib::Point64>& shared,
                       const Use& use) {
    size_t vertices = 0;
    int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = std::numeric_limits<int64_t>::max();
    int64_t x1 = std::numeric_limits<int64_t>::min(), y1 = std::numeric_limits<int64_t>::min();
    for (const auto& p : paths) {
        vertices += p.size();
        for (const auto& v : p) {
            x0 = std::min(x0, v.x);
            y0 = std::min(y0, v.y);
            x1 = std::max(x1, v.x);
            y1 = std::max(y1, v.y);
        }
    }
    if (vertices == 0) {
        shared.clear();
        return;
    }
    constexpr uint64_t kNarrow = uint64_t{1} << 32;
    if (static_cast<uint64_t>(x1) - static_cast<uint64_t>(x0) < kNarrow &&
        static_cast<uint64_t>(y1) - static_cast<uint64_t>(y0) < kNarrow) {
        const VertexIndex<uint32_t> index(paths, vertices, {x0, y0, x1, y1}, shared);
        use(index);
    } else {
        const VertexIndex<uint64_t> index(paths, vertices, {x0, y0, x1, y1}, shared);
        use(index);
    }
}

}  // namespace davinci::geometry
