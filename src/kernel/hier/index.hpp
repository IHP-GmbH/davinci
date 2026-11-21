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

// THE HIERARCHY INDEX of the hierarchical driver: a thin layer over the
// product's own store, built once per run in O(placements + rows).
//
// The product holds a layer as rows in their cells' frames (one cell per
// row), placements as SREF rows and AREF lattices that are never expanded.
// Nothing here copies geometry: rows stay the product's arrays, read through
// a view. What is added is what a context pass needs to ask "which rows of
// these layers lie near this window, placed under this cell, outside this
// one placement's subtree":
//
//   - the placements of every cell as a CSR, orientation codes 0..7 (GDS
//     order: mirror about x, then rotate), AREFs kept as lattices;
//   - per (cell, layer) the rows the cell owns, their boxes, the own box and
//     the subtree box (bottom-up; a lattice's extent from its corners);
//   - per cell a uniform grid over its rows and one over its placements,
//     so a query descends only into what touches its window;
//   - the occurrence tree of the cells that hold subject rows (every array
//     member a node), so a placement path can be excluded from a query.
//
// Orthogonal placements only: magnified or non-orthogonal variants are
// refused by the caller (the census found none on the four designs).

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace davinci::hier {

using i64 = std::int64_t;
using i32 = std::int32_t;

// A closed box; empty when x0 > x1.
struct Box {
    i64 x0 = std::numeric_limits<i64>::max();
    i64 y0 = std::numeric_limits<i64>::max();
    i64 x1 = std::numeric_limits<i64>::min();
    i64 y1 = std::numeric_limits<i64>::min();

    bool empty() const { return x0 > x1 || y0 > y1; }
    void add(const Box& b) {
        if (b.empty()) return;
        if (b.x0 < x0) x0 = b.x0;
        if (b.y0 < y0) y0 = b.y0;
        if (b.x1 > x1) x1 = b.x1;
        if (b.y1 > y1) y1 = b.y1;
    }
    Box grown(i64 d) const {
        if (empty()) return *this;
        return Box{x0 - d, y0 - d, x1 + d, y1 + d};
    }
    // closed boxes: a shared edge or corner touches
    bool touches(const Box& b) const {
        return !(empty() || b.empty() || b.x0 > x1 || b.x1 < x0 || b.y0 > y1 || b.y1 < y0);
    }
    // Whether the two boxes share positive area: a shared edge or corner does
    // not count. Two polygons whose boxes do not overlap so share no area.
    bool overlaps(const Box& b) const {
        return !empty() && !b.empty() && b.x0 < x1 && b.x1 > x0 && b.y0 < y1 && b.y1 > y0;
    }
    // Whether the box has positive area (a closed box may be a segment or a point).
    bool has_area() const { return x0 < x1 && y0 < y1; }
    bool contains(const Box& b) const {
        return !empty() && !b.empty() && b.x0 >= x0 && b.x1 <= x1 && b.y0 >= y0 && b.y1 <= y1;
    }
    Box clipped(const Box& b) const {
        Box r{x0 > b.x0 ? x0 : b.x0, y0 > b.y0 ? y0 : b.y0, x1 < b.x1 ? x1 : b.x1, y1 < b.y1 ? y1 : b.y1};
        return r;
    }
    bool operator==(const Box& b) const { return x0 == b.x0 && y0 == b.y0 && x1 == b.x1 && y1 == b.y1; }
};

// An orthogonal transform p -> M(code) p + (dx, dy). code = rotation
// (0..3, multiples of 90 degrees counter-clockwise) + 4 * mirror, the mirror
// about the x axis applied first (GDS).
struct Trans {
    int code = 0;
    i64 dx = 0;
    i64 dy = 0;

    void apply(i64 x, i64 y, i64& ox, i64& oy) const;
    Box apply(const Box& b) const;
    bool mirrors() const { return code >= 4; }
};

Trans compose(const Trans& outer, const Trans& inner);  // outer after inner
Trans inverse(const Trans& t);

// One row set of the product's store, viewed.
struct RowsView {
    const void* x = nullptr;   // vertices, int32 or int64 per coords64
    const void* y = nullptr;
    bool coords64 = false;
    const i64* sizes = nullptr;  // vertices per row
    const i64* cell = nullptr;   // owning cell per row
    i64 n = 0;
};

// The product's placement tables, cells already resolved from variants.
struct HierarchyView {
    i64 cell_count = 0;
    std::vector<i64> tops;
    // SREFs
    const i64* s_parent = nullptr;
    const i64* s_child = nullptr;
    const i64* s_code = nullptr;
    const i64* s_x = nullptr;
    const i64* s_y = nullptr;
    i64 n_sref = 0;
    // AREFs: member (c, r) at (x, y) + c * (cx, cy) + r * (rx, ry)
    const i64* a_parent = nullptr;
    const i64* a_child = nullptr;
    const i64* a_code = nullptr;
    const i64* a_x = nullptr;
    const i64* a_y = nullptr;
    const i64* a_cols = nullptr;
    const i64* a_rows = nullptr;
    const i64* a_cx = nullptr;
    const i64* a_cy = nullptr;
    const i64* a_rx = nullptr;
    const i64* a_ry = nullptr;
    i64 n_aref = 0;
};

// One placement record: an SREF is a 1 x 1 lattice.
struct Placement {
    i32 child = 0;
    i32 code = 0;
    i64 dx = 0;
    i64 dy = 0;
    i64 cols = 1;
    i64 rows = 1;
    i64 cx = 0, cy = 0, rx = 0, ry = 0;

    i64 members() const { return cols * rows; }
    // member m = column * rows + row (the product's AREF member order)
    Trans member(i64 m) const;
};

// The placement records of a hierarchy, grouped by parent cell. They do
// not depend on any layer, so one table, built once, serves every Index
// over the same placements (read-only, shared): an IHP block of 8.4 M
// placements holds 72 B each once instead of once per audited layer.
struct PlacementTable {
    i64 cells = 0;
    i64 srefs = 0, arefs = 0;      // what it was built from (checked on reuse)
    std::vector<i64> off;          // per cell (cells + 1)
    std::vector<Placement> pl;     // grouped by parent

    // Validates and groups the placements of `h` (throws std::invalid_argument
    // as the Index does). O(placements).
    static std::shared_ptr<const PlacementTable> build(const HierarchyView& h);
};
using SharedPlacements = std::shared_ptr<const PlacementTable>;

// A uniform grid over closed boxes; a query reports every box touching it
// exactly once (each box is reported from the first bin it shares with the
// query window).
class BoxGrid {
public:
    // boxes[ids[k]] for k < n; ids may be null (identity)
    void build(const Box* boxes, const i32* ids, i64 n);
    template <class F>
    void query(const Box& q, F&& f) const;
    bool built() const { return n_ > 0; }
    // Bytes the grid's own vectors hold (the boxes it reads are not its own).
    std::size_t bytes() const {
        return off_.capacity() * sizeof(i64) + (items_.capacity() + big_.capacity()) * sizeof(i32);
    }

private:
    const Box* boxes_ = nullptr;
    const i32* ids_ = nullptr;
    i64 n_ = 0;
    Box extent_;
    i64 cs_ = 1;
    i64 nx_ = 1;
    i64 ny_ = 1;
    std::vector<i64> off_;
    std::vector<i32> items_;   // positions k
    std::vector<i32> big_;     // positions of boxes spanning too many bins

    i64 bx(i64 x) const;
    i64 by(i64 y) const;
    i32 id(i64 k) const { return ids_ ? ids_[k] : static_cast<i32>(k); }
};

struct LayerIndex {
    RowsView rows;
    std::vector<i64> voff;          // vertex offset per row (n + 1)
    std::vector<Box> bbox;          // per row, cell frame
    std::vector<std::uint8_t> rect; // per row: an axis-parallel rectangle (4 vertices)
    std::vector<i64> cell_off;      // per cell (cells + 1) into cell_rows
    std::vector<i32> cell_rows;     // rows grouped by cell
    std::vector<Box> own_bb;        // per cell
    std::vector<Box> sub_bb;        // per cell, own + placed subtree
    std::vector<BoxGrid> grid;      // per cell, over its rows (cells with many rows)

    i64 vx(i64 v) const {
        return rows.coords64 ? static_cast<const i64*>(rows.x)[v] : static_cast<const i32*>(rows.x)[v];
    }
    i64 vy(i64 v) const {
        return rows.coords64 ? static_cast<const i64*>(rows.y)[v] : static_cast<const i32*>(rows.y)[v];
    }
};

// One step of a placement path: the placement record and the member.
struct Step {
    i32 place = -1;
    i64 member = 0;
};

// A node of the occurrence tree. A LATTICE NODE (member < 0) stands for
// every member of an AREF at once: arrays are not expanded where the child
// has no subject-bearing child of its own (the members are leaves of the
// subject's tree), so a 30 M-member array is one node; the context pass
// classifies its members instead of keying each.
struct OccNode {
    i32 parent = -1;   // node id, -1 for a top
    i32 cell = 0;
    i32 place = -1;    // global placement index, -1 for a top
    i32 member = 0;    // -1: a lattice node
};

// THE DEPTH GUARD of the query's recursion (one visit frame a level, on an
// OpenMP worker's stack): placement paths are held on the heap and any GDS
// nesting up to it is taken; deeper is refused.
// It is a stack bound, not the product's limit: the engine refuses a
// hierarchy past 300 levels (the placement tree's kMaxLevels) before building
// an Index, so a layout is accepted alike by every command.
constexpr int kMaxDepth = 1024;

// Every member of `pl` whose placed copy of `child` (a box in the child's
// frame) touches `q` (the parent's frame): f(member). Separable lattices by
// index ranges, anything else member by member.
template <class F>
void for_lattice_members(const Placement& pl, const Box& child, const Box& q, F&& f);

class Index {
public:
    // `subject` = the layer whose cells get an occurrence tree; with
    // `occurrences` false no tree is built (a pass that only queries).
    // `placements`: the table of `h`'s placements built already (shared);
    // null builds this index's own. One built from other placements (its
    // counts differ) is refused (std::invalid_argument).
    Index(const HierarchyView& h, const std::vector<RowsView>& layers, int subject,
          bool occurrences = true, SharedPlacements placements = nullptr);

    i64 cell_count() const { return cells_; }
    const std::vector<i64>& tops() const { return tops_; }
    int layer_count() const { return static_cast<int>(layers_.size()); }
    const LayerIndex& layer(int l) const { return layers_[static_cast<std::size_t>(l)]; }
    const Placement& placement(i32 p) const { return table_->pl[static_cast<std::size_t>(p)]; }
    i64 placement_count() const { return static_cast<i64>(table_->pl.size()); }

    // Subtree box of a cell over the layers in `mask`.
    Box sub_box(i32 cell, unsigned mask) const;

    // The placements a cell makes: global ids [begin, end), grouped by
    // parent; each one's box covers every member on every layer, in the
    // parent's frame.
    i64 placements_begin(i32 cell) const { return table_->off[static_cast<std::size_t>(cell)]; }
    i64 placements_end(i32 cell) const { return table_->off[static_cast<std::size_t>(cell) + 1]; }
    const Box& placement_box(i32 p) const { return pl_box_[static_cast<std::size_t>(p)]; }
    // Every placement of `cell` whose box touches `q` (the cell's frame):
    // f(placement id), each once.
    template <class F>
    void placements_touching(i32 cell, const Box& q, F&& f) const;
    // Every cell, children before parents; a cycle is refused.
    std::vector<i32> bottom_up_order() const;

    // The occurrence tree (cells holding subject rows and their ancestors).
    const std::vector<OccNode>& nodes() const { return nodes_; }
    // Occurrence nodes of `cell` (a cell owning subject rows).
    const i32* occurrences(i32 cell, i64& count) const {
        count = occ_off_[static_cast<std::size_t>(cell) + 1] - occ_off_[static_cast<std::size_t>(cell)];
        return occ_.data() + occ_off_[static_cast<std::size_t>(cell)];
    }
    // The path from the top to `node` (steps[0] is the first placement) and
    // the absolute transform of the node; returns the path length. For a
    // lattice node, `member` names the member the path ends at; -1 ends it
    // at the whole lattice (an exclusion) and `abs` is then the parent's.
    int path(i32 node, std::vector<Step>& steps, Trans& abs, i64 member = 0) const;
    i32 node_top(i32 node) const;
    bool lattice(i32 node) const { return nodes_[static_cast<std::size_t>(node)].member < 0; }
    // Occurrences a node stands for: a lattice's members, else 1.
    i64 node_members(i32 node) const {
        const OccNode& n = nodes_[static_cast<std::size_t>(node)];
        return n.member < 0 ? table_->pl[static_cast<std::size_t>(n.place)].members() : 1;
    }

    // Every row of a layer in `mask` whose box, placed under `root` (a cell
    // seen in its own frame), touches `q` (root frame). f(layer, row,
    // row frame -> root frame). With `excl` (a path from root of length
    // excl_len >= 1), the subtree that path ends at is skipped.
    template <class F>
    void query(i32 root, const Box& q, unsigned mask, const Step* excl, int excl_len, F&& f) const {
        visit(root, q, Trans{}, mask, excl, excl_len, 0, excl_len > 0, f);
    }

    // Statistics (for the route's report)
    i64 occurrence_count() const { return static_cast<i64>(nodes_.size()); }

    // Bytes the index holds: the capacities of its own vectors, grids
    // included (the row and placement columns it views are not its own, nor
    // the placement table it shares: freeing the index does not free it).
    // O(cells + layers).
    std::size_t bytes() const;

    // Hands over layer `l`'s row boxes to an owner that outlives this
    // index. The vector is MOVED, so its buffer -- and any view of it --
    // keeps its address; the index answers no query on that layer after.
    std::vector<Box> take_row_boxes(int l) { return std::move(layers_[static_cast<std::size_t>(l)].bbox); }

    // Free everything only a query reads (grids, boxes, row views); what
    // stays is the occurrence tree and the placements a path is composed
    // from. No query may run afterwards.
    void release_queries();

private:
    i64 cells_ = 0;
    std::vector<i64> tops_;
    SharedPlacements table_;        // the placement records (off: per cell; pl: grouped by parent)
    std::vector<Box> pl_box_;       // per placement, every member, every layer, parent frame
    std::vector<BoxGrid> pl_grid_;  // per cell, over its placements (cells with many)
    std::vector<i32> pl_ids_;       // identity ids for the placement grids
    // per cell: many placements and not one box on the indexed layers (no grid
    // was built, and a scan of them would meet nothing)
    std::vector<std::uint8_t> pl_none_;
    std::vector<LayerIndex> layers_;
    std::vector<OccNode> nodes_;
    std::vector<i64> occ_off_;      // per cell (cells + 1)
    std::vector<i32> occ_;

    void build_layer(LayerIndex& li, const RowsView& rv);
    void build_subtree_boxes(const std::vector<i32>& order);
    void build_occurrences(int subject);
    Box lattice_box(const Placement& p, const Box& child) const;

    template <class F>
    void visit(i32 cell, const Box& q, const Trans& to_root, unsigned mask, const Step* excl,
               int excl_len, int depth, bool on_path, F& f) const;
    template <class F>
    void visit_placement(i32 p, const Box& q, const Trans& to_root, unsigned mask, const Step* excl,
                         int excl_len, int depth, bool on_path, F& f) const;
};

// ---------------------------------------------------------------- inline templates

template <class F>
void BoxGrid::query(const Box& q, F&& f) const {
    if (n_ == 0 || q.empty() || !q.touches(extent_)) return;
    for (i32 k : big_) {
        if (boxes_[id(k)].touches(q)) f(id(k));
    }
    if (off_.empty()) return;
    const i64 qx0 = bx(q.x0), qy0 = by(q.y0), qx1 = bx(q.x1), qy1 = by(q.y1);
    for (i64 iy = qy0; iy <= qy1; ++iy) {
        for (i64 ix = qx0; ix <= qx1; ++ix) {
            const i64 bin = iy * nx_ + ix;
            for (i64 t = off_[static_cast<std::size_t>(bin)]; t < off_[static_cast<std::size_t>(bin) + 1]; ++t) {
                const i32 k = items_[static_cast<std::size_t>(t)];
                const Box& b = boxes_[id(k)];
                if (!b.touches(q)) continue;
                // report from the first shared bin only
                const i64 fx = bx(b.x0) > qx0 ? bx(b.x0) : qx0;
                const i64 fy = by(b.y0) > qy0 ? by(b.y0) : qy0;
                if (fx == ix && fy == iy) f(id(k));
            }
        }
    }
}

template <class F>
void Index::placements_touching(i32 cell, const Box& q, F&& f) const {
    const std::size_t c = static_cast<std::size_t>(cell);
    if (pl_grid_[c].built()) {
        pl_grid_[c].query(q, [&](i32 p) { f(p); });
        return;
    }
    if (pl_none_[c]) return;
    for (i64 p = table_->off[c]; p < table_->off[c + 1]; ++p) {
        if (pl_box_[static_cast<std::size_t>(p)].touches(q)) f(static_cast<i32>(p));
    }
}

template <class F>
void Index::visit(i32 cell, const Box& q, const Trans& to_root, unsigned mask, const Step* excl,
                  int excl_len, int depth, bool on_path, F& f) const {
    const std::size_t c = static_cast<std::size_t>(cell);
    for (int l = 0; l < layer_count(); ++l) {
        if (!(mask & (1u << l))) continue;
        const LayerIndex& li = layers_[static_cast<std::size_t>(l)];
        if (!li.own_bb[c].touches(q)) continue;
        if (li.grid[c].built()) {
            li.grid[c].query(q, [&](i32 row) { f(l, row, to_root); });
        } else {
            for (i64 t = li.cell_off[c]; t < li.cell_off[c + 1]; ++t) {
                const i32 row = li.cell_rows[static_cast<std::size_t>(t)];
                if (li.bbox[static_cast<std::size_t>(row)].touches(q)) f(l, row, to_root);
            }
        }
    }
    if (table_->off[c] == table_->off[c + 1] || pl_none_[c]) return;
    if (pl_grid_[c].built()) {
        pl_grid_[c].query(q, [&](i32 p) {
            visit_placement(p, q, to_root, mask, excl, excl_len, depth, on_path, f);
        });
    } else {
        for (i64 p = table_->off[c]; p < table_->off[c + 1]; ++p) {
            if (pl_box_[static_cast<std::size_t>(p)].touches(q)) {
                visit_placement(static_cast<i32>(p), q, to_root, mask, excl, excl_len, depth, on_path, f);
            }
        }
    }
}

template <class F>
void Index::visit_placement(i32 p, const Box& q, const Trans& to_root, unsigned mask, const Step* excl,
                            int excl_len, int depth, bool on_path, F& f) const {
    const Placement& pl = table_->pl[static_cast<std::size_t>(p)];
    const Box cb = sub_box(pl.child, mask);
    if (cb.empty()) return;
    if (depth + 1 >= kMaxDepth) throw std::length_error("hier: a placement path deeper than the depth guard");
    // the WHOLE lattice excluded: a lattice node's own placement
    if (on_path && depth + 1 == excl_len && excl[depth].place == p && excl[depth].member < 0) return;
    auto descend = [&](i64 m) {
        bool child_on_path = false;
        if (on_path && excl[depth].place == p && excl[depth].member == m) {
            if (depth + 1 == excl_len) return;  // the excluded subtree itself
            child_on_path = true;
        }
        const Trans t = pl.member(m);
        const Trans tinv = inverse(t);
        const Box cq = tinv.apply(q);
        if (!cb.touches(cq)) return;
        visit(pl.child, cq, compose(to_root, t), mask, excl, excl_len, depth + 1, child_on_path, f);
    };
    if (pl.members() == 1) {
        descend(0);
        return;
    }
    for_lattice_members(pl, cb, q, descend);
}

namespace detail {

// indices k in [0, n) with [lo_b, hi_b] + base + k * step touching [qlo, qhi]
inline void lattice_range(i64 lo_b, i64 hi_b, i64 base, i64 step, i64 n, i64 qlo, i64 qhi, i64& a, i64& b) {
    if (step == 0) {
        if (lo_b + base > qhi || hi_b + base < qlo) {
            a = 1;
            b = 0;
        } else {
            a = 0;
            b = n - 1;
        }
        return;
    }
    auto fdiv = [](i64 x, i64 y) {
        i64 q = x / y;
        if ((x % y != 0) && ((x < 0) != (y < 0))) --q;
        return q;
    };
    auto cdiv = [&](i64 x, i64 y) { return -fdiv(-x, y); };
    i64 kmin, kmax;
    if (step > 0) {
        kmin = cdiv(qlo - hi_b - base, step);
        kmax = fdiv(qhi - lo_b - base, step);
    } else {
        kmin = cdiv(qhi - lo_b - base, step);
        kmax = fdiv(qlo - hi_b - base, step);
    }
    a = kmin < 0 ? 0 : kmin;
    b = kmax > n - 1 ? n - 1 : kmax;
}

}  // namespace detail

template <class F>
void for_lattice_members(const Placement& pl, const Box& child, const Box& q, F&& f) {
    if (child.empty() || q.empty()) return;
    // member (c, r) is the placed child box shifted by c * col + r * row
    Trans t0;
    t0.code = pl.code;
    const Box b0 = t0.apply(child);  // placed at the origin
    i64 c0, c1, r0, r1;
    if (pl.cy == 0 && pl.rx == 0) {
        detail::lattice_range(b0.x0, b0.x1, pl.dx, pl.cx, pl.cols, q.x0, q.x1, c0, c1);
        detail::lattice_range(b0.y0, b0.y1, pl.dy, pl.ry, pl.rows, q.y0, q.y1, r0, r1);
    } else if (pl.cx == 0 && pl.ry == 0) {
        detail::lattice_range(b0.y0, b0.y1, pl.dy, pl.cy, pl.cols, q.y0, q.y1, c0, c1);
        detail::lattice_range(b0.x0, b0.x1, pl.dx, pl.rx, pl.rows, q.x0, q.x1, r0, r1);
    } else {
        for (i64 m = 0; m < pl.members(); ++m) {
            if (pl.member(m).apply(child).touches(q)) f(m);
        }
        return;
    }
    for (i64 c = c0; c <= c1; ++c)
        for (i64 r = r0; r <= r1; ++r) f(c * pl.rows + r);
}

}  // namespace davinci::hier
