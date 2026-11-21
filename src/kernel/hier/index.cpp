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

#include "hier/index.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace davinci::hier {

namespace {

// x' = a x + b y, y' = c x + d y per orientation code (rotation R(r) after
// the mirror F = diag(1, -1)).
struct Mat {
    int a, b, c, d;
};

constexpr Mat kMat[8] = {
    {1, 0, 0, 1},   {0, -1, 1, 0},  {-1, 0, 0, -1}, {0, 1, -1, 0},
    {1, 0, 0, -1},  {0, 1, 1, 0},   {-1, 0, 0, 1},  {0, -1, -1, 0},
};

// The orientation code 0..7 (rotation + 4 * mirror) of an orthogonal
// matrix, from the table above.
int code_of(const Mat& m) {
    for (int k = 0; k < 8; ++k) {
        if (kMat[k].a == m.a && kMat[k].b == m.b && kMat[k].c == m.c && kMat[k].d == m.d) return k;
    }
    throw std::logic_error("hier: not an orthogonal orientation");
}

struct Tables {
    int compose[8][8];
    int inverse[8];
    Tables() {
        for (int o = 0; o < 8; ++o) {
            for (int i = 0; i < 8; ++i) {
                const Mat& A = kMat[o];
                const Mat& B = kMat[i];
                Mat m{A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d, A.c * B.a + A.d * B.c,
                      A.c * B.b + A.d * B.d};
                compose[o][i] = code_of(m);
            }
            const Mat& A = kMat[o];
            inverse[o] = code_of(Mat{A.a, A.c, A.b, A.d});  // transpose
        }
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

// EVERY COORDINATE WITHIN A BUDGET, so no composition of transforms can
// overflow: placement offsets and lattice extents at most 2^40 dbu each
// (kMaxDepth = 1024 levels of three of them sum below 2^52), vertices at
// most 2^60.
constexpr i64 kCoordBudget = i64{1} << 40;
constexpr i64 kVertexBudget = i64{1} << 60;

// Whether |v| <= budget (the coordinate and vertex budgets above).
bool within(i64 v, i64 budget) { return v <= budget && v >= -budget; }

constexpr i64 kGridMinRows = 24;
constexpr i64 kGridMinPlacements = 12;
constexpr i64 kMaxNodes = 60'000'000;

}  // namespace

void Trans::apply(i64 x, i64 y, i64& ox, i64& oy) const {
    const Mat& m = kMat[code];
    ox = m.a * x + m.b * y + dx;
    oy = m.c * x + m.d * y + dy;
}

Box Trans::apply(const Box& b) const {
    if (b.empty()) return b;
    i64 ax, ay, bx, by;
    apply(b.x0, b.y0, ax, ay);
    apply(b.x1, b.y1, bx, by);
    return Box{std::min(ax, bx), std::min(ay, by), std::max(ax, bx), std::max(ay, by)};
}

Trans compose(const Trans& outer, const Trans& inner) {
    Trans t;
    t.code = tables().compose[outer.code][inner.code];
    i64 x, y;
    outer.apply(inner.dx, inner.dy, x, y);
    t.dx = x;
    t.dy = y;
    return t;
}

Trans inverse(const Trans& t) {
    Trans r;
    r.code = tables().inverse[t.code];
    const Mat& m = kMat[r.code];
    r.dx = -(m.a * t.dx + m.b * t.dy);
    r.dy = -(m.c * t.dx + m.d * t.dy);
    return r;
}

Trans Placement::member(i64 m) const {
    Trans t;
    t.code = code;
    const i64 c = rows > 0 ? m / rows : 0;
    const i64 r = rows > 0 ? m % rows : 0;
    t.dx = dx + c * cx + r * rx;
    t.dy = dy + c * cy + r * ry;
    return t;
}

// ---------------------------------------------------------------- BoxGrid

i64 BoxGrid::bx(i64 x) const {
    i64 v = (x - extent_.x0) / cs_;
    if (x < extent_.x0) v = 0;
    return v < 0 ? 0 : (v >= nx_ ? nx_ - 1 : v);
}

i64 BoxGrid::by(i64 y) const {
    i64 v = (y - extent_.y0) / cs_;
    if (y < extent_.y0) v = 0;
    return v < 0 ? 0 : (v >= ny_ ? ny_ - 1 : v);
}

void BoxGrid::build(const Box* boxes, const i32* ids, i64 n) {
    boxes_ = boxes;
    ids_ = ids;
    n_ = n;
    extent_ = Box{};
    for (i64 k = 0; k < n; ++k) extent_.add(boxes[id(k)]);
    off_.clear();
    items_.clear();
    big_.clear();
    if (n == 0 || extent_.empty()) {
        n_ = 0;
        return;
    }
    const i64 w = extent_.x1 - extent_.x0 + 1;
    const i64 h = extent_.y1 - extent_.y0 + 1;
    i64 side = static_cast<i64>(std::ceil(std::sqrt(static_cast<double>(n))));
    if (side < 1) side = 1;
    if (side > 512) side = 512;
    const i64 span = std::max(w, h);
    cs_ = std::max<i64>((span + side - 1) / side, 1);
    nx_ = (w + cs_ - 1) / cs_;
    ny_ = (h + cs_ - 1) / cs_;
    if (nx_ < 1) nx_ = 1;
    if (ny_ < 1) ny_ = 1;
    off_.assign(static_cast<std::size_t>(nx_ * ny_ + 1), 0);
    constexpr i64 kBigBins = 64;
    for (i64 k = 0; k < n; ++k) {
        const Box& b = boxes[id(k)];
        if (b.empty()) continue;
        const i64 x0 = bx(b.x0), x1 = bx(b.x1), y0 = by(b.y0), y1 = by(b.y1);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) > kBigBins) continue;
        for (i64 iy = y0; iy <= y1; ++iy)
            for (i64 ix = x0; ix <= x1; ++ix) ++off_[static_cast<std::size_t>(iy * nx_ + ix + 1)];
    }
    for (std::size_t i = 1; i < off_.size(); ++i) off_[i] += off_[i - 1];
    items_.assign(static_cast<std::size_t>(off_.back()), 0);
    std::vector<i64> at(off_.begin(), off_.end() - 1);
    for (i64 k = 0; k < n; ++k) {
        const Box& b = boxes[id(k)];
        if (b.empty()) continue;
        const i64 x0 = bx(b.x0), x1 = bx(b.x1), y0 = by(b.y0), y1 = by(b.y1);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) > kBigBins) {
            big_.push_back(static_cast<i32>(k));
            continue;
        }
        for (i64 iy = y0; iy <= y1; ++iy)
            for (i64 ix = x0; ix <= x1; ++ix)
                items_[static_cast<std::size_t>(at[static_cast<std::size_t>(iy * nx_ + ix)]++)] = static_cast<i32>(k);
    }
}

// ---------------------------------------------------------------- Index

namespace {

// The cell count and placement counts every index takes: int32 ids
// throughout (throws std::invalid_argument).
void check_counts(const HierarchyView& h) {
    if (h.cell_count <= 0) throw std::invalid_argument("hier: a layout without cells");
    if (h.cell_count > std::numeric_limits<i32>::max()) throw std::invalid_argument("hier: too many cells");
    constexpr i64 kMaxIds = std::numeric_limits<i32>::max();
    if (h.n_sref < 0 || h.n_aref < 0 || h.n_sref > kMaxIds - h.n_aref) {
        throw std::invalid_argument("hier: too many placements");
    }
}

}  // namespace

Index::Index(const HierarchyView& h, const std::vector<RowsView>& layers, int subject,
             bool occurrences, SharedPlacements placements) {
    check_counts(h);
    if (layers.empty() || layers.size() > 8) throw std::invalid_argument("hier: 1 to 8 layers");
    if (subject < 0 || subject >= static_cast<int>(layers.size())) throw std::invalid_argument("hier: bad subject");
    // rows and placements are named by int32 ids throughout the index
    constexpr i64 kMaxIds = std::numeric_limits<i32>::max();
    for (const RowsView& rv : layers) {
        if (rv.n < 0 || rv.n > kMaxIds) throw std::invalid_argument("hier: too many rows on a layer");
    }
    cells_ = h.cell_count;
    tops_ = h.tops;
    for (i64 t : tops_) {
        if (t < 0 || t >= cells_) throw std::invalid_argument("hier: a top outside the cell table");
    }
    if (placements != nullptr && (placements->cells != h.cell_count || placements->srefs != h.n_sref ||
                                  placements->arefs != h.n_aref)) {
        throw std::invalid_argument("hier: a placement table built from other placements");
    }
    table_ = placements != nullptr ? std::move(placements) : PlacementTable::build(h);
    layers_.resize(layers.size());
    for (std::size_t l = 0; l < layers.size(); ++l) build_layer(layers_[l], layers[l]);
    build_subtree_boxes(bottom_up_order());
    // grids over placements
    const std::vector<Placement>& pl = table_->pl;
    const std::vector<i64>& pl_off = table_->off;
    pl_grid_.resize(static_cast<std::size_t>(cells_));
    pl_none_.assign(static_cast<std::size_t>(cells_), 0);
    pl_ids_.resize(pl.size());
    for (std::size_t p = 0; p < pl.size(); ++p) pl_ids_[p] = static_cast<i32>(p);
    for (i64 c = 0; c < cells_; ++c) {
        const i64 a = pl_off[static_cast<std::size_t>(c)], b = pl_off[static_cast<std::size_t>(c) + 1];
        if (b - a >= kGridMinPlacements) {
            pl_grid_[static_cast<std::size_t>(c)].build(pl_box_.data(), pl_ids_.data() + a, b - a);
            // every box empty: a cell of 180 k standard-cell placements none
            // of which holds the layer was scanned whole by each of its own
            // 26 k rows (4 s of a 35/0 map that found no pair)
            pl_none_[static_cast<std::size_t>(c)] = pl_grid_[static_cast<std::size_t>(c)].built() ? 0 : 1;
        }
    }
    if (occurrences) {
        build_occurrences(subject);
    } else {
        occ_off_.assign(static_cast<std::size_t>(cells_) + 1, 0);
    }
}

// The placement table, grouped by parent cell (off / pl), each SREF a
// 1 x 1 lattice; refuses a cell id, orientation, lattice size or step
// outside the budgets. O(placements).
SharedPlacements PlacementTable::build(const HierarchyView& h) {
    check_counts(h);
    auto table = std::make_shared<PlacementTable>();
    table->cells = h.cell_count;
    table->srefs = h.n_sref;
    table->arefs = h.n_aref;
    const i64 cells = h.cell_count;
    std::vector<i64>& off = table->off;
    std::vector<Placement>& pl = table->pl;
    const std::size_t nc = static_cast<std::size_t>(cells);
    off.assign(nc + 1, 0);
    auto check = [&](i64 parent, i64 child, i64 code) {
        if (parent < 0 || parent >= cells || child < 0 || child >= cells) {
            throw std::invalid_argument("hier: a placement outside the cell table");
        }
        if (code < 0 || code > 7) throw std::invalid_argument("hier: a placement code outside 0..7");
    };
    for (i64 i = 0; i < h.n_sref; ++i) {
        check(h.s_parent[i], h.s_child[i], h.s_code[i]);
        if (!within(h.s_x[i], kCoordBudget) || !within(h.s_y[i], kCoordBudget)) {
            throw std::invalid_argument("hier: a placement beyond the coordinate budget (2^40 dbu)");
        }
        ++off[static_cast<std::size_t>(h.s_parent[i]) + 1];
    }
    for (i64 i = 0; i < h.n_aref; ++i) {
        check(h.a_parent[i], h.a_child[i], h.a_code[i]);
        if (!within(h.a_x[i], kCoordBudget) || !within(h.a_y[i], kCoordBudget)) {
            throw std::invalid_argument("hier: a placement beyond the coordinate budget (2^40 dbu)");
        }
        if (h.a_cols[i] < 1 || h.a_rows[i] < 1) throw std::invalid_argument("hier: an empty lattice");
        if (h.a_cols[i] > std::numeric_limits<i32>::max() / h.a_rows[i]) {
            throw std::invalid_argument("hier: a lattice above 2^31 members");
        }
        // a lattice's whole extent within the coordinate budget
        const i64 counts[4] = {h.a_cols[i], h.a_cols[i], h.a_rows[i], h.a_rows[i]};
        const i64 steps[4] = {h.a_cx[i], h.a_cy[i], h.a_rx[i], h.a_ry[i]};
        for (int k = 0; k < 4; ++k) {
            const i64 s = steps[k] < 0 ? -steps[k] : steps[k];
            if (steps[k] == std::numeric_limits<i64>::min() || (counts[k] > 1 && s > kCoordBudget / (counts[k] - 1))) {
                throw std::invalid_argument("hier: a lattice beyond the coordinate budget (2^40 dbu)");
            }
        }
        ++off[static_cast<std::size_t>(h.a_parent[i]) + 1];
    }
    for (std::size_t c = 1; c <= nc; ++c) off[c] += off[c - 1];
    pl.resize(static_cast<std::size_t>(off[nc]));
    std::vector<i64> at(off.begin(), off.end() - 1);
    for (i64 i = 0; i < h.n_sref; ++i) {
        Placement p;
        p.child = static_cast<i32>(h.s_child[i]);
        p.code = static_cast<i32>(h.s_code[i]);
        p.dx = h.s_x[i];
        p.dy = h.s_y[i];
        pl[static_cast<std::size_t>(at[static_cast<std::size_t>(h.s_parent[i])]++)] = p;
    }
    for (i64 i = 0; i < h.n_aref; ++i) {
        Placement p;
        p.child = static_cast<i32>(h.a_child[i]);
        p.code = static_cast<i32>(h.a_code[i]);
        p.dx = h.a_x[i];
        p.dy = h.a_y[i];
        p.cols = h.a_cols[i];
        p.rows = h.a_rows[i];
        p.cx = h.a_cx[i];
        p.cy = h.a_cy[i];
        p.rx = h.a_rx[i];
        p.ry = h.a_ry[i];
        pl[static_cast<std::size_t>(at[static_cast<std::size_t>(h.a_parent[i])]++)] = p;
    }
    return table;
}

// One layer's index: per row its vertex offset and box, the rows grouped by
// owning cell, each cell's own box and (for a cell with many rows) a grid
// over its rows. The rows are viewed, not copied. O(vertices).
void Index::build_layer(LayerIndex& li, const RowsView& rv) {
    li.rows = rv;
    const std::size_t n = static_cast<std::size_t>(rv.n);
    const std::size_t nc = static_cast<std::size_t>(cells_);
    li.voff.assign(n + 1, 0);
    for (std::size_t r = 0; r < n; ++r) {
        if (rv.sizes[r] < 0) throw std::invalid_argument("hier: a negative vertex count");
        li.voff[r + 1] = li.voff[r] + rv.sizes[r];
    }
    li.bbox.assign(n, Box{});
    li.rect.assign(n, 0);
    for (std::size_t r = 0; r < n; ++r) {
        Box b;
        const i64 v0 = li.voff[r], v1 = li.voff[r + 1];
        for (i64 v = v0; v < v1; ++v) {
            const i64 x = li.vx(v), y = li.vy(v);
            if (!within(x, kVertexBudget) || !within(y, kVertexBudget)) {
                throw std::invalid_argument("hier: a vertex beyond the coordinate budget (2^60 dbu)");
            }
            if (x < b.x0) b.x0 = x;
            if (x > b.x1) b.x1 = x;
            if (y < b.y0) b.y0 = y;
            if (y > b.y1) b.y1 = y;
        }
        li.bbox[r] = b;
        if (v1 - v0 == 4 && !b.empty() && b.x0 < b.x1 && b.y0 < b.y1) {
            bool ok = true;
            for (i64 v = v0; v < v1 && ok; ++v) {
                const i64 x = li.vx(v), y = li.vy(v);
                const i64 nv = v + 1 < v1 ? v + 1 : v0;
                const i64 x2 = li.vx(nv), y2 = li.vy(nv);
                ok = (x == b.x0 || x == b.x1) && (y == b.y0 || y == b.y1) && (x == x2 || y == y2) &&
                     !(x == x2 && y == y2);
            }
            li.rect[r] = ok ? 1 : 0;
        }
    }
    li.cell_off.assign(nc + 1, 0);
    for (std::size_t r = 0; r < n; ++r) {
        const i64 c = rv.cell[r];
        if (c < 0 || c >= cells_) throw std::invalid_argument("hier: a row outside the cell table");
        ++li.cell_off[static_cast<std::size_t>(c) + 1];
    }
    for (std::size_t c = 1; c <= nc; ++c) li.cell_off[c] += li.cell_off[c - 1];
    li.cell_rows.assign(n, 0);
    std::vector<i64> at(li.cell_off.begin(), li.cell_off.end() - 1);
    for (std::size_t r = 0; r < n; ++r) {
        li.cell_rows[static_cast<std::size_t>(at[static_cast<std::size_t>(rv.cell[r])]++)] = static_cast<i32>(r);
    }
    li.own_bb.assign(nc, Box{});
    for (std::size_t r = 0; r < n; ++r) li.own_bb[static_cast<std::size_t>(rv.cell[r])].add(li.bbox[r]);
    li.grid.resize(nc);
    for (std::size_t c = 0; c < nc; ++c) {
        const i64 a = li.cell_off[c], b = li.cell_off[c + 1];
        if (b - a >= kGridMinRows) li.grid[c].build(li.bbox.data(), li.cell_rows.data() + a, b - a);
    }
}

// Every cell, each after all the cells it places (children before
// parents); refuses a cycle. O(cells + placements).
std::vector<i32> Index::bottom_up_order() const {
    // iterative post-order over every cell; a cycle is refused
    const std::size_t nc = static_cast<std::size_t>(cells_);
    std::vector<std::uint8_t> state(nc, 0);  // 0 new, 1 open, 2 done
    std::vector<i32> order;
    order.reserve(nc);
    std::vector<std::pair<i32, i64>> stack;
    for (std::size_t s = 0; s < nc; ++s) {
        if (state[s]) continue;
        stack.emplace_back(static_cast<i32>(s), table_->off[s]);
        state[s] = 1;
        while (!stack.empty()) {
            auto& [c, next] = stack.back();
            if (next < table_->off[static_cast<std::size_t>(c) + 1]) {
                const i32 ch = table_->pl[static_cast<std::size_t>(next)].child;
                ++next;
                if (state[static_cast<std::size_t>(ch)] == 1) {
                    throw std::invalid_argument("hier: the placement graph has a cycle");
                }
                if (state[static_cast<std::size_t>(ch)] == 0) {
                    state[static_cast<std::size_t>(ch)] = 1;
                    stack.emplace_back(ch, table_->off[static_cast<std::size_t>(ch)]);
                }
            } else {
                state[static_cast<std::size_t>(c)] = 2;
                order.push_back(c);
                stack.pop_back();
            }
        }
    }
    return order;
}

// The box a lattice placement covers in its parent's frame: the child's box
// placed at the four corner members (a lattice is a parallelogram of
// translates, so its corners bound it). Empty for an empty child.
Box Index::lattice_box(const Placement& p, const Box& child) const {
    if (child.empty()) return child;
    Trans t;
    t.code = p.code;
    t.dx = p.dx;
    t.dy = p.dy;
    const Box b = t.apply(child);
    Box out = b;
    const i64 ccx = (p.cols - 1) * p.cx, ccy = (p.cols - 1) * p.cy;
    const i64 rrx = (p.rows - 1) * p.rx, rry = (p.rows - 1) * p.ry;
    out.add(Box{b.x0 + ccx, b.y0 + ccy, b.x1 + ccx, b.y1 + ccy});
    out.add(Box{b.x0 + rrx, b.y0 + rry, b.x1 + rrx, b.y1 + rry});
    out.add(Box{b.x0 + ccx + rrx, b.y0 + ccy + rry, b.x1 + ccx + rrx, b.y1 + ccy + rry});
    return out;
}

// Every cell's subtree box per layer and every placement's box over all
// layers, children before parents (`order` = bottom_up_order()); a
// lattice's box is its child's box at the four corner members.
// O(placements x layers).
void Index::build_subtree_boxes(const std::vector<i32>& order) {
    const std::size_t nc = static_cast<std::size_t>(cells_);
    for (auto& li : layers_) li.sub_bb = li.own_bb;
    pl_box_.assign(table_->pl.size(), Box{});
    for (i32 c : order) {  // children before parents
        for (i64 p = table_->off[static_cast<std::size_t>(c)]; p < table_->off[static_cast<std::size_t>(c) + 1]; ++p) {
            const Placement& pl = table_->pl[static_cast<std::size_t>(p)];
            for (auto& li : layers_) {
                const Box b = lattice_box(pl, li.sub_bb[static_cast<std::size_t>(pl.child)]);
                li.sub_bb[static_cast<std::size_t>(c)].add(b);
                pl_box_[static_cast<std::size_t>(p)].add(b);
            }
        }
    }
    (void)nc;
}

Box Index::sub_box(i32 cell, unsigned mask) const {
    Box b;
    for (int l = 0; l < layer_count(); ++l) {
        if (mask & (1u << l)) b.add(layers_[static_cast<std::size_t>(l)].sub_bb[static_cast<std::size_t>(cell)]);
    }
    return b;
}

// The occurrence tree of the subject layer, breadth first from the tops:
// one node per placement member whose subtree holds subject shapes, an
// array of a subject leaf kept as ONE lattice node; refuses a tree past
// kMaxNodes. O(nodes).
void Index::build_occurrences(int subject) {
    const LayerIndex& sl = layers_[static_cast<std::size_t>(subject)];
    nodes_.clear();
    std::vector<std::uint8_t> is_top(static_cast<std::size_t>(cells_), 0);
    for (i64 t : tops_) {
        if (is_top[static_cast<std::size_t>(t)]) continue;
        is_top[static_cast<std::size_t>(t)] = 1;
        if (sl.sub_bb[static_cast<std::size_t>(t)].empty()) continue;
        OccNode n;
        n.cell = static_cast<i32>(t);
        nodes_.push_back(n);
    }
    // a cell whose placed children hold no subject shape: its members are
    // leaves of the subject's tree, and an array of it stays one node
    std::vector<std::uint8_t> subject_kids(static_cast<std::size_t>(cells_), 0);
    for (i64 c = 0; c < cells_; ++c) {
        for (i64 p = table_->off[static_cast<std::size_t>(c)]; p < table_->off[static_cast<std::size_t>(c) + 1]; ++p) {
            if (!sl.sub_bb[static_cast<std::size_t>(table_->pl[static_cast<std::size_t>(p)].child)].empty()) {
                subject_kids[static_cast<std::size_t>(c)] = 1;
                break;
            }
        }
    }
    // breadth first: children of node k follow every node before them
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
        const i32 c = nodes_[k].cell;
        for (i64 p = table_->off[static_cast<std::size_t>(c)]; p < table_->off[static_cast<std::size_t>(c) + 1]; ++p) {
            const Placement& pl = table_->pl[static_cast<std::size_t>(p)];
            if (sl.sub_bb[static_cast<std::size_t>(pl.child)].empty()) continue;
            const bool separable = (pl.cy == 0 && pl.rx == 0) || (pl.cx == 0 && pl.ry == 0);
            const bool lattice = pl.members() > 1 && separable && !subject_kids[static_cast<std::size_t>(pl.child)];
            // every push counts against the cap, a lattice node's one included
            if (static_cast<i64>(nodes_.size()) + (lattice ? 1 : pl.members()) > kMaxNodes) {
                throw std::length_error("hier: the occurrence tree exceeds " + std::to_string(kMaxNodes) +
                                        " nodes");
            }
            if (lattice) {
                OccNode n;
                n.parent = static_cast<i32>(k);
                n.cell = pl.child;
                n.place = static_cast<i32>(p);
                n.member = -1;
                nodes_.push_back(n);
                continue;
            }
            for (i64 m = 0; m < pl.members(); ++m) {
                OccNode n;
                n.parent = static_cast<i32>(k);
                n.cell = pl.child;
                n.place = static_cast<i32>(p);
                n.member = static_cast<i32>(m);
                nodes_.push_back(n);
            }
        }
    }
    const std::size_t nc = static_cast<std::size_t>(cells_);
    occ_off_.assign(nc + 1, 0);
    for (const auto& n : nodes_) {
        const std::size_t c = static_cast<std::size_t>(n.cell);
        if (sl.cell_off[c + 1] > sl.cell_off[c]) ++occ_off_[c + 1];
    }
    for (std::size_t c = 1; c <= nc; ++c) occ_off_[c] += occ_off_[c - 1];
    occ_.assign(static_cast<std::size_t>(occ_off_[nc]), 0);
    std::vector<i64> at(occ_off_.begin(), occ_off_.end() - 1);
    for (std::size_t k = 0; k < nodes_.size(); ++k) {
        const std::size_t c = static_cast<std::size_t>(nodes_[k].cell);
        if (sl.cell_off[c + 1] > sl.cell_off[c]) occ_[static_cast<std::size_t>(at[c]++)] = static_cast<i32>(k);
    }
}

int Index::path(i32 node, std::vector<Step>& steps, Trans& abs, i64 member) const {
    steps.clear();
    i32 k = node;
    while (nodes_[static_cast<std::size_t>(k)].parent >= 0) {
        if (static_cast<int>(steps.size()) >= kMaxDepth) {
            throw std::length_error("hier: a placement path deeper than the depth guard");
        }
        const OccNode& n = nodes_[static_cast<std::size_t>(k)];
        // only the node itself can be a lattice: its ancestors own subject-bearing children
        steps.push_back(Step{n.place, n.member < 0 ? member : n.member});
        k = n.parent;
    }
    std::reverse(steps.begin(), steps.end());
    const int len = static_cast<int>(steps.size());
    abs = Trans{};
    for (int i = 0; i < len; ++i) {
        if (steps[i].member < 0) break;  // the whole lattice: the parent's transform
        abs = compose(abs, table_->pl[static_cast<std::size_t>(steps[i].place)].member(steps[i].member));
    }
    return len;
}

void Index::release_queries() {
    auto drop = [](auto& v) { std::decay_t<decltype(v)>().swap(v); };
    for (auto& li : layers_) {
        drop(li.voff);
        drop(li.bbox);
        drop(li.rect);
        drop(li.cell_rows);
        drop(li.own_bb);
        drop(li.sub_bb);
        drop(li.grid);
        li.rows = RowsView{};
    }
    drop(pl_box_);
    drop(pl_grid_);
    drop(pl_ids_);
    drop(pl_none_);
}

std::size_t Index::bytes() const {
    auto held = [](const auto& v) { return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type); };
    std::size_t total = held(tops_) + held(pl_box_) + held(pl_grid_) + held(pl_ids_) + held(pl_none_) +
                        held(layers_) + held(nodes_) + held(occ_off_) + held(occ_);
    for (const BoxGrid& g : pl_grid_) total += g.bytes();
    for (const LayerIndex& li : layers_) {
        total += held(li.voff) + held(li.bbox) + held(li.rect) + held(li.cell_off) + held(li.cell_rows) +
                 held(li.own_bb) + held(li.sub_bb) + held(li.grid);
        for (const BoxGrid& g : li.grid) total += g.bytes();
    }
    return total;
}

i32 Index::node_top(i32 node) const {
    i32 k = node;
    while (nodes_[static_cast<std::size_t>(k)].parent >= 0) k = nodes_[static_cast<std::size_t>(k)].parent;
    return nodes_[static_cast<std::size_t>(k)].cell;
}

}  // namespace davinci::hier
