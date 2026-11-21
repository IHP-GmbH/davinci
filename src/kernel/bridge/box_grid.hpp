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

// A READ-ONLY INDEX OF CLOSED BOXES, asked "which boxes meet this one".
//
// A uniform grid of about one cell per box over the boxes' extent, its
// columns and rows in the extent's proportion so that cells are about square
// (a flat extent gets many columns and few rows), held as compressed rows
// (one offset per cell, one id per box per cell it covers).
// A box covering more than kWideCells cells is not stamped; it sits in a short
// list every query reads, so one chip-sized box costs one test per query
// rather than an entry in every cell. When that list is long it is indexed in
// a grid of its own, coarser by as much as the wide boxes are fewer
// (wide_grid_), and a query reads only the wide boxes that grid finds -- still
// first and in id order, as a scan of the list reports them. A query then
// visits the cells its own box covers -- or, when that is more cells than
// there are boxes, tests every box
// -- and reports each meeting box ONCE: a box is reported only in the first
// cell (lowest column, then lowest row) that both it and the query cover, so
// no "seen" set is kept.
//
// Memory: 32 B per box, 4 B per cell it covers (at most kWideCells), 4 B per
// grid cell (about one per box); a wide list's own grid adds the same per wide
// box. Built once, then shared by every thread.
//
// A grid holds at most box_grid_limit() boxes (67,108,863: ids and stamp
// offsets are 32-bit, and a box takes up to 64 stamps). Every caller asks
// box_grid_fits() first and, above the limit, answers without an index --
// all its shortcuts decide nothing -- so a set that large costs time, never
// a failed command.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "common/grid_math.hpp"

namespace davinci::bridge {

// The most boxes one grid can index: 2^32 - 1 stamps of 32-bit offsets, at
// most 64 stamps per box (BoxGrid::kWideCells).
inline constexpr size_t kBoxGridMostBoxes = std::numeric_limits<uint32_t>::max() / 64;

// The limit in force. Only a test lowers it (set_box_grid_limit), to reach
// the over-the-limit answers of the callers without 67 M boxes.
inline std::atomic<size_t> box_grid_limit_in_force{kBoxGridMostBoxes};

// The number of boxes a grid may hold now. O(1), any thread.
inline size_t box_grid_limit() {
    return box_grid_limit_in_force.load(std::memory_order_relaxed);
}

// Lowers (or restores) the limit, never above kBoxGridMostBoxes; returns
// the limit it replaces. For tests only: call it while no grid is built.
inline size_t set_box_grid_limit(size_t boxes) {
    return box_grid_limit_in_force.exchange(std::min(boxes, kBoxGridMostBoxes),
                                            std::memory_order_relaxed);
}

// Whether a grid over `boxes` boxes can be built. O(1).
inline bool box_grid_fits(size_t boxes) { return boxes <= box_grid_limit(); }

// Whether a long wide list gets a grid of its own (BoxGrid's notes). Only a
// test or an A/B measurement turns it off, to compare with the plain scan:
// the answers are the same either way.
inline std::atomic<bool> box_grid_wide_index_in_force{true};

// The setting in force. O(1), any thread.
inline bool box_grid_wide_index() { return box_grid_wide_index_in_force.load(std::memory_order_relaxed); }

// Turns the wide lists' grids on or off for grids built from now on; returns
// the setting it replaces. For tests and A/B runs only.
inline bool set_box_grid_wide_index(bool on) {
    return box_grid_wide_index_in_force.exchange(on, std::memory_order_relaxed);
}

// A closed axis-aligned box, corners included.
struct GridBox {
    int64_t x0, y0, x1, y1;
};

// Whether two closed boxes share at least one point. O(1).
inline bool grid_boxes_meet(const GridBox& a, const GridBox& b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

class BoxGrid {
public:
    // Indexes `boxes` (taken over; box i keeps id i). Each box must have
    // x0 <= x1 and y0 <= y1, and there must be at most box_grid_limit() of
    // them: the callers check box_grid_fits() and never build a grid above
    // it (the throw below is the last line of defence, not an answer).
    // O(n + stamped cells), and the same again for the wide list's own grid.
    explicit BoxGrid(std::vector<GridBox> boxes) : BoxGrid(std::move(boxes), 0) {}

    // How many boxes are indexed.
    size_t size() const { return boxes_.size(); }
    // Box `id`, as it was given. O(1).
    const GridBox& box(size_t id) const { return boxes_[id]; }
    // The ids of the boxes too wide to stamp, which every query reads, in
    // id order. A caller with a better index for some of them (an edge
    // meet's long axis-parallel edges) takes those out and builds a grid
    // over the rest. O(1).
    const std::vector<uint32_t>& wide_ids() const { return wide_; }

    // Calls `visit(id)` once for every indexed box that meets `query`, until
    // `visit` answers false; returns false if it was stopped. The wide boxes
    // come first, in id order, then the stamped ones cell by cell. Work: the
    // cells the query covers (or every box, whichever is fewer), plus the
    // wide list -- or, when it has its own grid, that grid's query and a sort
    // of the wide boxes found. Safe to call from many threads at once.
    template <typename Visit>
    bool for_each_meeting(const GridBox& query, Visit&& visit) const {
        if (boxes_.empty() || !grid_boxes_meet(query, all_)) return true;
        if (wide_grid_) {
            if (!visit_wide_by_grid(query, visit)) return false;
        } else {
            for (uint32_t id : wide_) {
                if (grid_boxes_meet(boxes_[id], query) && !visit(id)) return false;
            }
        }
        return visit_stamped(query, visit);
    }

private:
    // A box stamped into more cells than this goes to the wide list.
    static constexpr uint64_t kWideCells = 64;
    // The most cells a grid has (4 MB of offsets).
    static constexpr double kMostCells = 1024.0 * 1024.0;
    // A wide list longer than this gets a grid of its own. Below it a scan
    // costs a few dozen box tests a query, less than a second grid's query.
    static constexpr size_t kWideListMostScanned = 64;
    // How deep wide lists' grids nest: a grid of the wide boxes may have a
    // wide list of its own (boxes over 64 of ITS cells), which may be indexed
    // in turn; each level holds fewer boxes than the one above.
    static constexpr int kWideGridMostDepth = 3;

    // Indexes `boxes` as the public constructor says; `depth` counts the wide
    // lists' grids above this one (0 for a caller's grid).
    BoxGrid(std::vector<GridBox> boxes, int depth) : boxes_(std::move(boxes)) {
        static_assert(kBoxGridMostBoxes <= std::numeric_limits<uint32_t>::max() / kWideCells,
                      "ids and stamp offsets are 32-bit: at most kWideCells stamps per box");
        const size_t n = boxes_.size();
        if (n == 0) return;
        if (!box_grid_fits(n)) {
            throw std::length_error("box grid: too many boxes for 32-bit stamps");
        }
        all_ = boxes_[0];
        for (const GridBox& b : boxes_) {
            all_.x0 = std::min(all_.x0, b.x0);
            all_.y0 = std::min(all_.y0, b.y0);
            all_.x1 = std::max(all_.x1, b.x1);
            all_.y1 = std::max(all_.y1, b.y1);
        }
        choose_cell_counts(n);
        // Every coordinate's cell index stays below the axis count: the edge
        // is span / cells + 1, which cannot wrap (spans are below 2^62).
        cell_w_ = davinci::common::coordinate_offset(all_.x1, all_.x0) / cells_x_ + 1;
        cell_h_ = davinci::common::coordinate_offset(all_.y1, all_.y0) / cells_y_ + 1;
        cell_start_.assign(cells_x_ * cells_y_ + 1, 0);
        // two passes over the boxes: counts per cell, then the ids in place
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<uint32_t> cursor;
            if (pass == 1) {
                for (size_t c = 0; c + 1 < cell_start_.size(); ++c) cell_start_[c + 1] += cell_start_[c];
                cell_ids_.resize(cell_start_.back());
                cursor.assign(cell_start_.begin(), cell_start_.end() - 1);
            }
            for (size_t i = 0; i < n; ++i) {
                uint64_t cx0, cx1, cy0, cy1;
                cells_of(boxes_[i], cx0, cx1, cy0, cy1);
                if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kWideCells) {
                    if (pass == 0) wide_.push_back(static_cast<uint32_t>(i));
                    continue;
                }
                for (uint64_t cx = cx0; cx <= cx1; ++cx) {
                    for (uint64_t cy = cy0; cy <= cy1; ++cy) {
                        const uint64_t cell = cx * cells_y_ + cy;
                        if (pass == 0) {
                            ++cell_start_[cell + 1];
                        } else {
                            cell_ids_[cursor[cell]++] = static_cast<uint32_t>(i);
                        }
                    }
                }
            }
        }
        if (wide_.size() > kWideListMostScanned && depth < kWideGridMostDepth && box_grid_wide_index()) {
            index_wide_list(depth);
        }
    }

    // WHY A GRID FOR THE WIDE LIST. Merged rows of a standard-cell layout
    // (active strips, implant and power rails along a row) are boxes hundreds
    // of cells long and a few tall. On a 108 M polygon design the merged
    // Activ held 7,087 of them (median 220 x 3.75 um against 4.1 um cells),
    // and an edge clip's two queries per edge read all of them: 2 x 10^11 box
    // tests for 14.9 M edges, nearly all of the clip's time. The wide boxes
    // are far fewer than the boxes, so a grid of about one cell per WIDE box
    // has cells as many times larger, and those strips cover a handful of its
    // cells each. A box wide even there goes to that grid's own wide list
    // (indexed in turn, at most kWideGridMostDepth levels deep). The grid is
    // kept only when it stamps at least one box: a list of boxes that all
    // span the extent is cheaper scanned. O(wide boxes + their stamps).
    void index_wide_list(int depth) {
        std::vector<GridBox> wide_boxes;
        wide_boxes.reserve(wide_.size());
        for (uint32_t id : wide_) wide_boxes.push_back(boxes_[id]);
        auto grid = std::make_shared<const BoxGrid>(BoxGrid(std::move(wide_boxes), depth + 1));
        if (grid->wide_.size() < wide_.size()) wide_grid_ = std::move(grid);
    }

    // Visits the wide boxes meeting `query` as the plain scan would: each
    // once, in id order (the order of wide_, which is ascending), stopping
    // when `visit` answers false. The wide list's grid answers positions in
    // wide_, gathered and sorted first -- on the stack while they are few (a
    // query meets a handful of strips), so the tens of millions of queries of
    // one command allocate nothing. O(that grid's query + found log found).
    template <typename Visit>
    bool visit_wide_by_grid(const GridBox& query, Visit& visit) const {
        uint32_t on_stack[kOnStack];
        std::vector<uint32_t> spilled;
        size_t count = wide_grid_->collect_meeting(query, on_stack, spilled);
        uint32_t* found = on_stack;
        if (!spilled.empty()) {
            spilled.insert(spilled.end(), on_stack, on_stack + count);
            count = spilled.size();
            found = spilled.data();
        }
        std::sort(found, found + count);
        for (size_t i = 0; i < count; ++i) {
            if (!visit(wide_[found[i]])) return false;
        }
        return true;
    }

    // How many found ids fit on the stack before they spill into a vector.
    static constexpr size_t kOnStack = 32;

    // The ids of the boxes meeting `query`, unsorted: the first kOnStack in
    // `on_stack`, any more appended to `spilled`; answers how many went on
    // the stack. NOT a template on purpose: for_each_meeting instantiates
    // visit_wide_by_grid for its visitor, which queries the wide list's grid
    // with a visitor of its own -- were that a template call, every level
    // would instantiate the next without end. O(for_each_meeting).
    size_t collect_meeting(const GridBox& query, uint32_t* on_stack, std::vector<uint32_t>& spilled) const {
        size_t count = 0;
        for_each_meeting(query, [&](uint32_t k) {
            if (count < kOnStack) {
                on_stack[count++] = k;
            } else {
                spilled.push_back(k);
            }
            return true;
        });
        return count;
    }

    // Visits the stamped boxes meeting `query`, each once, cell by cell,
    // stopping when `visit` answers false. O(the cells the query covers and
    // their entries, or every box when that is fewer).
    template <typename Visit>
    bool visit_stamped(const GridBox& query, Visit& visit) const {
        uint64_t qx0, qx1, qy0, qy1;
        cells_of(query, qx0, qx1, qy0, qy1);
        if ((qx1 - qx0 + 1) * (qy1 - qy0 + 1) > boxes_.size()) {
            // a query bigger than the index: one test per stamped box
            for (size_t id = 0; id < boxes_.size(); ++id) {
                uint64_t bx0, bx1, by0, by1;
                cells_of(boxes_[id], bx0, bx1, by0, by1);
                if ((bx1 - bx0 + 1) * (by1 - by0 + 1) > kWideCells) continue;  // read above
                if (grid_boxes_meet(boxes_[id], query) && !visit(static_cast<uint32_t>(id))) return false;
            }
            return true;
        }
        for (uint64_t cx = qx0; cx <= qx1; ++cx) {
            for (uint64_t cy = qy0; cy <= qy1; ++cy) {
                const uint64_t cell = cx * cells_y_ + cy;
                for (uint32_t k = cell_start_[cell]; k < cell_start_[cell + 1]; ++k) {
                    const uint32_t id = cell_ids_[k];
                    uint64_t bx0, bx1, by0, by1;
                    cells_of(boxes_[id], bx0, bx1, by0, by1);
                    // reported in the first cell both cover, so once
                    if (cx != std::max(bx0, qx0) || cy != std::max(by0, qy0)) continue;
                    if (grid_boxes_meet(boxes_[id], query) && !visit(id)) return false;
                }
            }
        }
        return true;
    }

    // The column and row counts for n boxes over the extent all_: about one
    // cell per box (at most kMostCells), split between the axes in the
    // extent's proportion so that a cell is about as wide as it is tall. A
    // square COUNT of cells on a flat extent would make each cell a sliver,
    // and an ordinary box would then cover more than kWideCells of them and
    // land on the wide list every query reads. O(1).
    void choose_cell_counts(size_t n) {
        const double cells = std::clamp(static_cast<double>(n), 1.0, kMostCells);
        const double width = static_cast<double>(davinci::common::coordinate_offset(all_.x1, all_.x0)) + 1.0;
        const double height = static_cast<double>(davinci::common::coordinate_offset(all_.y1, all_.y0)) + 1.0;
        // cells_x / cells_y = width / height and cells_x * cells_y = cells
        const double columns = std::clamp(std::ceil(std::sqrt(cells * width / height)), 1.0, cells);
        const double rows = std::clamp(std::ceil(cells / columns), 1.0, cells);
        cells_x_ = static_cast<uint64_t>(columns);
        cells_y_ = static_cast<uint64_t>(rows);
    }

    // The cell columns cx0..cx1 and rows cy0..cy1 a box covers, clamped to
    // the grid (a query reaching past the extent covers the border cells).
    void cells_of(const GridBox& b, uint64_t& cx0, uint64_t& cx1, uint64_t& cy0,
                  uint64_t& cy1) const {
        using davinci::common::clamped_cell_index;
        cx0 = clamped_cell_index(b.x0, all_.x0, cell_w_, cells_x_);
        cx1 = clamped_cell_index(b.x1, all_.x0, cell_w_, cells_x_);
        cy0 = clamped_cell_index(b.y0, all_.y0, cell_h_, cells_y_);
        cy1 = clamped_cell_index(b.y1, all_.y0, cell_h_, cells_y_);
    }

    std::vector<GridBox> boxes_;
    GridBox all_{0, 0, 0, 0};
    uint64_t cells_x_ = 1, cells_y_ = 1, cell_w_ = 1, cell_h_ = 1;
    std::vector<uint32_t> cell_start_;
    std::vector<uint32_t> cell_ids_;
    std::vector<uint32_t> wide_;
    // The wide boxes' own grid (box k there is boxes_[wide_[k]]), or null
    // while the list is short enough to scan. Shared, so a grid stays
    // copyable.
    std::shared_ptr<const BoxGrid> wide_grid_;
};

}  // namespace davinci::bridge
