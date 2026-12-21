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

#include "port/p5/graph.hpp"
#include "port/p8/columns.hpp"
#include <mutex>

namespace davinci::port::layout {

enum class ReadAction { ReturnLayer, TransformPolygons, RefuseLabels };
ReadAction read_action(bool transformed, bool text, int64_t rows) noexcept;

// Retain immutable endpoint snapshots for the lazy child-by-parent CSR.
class LayoutRead {
public:
    LayoutRead(hierarchy::TypedSpan child, hierarchy::TypedSpan parent, int64_t cells, int64_t file_root);
    hierarchy::TypedSpan candidates() const;
    void choose(const hierarchy::TypedSpan& ids);
    p8::Buffers scoped_polygons(p8::Column cells, p8::Column variants, p8::Column x,
                               p8::Column y, p8::Column sizes) const;
    void prepare_cell_graph();
    p5::SparseGraph take_cell_graph() noexcept;

    int64_t cell_count, cycle_count = 0, first_stuck = -1;
    bool flat;
    std::shared_ptr<p8::Buffer> depth, reach;

private:
    hierarchy::TypedSpan child_, parent_;
    std::once_flag graph_ready_;
    p5::SparseGraph graph_;
    int64_t initial_root_;
    std::shared_ptr<p8::Buffer> candidates_;
    p8::Buffers graph_info(p8::Column roots) const;
};

} // namespace davinci::port::layout
