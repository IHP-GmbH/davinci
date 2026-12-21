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
#include "port/layout/read.hpp"

#include <algorithm>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace davinci::port::layout {
namespace {

p5::ColumnView endpoint(const hierarchy::TypedSpan& span) {
    const auto pin = span.view(hierarchy::ColumnKind::Int64, sizeof(int64_t), 0, span.length());
    if (pin.stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
    return {static_cast<const int64_t*>(pin.data), pin.length};
}

} // namespace

ReadAction read_action(bool transformed, bool text, int64_t rows) noexcept {
    if (!transformed) return ReadAction::ReturnLayer;
    if (text) return ReadAction::RefuseLabels;
    return rows ? ReadAction::TransformPolygons : ReadAction::ReturnLayer;
}

p8::Buffers LayoutRead::graph_info(p8::Column roots) const {
    const auto child = child_.view(hierarchy::ColumnKind::Int64, sizeof(int64_t), 0, child_.length());
    const auto parent = parent_.view(hierarchy::ColumnKind::Int64, sizeof(int64_t), 0, parent_.length());
    return p8::graph_info(p8::admitted_column(child), p8::admitted_column(parent), cell_count, roots);
}

LayoutRead::LayoutRead(hierarchy::TypedSpan child, hierarchy::TypedSpan parent,
                       int64_t cells, int64_t file_root)
    : cell_count(cells), flat(cells == 1 && !child.length()),
      child_(std::move(child)), parent_(std::move(parent)), initial_root_(file_root) {
    if (cells < 0 || cells > UINT32_MAX) throw std::out_of_range("cell outside graph");
    // The file's single root is a hint for the BFS only. The graph's tops
    // and residual cycle members always decide admission and its error order.
    const bool have_root = file_root >= 0 && file_root < cells;
    const p8::Column roots{&file_root, have_root ? 1 : 0, sizeof(file_root), p8::I64};
    auto info = graph_info(roots);
    cycle_count = info[1]->size;
    if (cycle_count) {
        first_stuck = info[1]->integer(0);
        return;
    }
    candidates_ = p8::convert(p8::buffer_column(*info[0]), p8::U32, {}, false);
    if (have_root) {
        depth = std::move(info[3]);
        reach = std::move(info[4]);
    }
}

hierarchy::TypedSpan LayoutRead::candidates() const {
    return p8::buffer_span(candidates_);
}

void LayoutRead::choose(const hierarchy::TypedSpan& ids) {
    const auto pin = ids.view(hierarchy::ColumnKind::UInt32, sizeof(uint32_t), 0, ids.length());
    const auto selected = p8::admitted_column(pin);
    if (!depth || selected.size != 1 || selected.integer(0) != initial_root_) {
        depth.reset();
        reach.reset();
        auto info = graph_info(selected);
        depth = std::move(info[3]);
        reach = std::move(info[4]);
    }
    if (!selected.size || p8::reduction(p8::buffer_column(*reach), false) == cell_count) reach.reset();
    candidates_.reset();
}

p8::Buffers LayoutRead::scoped_polygons(p8::Column cells, p8::Column variants, p8::Column x,
                                       p8::Column y, p8::Column sizes) const {
    if (!reach || !variants.size) return {};
    const auto mask = p8::buffer_column(*reach);
    const auto kept = [&](int64_t row) { return mask.integer(cells.integer(variants.integer(row))) != 0; };
    const auto rows = std::views::iota(int64_t{0}, variants.size);
    if (std::ranges::all_of(rows, kept)) return {};

    // An overridden decoder scope needs a materialized owning layer.
    const auto selected = p8::scoped_rows(mask, cells, variants);
    const auto keep = p8::buffer_column(*selected);
    auto rings = p8::gather_rings(x, y, sizes, keep);
    rings.push_back(selected);
    return rings;
}

void LayoutRead::prepare_cell_graph() {
    std::call_once(graph_ready_, [&] {
        graph_ = p5::sparse_graph(endpoint(child_), endpoint(parent_), cell_count);
        child_ = {};
        parent_ = {};
    });
}

p5::SparseGraph LayoutRead::take_cell_graph() noexcept {
    return std::move(graph_);
}

} // namespace davinci::port::layout
