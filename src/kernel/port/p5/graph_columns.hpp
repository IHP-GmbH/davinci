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
#include "port/stream/columns.hpp"
#include "../core/hierarchy/owner_view.hpp"

namespace davinci::port::p5 {

struct CopyCounts {
    uint64_t into, out_of, widened;
};

CopyCounts copy_counts(bool reset);
void count_input_bytes(size_t bytes);
void count_output_bytes(size_t bytes);

// The binding holds the external buffer or checked pin until the call returns.
// Non-contiguous or non-native inputs use the converted storage in this object.
struct GraphInput {
    ColumnView view;
    p8::Column contiguous;
    void bind(stream::StreamColumn source, bool boolean, bool endpoint);
    void bind(const hierarchy::CheckedView& source, bool endpoint);
    void snapshot();
private:
    void set_view(const uint8_t* data, int64_t count, size_t width);
    stream::StreamBuffer converted_;
    std::unique_ptr<uint8_t[]> bytes_;
};

int64_t components(ColumnView a, ColumnView b, int64_t nodes, int64_t offset_b,
                   bool active_only, bool dense, int threads, int64_t* labels);
hierarchy::TypedSpan component_labels(size_t nodes, int64_t*& labels);

inline std::shared_ptr<SparseGraph> hold_graph(SparseGraph graph) {
    return std::make_shared<SparseGraph>(std::move(graph));
}

inline hierarchy::TypedSpan graph_span(const std::shared_ptr<SparseGraph>& graph, Column& values) {
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(graph, std::span(values));
}

hierarchy::TypedSpan alias_column(const std::shared_ptr<void>& owner, void* data, size_t count,
                                  hierarchy::ColumnKind kind, bool writable);
hierarchy::TypedSpan constant_column(int64_t value, size_t length);
hierarchy::TypedSpan copied_column(stream::StreamColumn source, int type);

Column copy_column(ColumnView view);
hierarchy::TypedSpan take_column(Column& values);
hierarchy::TypedSpan take_flags(std::vector<uint8_t>& values);
hierarchy::TypedSpan take_mask(Column& values);
void export_mask(const Column& values, uint8_t* out);
void export_integer(const Column& values, void* out, size_t width, bool swapped);

}  // namespace davinci::port::p5
