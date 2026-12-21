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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <span>
#include <atomic>
#include <iterator>
#include "connectivity/net_components.hpp"

namespace davinci::port::p5 {
using Column = std::vector<int64_t>;

// Bytes the p5 kernels copied to widen an int32 input to int64 (ColumnView::
// widened); with the binding's own copy-in / copy-out counts, what a test
// asserts stays ~0 for int32 input on the stack extension's paths.
inline std::atomic<uint64_t> column_bytes_widened{0};
inline uint64_t column_bytes_widened_read(bool reset) {
    return reset ? column_bytes_widened.exchange(0) : column_bytes_widened.load();
}

// A READ-ONLY INPUT COLUMN, in place: int64, int32 or uint8 (bool) elements over memory the
// caller owns (the binding's view of a numpy buffer, or a Column). 1.2.0's
// numpy bodies read their arrays in place; the port's binding had copied every
// column into a std::vector first (twice the column per call, int32 widened).
// Element reads widen one value at a time; a kernel whose arithmetic needs a
// contiguous int64 run calls widened() -- a named copy at that place only.
class ColumnView {
public:
    class const_iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = int64_t;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = int64_t;
        const_iterator() = default;
        const_iterator(const ColumnView* v, size_t i) : v_(v), i_(i) {}
        int64_t operator*() const { return (*v_)[i_]; }
        int64_t operator[](difference_type k) const { return (*v_)[i_ + k]; }
        const_iterator& operator++() { ++i_; return *this; }
        const_iterator operator++(int) { auto t = *this; ++i_; return t; }
        const_iterator& operator--() { --i_; return *this; }
        const_iterator operator--(int) { auto t = *this; --i_; return t; }
        const_iterator& operator+=(difference_type k) { i_ += k; return *this; }
        const_iterator& operator-=(difference_type k) { i_ -= k; return *this; }
        const_iterator operator+(difference_type k) const { return {v_, i_ + k}; }
        const_iterator operator-(difference_type k) const { return {v_, i_ - k}; }
        difference_type operator-(const const_iterator& o) const {
            return static_cast<difference_type>(i_) - static_cast<difference_type>(o.i_);
        }
        bool operator==(const const_iterator& o) const { return i_ == o.i_; }
        bool operator!=(const const_iterator& o) const { return i_ != o.i_; }
        bool operator<(const const_iterator& o) const { return i_ < o.i_; }
        bool operator>(const const_iterator& o) const { return i_ > o.i_; }
        bool operator<=(const const_iterator& o) const { return i_ <= o.i_; }
        bool operator>=(const const_iterator& o) const { return i_ >= o.i_; }
    private:
        const ColumnView* v_ = nullptr;
        size_t i_ = 0;
    };
    ColumnView() = default;
    ColumnView(const Column& v) : wide_(v.data()), n_(v.size()) {}  // NOLINT: implicit, the kernels' own Columns
    ColumnView(const int64_t* p, size_t n) : wide_(p), n_(n) {}
    ColumnView(const int32_t* p, size_t n) : narrow_(p), n_(n) {}
    ColumnView(const uint8_t* p, size_t n) : bits_(p), n_(n) {}
    size_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    bool narrow() const { return wide_ == nullptr && n_ != 0; }
    int64_t operator[](size_t i) const {
        // A contiguous external array may begin at an odd byte offset.
        if (wide_) return load(wide_, i);
        if (narrow_) return load(narrow_, i);
        return bits_[i];
    }
    int64_t front() const { return (*this)[0]; }
    int64_t back() const { return (*this)[n_ - 1]; }
    const_iterator begin() const { return {this, 0}; }
    const_iterator end() const { return {this, n_}; }
    // The int64 elements in place; only for a wide view (an int32 one must be widened()).
    const int64_t* data() const {
        if (narrow()) throw std::logic_error("p5: an int32 column read as int64 memory; widen it");
        return wide_;
    }
    // An int64 copy (COUNTED in column_bytes_widened when the view is int32).
    Column widened() const {
        if (narrow()) column_bytes_widened.fetch_add(n_ * sizeof(int64_t), std::memory_order_relaxed);
        return Column(begin(), end());
    }
    // int64 memory to read: the view's own when wide, else `scratch` filled by widened().
    const int64_t* wide_data(Column& scratch) const {
        if (!narrow() && reinterpret_cast<uintptr_t>(wide_) % alignof(int64_t) == 0) return wide_;
        scratch = widened();
        return scratch.data();
    }
private:
    template<typename T>
    static T load(const T* data, size_t i) {
        T value;
        std::memcpy(&value, reinterpret_cast<const unsigned char*>(data) + i * sizeof(T), sizeof(T));
        return value;
    }
    const int64_t* wide_ = nullptr;
    const int32_t* narrow_ = nullptr;
    const uint8_t* bits_ = nullptr;
    size_t n_ = 0;
};

struct GraphResult {
    Column indptr, indices, labels, ptr, members, top_cell, top_level;
    int64_t groups = 0;
};
Column pairs_ptr(ColumnView a, ColumnView b, int64_t nodes);
void group_csr(ColumnView labels, int64_t groups, Column& ptr, Column& members);
Column segment(ColumnView ptr, ColumnView values, bool maximum, int64_t fill);
void dominators(ColumnView parent, ColumnView child, ColumnView level,
                int64_t root, Column& idom, Column& depth);
Column lca(ColumnView a, ColumnView b, ColumnView idom, ColumnView depth);
Column group_dominators(ColumnView ptr, ColumnView cells,
                        ColumnView idom, ColumnView depth);
Column combine_dominators(ColumnView gid, ColumnView cells, int64_t groups,
                          ColumnView idom, ColumnView depth);
GraphResult interaction_groups(ColumnView a, ColumnView b, int64_t nodes,
    ColumnView level, ColumnView cell, int64_t top, ColumnView cell_level,
    ColumnView idom, ColumnView depth, bool has_level, bool has_cell,
    bool has_cell_level, int threads);
struct SparseGraph {
    Column ptr, indices, data;
};
SparseGraph sparse_graph(ColumnView row, ColumnView col, int64_t nodes);
Column graph_depth(ColumnView child, ColumnView parent, int64_t nodes,
                   ColumnView roots);
Column ring_starts(ColumnView sizes);
// How many ring sizes ring_starts() has read in this process: a whole-layer
// prefix rebuilt per group or net shows as rings x groups, a prefix shared
// by a call as about the call's rings.
uint64_t ring_starts_read();
struct Rings { Column x, y, sizes, ids; };
Rings take_rings(ColumnView x, ColumnView y, ColumnView sizes,
                 ColumnView ids, int threads);
// Reuse ring_starts(sizes) across selections; only selected rings are visited.
Rings take_rings(ColumnView x, ColumnView y, ColumnView sizes,
                 ColumnView starts, std::span<const int64_t> ids, int threads);
Column ring_areas(ColumnView x, ColumnView y, ColumnView sizes, int threads);
Column rows_and_forks(ColumnView labels, ColumnView source, int64_t rows,
                      bool force, std::vector<uint8_t>& split);
Column first_ring_order(ColumnView roots, ColumnView new_roots, int64_t groups);
struct ExtensionResult { Column labels, remap; int64_t groups = 0; };
ExtensionResult extend_components(ColumnView old_dense, ColumnView old_bounds,
    int64_t old_nets, ColumnView sub, ColumnView sub_layers,
    ColumnView sub_starts, ColumnView new_counts, int threads);
Column sparse_rows(const SparseGraph& graph);
Column sparse_dense(const SparseGraph& graph, int64_t nodes);
SparseGraph sparse_compare(const SparseGraph& a, const SparseGraph& b);
struct NetGeometry { Rings rings; Column net, area, boundary; };
NetGeometry net_geometry(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView net, int64_t nets, bool perimeter, bool geometry, int threads);
// net_geometry for the nets `wanted` flags (one flag a net; empty = every
// net). Rings come out in net order, as net_geometry's do, so a flagged net's
// rings equal its rings in the whole layer's answer.
NetGeometry net_geometry_of(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView net, int64_t nets, ColumnView wanted, bool perimeter, bool geometry, int threads);
Column gather(ColumnView values, ColumnView indices);
Column net_remap(int64_t nets, const std::vector<Column>& groups, int threads);
Column nonzero(ColumnView values);
Column ring_order(ColumnView x, ColumnView y, ColumnView sizes, ColumnView frame);
Column net_remap_columns(int64_t nets, const std::vector<std::vector<Column>>& groups, int threads);
struct NamedColumn {
    std::span<const std::string> names;
    Column labels;

    // The caller keeps this immutable name column alive through name_remap.
    void borrow_names(const std::vector<std::string>& storage) noexcept { names = storage; }
};
struct NameRule { std::string cell; bool has_cell = false; std::vector<std::string> names; };
Column name_remap(int64_t nets, const std::vector<NamedColumn>& columns,
    const std::vector<NameRule>& implicit, const std::vector<NameRule>& explicit_rules,
    const std::string& top, int threads);
Rings text_markers(ColumnView x, ColumnView y);
std::vector<std::string> take_texts(const std::vector<std::string>& names, ColumnView source);
Column keep_rows(ColumnView skip);
Column carry_totals(ColumnView values, ColumnView remap, int64_t nets);
inline bool all_equal(ColumnView values, int64_t value) {
    for (auto item : values) if (item != value) return false;
    return true;
}
struct StackEdge { int64_t a = 0, b = 0; ColumnView first, second; };  // the binding's views, read in place
struct StackLabels { std::vector<Column> labels; int64_t groups = 0; };
inline StackLabels stack_components(ColumnView counts, const std::vector<StackEdge>& edges, int threads) {
    auto bounds = ring_starts(counts);
    if (bounds.back() >= 4294967295LL) throw std::length_error("nets: stack exceeds forest range");
    Column first, second;
    for (const auto& edge : edges) {
        if (edge.a < 0 || edge.b < 0 || static_cast<uint64_t>(edge.a) >= counts.size() || static_cast<uint64_t>(edge.b) >= counts.size() || edge.first.size() != edge.second.size())
            throw std::invalid_argument("nets: invalid layer pair or columns");
        for (size_t i = 0; i < edge.first.size(); ++i) {
            if (edge.first[i] < 0 || edge.first[i] >= counts[edge.a] || edge.second[i] < 0 || edge.second[i] >= counts[edge.b])
                throw std::invalid_argument("nets: pair row outside layer");
            first.push_back(bounds[edge.a] + edge.first[i]); second.push_back(bounds[edge.b] + edge.second[i]);
        }
    }
    Column dense(bounds.back()); StackLabels out;
    out.groups = connectivity::edge_components(dense.size(), first.data(), second.data(), first.size(), 0, false, true, threads, dense.data());
    for (size_t k = 0; k < counts.size(); ++k) out.labels.emplace_back(dense.begin() + bounds[k], dense.begin() + bounds[k + 1]);
    return out;
}
inline size_t unique_count(ColumnView view) {
    Column values(view.begin(), view.end());  // the sort's working copy (1.2.0's np.unique sorts a copy too)
    std::sort(values.begin(), values.end());
    return static_cast<size_t>(std::unique(values.begin(), values.end()) - values.begin());
}
}  // namespace davinci::port::p5
