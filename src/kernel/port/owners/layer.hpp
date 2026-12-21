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

#include "port/p8/columns.hpp"
#include "store_payload.hpp"

namespace davinci::port::owners {

struct RowWindow {
    bool ascending;
    int64_t first;
    int64_t last;
};

class LayerState {
public:
    // Slots may be unset on a route answer whose rows have not materialised.
    // Route facades share this flag store with the ordinary Layer descriptors.
    static LayerState hollow(int64_t number, int64_t type) noexcept {
        LayerState state;
        state.set(layer, number);
        state.set(datatype, type);
        state.set(raw, false);
        state.set(valid, true);
        state.set(merged_edges, false);
        state.set(split, false);
        return state;
    }
    static constexpr unsigned split_field() { return split; }
    static constexpr unsigned outline_field() { return outline; }
    bool pending_merge() const noexcept { return get(pending) != 0; }
    void pending_merge(bool value) noexcept { set(pending, value); }
    void default_flags() {
        constexpr unsigned defaults = (1u << valid) - (1u << raw);
        present_ |= defaults;
        flags_ &= ~defaults;
    }
    bool has(unsigned field) const { return present_ & (1u << field); }
    void clear(unsigned field) { present_ &= ~(1u << field); }
    void set(unsigned field, int64_t value) {
        present_ |= 1u << field;
        if (field < 2) numbers_[field] = value;
        else if (value) flags_ |= 1u << field;
        else flags_ &= ~(1u << field);
    }
    int64_t get(unsigned field) const {
        return field < 2 ? numbers_[field] : !!(flags_ & (1u << field));
    }
    static hierarchy::TypedSpan borrow(const std::shared_ptr<StoreColumn>& source);
    static p8::Buffers copy_vertices(p8::Column x, p8::Column y, p8::Column sizes, int width);
    static p8::Buffers metadata(p8::Column sizes);
    static p8::Buffers flat_columns(p8::Column sizes);
    static p8::Buffers selected_facts(p8::Column x, p8::Column y, p8::Column sizes, p8::Column rows);
    enum class Release { Error = -1, Defer, Keep, DropReference, DropOwner };
    static Release forget(bool kept, void* layer, int (*reference)(void*), int (*original)(void*));
    static p8::Buffers rectangle(const std::vector<int64_t>& corners, int type);
    static std::shared_ptr<p8::Buffer> promote(p8::Column mine, const p8::Column* record, bool shared);
    static p8::Buffers projected_pairs(const p4::PairPayload&, p8::Column rows, int coordinate_type);
    static std::vector<int64_t> vertex_rows(const int64_t* counts, int64_t size, int64_t low,
                                            bool bounded, int64_t high);
    static bool held_table(const p8::Column* columns, size_t count, bool pairs) noexcept;
    static RowWindow host_window(p8::Column rows);

private:
    enum Field : unsigned { layer, datatype, raw, clean, kept_view, merged_edges, deep_rows,
                            in_cells, resolved_edges, valid, pending, split, outline };
    int64_t numbers_[2]{};
    unsigned present_ = 0, flags_ = 0;
};

}  // namespace davinci::port::owners
