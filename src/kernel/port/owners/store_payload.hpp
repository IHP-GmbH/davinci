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

#include "../../../core/hierarchy/owner_view.hpp"

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace davinci::port::owners {

enum class RowSource { Polygon, Edge, Pair, Text, Unknown };

inline RowSource row_source(std::string_view name) noexcept {
    if (name == "polygon") return RowSource::Polygon;
    if (name == "edge") return RowSource::Edge;
    if (name == "edge_pair") return RowSource::Pair;
    if (name == "text") return RowSource::Text;
    return RowSource::Unknown;
}

// The compatibility exporter can be a slice of the producer's column. Store
// the exported shape and byte stride separately from the producer's pin.
struct StoreColumn {
    const void* data = nullptr;
    std::ptrdiff_t count = 0;
    std::ptrdiff_t width = 1;
    std::ptrdiff_t stride = 1;
    bool writable = true;
    // Set only for an imported allocation until it issues its first mutable array header.
    bool private_header = false;

    void bind(const hierarchy::CheckedView& view) {
        // The read slot already admitted this snapshot, including its native pin.
        view_ = view;
        data = view.data;
        count = static_cast<std::ptrdiff_t>(view.length);
        width = static_cast<std::ptrdiff_t>(view.width);
        stride = view.stride * width;
        writable = view.writable;
    }

    void inherit(const StoreColumn& parent) {
        view_ = parent.view_;
        allocation_ = parent.allocation_;
    }

    void own(std::shared_ptr<void> allocation) { allocation_ = std::move(allocation); }
    std::string format;

private:
    hierarchy::CheckedView view_;
    std::shared_ptr<void> allocation_;
};

enum class Stream { X, Y, Sizes, Offsets, Variants };
enum class TableKind { Polygon, Edge, Pair, Text };

// Each table uses its public fixed column order. Polygon has cell, count,
// ortho, ring; edge has polygon id and four endpoints; pair has eight
// endpoints and symmetry; text has cell, x and y.
struct StoredTable {
    explicit StoredTable(std::size_t count) : columns_(count) {}

    void set(std::size_t field, const std::shared_ptr<StoreColumn>& column) {
        columns_.at(field).store(column);
    }
    std::shared_ptr<StoreColumn> column(std::size_t field) const {
        return columns_.at(field).load();
    }
private:
    std::vector<std::atomic<std::shared_ptr<StoreColumn>>> columns_;
};

struct StoreIdentity {
    std::atomic<std::int64_t> number[3] = {};
    std::atomic<RowSource> source = RowSource::Unknown;
    void set_number(std::size_t i, std::int64_t n) { number[i] = n; }
    std::int64_t get_number(std::size_t i) const { return number[i]; }
    void set_source(RowSource rows) { source = rows; }
    RowSource get_source() const { return source; }
};

struct OriginFlag {
    std::atomic_bool value = false;
    std::atomic_bool dynamic = false;
};

struct StoredPayload {
    StoreIdentity identity;
    OriginFlag original;
    // The read pin retains the database whose promotion can replace this x.
    std::atomic<uintptr_t> x_width_domain = 0;
    std::atomic_bool deep_rows = false;
    std::atomic_bool edge_resolved = false;
    std::atomic_bool in_cells = false;

    void set_stream(Stream field, const std::shared_ptr<StoreColumn>& column) {
        streams_.at(static_cast<unsigned>(field)).store(column);
    }
    std::shared_ptr<StoreColumn> stream(Stream field) const {
        return streams_.at(static_cast<unsigned>(field)).load();
    }
    void set_table(TableKind kind, const std::shared_ptr<StoredTable>& table) {
        tables_.at(static_cast<unsigned>(kind)).store(table);
    }
    std::shared_ptr<StoredTable> table(TableKind kind) const {
        return tables_.at(static_cast<unsigned>(kind)).load();
    }

    // A missing stream or table requires the public object's own accessor,
    // including its original error for a missing or malformed payload.
    std::ptrdiff_t row_count() const {
        std::shared_ptr<StoreColumn> rows;
        const auto source = identity.get_source();
        if (source == RowSource::Polygon) {
            rows = stream(Stream::Sizes);
        } else if (source != RowSource::Unknown) {
            const auto kind = source == RowSource::Edge ? TableKind::Edge :
                source == RowSource::Pair ? TableKind::Pair : TableKind::Text;
            const auto owner = table(kind);
            if (owner) rows = owner->column(0);
        }
        return rows ? rows->count : -1;
    }
private:
    std::array<std::atomic<std::shared_ptr<StoreColumn>>, 5> streams_;
    std::array<std::atomic<std::shared_ptr<StoredTable>>, 4> tables_;
};

struct Reservation {
    std::int64_t count = 0;
    bool described = false;
    bool needs_build() const noexcept { return !described; }
    static bool forwards(std::string_view name) noexcept { return !name.starts_with("__"); }
};

} // namespace davinci::port::owners
