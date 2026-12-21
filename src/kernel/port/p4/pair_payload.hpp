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

#include "port/p4/pair_rows.hpp"

#include <cstdlib>
#include <memory>
#include <optional>

namespace davinci::port::p4 {

// Imported columns own their native vectors. A distance result can transfer its
// packed allocation directly. Both forms expose the same eight read-only spans.
class PairPayload {
public:
    void import_column(size_t index, p5::ColumnView column, size_t rows, bool narrow);
    void import_symmetry(const uint8_t* bytes, size_t count, size_t rows);
    void adopt(bridge::PairColumns& columns, std::vector<uint8_t>& flags);
    void copy_from(const PairPayload& source);
    void join(const PairPayload& left, const PairPayload& right);
    PairView view() const { return block_ ? spans_ : storage_.view(); }

    const std::vector<std::vector<int64_t>>* wide_columns(
        std::vector<std::vector<int64_t>>& scratch) const;
    template<typename T>
    void export_column(size_t index, T* out) const {
        if (!block_) return storage_.export_column(index, out);
        const auto& col = spans_.columns[index];
        std::copy(col.begin(), col.end(), out);
    }
    const void* packed_data() const { return block_.get(); }
    bool has_symmetric() const { return symmetry_.has_value(); }
    const uint8_t* symmetry_data() const { return symmetry_ ? symmetry_->data() : nullptr; }
    void export_symmetry(uint8_t* out) const;

private:
    PairStorage storage_;
    std::unique_ptr<void, decltype(&std::free)> block_{nullptr, std::free};
    PairView spans_;
    std::optional<std::vector<uint8_t>> symmetry_;
    void append_symmetry(std::vector<uint8_t>& out, size_t count) const;
};

}  // namespace davinci::port::p4
