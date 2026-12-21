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

#include "port/p4/pair_payload.hpp"

#include <stdexcept>

namespace davinci::port::p4 {

namespace {
template<typename T>
void concatenate(std::vector<T>& dest, const p5::ColumnView& a, const p5::ColumnView& b) {
    dest.reserve(a.size() + b.size());
    dest.insert(dest.end(), a.begin(), a.end());
    dest.insert(dest.end(), b.begin(), b.end());
}
}  // namespace

void PairStorage::join(const PairView& left, const PairView& right) {
    for (size_t i = 0; i < left.columns.size(); ++i) {
        const auto& a = left.columns[i];
        const auto& b = right.columns[i];
        if ((a.empty() || a.narrow()) && (b.empty() || b.narrow())) {
            concatenate(narrow_[i], a, b);
        } else {
            concatenate(wide_[i], a, b);
        }
    }
}

void PairPayload::import_column(size_t index, p5::ColumnView column, size_t rows, bool narrow) {
    if (column.size() != rows) throw std::invalid_argument("edge-pair column length mismatch");
    storage_.assign(index, column, narrow);
}

void PairPayload::import_symmetry(const uint8_t* bytes, size_t count, size_t rows) {
    if (count != rows) throw std::invalid_argument("edge-pair symmetry length mismatch");
    auto& flags = symmetry_.emplace();
    if (count) flags.assign(bytes, bytes + count);
}

void PairPayload::adopt(bridge::PairColumns& columns, std::vector<uint8_t>& flags) {
    const size_t n = columns.rows();
    if (flags.size() != n) throw std::invalid_argument("edge-pair symmetry length mismatch");
    block_.reset(columns.release());
    if (n) {
        for (size_t i = 0; i < spans_.columns.size(); ++i) {
            spans_.columns[i] = columns.is_wide()
                ? p5::ColumnView(static_cast<const int64_t*>(block_.get()) + i * n, n)
                : p5::ColumnView(static_cast<const int32_t*>(block_.get()) + i * n, n);
        }
    }
    symmetry_.emplace().swap(flags);
}

const std::vector<std::vector<int64_t>>* PairPayload::wide_columns(
        std::vector<std::vector<int64_t>>& scratch) const {
    if (!block_) return storage_.wide_columns(scratch);
    scratch.resize(spans_.columns.size());
    for (size_t i = 0; i < spans_.columns.size(); ++i) {
        const auto& col = spans_.columns[i];
        scratch[i].assign(col.begin(), col.end());
    }
    return &scratch;
}

void PairPayload::export_symmetry(uint8_t* out) const {
    std::copy(symmetry_->begin(), symmetry_->end(), out);
}

void PairPayload::append_symmetry(std::vector<uint8_t>& out, size_t count) const {
    if (symmetry_) out.insert(out.end(), symmetry_->begin(), symmetry_->end());
    else out.insert(out.end(), count, 0);
}

void PairPayload::copy_from(const PairPayload& source) {
    storage_.join(source.view(), PairView{});
    if (source.symmetry_) {
        // Importing the public bool mask as uint8 normalizes each byte.
        const auto& mask = *source.symmetry_;
        auto& flags = symmetry_.emplace(mask.size());
        std::transform(mask.begin(), mask.end(), flags.begin(), [](uint8_t flag) {
            return static_cast<uint8_t>(flag != 0);
        });
    }
}

void PairPayload::join(const PairPayload& left, const PairPayload& right) {
    const auto a = left.view();
    const auto b = right.view();
    storage_.join(a, b);
    if (left.symmetry_ || right.symmetry_) {
        const size_t left_size = a.columns.front().size();
        const size_t right_size = b.columns.front().size();
        auto& flags = symmetry_.emplace();
        flags.reserve(left_size + right_size);
        left.append_symmetry(flags, left_size);
        right.append_symmetry(flags, right_size);
    }
}

}  // namespace davinci::port::p4
