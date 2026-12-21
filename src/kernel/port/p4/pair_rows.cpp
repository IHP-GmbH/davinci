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

#include "port/p4/pair_rows.hpp"

#include "api/edge_set.hpp"
#include "bridge/pair_polygons.hpp"

#include <algorithm>
#include <stdexcept>

namespace davinci::port::p4 {

void PairStorage::assign(size_t index, p5::ColumnView column, bool int32_run) {
    if (int32_run && !column.narrow() && !std::all_of(column.begin(), column.end(), [](int64_t v) {
            return v >= INT32_MIN && v <= INT32_MAX;
        })) throw std::overflow_error("edge-pair coordinate exceeds int32");
    if (column.narrow() || int32_run) {
        narrow_[index].assign(column.begin(), column.end());
        wide_[index].clear();
    } else {
        wide_[index].assign(column.begin(), column.end());
        narrow_[index].clear();
    }
}

PairView PairStorage::view() const {
    PairView result;
    for (size_t i = 0; i < result.columns.size(); ++i) {
        result.columns[i] = narrow_[i].empty() ? p5::ColumnView(wide_[i])
            : p5::ColumnView(narrow_[i].data(), narrow_[i].size());
    }
    return result;
}

void PairStorage::append(const PairStorage& right) {
    const auto columns = right.view().columns;
    for (size_t i = 0; i < columns.size(); ++i) {
        const auto& col = columns[i];
        if (col.empty()) continue;
        if (col.narrow() && wide_[i].empty()) {
            narrow_[i].insert(narrow_[i].end(), col.begin(), col.end());
        } else {
            if (!narrow_[i].empty()) {
                wide_[i].assign(narrow_[i].begin(), narrow_[i].end());
                std::vector<int32_t>().swap(narrow_[i]);
            }
            wide_[i].insert(wide_[i].end(), col.begin(), col.end());
        }
    }
}

const std::vector<std::vector<int64_t>>* PairStorage::wide_columns(
        std::vector<std::vector<int64_t>>& scratch) const {
    if (std::none_of(narrow_.begin(), narrow_.end(), [](const auto& col) { return !col.empty(); })) {
        return &wide_;
    }
    const auto cols = view().columns;
    scratch.resize(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        scratch[i].assign(cols[i].begin(), cols[i].end());
    }
    return &scratch;
}

namespace {
size_t table_size(size_t count) {
    if (count > std::vector<int64_t>().max_size() / 8) {
        throw std::length_error("edge-pair table is too large");
    }
    return count * 8;
}

}  // namespace

std::vector<int64_t> PairView::packed() const {
    const size_t n = columns.front().size();
    std::vector<int64_t> result(table_size(n));
    if (n) {
        for (size_t c = 0; c < columns.size(); ++c) {
            std::copy(columns[c].begin(), columns[c].end(), result.data() + c * n);
        }
    }
    return result;
}

std::unique_ptr<api::EdgeSet> pair_edges(uint32_t key, const PairView& pairs) {
    const size_t n = pairs.columns.front().size();
    std::vector<int64_t> rows(table_size(n));
#pragma omp parallel for schedule(static) if(n >= 4096)
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < 8; ++c) {
            rows[r * 8 + c] = pairs.columns[c][r];
        }
    }
    return bridge::edge_set_from_rows(key, rows.data(), n * 2, true);
}

bool pair_rings(const PairView& pairs, int64_t enlargement, bridge::RingStream& rings) {
    std::array<std::vector<int64_t>, 8> scratch;
    const int64_t* ptrs[8];
    for (size_t c = 0; c < pairs.columns.size(); ++c) {
        const auto col = pairs.columns[c];
        if (col.narrow()) {
            scratch[c].resize(col.size());
            std::copy(col.begin(), col.end(), scratch[c].begin());
            ptrs[c] = scratch[c].data();
        } else {
            ptrs[c] = col.data();
        }
    }
    std::vector<uint8_t> keep;
    return bridge::pair_polygons(ptrs, pairs.columns.front().size(), enlargement,
                                 rings.x, rings.y, rings.sizes, keep);
}

bool rings_fit(const bridge::RingStream& rings, int64_t low, int64_t high) {
    const auto fits = [=](int64_t value) { return low <= value && value <= high; };
    return std::all_of(rings.x.begin(), rings.x.end(), fits)
        && std::all_of(rings.y.begin(), rings.y.end(), fits);
}

void narrow_ring(std::vector<int64_t>& source, std::vector<int32_t>& result) {
    result.assign(source.begin(), source.end());
    std::vector<int64_t>().swap(source);
}

template<typename T>
static void gather_pairs(const PairView& pairs, const std::vector<int64_t>& selected,
                         T* dest) {
    const size_t k = selected.size();
#pragma omp parallel for schedule(static) if(k >= 4096)
    for (size_t i = 0; i < k; ++i) {
        for (size_t c = 0; c < 8; ++c) {
            dest[c * k + i] = static_cast<T>(pairs.columns[c][selected[i]]);
        }
    }
}

void select_pairs(const int64_t* values, size_t count, const uint8_t* flags,
                  size_t flag_count, bool has_flags, bool boolean_flags,
                  const std::vector<int64_t>& selected,
                  bool wide, bridge::PairColumns& result, std::vector<uint8_t>& symmetric) {
    select_pairs(packed_pair_view(values, count), flags, flag_count, has_flags, boolean_flags,
                 selected, wide, result, symmetric);
}

void select_pairs(const PairView& pairs, const uint8_t* flags, size_t flag_count, bool has_flags,
                  bool boolean_flags, const std::vector<int64_t>& selected, bool wide,
                  bridge::PairColumns& result, std::vector<uint8_t>& symmetric) {
    result.allocate(selected.size(), wide);
    if (wide) {
        gather_pairs(pairs, selected, static_cast<int64_t*>(result.data()));
    } else {
        gather_pairs(pairs, selected, static_cast<int32_t*>(result.data()));
    }
    symmetric.resize(selected.size(), 0);
    if (has_flags && !selected.empty()) {
        // The scanner emits increasing row indices.
        if (static_cast<size_t>(selected.back()) >= flag_count) {
            throw std::out_of_range("Out of bounds on buffer access (axis 0)");
        }
        // An owner's public bool export was converted to uint8 before selection.
        // A foreign uint8 column already carried the bytes passed to the gather.
        std::transform(selected.begin(), selected.end(), symmetric.begin(), [=](int64_t row) {
            return boolean_flags ? static_cast<uint8_t>(flags[row] != 0) : flags[row];
        });
    }
}

}  // namespace davinci::port::p4
