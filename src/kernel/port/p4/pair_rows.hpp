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

#include "bridge/distance.hpp"
#include "bridge/rings.hpp"
#include "port/p5/graph.hpp"

#include <algorithm>
#include <array>

namespace davinci::port::p4 {

struct PairView {
    std::array<p5::ColumnView, 8> columns;
    std::vector<int64_t> packed() const;
};

inline PairView packed_pair_view(const int64_t* values, size_t n) {
    PairView pairs;
    if (n) {
        for (size_t c = 0; c < pairs.columns.size(); ++c)
            pairs.columns[c] = p5::ColumnView(values + c * n, n);
    }
    return pairs;
}

std::vector<int64_t> distance_rows(const PairView& pairs, int64_t lo, int64_t hi, bool negate);
void select_pairs(const PairView& pairs, const uint8_t* flags, size_t flag_count, bool has_flags,
                  bool boolean_flags, const std::vector<int64_t>& selected, bool wide,
                  bridge::PairColumns& result, std::vector<uint8_t>& symmetric);

class PairStorage {
public:
    void assign(size_t index, p5::ColumnView column, bool int32_run);
    PairView view() const;
    template<typename T>
    void export_column(size_t index, T* out) const {
        const auto col = view().columns[index];
        std::copy(col.begin(), col.end(), out);
    }
    void append(const PairStorage& right);
    void join(const PairView& left, const PairView& right);
    const std::vector<std::vector<int64_t>>* wide_columns(
        std::vector<std::vector<int64_t>>& scratch) const;
private:
    std::array<std::vector<int32_t>, 8> narrow_;
    std::vector<std::vector<int64_t>> wide_{8};
};

std::unique_ptr<api::EdgeSet> pair_edges(uint32_t key, const PairView& pairs);
bool pair_rings(const PairView& pairs, int64_t enlargement, bridge::RingStream& rings);
bool rings_fit(const bridge::RingStream& rings, int64_t low, int64_t high);
void narrow_ring(std::vector<int64_t>& source, std::vector<int32_t>& result);
void select_pairs(const int64_t* values, size_t count, const uint8_t* flags,
                  size_t flag_count, bool has_flags, bool boolean_flags,
                  const std::vector<int64_t>& selected,
                  bool wide, bridge::PairColumns& result, std::vector<uint8_t>& symmetric);

}  // namespace davinci::port::p4
