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

#include "port/hier/frame_resolver.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <tuple>

namespace davinci::port::hier {

void FrameResolver::record(const davinci::hier::BentMergeStats& s) noexcept {
    const Counts increment{1, uint64_t(s.cells), uint64_t(s.items), uint64_t(s.passed),
                           uint64_t(s.formed), uint64_t(s.lifted), uint64_t(s.pairs_tested),
                           uint64_t(s.contacts), uint64_t(s.shape_pairs), uint64_t(s.roots),
                           uint64_t(s.candidates), uint64_t(s.edge_pairs), uint64_t(s.edge_visits)};
    std::transform(totals_.begin(), totals_.end(), increment.begin(), totals_.begin(), std::plus<>{});
}

bool FrameResolver::identity_cells(const int64_t* variants, const p8::Buffer& cells, p8::Column identities) {
    // Visit even the later cells on a mismatch. Invalid indices precede the frame refusal.
    return std::inner_product(cells.words.begin(), cells.words.begin() + cells.size, variants, true,
                              std::logical_and<>{}, [&](int64_t cell, int64_t variant) {
        return identities.integer(cell) == variant;
    });
}

bool FrameResolver::enough_copies(int64_t first, int64_t second, int64_t minimum) noexcept {
    return static_cast<__int128>(first) + second >= minimum;
}

bool FrameResolver::other_first(int64_t first_area, int64_t second_area,
                                int64_t first_copies, int64_t second_copies) noexcept {
    return std::tie(second_area, second_copies) < std::tie(first_area, first_copies);
}

bool FrameResolver::all_exact(const std::vector<uint8_t>& exact) noexcept {
    return std::all_of(exact.begin(), exact.end(), [](uint8_t value) { return value == 1; });
}

std::vector<uint32_t> FrameResolver::unsigned_counts(const int64_t* counts, int64_t rows) {
    if (!rows) return {};
    return std::vector<uint32_t>(counts, counts + rows);
}

std::vector<uint32_t> FrameResolver::cell_variants(const int64_t* identities, int64_t count,
                                                   const int64_t* cells, int64_t rows) {
    std::vector<uint32_t> variants(rows);
    if (rows) {
        std::transform(cells, cells + rows, variants.begin(), [&](int64_t cell) {
            if (cell < 0 || cell >= count) throw std::out_of_range("row outside column");
            return static_cast<uint32_t>(identities[cell]);
        });
    }
    return variants;
}

}  // namespace davinci::port::hier
