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

#include "hier/bent_merge.hpp"
#include "port/p8/columns.hpp"
#include <array>

namespace davinci::port::hier {

class FrameResolver {
public:
    // One entry for the call followed by the twelve public cluster counts.
    using Counts = std::array<uint64_t, 13>;
    void record(const davinci::hier::BentMergeStats& stats) noexcept;
    uint64_t count(size_t field) const noexcept { return totals_[field]; }

    static bool identity_cells(const int64_t* variants, const p8::Buffer& cells, p8::Column identities);
    static bool enough_copies(int64_t first, int64_t second, int64_t minimum) noexcept;
    static bool other_first(int64_t first_area, int64_t second_area,
                            int64_t first_copies, int64_t second_copies) noexcept;
    static bool all_exact(const std::vector<uint8_t>& exact) noexcept;
    static std::vector<uint32_t> unsigned_counts(const int64_t* counts, int64_t rows);
    static std::vector<uint32_t> cell_variants(const int64_t* identities, int64_t count,
                                               const int64_t* cells, int64_t rows);
private:
    Counts totals_{};
};

}  // namespace davinci::port::hier
