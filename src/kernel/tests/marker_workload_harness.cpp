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

// Keep the real CPU check and ordering code; unused device selection is discarded.
#define main distance_order_tests_main
#include "distance_order_harness.cpp"
#undef main
#include "checks/lane/choice.cpp"
#include <iostream>

// Measure the actual third calibration workload, not the timing stand-in. O(edges + markers).
int main() {
    using namespace davinci::checks::lane;
    const auto dense = measure_space(2, false, false, 1, true);
    const auto edges = 65536 / calibration_divisor();
    const auto markers = dense.answer.size() / 8;
    assert(dense.answered && markers >= 4 * static_cast<std::size_t>(edges));
    std::cout << "dense calibration: edges=" << edges << " markers=" << markers
              << " markers_per_edge=" << double(markers) / edges << "\n";
}
