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
#include "port/p8/calibration.hpp"
#include "port/p4/expressions.hpp"

namespace davinci::port::p8 {

// Encode integer metadata in the exact representation consumed by the calibration policy.
std::vector<std::string> calibration_integers(Column input);
std::vector<int64_t> calibration_candidates(Column input);
std::string select_measurements(const FormatMeasurements& measurements, bool durable,
                                const std::string& rate, const std::string& tolerance);
p4::Column expression_numbers(Column source);
hierarchy::TypedSpan expression_truth_span(const p4::Column& value, int64_t rows);
void export_expression_bools(const p4::Column& value, uint8_t* output) noexcept;
int bind_expression_input(p4::Program& program, const std::string& key, const p4::Column& value);

// Normalize a native selector's answer; negative positions refuse, duplicates and disorder do not.
Buffers selection_rows(Column rows);
Buffers array_members(const std::vector<Column>& arrays);
// Columns: cell_of, angle, mag, mirror; singles: parent, child, id, dx, dy;
// arrays: cols, rows, x, y, csx, csy, rsx, rsy, parent, child, id.
Buffers bent_placements(const std::vector<Column>& variants, const std::vector<Column>& singles,
                        const std::vector<Column>& arrays, int64_t cells);
std::shared_ptr<Buffer> edge_windows(Column edges);
Buffers split_masks(Column sloped, Column near);
std::shared_ptr<Buffer> split_combine(Column swept, Column shared, Column merged);
std::shared_ptr<Buffer> wanted_rows(Column nets, Column wanted);
// Stable query CSR, sorted boxes and inverse permutation, validating row containment.
Buffers prepare_queries(Column rows, Column boxes, Column own);
// Exact nonnegative integer, decimal encoded at the binding boundary (no floating point).
std::string placed_points(Column offsets, Column points, Column copies);
}
