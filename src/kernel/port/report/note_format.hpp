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
// An output's notes_format=: a printf-style line filled per written row.
//
// Every placeholder names its value, %(name)<flags><width>.<precision><conversion>, as
// Python's own %-formatting spells a named value: flags from "-+ #0", the conversions
// d i (a number written as its integer part), f F e E g G (a number) and s (text); %%
// is a percent sign. The binding resolves each name to a property column of the layer,
// the written row's position or a measure of its geometry; this file parses, measures
// and fills, one line per written row.
#include <cstdint>
#include <string>
#include <vector>

#include "port/p8/columns.hpp"

namespace davinci::port::report {

struct NotePlaceholder {
    std::string name;
    std::string text;       // the placeholder as written, for messages
    std::string flags;      // any of "-+ #0", in the order written
    int width = -1;         // -1: none
    int precision = -1;     // -1: none
    char conversion = 0;    // one of d i f F e E g G s
};

struct NoteFormat {
    std::vector<std::string> literals;          // placeholders.size() + 1 pieces of text
    std::vector<NotePlaceholder> placeholders;
};

// Where a placeholder's value comes from (the binding decides, per placeholder).
enum NoteSource : int { NumberProperty = 0, TextProperty = 1, Measured = 2, RowPosition = 3 };

// A written row's geometry measured in microns (the binding names them).
enum NoteMeasure : int { Left = 0, Bottom = 1, Right = 2, Top = 3, Area = 4, Length = 5, Distance = 6 };

// Throws std::invalid_argument naming the placeholder that is not well formed.
NoteFormat parse_note_format(const std::string& spec);

// The placeholders' names and their text as written (the conversion is its last
// character), in the order written.
void note_format_fields(const std::string& spec, std::vector<std::string>& names,
                        std::vector<std::string>& texts);

// One column per measure asked, one value per written row (NaN for a row without
// vertices). shape 0: polygons (x, y, starts, sizes: a row is the run of sizes[row]
// vertices from starts[row]); 1: edges (x1, y1, x2, y2); 2: edge pairs
// (a_x1, a_y1, a_x2, a_y2, b_x1, b_y1, b_x2, b_y2). dbu: database units per micron.
std::vector<std::vector<double>> note_measures(int shape, const std::vector<int>& measures,
                                               const std::vector<p8::Column>& columns, int64_t size,
                                               p8::Column rows, bool subset, int64_t dbu);

// One note per written row whose every named value is present (a property's text, a
// number that is not NaN); the other rows get none. Per placeholder: its source and
// its slot (the store's column, or the measured column). Writer buffers: text,
// note_off, item_off, kind.
p8::Buffers format_notes(const std::string& spec, const std::vector<int>& sources,
                         const std::vector<size_t>& slots,
                         const std::vector<std::vector<double>>& numbers,
                         const std::vector<std::vector<std::string>>& text,
                         const std::vector<std::vector<uint8_t>>& present, int64_t size,
                         const std::vector<std::vector<double>>& measured, p8::Column rows,
                         bool subset);

}  // namespace davinci::port::report
