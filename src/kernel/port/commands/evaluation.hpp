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

#include "port/p3/expression.hpp"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace davinci::port::commands::evaluation {

// One parsed scalar-language node, flattened by the facade, children before their parents. Children are
// indices into the same vector. `tag` is the parser's node kind; `text` is the operator, name, literal or
// call name; for an attribute chain it is the dotted spelling and `shape_root` says the chain starts at the
// name 'shape'. `source` >= 0 marks a text with no strict UTF-8 form (an index into the facade's strings).
struct Syntax {
    std::string tag, text;
    double number = 0;
    std::vector<int> children;
    bool shape_root = false;
    int64_t source = -1;
};

// A scalar binding the facade resolved for one name.
struct Variable {
    bool textual = false;
    double number = 0;
    std::string text;
    int64_t source = -1;
};

// Lookup of a scalar binding by name: 0 when the name is not bound, 1 when `out` holds its value, and a
// negative value when the facade's conversion failed and left the error with it.
using Lookup = int (*)(void* context, const std::string& name, Variable& out);

// Outcome of a lowering.
constexpr int status_lowered = 0, status_refused = 1, status_lookup_failed = 2;

struct Lowered {
    int status = status_lowered;
    std::string message;                    // the refusal text
    std::vector<p3::ExprNode> code;         // instructions, children before parents
    std::vector<int64_t> sources;           // per instruction, the unencodable text it carries or -1
    int root = -1;
    int64_t unencodable = -1;               // the first such source in instruction order
};

// Lower the scalar syntax tree rooted at `root` to native instructions, resolving names against the
// bindings (a name bound by an earlier `var` instruction stays a name). Refusals come back in the result,
// in the order the walk meets them.
Lowered lower(const std::vector<Syntax>& syntax, int root, Lookup lookup, void* context);

// The slot of a shape measurement name in the fixed measurement table, or -1.
int measure_slot(const std::string& name);

// The rows a predicate keeps -- true and not skipped -- in ascending order. Both columns hold one byte per
// row; a skip mask of another length is refused.
std::vector<int64_t> predicate_rows(const uint8_t* truth, int64_t rows, const uint8_t* skipped, int64_t skips);

// Both halves of a split in one pass: the rows predicate_rows keeps, and every other row.
std::pair<std::vector<int64_t>, std::vector<int64_t>> split_rows(
    const uint8_t* truth, int64_t rows, const uint8_t* skipped, int64_t skips);

}
