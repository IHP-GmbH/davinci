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

#include "port/p4/expressions.hpp"
#include "port/p8/preparation.hpp"

#include <map>
#include <string>

namespace davinci::port::p8 {

// A context's values, admitted once as native columns before a program binds.
// Binding reads these tables and the program's own locals only, so nothing a
// program names can change the rows or the skipped state while it binds.
struct ExpressionInputs {
    std::map<std::string, p4::Column> variables, scalars, shape;
    // Function name -> secondary name -> column. A secondary key is its UTF-8
    // name behind "s", or "n" for the one non-text key a call can spell (None).
    std::map<std::string, std::map<std::string, p4::Column>> keyed;
};

// Bind a free name to the first table holding it -- the program's locals, the
// variables, then the scalars -- as an input checked against the row count.
// False when none holds it: the caller tries the row properties next.
inline bool bind_name(p4::Program& program, const ExpressionInputs& inputs, const std::string& name) {
    if (const auto local = program.locals.find(name); local != program.locals.end()) {
        program.input(name, local->second);
        return true;
    }
    for (const auto* table : {&inputs.variables, &inputs.scalars}) {
        if (const auto found = table->find(name); found != table->end()) {
            program.input(name, found->second);
            return true;
        }
    }
    return false;
}

// Bind one admitted column of a table as the input node a program reads.
// False when the table does not hold it.
inline bool bind_table_input(p4::Program& program, const std::map<std::string, p4::Column>& table,
                             const std::string& key, const std::string& input, int& node) {
    const auto found = table.find(key);
    if (found == table.end()) return false;
    node = bind_expression_input(program, input, found->second);
    return true;
}

inline bool bind_keyed(p4::Program& program, const ExpressionInputs& inputs, const std::string& function,
                       const std::string& key, const std::string& input, int& node) {
    const auto table = inputs.keyed.find(function);
    return table != inputs.keyed.end() && bind_table_input(program, table->second, key, input, node);
}

inline bool bind_shape(p4::Program& program, const ExpressionInputs& inputs, const std::string& key,
                       const std::string& input, int& node) {
    return bind_table_input(program, inputs.shape, key, input, node);
}
}  // namespace davinci::port::p8
