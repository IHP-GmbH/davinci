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

#include "port/p8/numeric_props_python.hpp"

namespace davinci::port::p3 {

// External iterables can change their length in an encoder callback. Consume
// one element at a time with Python's iteration and bytes conversion semantics.
inline PyObject* import_label_strings(PyObject* labels, std::vector<std::string>& words) {
    using namespace p8::property_python;
    auto iterator = owned(PyObject_GetIter(labels));
    Reference value;
    while (auto* item = PyIter_Next(iterator.get())) {
        value.reset(item);
        words.emplace_back();
        encode(value.get(), words.back());
    }
    if (PyErr_Occurred()) python_error();
    // The final encoder stays alive through admission of the pattern.
    return value ? value.release() : Py_NewRef(Py_None);
}

}  // namespace davinci::port::p3
