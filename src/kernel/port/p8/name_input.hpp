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

namespace davinci::port::p8 {

// The public interface first calls every encoder, then admits the resulting
// bytes. An encoder can return a mutable bytearray or raise a later error.
inline std::vector<std::string> encoded_names(PyObject* names) {
    using namespace property_python;
    auto iterator = owned(PyObject_GetIter(names));
    std::vector<Reference> encoded;
    while (auto* next = PyIter_Next(iterator.get())) {
        Reference value(next);
        encoded.push_back(owned(PyObject_CallMethod(value.get(), "encode", "s", "utf-8")));
    }
    if (PyErr_Occurred()) python_error();
    std::vector<std::string> result;
    result.reserve(encoded.size());
    std::ranges::transform(encoded, std::back_inserter(result), [](const Reference& value) {
        if (PyByteArray_Check(value.get()))
            return std::string(PyByteArray_AS_STRING(value.get()), PyByteArray_GET_SIZE(value.get()));
        char* bytes;
        Py_ssize_t length;
        if (PyBytes_AsStringAndSize(value.get(), &bytes, &length) < 0) python_error();
        return std::string(bytes, length);
    });
    return result;
}

} // namespace davinci::port::p8
