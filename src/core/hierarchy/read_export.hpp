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

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace davinci::hierarchy {

// The Python API requests a fresh list. Fill slots in order under the GIL and
// release already exported values if allocating a later item fails.
template<class T, class Encode>
PyObject* export_list(const std::vector<T>& values, Encode encode) {
    auto* result = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (!result) return nullptr;
    Py_ssize_t position = 0;
    std::for_each(values.begin(), values.end(), [&](const T& value) {
        if (!result) return;
        if (PyObject* item = encode(value)) {
            PyList_SET_ITEM(result, position++, item);
        } else {
            Py_CLEAR(result);
        }
    });
    return result;
}

inline PyObject* export_layer_keys(const std::vector<uint32_t>& keys) {
    return export_list(keys, [](uint32_t key) {
        return Py_BuildValue("(II)", key >> 16, key & 0xffffu);
    });
}

inline PyObject* export_read_strings(const std::vector<std::string>& words) {
    return export_list(words, [](const std::string& word) {
        return PyUnicode_DecodeUTF8(word.data(), static_cast<Py_ssize_t>(word.size()), "replace");
    });
}

} // namespace davinci::hierarchy
