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
#include "port/p2/expression.hpp"
#include "port/p8/numeric_props_python.hpp"
#include <optional>

namespace davinci::port::p2 {

// Only external object arrays need the interpreter. Keep each admitted atom
// alive across its conversion, which may replace the caller's array element.
inline void variable_objects(ExpressionColumn& out, PyObject* values, PyObject* initial, PyObject* numeric_types,
                             size_t count, bool scalar, bool unicode) {
    using namespace p8::property_python;
    out.text_kind = true;
    out.text_numeric = unicode;
    out.numbers.resize(count);
    out.strings.resize(count);
    out.present.resize(count);
    if (!count) return;
    std::optional<ColumnBuffer> buffer;
    if (!scalar && !buffer.emplace().acquire(values, count, false)) buffer.reset();
    bool recheck_rank = false;
    auto import = [&](size_t row) {
        bool use_initial = scalar;
        if (recheck_rank) {
            auto ndim = owned(PyObject_GetAttrString(values, "ndim"));
            const long rank = PyLong_AsLong(ndim.get());
            if (rank == -1 && PyErr_Occurred()) python_error();
            use_initial = rank == 0;
        }
        Reference item;
        if (use_initial) item = owned(Py_NewRef(initial));
        else if (buffer) item = owned(Py_NewRef(buffer->get(row)));
        else item = owned(PySequence_GetItem(values, static_cast<Py_ssize_t>(row)));
        if (item.get() == Py_None) return;
        // An external encoder or numeric conversion can reshape or retype
        // its array. Later rows must observe that new indexing protocol.
        if (!(PyUnicode_CheckExact(item.get()) || PyLong_CheckExact(item.get()) ||
              PyFloat_CheckExact(item.get()) || PyBool_Check(item.get()))) {
            buffer.reset();
            recheck_rank = true;
        }
        if (PyUnicode_Check(item.get())) {
            encode(item.get(), out.strings[row]);
            out.present[row] = 1;
        } else {
            const int numeric = PyObject_IsInstance(item.get(), numeric_types);
            if (numeric < 0) python_error();
            if (!numeric) {
                PyErr_SetString(PyExc_TypeError, "an expression variable contains unsupported objects");
                python_error();
            }
            auto number = owned(PyNumber_Float(item.get()));
            out.numbers[row] = PyFloat_AS_DOUBLE(number.get());
            out.present[row] = 2;
        }
    };
    if (scalar && (initial == Py_None || PyUnicode_CheckExact(initial) || PyLong_CheckExact(initial) ||
                   PyBool_Check(initial) || PyFloat_CheckExact(initial))) {
        import(0);
        std::fill(out.numbers.begin() + 1, out.numbers.end(), out.numbers[0]);
        std::fill(out.strings.begin() + 1, out.strings.end(), out.strings[0]);
        std::fill(out.present.begin() + 1, out.present.end(), out.present[0]);
    } else {
        std::ranges::for_each(std::views::iota(size_t{0}, count), import);
    }
}

}  // namespace davinci::port::p2
