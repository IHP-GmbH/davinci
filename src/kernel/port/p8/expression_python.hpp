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
#include "port/p8/numeric_props_python.hpp"

#include <optional>

namespace davinci::port::p8 {

inline p4::Column import_expression_objects(PyObject* array, size_t count, bool mixed, bool object_format) {
    using namespace property_python;
    p4::Column out;
    out.text = true;
    out.strings.reserve(count);
    out.present.reserve(count);
    std::optional<ColumnBuffer> input;
    if (object_format && !input.emplace().acquire(array, count, false)) input.reset();

    std::ranges::for_each(std::views::iota(size_t{0}, count), [&](size_t row) {
        auto word = owned(input ? Py_NewRef(input->get(row)) : PySequence_GetItem(array, row));
        if (word.get() == Py_None) {
            out.missing();
        } else if (PyUnicode_CheckExact(word.get())) {
            Py_ssize_t length;
            const char* text = PyUnicode_AsUTF8AndSize(word.get(), &length);
            if (!text) python_error();
            out.utf8(text, length);
        } else if (PyUnicode_Check(word.get())) {
            // A user encoder may mutate its source. Subsequent reads use live
            // indices and retain both its encoding argument and exception.
            input.reset();
            auto data = owned(PyObject_CallMethod(word.get(), "encode", "s", "utf-8"));
            if (PyByteArray_Check(data.get())) {
                out.utf8(PyByteArray_AS_STRING(data.get()), PyByteArray_GET_SIZE(data.get()));
            } else {
                char* bytes;
                Py_ssize_t length;
                if (PyBytes_AsStringAndSize(data.get(), &bytes, &length) < 0) python_error();
                out.utf8(bytes, length);
            }
        } else if (mixed) {
            if (PyFloat_CheckExact(word.get())) {
                p4::object_number(out, PyFloat_AS_DOUBLE(word.get()));
            } else if (PyLong_CheckExact(word.get())) {
                const double n = PyLong_AsDouble(word.get());
                if (n == -1 && PyErr_Occurred()) python_error();
                p4::object_number(out, n);
            } else {
                input.reset();
                auto number = owned(PyNumber_Float(word.get()));
                p4::object_number(out, PyFloat_AS_DOUBLE(number.get()));
            }
        } else {
            throw std::invalid_argument("a string property contains an unsupported value");
        }
    });
    return out;
}

inline PyObject* expression_text_item(const p4::Column& value, size_t row) {
    using namespace property_python;
    const auto tag = value.present[row];
    if (!tag) return Py_NewRef(Py_None);
    if (tag == 2) return owned(PyFloat_FromDouble(value.numbers[row])).release();
    const auto& text = value.strings[row];
    return owned(PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), "strict")).release();
}

inline void export_expression_text(const p4::Column& value, PyObject* array) {
    using namespace property_python;
    ColumnBuffer out;
    const size_t count = value.size();
    const bool buffered = out.acquire(array, count, true);
    std::ranges::for_each(std::views::iota(size_t{0}, count), [&](size_t row) {
        auto item = owned(expression_text_item(value, row));
        if (buffered) out.set(row, std::move(item));
        else if (PySequence_SetItem(array, static_cast<Py_ssize_t>(row), item.get()) < 0) python_error();
    });
}

}  // namespace davinci::port::p8
