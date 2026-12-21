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
#include "port/p8/numeric_props.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <ranges>
#include <stdexcept>

namespace davinci::port::p8 {
namespace property_python {

// Cython's C++ exception adapter propagates the error already set by CPython.
[[noreturn]] inline void python_error() {
    throw std::runtime_error("property conversion failed");
}

struct Decref {
    void operator()(PyObject* object) const { Py_DECREF(object); }
};
using Reference = std::unique_ptr<PyObject, Decref>;

inline Reference owned(PyObject* object) {
    if (!object) python_error();
    return Reference(object);
}

// Object buffers may be strided or unaligned. Foreign accessors and arrays
// with other formats use Python subscripting, including its error handling.
class ColumnBuffer {
    Py_buffer view_{};
public:
    ColumnBuffer() = default;
    ColumnBuffer(const ColumnBuffer&) = delete;
    ColumnBuffer& operator=(const ColumnBuffer&) = delete;
    ~ColumnBuffer() { if (view_.obj) PyBuffer_Release(&view_); }

    bool acquire(PyObject* array, size_t count, bool writing) {
        if (PyObject_GetBuffer(array, &view_, PyBUF_FORMAT | PyBUF_STRIDES) < 0) {
            if (PyErr_ExceptionMatches(PyExc_MemoryError)) python_error();
            PyErr_Clear();
            return false;
        }
        return view_.ndim == 1 && view_.strides && view_.shape &&
               view_.shape[0] == static_cast<Py_ssize_t>(count) &&
               view_.itemsize == sizeof(PyObject*) && view_.format &&
               std::strcmp(view_.format, "O") == 0 && (!writing || !view_.readonly) &&
               (!view_.suboffsets || view_.suboffsets[0] < 0);
    }

    void copy_numbers(const NumericProps& props, size_t slot, PyObject* array, Py_ssize_t count) {
        if (PyObject_GetBuffer(array, &view_, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0)
            python_error();
        if (view_.ndim != 1 || !view_.shape || view_.shape[0] != count ||
            view_.itemsize != sizeof(double) || !view_.format || std::strcmp(view_.format, "d") != 0)
            throw std::invalid_argument("property column length differs");
        props.export_numbers(slot, static_cast<double*>(view_.buf), static_cast<size_t>(count));
    }

    char* address(size_t row) const {
        return static_cast<char*>(view_.buf) + static_cast<Py_ssize_t>(row) * view_.strides[0];
    }
    PyObject* get(size_t row) const {
        PyObject* value;
        std::memcpy(&value, address(row), sizeof(value));
        return value ? value : Py_None;
    }
    void set(size_t row, Reference value) const {
        PyObject* previous;
        char* at = address(row);
        std::memcpy(&previous, at, sizeof(previous));
        PyObject* replacement = value.release();
        std::memcpy(at, &replacement, sizeof(replacement));
        Py_XDECREF(previous);
    }
};

inline void encode(PyObject* word, std::string& result) {
    Py_ssize_t length;
    if (PyUnicode_CheckExact(word) && PyUnicode_IS_ASCII(word)) {
        result.assign(reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(word)), PyUnicode_GET_LENGTH(word));
        return;
    }
    // Encode into temporary bytes so an imported non-ASCII string need
    // not retain a second representation on the caller's Python object.
    auto encoded = owned(PyUnicode_CheckExact(word) ? PyUnicode_AsUTF8String(word) :
                         PyObject_CallMethod(word, "encode", "s", "utf8"));
    if (PyByteArray_Check(encoded.get())) {
        result.assign(PyByteArray_AS_STRING(encoded.get()), PyByteArray_GET_SIZE(encoded.get()));
    } else {
        char* bytes;
        if (PyBytes_AsStringAndSize(encoded.get(), &bytes, &length) < 0) python_error();
        result.assign(bytes, length);
    }
}

inline Reference decode(const NumericProps& props, size_t slot, size_t row) {
    if (!props.present.at(slot).at(row)) return owned(Py_NewRef(Py_None));
    const auto& word = props.text.at(slot).at(row);
    return owned(PyUnicode_DecodeUTF8(word.data(), static_cast<Py_ssize_t>(word.size()), "strict"));
}

}  // namespace property_python

inline void encode_property(PyObject* column, bool scalar, bool direct_array, const uint8_t* mask,
                            size_t count, std::vector<std::string>& text, std::vector<uint8_t>& valid) {
    using namespace property_python;
    ColumnBuffer input;
    const bool buffered = !scalar && direct_array && input.acquire(column, count, false);
    const bool exact_scalar = scalar && PyUnicode_CheckExact(column);
    size_t first = count;
    text.resize(count);
    valid.assign(count, 0);
    std::ranges::for_each(std::views::iota(size_t{0}, count), [&](size_t row) {
        if (mask && !mask[row]) return;
        if (exact_scalar) {
            if (first == count) {
                encode(column, text[row]);
                first = row;
            } else {
                text[row] = text[first];
            }
        } else if (scalar || buffered) {
            PyObject* word = scalar ? column : input.get(row);
            if (word == Py_None) return;
            // An encoder can replace the object in the external array.
            Reference held(Py_NewRef(word));
            encode(held.get(), text[row]);
        } else {
            auto index = owned(PyLong_FromSize_t(row));
            // The caller's first lookup tests presence; the next supplies the encoder.
            if (owned(PyObject_GetItem(column, index.get())).get() == Py_None) return;
            auto word = owned(PyObject_GetItem(column, index.get()));
            encode(word.get(), text[row]);
        }
        valid[row] = 1;
    });
}

// Foreign carriers may expose a one-shot iterable. Consume it before
// checking its length, so an earlier encoder or iterator refusal is retained.
inline void import_property_words(PyObject* column, size_t count, std::vector<std::string>& words,
                                  std::vector<uint8_t>& valid) {
    using namespace property_python;
    auto iterator = owned(PyObject_GetIter(column));
    while (auto* item = PyIter_Next(iterator.get())) {
        Reference value(item);
        words.emplace_back();
        if (item != Py_None) encode(item, words.back());
        valid.push_back(item != Py_None);
    }
    if (PyErr_Occurred()) python_error();
    if (words.size() != count) throw std::invalid_argument("property column length differs");
}

inline void export_property_text(const NumericProps& props, size_t slot, PyObject* out, bool direct_array) {
    using namespace property_python;
    const auto count = static_cast<size_t>(props.size());
    ColumnBuffer output;
    const bool buffered = direct_array && output.acquire(out, count, true);
    props.check_column(slot);
    std::ranges::for_each(std::views::iota(size_t{0}, count), [&](size_t row) {
        auto word = decode(props, slot, row);
        if (buffered) {
            output.set(row, std::move(word));
        } else {
            auto index = owned(PyLong_FromSize_t(row));
            if (PyObject_SetItem(out, index.get(), word.get()) < 0) python_error();
        }
    });
}

inline PyObject* property_list(const NumericProps& props, size_t slot) {
    using namespace property_python;
    const auto count = static_cast<Py_ssize_t>(props.size());
    auto result = owned(PyList_New(count));
    if (props.size() != count) throw std::invalid_argument("property column length differs");
    props.check_column(slot);
    const bool textual = props.textual(slot);
    std::ranges::for_each(std::views::iota(size_t{0}, static_cast<size_t>(count)), [&](size_t row) {
        if (textual) {
            PyList_SET_ITEM(result.get(), row, decode(props, slot, row).release());
        } else {
            const double number = props.numbers.at(slot)[row];
            auto value = owned(std::isnan(number) ? Py_NewRef(Py_None) : PyFloat_FromDouble(number));
            PyList_SET_ITEM(result.get(), row, value.release());
        }
    });
    return result.release();
}

inline PyObject* export_properties(const NumericProps& props, int mode, PyObject* empty,
                                   PyObject* numeric_dtype, PyObject* text_dtype) {
    using namespace property_python;
    const auto schema = props.ordered_items();
    auto result = owned(PyDict_New());
    Reference number, string_kind;
    if (mode == 0) {
        number = owned(PyUnicode_InternFromString("number"));
        string_kind = owned(PyUnicode_InternFromString("string"));
    }
    std::for_each(schema.begin(), schema.end(), [&](const auto& entry) {
        const auto& [name, slot] = entry;
        auto key = owned(PyUnicode_DecodeUTF8(name.data(), static_cast<Py_ssize_t>(name.size()), "surrogatepass"));
        const bool textual = props.textual(slot);
        Reference value;
        if (mode == 0) {
            value = owned(Py_NewRef(textual ? string_kind.get() : number.get()));
        } else if (mode == 1) {
            props.check_column(slot);
            const auto count = static_cast<Py_ssize_t>(props.size());
            auto shape = owned(PyLong_FromSsize_t(count));
            value = owned(PyObject_CallFunctionObjArgs(empty, shape.get(), textual ? text_dtype : numeric_dtype, nullptr));
            if (props.size() != count || props.textual(slot) != textual)
                throw std::invalid_argument("property column length differs");
            if (textual) export_property_text(props, slot, value.get(), true);
            else ColumnBuffer{}.copy_numbers(props, slot, value.get(), count);
        } else {
            value = owned(property_list(props, slot));
        }
        if (PyDict_SetItem(result.get(), key.get(), value.get()) < 0) python_error();
    });
    return result.release();
}

// User-defined key protocols may raise or replace the input column on a
// lookup. Observe each external read at the same point as the grouped max.
inline void reduce_keyed_numbers(const NumericProps& source, PyObject* positions, PyObject* key,
                                 const int64_t* groups, size_t count, NumericProps& out, size_t dest) {
    const double absent = std::numeric_limits<double>::quiet_NaN();
    auto& result = out.numbers.at(dest);
    result.assign(out.size(), absent);
    size_t row = 0;
    if (count) std::for_each_n(groups, count, [&](int64_t group) {
        auto entry = property_python::owned(PyObject_GetItem(positions, key));
        const size_t slot = PyLong_AsSize_t(entry.get());
        if (slot == static_cast<size_t>(-1) && PyErr_Occurred()) property_python::python_error();
        const double value = source.numbers.at(slot).at(row++);
        double& prior = result.at(group);
        if (!std::isnan(value) && (std::isnan(prior) || value > prior)) prior = value;
    });
    std::replace_if(result.begin(), result.end(), [](double value) { return std::isinf(value); }, absent);
}
}  // namespace davinci::port::p8
