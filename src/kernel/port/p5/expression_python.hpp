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
#include "port/p5/expression.hpp"
#include "port/stream/result_column.hpp"
#include "../core/hierarchy/read_export.hpp"
#include "port/p8/numeric_props_python.hpp"

namespace davinci::port::p5 {

// Common Python integer sequences can be admitted directly into their final
// storage. Foreign scalars and wider integers use the public dtype inference.
inline bool integer_sequence(PyObject* values, hierarchy::TypedSpan& result) {
    const auto n = PySequence_Fast_GET_SIZE(values);  // exact list or tuple
    auto** items = PySequence_Fast_ITEMS(values);
    if (n && std::all_of(items, items + n, [](auto* item) { return PyBool_Check(item); })) {
        std::vector<uint8_t> flags(n);
        std::transform(items, items + n, flags.begin(), [](auto* item) { return item == Py_True; });
        result = stream::take_mask(flags);
        return true;
    }
    std::vector<int64_t> words;
    if (n) {
        if (!std::all_of(items, items + n, [](auto* item) { return PyLong_CheckExact(item) || PyBool_Check(item); }))
            return false;
        words.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            int overflow = 0;
            auto value = PyLong_AsLongLongAndOverflow(items[i], &overflow);
            if (overflow) return false;
            words.push_back(value);
        }
    }
    result = stream::take_result(words);
    return true;
}

// External names use str(value) and the default UTF-8 encoder in iteration order.
inline std::vector<std::string> import_names(PyObject* iterable) {
    using namespace p8::property_python;
    std::vector<std::string> names;
    auto iterator = owned(PyObject_GetIter(iterable));
    Reference value;
    while (auto* item = PyIter_Next(iterator.get())) {
        value.reset(item);
        auto word = owned(PyObject_Str(item));
        auto bytes = owned(PyUnicode_AsUTF8String(word.get()));
        names.emplace_back(PyBytes_AS_STRING(bytes.get()), PyBytes_GET_SIZE(bytes.get()));
    }
    if (PyErr_Occurred()) python_error();
    return names;
}

inline PyObject* export_names(const std::vector<std::string>& names) {
    return hierarchy::export_list(names, [](const std::string& word) {
        return PyUnicode_DecodeUTF8(word.data(), static_cast<Py_ssize_t>(word.size()), "strict");
    });
}

// Text and mixed values become Python objects only at a public export.
inline void export_expression_objects(const Value& value, PyObject* array, bool direct) {
    using namespace p8::property_python;
    const size_t count = value.textual ? value.strings.size() : value.numbers.size();
    ColumnBuffer output;
    const bool buffered = direct && output.acquire(array, count, true);
    std::ranges::for_each(std::views::iota(size_t{0}, count), [&](size_t row) {
        Reference item;
        if (value.textual || value.string_mask[row]) {
            const auto& word = value.strings[row];
            item = owned(PyUnicode_DecodeUTF8(word.data(), static_cast<Py_ssize_t>(word.size()), "strict"));
        } else {
            item = owned(PyFloat_FromDouble(value.numbers[row]));
        }
        if (buffered) {
            output.set(row, std::move(item));
        } else {
            auto index = owned(PyLong_FromSize_t(row));
            if (PyObject_SetItem(array, index.get(), item.get()) < 0) python_error();
        }
    });
}

// Both buffers have already passed object[:] admission. Keep each selected
// object alive while replacing the target reference, including repeated rows.
inline void gather_property_objects(PyObject* values, ColumnView mask, ColumnView ids, PyObject* result) {
    using namespace p8::property_python;
    ColumnBuffer input, output;
    if (!input.acquire(values, mask.size(), false) || !output.acquire(result, ids.size(), true))
        throw std::invalid_argument("property: object buffer length differs");
    std::ranges::for_each(std::views::iota(size_t{0}, ids.size()), [&](size_t i) {
        const auto row = static_cast<size_t>(ids[i]);
        output.set(i, owned(Py_NewRef(mask[row] ? input.get(row) : Py_None)));
    });
}
}  // namespace davinci::port::p5
