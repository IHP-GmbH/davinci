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
#include "port/arrays/labels.hpp"

#include "port/arrays/label_glob.hpp"
#include "../core/hierarchy/read_export.hpp"
#include "port/p8/numeric_props_python.hpp"

#include <algorithm>
#include <iterator>
#include <ranges>

namespace davinci::port::arrays {

void TextTable::select(p8::Column rows) {
    // Validate the entire gather at first read, even for a subsequent brace refusal.
    const auto ids = std::views::iota(int64_t{0}, rows.size);
    positions_.resize(rows.size);
    std::ranges::transform(ids, positions_.begin(), [&](auto i) {
        const auto row = rows.integer(i);
        if (row < 0 || static_cast<uint64_t>(row) >= words_->size())
            throw std::out_of_range("text row outside bounds");
        return row;
    });
    selected_ = true;
}

PyObject* TextTable::export_strings() const {
    if (!selected_) return hierarchy::export_read_strings(*words_);
    return hierarchy::export_list(positions_, [&](int64_t pos) {
        const auto& value = (*words_)[pos];
        return PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()), "replace");
    });
}

std::vector<int64_t> TextTable::matching(const std::string& pattern, bool glob) const {
    const auto ids = std::views::iota(int64_t{0}, static_cast<int64_t>(size()));
    std::vector<int64_t> rows;
    if (glob) {
        const Glob matcher(pattern);
        std::ranges::copy_if(ids, std::back_inserter(rows),
                             [&](auto i) { return matcher.matches(word(i)); });
    } else {
        std::ranges::copy_if(ids, std::back_inserter(rows),
                             [&](auto i) { return word(i) == pattern; });
    }
    return rows;
}

std::vector<int64_t> matching_export(PyObject* names, PyObject* pattern, PyObject* fnmatch,
                                     bool glob, bool discard) {
    using namespace p8::property_python;
    // An element can change the live iterable, raise during comparison or
    // return an object with its own truth conversion. Keep that order under the GIL.
    auto iterator = owned(PyObject_GetIter(names));
    auto method = glob ? owned(PyUnicode_InternFromString("fnmatchcase")) : Reference{};
    Reference word;
    std::vector<int64_t> rows;
    for (int64_t row = 0; auto* item = PyIter_Next(iterator.get()); ++row) {
        word.reset(item);
        if (discard && !glob && PyUnicode_CheckExact(item) && PyUnicode_CheckExact(pattern))
            continue;
        auto compared = owned(glob ? PyObject_CallMethodObjArgs(fnmatch, method.get(), item, pattern, nullptr)
                                   : PyObject_RichCompare(item, pattern, Py_EQ));
        const int hit = PyObject_IsTrue(compared.get());
        if (hit < 0) python_error();
        if (hit && !discard) rows.push_back(row);
    }
    if (PyErr_Occurred()) python_error();
    return rows;
}

}  // namespace davinci::port::arrays
