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

#include "port/p8/columns.hpp"

#include <Python.h>
#include <cstdint>
#include <string>
#include <vector>

namespace davinci::port::arrays {

// The binding holds the admitted reader pin while this view is in use.
class TextTable {
public:
    void bind(const std::vector<std::string>& words) noexcept { words_ = &words; }
    void select(p8::Column rows);
    size_t size() const noexcept { return selected_ ? positions_.size() : words_->size(); }
    std::vector<int64_t> matching(const std::string& pattern, bool glob) const;
    PyObject* export_strings() const;

private:
    const std::vector<std::string>* words_ = nullptr;
    std::vector<int64_t> positions_;
    bool selected_ = false;
    const std::string& word(size_t row) const {
        return (*words_)[selected_ ? static_cast<size_t>(positions_[row]) : row];
    }
};

std::vector<int64_t> matching_export(PyObject* names, PyObject* pattern, PyObject* fnmatch,
                                     bool glob, bool discard);

}  // namespace davinci::port::arrays
