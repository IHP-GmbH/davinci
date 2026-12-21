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
#include <map>
#include <utility>

namespace davinci::port::p8 {

// Slots stay stable across replacements and erases for the native expression
// and note kernels. A zero-length column still has a kind.
class NumericProps {
public:
    std::vector<std::vector<double>> numbers;
    std::vector<std::vector<std::string>> text;
    std::vector<std::vector<uint8_t>> present;

    void reset(int64_t rows);
    int64_t size() const { return rows_; }
    bool empty() const { return active_ == 0; }
    bool has_text() const { return text_count_ != 0; }
    bool columns_exportable() const;
    bool first_named_column_is_text() const { return !names_.empty() && textual(names_.begin()->second); }
    bool textual(size_t slot) const { return kinds_.at(slot) == Text; }
    int64_t find(const std::string& name) const;
    std::vector<std::string> keys() const;
    std::vector<std::pair<std::string, size_t>> ordered_items() const;
    std::vector<std::pair<std::string, size_t>> items() const;
    void check_borrowed_columns(std::vector<uint8_t>& types, size_t count) const;
    void release_names() { names_.clear(); }
    size_t ensure(const std::string& name);
    void reserve_slot();
    size_t append_slot();
    void replace(size_t slot, std::vector<double>& values, std::vector<std::string>& words,
                 std::vector<uint8_t>& valid, bool textual);
    void drop(const std::string& name);
    void erase_slot(size_t slot);
    void check_column(size_t slot) const;
    void export_numbers(size_t slot, double* dest, size_t count) const;
    void copy_to(NumericProps& out) const { out = *this; }
    void gather(Column rows, bool exact, NumericProps& out) const;
    bool concatenate(const NumericProps& right, NumericProps& out, std::string& conflict) const;
    void concat_column(int64_t left_slot, const NumericProps& right, int64_t right_slot,
                       NumericProps& out, size_t dest, bool is_text) const;
    void validate_groups(const int64_t* groups, size_t count, int64_t n_group) const;
    void group_max(const int64_t* groups, size_t count, int64_t n_group, NumericProps& out) const;
    void reduce_column(size_t src, const int64_t* groups, NumericProps& out, size_t dest) const;

private:
    bool column_has_size(size_t slot) const;
    enum Kind : uint8_t { Vacant, Number, Text };
    int64_t rows_ = 0;
    size_t active_ = 0, text_count_ = 0;
    std::map<std::string, size_t> names_;
    std::vector<Kind> kinds_;
};

void prepare_numbers(const double* values, const uint8_t* mask, size_t count,
                     std::vector<double>& out);
void broadcast_number(double value, const uint8_t* mask, size_t count, std::vector<double>& out);

}  // namespace davinci::port::p8
