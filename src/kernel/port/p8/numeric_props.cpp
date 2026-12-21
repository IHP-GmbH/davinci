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
#include "port/p8/numeric_props.hpp"
#include "port/p8/notes.hpp"
#include "port/p8/payload_columns.hpp"
#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace davinci::port::p8 {

void NumericProps::reset(int64_t rows) {
    if (rows < 0) throw std::invalid_argument("negative property row count");
    *this = NumericProps{};
    rows_ = rows;
}

int64_t NumericProps::find(const std::string& name) const {
    const auto entry = names_.find(name);
    return entry == names_.end() ? -1 : static_cast<int64_t>(entry->second);
}

std::vector<std::string> NumericProps::keys() const {
    std::vector<std::string> keys;
    keys.reserve(names_.size());
    std::transform(names_.begin(), names_.end(), std::back_inserter(keys),
                   [](const auto& entry) { return entry.first; });
    return keys;
}

std::vector<std::pair<std::string, size_t>> NumericProps::ordered_items() const {
    return {names_.begin(), names_.end()};
}

std::vector<std::pair<std::string, size_t>> NumericProps::items() const {
    auto entries = ordered_items();
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
    });
    return entries;
}

void NumericProps::reserve_slot() {
    const size_t slot = kinds_.size();
    if (slot == kinds_.capacity() || slot == numbers.capacity() ||
        slot == text.capacity() || slot == present.capacity()) {
        const size_t capacity = slot + slot / 2 + 1;
        numbers.reserve(capacity);
        text.reserve(capacity);
        present.reserve(capacity);
        kinds_.reserve(capacity);
    }
}

size_t NumericProps::append_slot() {
    const size_t slot = kinds_.size();
    reserve_slot();
    numbers.emplace_back();
    text.emplace_back();
    present.emplace_back();
    kinds_.push_back(Vacant);
    return slot;
}

size_t NumericProps::ensure(const std::string& name) {
    auto [entry, inserted] = names_.try_emplace(name, kinds_.size());
    if (inserted) {
        try {
            append_slot();
        } catch (...) {
            names_.erase(entry);
            throw;
        }
    }
    return entry->second;
}

void NumericProps::replace(size_t slot, std::vector<double>& values, std::vector<std::string>& words,
                           std::vector<uint8_t>& valid, bool is_text) {
    auto& kind = kinds_.at(slot);
    if (kind == Vacant) ++active_;
    if (kind == Text) --text_count_;
    if (is_text) ++text_count_;
    kind = is_text ? Text : Number;
    numbers[slot].swap(values);
    text[slot].swap(words);
    present[slot].swap(valid);
}

void NumericProps::erase_slot(size_t slot) {
    auto& kind = kinds_.at(slot);
    if (kind == Vacant) return;
    if (kind == Text) --text_count_;
    --active_;
    kind = Vacant;
    std::vector<double>().swap(numbers[slot]);
    std::vector<std::string>().swap(text[slot]);
    std::vector<uint8_t>().swap(present[slot]);
}

void NumericProps::drop(const std::string& name) {
    const auto entry = names_.find(name);
    if (entry != names_.end()) {
        erase_slot(entry->second);
        names_.erase(entry);
    }
}

bool NumericProps::column_has_size(size_t slot) const {
    const auto count = static_cast<size_t>(rows_);
    return textual(slot) ? text[slot].size() == count && present[slot].size() == count
                         : numbers[slot].size() == count;
}

void NumericProps::check_column(size_t slot) const {
    if (!column_has_size(slot)) throw std::invalid_argument("property column length differs");
}

bool NumericProps::columns_exportable() const {
    return std::all_of(names_.begin(), names_.end(), [&](const auto& entry) {
        const auto slot = entry.second;
        return column_has_size(slot) && (!textual(slot) || valid_text(text[slot]));
    });
}

void NumericProps::check_borrowed_columns(std::vector<uint8_t>& types, size_t count) const {
    // A Python accessor can replace a column after the expression bound its
    // name and kind. Only the slots present at binding time are read.
    for (size_t slot = 0; slot < types.size(); ++slot) {
        if (types[slot] == 2) {
            types[slot] = 0;
        } else if (slot >= numbers.size() || (types[slot] ?
                   text[slot].size() < count || present[slot].size() < count :
                   numbers[slot].size() < count)) {
            throw std::invalid_argument("property column length differs");
        }
    }
}

void NumericProps::export_numbers(size_t slot, double* dest, size_t count) const {
    if (numbers.at(slot).size() != count) throw std::invalid_argument("property column length differs");
    if (count) std::memcpy(dest, numbers[slot].data(), count * sizeof(double));
}

void NumericProps::gather(Column rows, bool exact, NumericProps& out) const {
    gather_properties(numbers, text, present, rows_, rows,
                      out.numbers, out.text, out.present, exact);
    out.names_ = names_;
    out.kinds_ = kinds_;
    out.active_ = active_;
    out.text_count_ = text_count_;
    out.rows_ = rows.size;
}

bool NumericProps::concatenate(const NumericProps& right, NumericProps& out, std::string& conflict) const {
    auto left_it = names_.begin();
    auto right_it = right.names_.begin();
    while (left_it != names_.end() || right_it != right.names_.end()) {
        const bool take_left = left_it != names_.end() &&
                               (right_it == right.names_.end() || left_it->first <= right_it->first);
        const bool take_right = right_it != right.names_.end() &&
                                (left_it == names_.end() || right_it->first <= left_it->first);
        const auto& name = take_left ? left_it->first : right_it->first;
        const int64_t left_slot = take_left ? static_cast<int64_t>(left_it->second) : -1;
        const int64_t right_slot = take_right ? static_cast<int64_t>(right_it->second) : -1;
        if (take_left && take_right && textual(left_slot) != right.textual(right_slot)) {
            conflict = name;
            return false;
        }
        const bool is_text = take_left ? textual(left_slot) : right.textual(right_slot);
        concat_column(left_slot, right, right_slot, out, out.ensure(name), is_text);
        if (take_left) ++left_it;
        if (take_right) ++right_it;
    }
    return true;
}

void NumericProps::concat_column(int64_t left_slot, const NumericProps& right, int64_t right_slot,
                                 NumericProps& out, size_t dest, bool is_text) const {
    if (out.size() < rows_ || out.size() - rows_ != right.size())
        throw std::invalid_argument("property column length differs");
    std::vector<double> values;
    std::vector<std::string> words;
    std::vector<uint8_t> valid;
    if (is_text) {
        words.reserve(out.size());
        valid.reserve(out.size());
        append_text(words, valid, rows_, left_slot >= 0 ? &text.at(left_slot) : nullptr,
                    left_slot >= 0 ? &present.at(left_slot) : nullptr);
        append_text(words, valid, right.rows_, right_slot >= 0 ? &right.text.at(right_slot) : nullptr,
                    right_slot >= 0 ? &right.present.at(right_slot) : nullptr);
    } else {
        values.reserve(out.size());
        append_numbers(values, rows_, left_slot >= 0 ? &numbers.at(left_slot) : nullptr);
        append_numbers(values, right.rows_, right_slot >= 0 ? &right.numbers.at(right_slot) : nullptr);
    }
    out.replace(dest, values, words, valid, is_text);
}

void NumericProps::validate_groups(const int64_t* groups, size_t count, int64_t n_group) const {
    if (count != static_cast<size_t>(rows_) || n_group < 0)
        throw std::invalid_argument("invalid property groups");
    check_groups(groups, count, n_group);
}

void NumericProps::group_max(const int64_t* groups, size_t count, int64_t n_group, NumericProps& out) const {
    if (count != static_cast<size_t>(rows_) || n_group != out.size())
        throw std::invalid_argument("invalid property groups");
    for (const auto& [name, slot] : names_)
        reduce_column(slot, groups, out, out.ensure(name));
}

void NumericProps::reduce_column(size_t src, const int64_t* groups, NumericProps& out, size_t dest) const {
    std::vector<double> values;
    std::vector<std::string> words;
    std::vector<uint8_t> valid;
    const bool is_text = textual(src);
    if (is_text)
        max_text(text.at(src), present.at(src), groups, rows_, out.size(), words, valid);
    else
        max_numbers(numbers.at(src), groups, rows_, out.size(), values);
    out.replace(dest, values, words, valid, is_text);
}

void prepare_numbers(const double* values, const uint8_t* mask, size_t count,
                     std::vector<double>& out) {
    out.resize(count);
    if (mask) masked_numbers(values, mask, out);
    else if (count) std::memcpy(out.data(), values, count * sizeof(double));
}

void broadcast_number(double value, const uint8_t* mask, size_t count, std::vector<double>& out) {
    if (!mask) {
        out.assign(count, value);
        return;
    }
    out.resize(count);
    std::transform(mask, mask + count, out.begin(), [value](uint8_t live) {
        return live ? value : std::numeric_limits<double>::quiet_NaN();
    });
}

}  // namespace davinci::port::p8
