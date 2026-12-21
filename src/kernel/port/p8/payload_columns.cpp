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
#include "port/p8/payload_columns.hpp"
#include "port/p8/notes.hpp"
#include "checks/parallel.hpp"

#include <algorithm>
#include <ranges>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace davinci::port::p8 {
namespace {
constexpr double absent = std::numeric_limits<double>::quiet_NaN();

template<class T>
void append(std::vector<T>& out, size_t size, const std::vector<T>* values, const T& missing) {
    if (values) {
        if (values->size() < size) throw std::invalid_argument("property column length differs");
        out.insert(out.end(), values->begin(), values->begin() + size);
    } else {
        out.insert(out.end(), size, missing);
    }
}

// A custom Python encoder may have supplied bytes that the public column
// would reject on export. In that case the binding runs the original decoder.
bool valid_utf8(std::string_view text) {
    for (size_t i = 0; i < text.size();) {
        const auto lead = static_cast<uint8_t>(text[i++]);
        if (lead < 0x80) continue;
        if (lead < 0xc2 || lead > 0xf4) return false;
        const size_t tail = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (tail > text.size() - i) return false;
        const auto second = static_cast<uint8_t>(text[i]);
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) return false;
        for (size_t end = i + tail; i < end; ++i)
            if ((static_cast<uint8_t>(text[i]) & 0xc0) != 0x80) return false;
    }
    return true;
}
}

Buffers tagged_store(const std::vector<std::string>& names, const std::vector<size_t>& slots,
                     const std::vector<int>& kinds, const std::vector<std::vector<double>>& numbers,
                     const std::vector<std::vector<std::string>>& text,
                     const std::vector<std::vector<uint8_t>>& present, int64_t size, Column rows, bool subset) {
    std::vector<Column> views(slots.size());
    std::transform(slots.begin(), slots.end(), views.begin(), [&](size_t pos) {
        const auto& values = numbers.at(pos);
        return Column{values.data(), static_cast<int64_t>(values.size()), sizeof(double), F64};
    });
    return tagged_notes(names, views, text, present, kinds, size, rows, subset, &slots);
}

void masked_numbers(const double* values, const uint8_t* mask, std::vector<double>& out) {
    Column input{values, static_cast<int64_t>(out.size()), sizeof(double), F64};
    const auto indices = std::views::iota(size_t{0}, out.size());
    std::ranges::transform(indices, out.begin(), [&](size_t i) { return mask[i] ? input.real(i) : absent; });
}

size_t next_invalid_text(const std::vector<std::string>& values, size_t first) {
    const auto bad = std::find_if_not(values.begin() + first, values.end(), valid_utf8);
    return static_cast<size_t>(bad - values.begin());
}

bool valid_text(const std::vector<std::string>& values) {
    return next_invalid_text(values, 0) == values.size();
}

void append_numbers(std::vector<double>& out, size_t count, const std::vector<double>* values) {
    append(out, count, values, absent);
}

void append_text(std::vector<std::string>& out, std::vector<uint8_t>& present, size_t count,
                 const std::vector<std::string>* text, const std::vector<uint8_t>* valid) {
    append(out, count, text, std::string{});
    append(present, count, valid, uint8_t{0});
}

void check_groups(const int64_t* groups, size_t count, int64_t n_group) {
    if (count && std::any_of(groups, groups + count, [=](auto group) {
        return group < 0 || group >= n_group;
    })) throw std::invalid_argument("property group out of range");
}

void max_numbers(const std::vector<double>& values, const int64_t* groups,
                 size_t count, size_t n_group, std::vector<double>& out) {
    out.assign(n_group, absent);
    if (values.size() < count) throw std::invalid_argument("property column length differs");
    // Strict comparison keeps the first signed zero in a tie.
    std::for_each_n(values.begin(), count, [&](double value) {
        double& prior = out.at(*groups++);
        if (!std::isnan(value) && (std::isnan(prior) || value > prior)) prior = value;
    });
    std::replace_if(out.begin(), out.end(), [](double v) { return std::isinf(v); }, absent);
}

void max_text(const std::vector<std::string>& values, const std::vector<uint8_t>& valid,
              const int64_t* groups, size_t count, size_t n_group,
              std::vector<std::string>& out, std::vector<uint8_t>& present) {
    if (values.size() < count || valid.size() < count)
        throw std::invalid_argument("property column length differs");
    std::vector<int64_t> winner(n_group, -1);
    size_t row = 0;
    std::for_each_n(valid.begin(), count, [&](uint8_t live) {
        auto& prior = winner.at(groups[row]);
        if (live && (prior < 0 || values[row] > values[prior])) prior = row;
        ++row;
    });
    out.resize(n_group);
    present.resize(n_group);
    std::transform(winner.begin(), winner.end(), present.begin(), [](auto i) { return i >= 0; });
    std::transform(winner.begin(), winner.end(), out.begin(), [&](auto i) {
        return i < 0 ? std::string{} : values[i];
    });
}

std::vector<int64_t> first_contributors(const std::vector<int64_t>& groups,
                                        const std::vector<int64_t>& labels) {
    std::vector<int64_t> first(groups.size(), -1);
    int64_t row = 0;
    std::for_each(groups.begin(), groups.end(), [&](int64_t group) {
        auto& slot = first.at(group);
        if (slot < 0) slot = row;
        ++row;
    });
    std::vector<int64_t> rows(labels.size());
    std::transform(labels.begin(), labels.end(), rows.begin(), [&](auto group) { return first.at(group); });
    return rows;
}

void import_numbers(Column values, std::vector<double>& out) {
    if (values.size != static_cast<int64_t>(out.size()))
        throw std::invalid_argument("property column length differs");
    if (values.type == F64 && values.stride == sizeof(double)) {
        if (!out.empty()) std::memcpy(out.data(), values.data, out.size() * sizeof(double));
        return;
    }
    const int threads = checks::detail::threads_for(values.size, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) if(threads > 1)
    for (int64_t i = 0; i < values.size; ++i) out[i] = values.real(i);
}
}
