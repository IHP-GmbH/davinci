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

#include "port/p2/reduction.hpp"
#include "machine/column_ops.hpp"
#include "port/ring_measures.hpp"
#include "port/stream/admission.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
namespace davinci::port::p2 {
namespace {
std::atomic<uint64_t> walks{0};
std::mutex group_mutex;
GroupCounts group_counts{};

template<class T, bool boolean = false>
void convert_property_numbers(p8::Column source, double* dest) {
    const auto* data = static_cast<const unsigned char*>(source.data);
    #pragma omp simd
    for (int64_t i = 0; i < source.size; ++i) {
        T value;
        std::memcpy(&value, data + i * source.stride, sizeof(T));
        if constexpr (boolean) dest[i] = value != 0;
        else dest[i] = static_cast<double>(value);
    }
}
}

uint64_t contributor_walks(bool reset) {
    return reset ? walks.exchange(0, std::memory_order_relaxed) : walks.load(std::memory_order_relaxed);
}

GroupCounts merge_group_work(bool reset) {
    const std::lock_guard lock(group_mutex);
    const auto snapshot = group_counts;
    if (reset) group_counts.fill(0);
    return snapshot;
}

std::unique_ptr<api::PolygonSet> merge_groups(api::PolygonSet& source, ContributorGroups& groups) {
    MergeGroupWork work;
    auto result = merge_with_groups(source, groups, work);
    const std::lock_guard lock(group_mutex);
    ++group_counts[0];
    group_counts[1] += work.clusters;
    group_counts[2] += work.shortcut;
    group_counts[3] += work.refined;
    group_counts[4] += work.refined_rows;
    return result;
}

ContributorGroups walk_contributors(api::PolygonSet& source, api::PolygonSet& result, bool component_last) {
    auto groups = component_last ? component_contributors(source, result) : contributors(source, result);
    walks.fetch_add(1, std::memory_order_relaxed);
    return groups;
}

void export_group_rows(const ContributorGroups& groups, int32_t* dest) noexcept {
    std::copy(groups.rows.begin(), groups.rows.end(), dest);
}

void export_property_numbers(p8::Column source, double* dest) {
    if (!source.size) return;
    if (source.type == p8::F64 && source.stride == sizeof(double)) {
        std::memcpy(dest, source.data, source.size * sizeof(double));
        return;
    }
    switch (source.type) {
        case p8::Bool: return convert_property_numbers<uint8_t, true>(source, dest);
        case p8::U8: return convert_property_numbers<uint8_t>(source, dest);
        case p8::I8: return convert_property_numbers<int8_t>(source, dest);
        case p8::U16: return convert_property_numbers<uint16_t>(source, dest);
        case p8::I16: return convert_property_numbers<int16_t>(source, dest);
        case p8::U32: return convert_property_numbers<uint32_t>(source, dest);
        case p8::I32: return convert_property_numbers<int32_t>(source, dest);
        case p8::U64: return convert_property_numbers<uint64_t>(source, dest);
        case p8::I64: return convert_property_numbers<int64_t>(source, dest);
        case p8::F64: return convert_property_numbers<double>(source, dest);
        default: throw std::invalid_argument("expected a one-dimensional numeric column");
    }
}

void reduce_property(const p8::NumericProps& source, size_t slot, bool textual, const ContributorGroups& groups,
                     p8::NumericProps& out, size_t dest) {
    std::vector<double> numbers;
    std::vector<std::string> words;
    std::vector<uint8_t> present;
    if (textual) {
        reduce_strings(source.text.at(slot), source.present.at(slot), groups.start, groups.rows, words, present);
    } else {
        numbers = reduce_numbers(source.numbers.at(slot), groups.start, groups.rows);
    }
    out.replace(dest, numbers, words, present, textual);
}

void reduce_properties(const p8::NumericProps& source, const ContributorGroups& groups, p8::NumericProps& out) {
    for (const auto& [name, slot] : source.ordered_items()) {
        reduce_property(source, slot, source.textual(slot), groups, out, out.ensure(name));
    }
}

std::vector<int64_t> ring_hole_counts(RowSpan x, RowSpan y, RowSpan sizes) {
    const auto rows = static_cast<int64_t>(sizes.size());
    // Reuse the row-identity buffer for the size snapshot. The scan consumes
    // exactly the sizes that passed validation even when a writable alias changes.
    std::vector<int64_t> ring_rows(sizes.begin(), sizes.end());
    if (!stream::tiles({ring_rows.data(), rows}, x.size(), y.size()))
        throw std::invalid_argument("row_hole_loops: sizes do not tile the vertices");
    if (x.empty()) return ring_rows;
    machine::math::ColumnOps ops;
    std::vector<int64_t> offsets(rows + 1);
    ops.exclusive_scan(ring_rows.data(), offsets.data(), rows);
    offsets.back() = static_cast<int64_t>(x.size());
    p8::sequence(ring_rows.data(), rows);
    return row_hole_loops(ops, x.data(), y.data(), offsets, ring_rows, rows);
}

std::vector<double> reduce_numbers(const std::vector<double>& values,
                                  const std::vector<int64_t>& start, const std::vector<int32_t>& rows) {
    const int64_t n=static_cast<int64_t>(start.size())-1;
    std::vector<double> output(static_cast<size_t>(std::max<int64_t>(n,0)),std::numeric_limits<double>::quiet_NaN());
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t g=0; g<n; ++g) {
        try {
            for (int64_t k=start[g]; k<start[g+1]; ++k) {
                const double value=values.at(static_cast<size_t>(rows[k]));
                if (!std::isnan(value) && (std::isnan(output[g]) || value>output[g])) output[g]=value;
            }
            if (std::isinf(output[g])) output[g]=std::numeric_limits<double>::quiet_NaN();
        } catch (...) {
#pragma omp critical(p2_number_error)
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return output;
}
void reduce_strings(const std::vector<std::string>& values,const std::vector<uint8_t>& present,
                    const std::vector<int64_t>& start, const std::vector<int32_t>& rows,
                    std::vector<std::string>& output,std::vector<uint8_t>& found) {
    const int64_t n=static_cast<int64_t>(start.size())-1;
    output.resize(static_cast<size_t>(std::max<int64_t>(n,0))); found.assign(output.size(),0);
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t g=0; g<n; ++g) {
        try {
            for (int64_t k=start[g]; k<start[g+1]; ++k) if (present.at(static_cast<size_t>(rows[k]))) {
                const auto& value=values.at(static_cast<size_t>(rows[k]));
                if (!found[g] || value>output[g]) { output[g]=value; found[g]=1; }
            }
        } catch (...) {
#pragma omp critical(p2_string_error)
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
}
}
