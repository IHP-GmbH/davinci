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

#include "placement_view.hpp"
#include "checks/parallel.hpp"
#include "port/p5/transforms.hpp"
#include "port/p7/frames.hpp"
#include "port/p7/rows.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <ranges>

namespace davinci::port::layout {
namespace {
struct Linear {
    double angle_degrees;
    double magnification;
    bool mirror;
};

template<class T>
TypedSpan pinned(const OwnerToken& token, Column column, bool writable) {
    const auto data = std::span(static_cast<const T*>(column.data), static_cast<size_t>(column.size));
    if (!writable) return TypedSpan::from_buffer(token, data);
    return TypedSpan::from_buffer(token, std::span(const_cast<T*>(data.data()), data.size()));
}
}

TypedSpan foreign_span(Column column, std::shared_ptr<void> allocation, bool writable) {
    auto owner = std::make_shared<Owned<std::shared_ptr<void>>>(std::move(allocation));
    const OwnerToken token(owner);
    switch (column.type) {
        case p8::I32: return pinned<int32_t>(token, column, writable);
        case p8::I64: return pinned<int64_t>(token, column, writable);
        case p8::U32: return pinned<uint32_t>(token, column, writable);
        case p8::U64: return pinned<uint64_t>(token, column, writable);
        case p8::I8: return pinned<int8_t>(token, column, writable);
        case p8::I16: return pinned<int16_t>(token, column, writable);
        case p8::U16: return pinned<uint16_t>(token, column, writable);
        case p8::U8: return pinned<uint8_t>(token, column, writable);
        case p8::F64: return pinned<double>(token, column, writable);
        case p8::Bool: return pinned<bool>(token, column, writable);
        default: throw std::invalid_argument("expected a one-dimensional numeric column");
    }
}

namespace {
Buffers matrix_entries(Column angle, Column mag, Column mirror, Column rows) {
    Buffers result;
    std::array<int64_t*, 4> output;
    for (auto& target : output) {
        result.push_back(std::make_shared<p8::Buffer>(rows.size, p8::F64));
        target = result.back()->words.data();
    }
    const int threads = checks::detail::threads_for(rows.size, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) if(threads > 1) schedule(static)
    for (int64_t i = 0; i < rows.size; ++i) {
        const int64_t row = rows.integer(i);
        const auto entries = p5::transform::entries(Linear{angle.real(row), mag.real(row),
                                                           static_cast<uint8_t>(mirror.integer(row)) != 0});
        for (size_t j = 0; j < entries.size(); ++j)
            std::memcpy(output[j] + i, &entries[j], sizeof(double));
    }
    return result;
}
}

Buffers variant_matrix(Column angle, Column mag, Column mirror, Column cell, int64_t cells) {
    auto result = p8::matrix_info(angle, mag, mirror, cell, cells);
    auto entries = matrix_entries(angle, mag, mirror, p8::buffer_column(*result[3]));
    result.insert(result.end(), entries.begin(), entries.end());
    return result;
}

bool identity_frames(Column cell, const p8::Buffer& identities, Column variants) {
    const auto rows = std::views::iota(int64_t{0}, variants.size);
    // Read every index even after a mismatch. matrix_info already checked every cell.
    return std::accumulate(rows.begin(), rows.end(), true, [&](bool equal, int64_t row) {
        const int64_t variant = variants.integer(row);
        const int64_t expected = identities.integer(cell.integer(variant));
        return equal && variant == expected;
    });
}

Buffers placements(const std::vector<Column>& table, Column cell, Column live, bool select,
                   bool lattice, bool host) {
    Buffers result;
    try {
        auto ref = p8::convert(table.at(0), p8::I64, live, select);
        auto parent = p8::convert(table.at(1), p8::I64, live, select);
        result = {ref, parent, p8::convert(cell, cell.type, p8::buffer_column(*ref), true),
                  p8::convert(cell, cell.type, p8::buffer_column(*parent), true)};
        for (size_t j = 2; j < table.size(); ++j) {
            const bool dimensions = lattice && (j == 4 || j == 5);
            result.push_back(p8::convert(table[j], dimensions ? p8::I64 : table[j].type, live, select));
        }
    } catch (const std::out_of_range&) {
        if (host) throw std::out_of_range("row outside column");
        throw;
    }
    return result;
}

namespace {
std::vector<Column> plan_columns(const std::vector<TypedSpan>& pins) {
    std::vector<Column> columns(pins.size());
    std::ranges::transform(pins, columns.begin(), [](const auto& pin) {
        return p8::admitted_column(admit(pin));
    });
    return columns;
}

std::vector<TypedSpan> plan_matrix(const std::vector<Column>& ct, int64_t cells, bool host) {
    std::vector<TypedSpan> result;
    if (host) {
        auto info = p7::variants(static_cast<const int64_t*>(ct[0].data),
                                 static_cast<const double*>(ct[1].data), static_cast<const double*>(ct[2].data),
                                 static_cast<const uint8_t*>(ct[3].data), ct[0].size, cells);
        result = {flags(std::move(info.exact)), own(std::move(info.quarter)), flags(std::move(info.mirror)),
                  own(std::move(info.nvid)), own(std::move(info.ident))};
    } else {
        for (auto& buffer : p8::matrix_info(ct[1], ct[2], ct[3], ct[0], cells))
            result.push_back(p8::buffer_span(buffer));
    }
    for (auto& buffer : matrix_entries(ct[1], ct[2], ct[3], p8::admitted_column(admit(result[3]))))
        result.push_back(p8::buffer_span(buffer));
    return result;
}
}

PlacementView::PlacementView(PlacementSnapshot snapshot, bool host) : source(std::move(snapshot)) {
    const auto ct = plan_columns(source.variants);
    matrix = plan_matrix(ct, source.cells, host);
    if (!host && source.overflow) throw std::overflow_error("placement multiplicity exceeds int64");
    const auto live = plan_columns(source.selected);
    const bool select = !live.empty();
    single = placements(plan_columns(source.single), ct[0], select ? live[0] : Column{}, select, false, host);
    lattice = placements(plan_columns(source.lattice), ct[0], select ? live[1] : Column{}, select, true, host);
    source.single.clear();
    source.lattice.clear();
    source.selected.clear();
}

TypedSpan ring_column(const TypedSpan& span, int type, const TypedSpan* picked, bool trim) {
    const auto view = admit(span);
    auto input = p8::admitted_column(view);
    if (trim && input.size) --input.size;
    if (!picked && !trim && input.type == type && view.stride == 1) return span;
    if (!picked && input.type == type && view.stride == 1) {
        auto retained = std::make_shared<CheckedView>(view);
        return foreign_span(input, std::move(retained), view.writable);
    }
    if (!picked && type == p8::I64 && view.stride == 1 && input.type == p8::U32 && input.size) {
        const auto* data = static_cast<const uint32_t*>(input.data);
        return own(std::vector<int64_t>(data, data + input.size));
    }
    const Column rows = picked ? p8::admitted_column(admit(*picked)) : Column{};
    try {
        return p8::buffer_span(p8::convert(input, type, rows, picked != nullptr));
    } catch (const std::out_of_range&) {
        throw std::invalid_argument("row index outside column");
    }
}

std::vector<TypedSpan> resolved_frames(const std::vector<TypedSpan>& rings, const TypedSpan& chosen,
                                       const TypedSpan& cells, int64_t gap, int64_t limit) {
    std::vector<CheckedView> fields;
    for (const auto& span : rings) fields.push_back(admit(span));
    const auto mask = admit(chosen), mapping = admit(cells);
    if (fields.size() != 5 || fields[0].kind != fields[1].kind ||
        (fields[0].kind != ColumnKind::Int32 && fields[0].kind != ColumnKind::Int64) ||
        fields[2].kind != ColumnKind::Int64 || fields[3].kind != ColumnKind::Int64 ||
        fields[4].kind != ColumnKind::UInt32 || mapping.kind != ColumnKind::Int64 ||
        mask.kind != ColumnKind::UInt8)
        throw std::invalid_argument("invalid placement column type");
    if (fields[0].length != fields[1].length) throw std::invalid_argument("frame coordinate dimensions or widths differ");
    if (fields[2].length != fields[3].length || fields[3].length != fields[4].length)
        throw std::invalid_argument("frame ring column counts differ");
    if (mapping.stride != 1 || mask.stride != 1 ||
        std::ranges::any_of(fields, [](const auto& v) { return v.stride != 1; }))
        throw std::invalid_argument("column is not contiguous");
    const auto owners = p8::convert(p8::admitted_column(fields[4]), p8::I64, {}, false);
    const p7::FrameView input{fields[0].data, fields[1].data,
        static_cast<const int64_t*>(fields[2].data), static_cast<const int64_t*>(fields[3].data),
        owners->words.data(), static_cast<int64_t>(fields[0].length),
        static_cast<int64_t>(fields[3].length), fields[0].kind == ColumnKind::Int64};
    auto merged = p7::resolve_frames(input, static_cast<const uint8_t*>(mask.data), mask.length,
                                     static_cast<const int64_t*>(mapping.data), mapping.length, gap, limit);
    if (!merged.changed) return {};
    return {input.wide ? own(std::move(merged.x)) : own(p7::narrow(merged.x)),
            input.wide ? own(std::move(merged.y)) : own(p7::narrow(merged.y)),
            own(std::move(merged.first)), own(std::move(merged.sizes)),
            own(cast_column<uint32_t>(merged.owner)), own(std::move(merged.hole))};
}
} // namespace davinci::port::layout
