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

#include "port/owners/layer.hpp"

#include "checks/parallel.hpp"
#include "port/arrays/table.hpp"
#include "port/p4/pair_payload.hpp"
#include "port/p7/rows.hpp"

#include <algorithm>
#include <cstring>
#include <ranges>

namespace davinci::port::owners {

bool LayerState::held_table(const p8::Column* columns, size_t count, bool pairs) noexcept {
    if (pairs ? (count != 8 && count != 9) : count != 5) return false;
    const int coord = columns[pairs ? 0 : 1].type;
    if (coord != p8::I32 && coord != p8::I64) return false;
    for (size_t i = 0; i < count; ++i) {
        const int kind = !pairs && i == 0 ? p8::I64 : i == 8 ? p8::Bool : coord;
        const int width = kind == p8::I64 ? 8 : kind == p8::I32 ? 4 : 1;
        if (columns[i].type != kind || (columns[i].size > 1 && columns[i].stride != width))
            return false;
    }
    return true;
}

RowWindow LayerState::host_window(p8::Column rows) {
    if (!rows.size) return {true, 0, 0};
    // Admission has converted every accepted species to native int64.
    const auto read = [&](int64_t i) {
        int64_t value;
        std::memcpy(&value, static_cast<const char*>(rows.data) + i * rows.stride, sizeof(value));
        return value;
    };
    const auto pairs = std::views::iota(int64_t{1}, rows.size);
    const bool ascending = std::ranges::all_of(pairs, [&](int64_t i) { return read(i - 1) < read(i); });
    return {ascending, read(0), read(rows.size - 1)};
}

namespace {
template<typename T>
hierarchy::TypedSpan borrow_view(const std::shared_ptr<StoreColumn>& column) {
    static const hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 1};
    hierarchy::OwnerToken owner(std::shared_ptr<const hierarchy::OwnerGeneration>(column, &generation));
    const auto stride = column->stride / static_cast<std::ptrdiff_t>(sizeof(T));
    const auto count = static_cast<size_t>(column->count);
    auto* first = static_cast<const T*>(column->data);
    const auto step = stride < 0 ? size_t{0} - static_cast<size_t>(stride) : static_cast<size_t>(stride);
    if (count > 1 && step > ((PTRDIFF_MAX / sizeof(T)) - 1) / (count - 1))
        throw std::overflow_error("buffer size overflow");
    const size_t length = count ? (count - 1) * step + 1 : 0;
    if (count && stride < 0) first -= length - 1;
    if (column->writable)
        return hierarchy::TypedSpan::from_buffer(owner, std::span(const_cast<T*>(first), length), stride);
    return hierarchy::TypedSpan::from_buffer(owner, std::span(first, length), stride);
}
}

hierarchy::TypedSpan LayerState::borrow(const std::shared_ptr<StoreColumn>& column) {
    // Non-integral, zero and unaligned strides retain their public buffer adapter.
    switch (arrays::stored_view(*column).type) {
        case p8::I32: return borrow_view<int32_t>(column);
        case p8::I64: return borrow_view<int64_t>(column);
        case p8::U32: return borrow_view<uint32_t>(column);
        case p8::Bool: return borrow_view<bool>(column);
        case p8::U8: return borrow_view<uint8_t>(column);
        case p8::F64: return borrow_view<double>(column);
        case p8::U64: return borrow_view<uint64_t>(column);
        case p8::I8: return borrow_view<int8_t>(column);
        case p8::I16: return borrow_view<int16_t>(column);
        case p8::U16: return borrow_view<uint16_t>(column);
        default: throw std::invalid_argument("expected a one-dimensional numeric column");
    }
}

p8::Buffers LayerState::copy_vertices(p8::Column x, p8::Column y, p8::Column sizes, int width) {
    if (x.size != y.size) throw std::invalid_argument("ring columns must have equal lengths");
    int64_t total = 0;
    std::ranges::for_each(std::views::iota(int64_t{0}, sizes.size), [&](int64_t i) {
        const auto n = sizes.integer(i);
        if (n < 0 || n > x.size - total) throw std::invalid_argument("invalid ring size");
        total += n;
    });
    if (total != x.size) throw std::invalid_argument("ring sizes do not match vertices");
    const int kind = width == 32 ? p8::I32 : p8::I64;
    try {
        return {p8::convert(x, kind, {}, false), p8::convert(y, kind, {}, false),
                p8::convert(sizes, p8::I64, {}, false)};
    } catch (const std::overflow_error&) {
        throw std::overflow_error("generated coordinate leaves the run's 32-bit width");
    }
}

p8::Buffers LayerState::metadata(p8::Column sizes) {
    std::shared_ptr<p8::Buffer> offsets;
    try {
        offsets = p8::offsets(sizes);
    } catch (const std::overflow_error&) {
        throw std::overflow_error("generated coordinate leaves int64");
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("negative ring size");
    }
    try {
        return {offsets, p8::sequence(sizes.size, p8::U32, 0, false), p8::convert(sizes, p8::U32, {}, false)};
    } catch (const std::overflow_error&) {
        throw std::overflow_error("row metadata exceeds uint32");
    }
}

p8::Buffers LayerState::flat_columns(p8::Column sizes) {
    return {p8::convert(sizes, p8::U32, {}, false),
            p8::sequence(sizes.size, p8::U32, 0, false)};
}

p8::Buffers LayerState::selected_facts(p8::Column x, p8::Column y, p8::Column sizes, p8::Column rows) {
    const auto selected = p8::gather_rings(x, y, sizes, rows);
    return p8::polygon_facts(p8::buffer_column(*selected[0]), p8::buffer_column(*selected[1]),
                             p8::buffer_column(*selected[2]));
}

std::shared_ptr<p8::Buffer> LayerState::promote(p8::Column mine, const p8::Column* record, bool shared) {
    // A record already widened by a sibling supplies the very same allocation.
    if (!shared && record && record->type != p8::I32 && record->size == mine.size) return {};
    return p8::convert(mine, p8::I64, {}, false);
}

p8::Buffers LayerState::projected_pairs(const p4::PairPayload& owner, p8::Column rows, int coordinate_type) {
    const auto view = owner.view();
    const auto size = view.columns.front().size();
    std::vector<int64_t> selected(rows.size);
    std::ranges::transform(std::views::iota(int64_t{0}, rows.size), selected.begin(), [&](int64_t i) {
        const auto row = rows.integer(i);
        if (row < 0 || static_cast<size_t>(row) >= size) throw std::out_of_range("column row outside bounds");
        return row;
    });
    const int threads = checks::detail::threads_for(rows.size, 65536, omp_get_max_threads());
    p8::Buffers output;
    for (const auto& column : view.columns) {
        auto dst = std::make_shared<p8::Buffer>(rows.size, coordinate_type);
        const auto gather = [&](auto* out) {
            #pragma omp parallel for num_threads(threads) if(threads > 1) schedule(static)
            for (int64_t i = 0; i < rows.size; ++i) out[i] = column[selected[i]];
        };
        if (coordinate_type == p8::I32) gather(static_cast<int32_t*>(dst->data()));
        else gather(static_cast<int64_t*>(dst->data()));
        output.push_back(std::move(dst));
    }
    if (owner.has_symmetric()) {
        const p8::Column flags{owner.symmetry_data(), static_cast<int64_t>(size), 1, p8::Bool};
        const p8::Column positions{selected.data(), rows.size, 8, p8::I64};
        output.push_back(p8::convert(flags, p8::Bool, positions, true));
    }
    return output;
}

std::vector<int64_t> LayerState::vertex_rows(const int64_t* counts, int64_t size,
                                            int64_t low, bool bounded, int64_t high) {
    const auto mask = p7::window_mask(counts, size, true, low, bounded, high, true, false);
    return p5::nonzero(p5::ColumnView(mask.data(), mask.size()));
}

LayerState::Release LayerState::forget(bool kept, void* layer, int (*reference)(void*), int (*original)(void*)) {
    if (kept) return Release::Defer;
    const int ref = reference(layer);
    if (ref < 0) return Release::Error;
    if (ref) return Release::DropReference;
    const int read = original(layer);
    if (read < 0) return Release::Error;
    return read ? Release::Keep : Release::DropOwner;
}

p8::Buffers LayerState::rectangle(const std::vector<int64_t>& corners, int type) {
    auto columns = p8::box_ring(corners, type);
    const auto sizes = p8::buffer_column(*columns[2]);
    auto counts = p8::convert(sizes, p8::U32, {}, false);
    columns.push_back(p8::sequence(sizes.size, p8::U32, 0, false));
    columns.push_back(std::move(counts));
    return columns;
}

}  // namespace davinci::port::owners
