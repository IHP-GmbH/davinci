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

#include "port/commands/generate.hpp"

#include <cstring>
#include <vector>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <utility>

namespace davinci::port::commands {

int64_t top_variant(p8::Column ident, int64_t top) {
    const int64_t at = top < 0 ? top + ident.size : top;
    if (at < 0 || at >= ident.size)
        throw std::out_of_range("index " + std::to_string(top) + " is out of bounds for axis 0 with size "
                                + std::to_string(ident.size));
    return ident.integer(at);
}

namespace {
constexpr int64_t kTeamRows = 65536;

template <class T>
T load(const uint8_t* at) {
    T value;
    std::memcpy(&value, at, sizeof value);
    return value;
}

// Reject what integer() would throw on, serially, so no worker thread ever throws.
void admit(const p8::Column& column, bool wrap) {
    if (column.type == p8::F64) throw std::invalid_argument("expected an integer column");
    if (wrap || column.type != p8::U64) return;
    const auto* base = static_cast<const uint8_t*>(column.data);
    for (int64_t i = 0; i < column.size; ++i)
        if (load<uint64_t>(base + i * column.stride) > static_cast<uint64_t>(INT64_MAX))
            throw std::overflow_error("integer exceeds int64");
}

// One pass casting a column of type T to O, honouring the stride. Answers whether a value lies
// outside O's range (written cast; the caller decides); where every T fits O the test compiles away.
template <class T, class O>
bool cast_pass(const p8::Column& column, O* out) {
    const auto* base = static_cast<const uint8_t*>(column.data);
    const int64_t n = column.size, stride = column.stride;
    if (stride == static_cast<int64_t>(sizeof(T)) && std::is_same<T, O>::value) {
        if (n) std::memcpy(out, base, static_cast<size_t>(n) * sizeof(O));
        return false;
    }
    unsigned char outside = 0;
#pragma omp parallel for schedule(static) if (n > kTeamRows) reduction(| : outside)
    for (int64_t i = 0; i < n; ++i) {
        const T value = load<T>(base + i * stride);
        outside |= static_cast<unsigned char>(!std::in_range<O>(value));
        out[i] = static_cast<O>(value);
    }
    return outside != 0;
}

// The column's type is switched on once; the loop that follows has a fixed element type.
template <class O>
bool cast_column(const p8::Column& column, O* out) {
    switch (column.type) {
    case p8::Bool: case p8::U8: return cast_pass<uint8_t>(column, out);
    case p8::I8: return cast_pass<int8_t>(column, out);
    case p8::I16: return cast_pass<int16_t>(column, out);
    case p8::U16: return cast_pass<uint16_t>(column, out);
    case p8::I32: return cast_pass<int32_t>(column, out);
    case p8::U32: return cast_pass<uint32_t>(column, out);
    case p8::I64: return cast_pass<int64_t>(column, out);
    case p8::U64: return cast_pass<uint64_t>(column, out);
    default: throw std::invalid_argument("expected an integer column");
    }
}
}  // namespace

p8::Buffers attributed_columns(p8::Column sizes, p8::Column variants, p8::Column ident, int64_t top,
                               bool generated, bool cast_sizes, bool cast_variants) {
    if (!generated && variants.size != sizes.size) return {};
    const int64_t n = sizes.size;
    const int64_t fill = generated ? top_variant(ident, top) : 0;
    if (cast_sizes) admit(sizes, false);
    if (!generated && cast_variants) admit(variants, false);
    std::shared_ptr<p8::Buffer> counts, owners;
    if (cast_sizes) {
        counts = std::make_shared<p8::Buffer>(n, p8::I64);
        cast_column(sizes, static_cast<int64_t*>(counts->data()));
    }
    if (generated || cast_variants) {
        owners = std::make_shared<p8::Buffer>(n, p8::I64);
        auto* o = static_cast<int64_t*>(owners->data());
        if (generated) {
#pragma omp parallel for schedule(static) if (n > kTeamRows)
            for (int64_t i = 0; i < n; ++i) o[i] = fill;
        } else {
            cast_column(variants, o);
        }
    }
    return {counts, owners};
}

p8::Buffers owner_columns(p8::Column sizes, p8::Column variants, bool cast_sizes, bool cast_variants) {
    auto cast = [](const p8::Column& column, bool wanted, const char* name) -> std::shared_ptr<p8::Buffer> {
        if (!wanted) return nullptr;
        admit(column, true);
        auto out = std::make_shared<p8::Buffer>(column.size, p8::U32);
        if (cast_column(column, static_cast<uint32_t*>(out->data())))
            throw std::overflow_error(std::string(name) + " holds a value outside uint32");
        return out;
    };
    auto owners = cast(variants, cast_variants, "variants");
    return {owners, cast(sizes, cast_sizes, "sizes")};
}

namespace {
// One ring-parallel pass: edge j ends at vertex j and starts at the ring's previous vertex (its last, for
// the first). Coordinates keep the input's width.
template <class T>
p8::Buffers edge_pass(const p8::Column& x, const p8::Column& y, const std::vector<int64_t>& off,
                      const std::vector<int64_t>& owner, int type) {
    const int64_t total = x.size, rings = static_cast<int64_t>(owner.size());
    auto id = std::make_shared<p8::Buffer>(total, p8::I64);
    auto x1 = std::make_shared<p8::Buffer>(total, type), y1 = std::make_shared<p8::Buffer>(total, type);
    auto x2 = std::make_shared<p8::Buffer>(total, type), y2 = std::make_shared<p8::Buffer>(total, type);
    auto* o = static_cast<int64_t*>(id->data());
    auto* ax = static_cast<T*>(x1->data());
    auto* ay = static_cast<T*>(y1->data());
    auto* bx = static_cast<T*>(x2->data());
    auto* by = static_cast<T*>(y2->data());
    const auto* px = static_cast<const uint8_t*>(x.data);
    const auto* py = static_cast<const uint8_t*>(y.data);
#pragma omp parallel for schedule(dynamic, 256) if (total > kTeamRows)
    for (int64_t r = 0; r < rings; ++r) {
        const int64_t lo = off[r], hi = off[r + 1];
        for (int64_t j = lo; j < hi; ++j) {
            const int64_t from = j == lo ? hi - 1 : j - 1;
            o[j] = owner[r];
            ax[j] = load<T>(px + from * x.stride);
            ay[j] = load<T>(py + from * y.stride);
            bx[j] = load<T>(px + j * x.stride);
            by[j] = load<T>(py + j * y.stride);
        }
    }
    return {id, x1, y1, x2, y2};
}
}  // namespace

p8::Buffers drawn_edges(p8::Column x, p8::Column y, p8::Column sizes, p8::Column index_ref, bool has_ref) {
    // Every check and every integer() read happens serially, in the order of the rows, before the pass.
    const int64_t rings = sizes.size;
    std::vector<int64_t> off(static_cast<size_t>(rings) + 1, 0);
    int64_t sum = 0;
    for (int64_t r = 0; r < rings; ++r) {
        const int64_t n = sizes.integer(r);
        if (n < 0) throw std::invalid_argument("negative polygon size");
        if (n > INT64_MAX - sum) throw std::overflow_error("vertex count overflow");
        sum += n;
        off[r + 1] = sum;
    }
    if (x.size != y.size) throw std::invalid_argument("column lengths differ");
    if ((x.type != p8::I32 && x.type != p8::I64) || x.type != y.type)
        throw std::invalid_argument("coordinates must share int32 or int64");
    if (sum != x.size) throw std::invalid_argument("invalid polygon offsets");
    std::vector<int64_t> owner(static_cast<size_t>(rings));
    for (int64_t r = 0; r < rings; ++r)
        owner[r] = has_ref ? (off[r + 1] > off[r] ? index_ref.integer(r) : 0) : r;
    return x.type == p8::I32 ? edge_pass<int32_t>(x, y, off, owner, p8::I32)
                             : edge_pass<int64_t>(x, y, off, owner, p8::I64);
}

}  // namespace davinci::port::commands
