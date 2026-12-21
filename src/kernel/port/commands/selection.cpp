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

#include "port/commands/selection.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace davinci::port::commands {

namespace {
constexpr int64_t kTeamEdges = 65536;
constexpr int64_t kChunkEdges = 16384;

template <class S>
S load(const uint8_t* at) {
    S value;
    std::memcpy(&value, at, sizeof value);
    return value;
}

// One pass over equal chunks of edges, so a single huge ring is shared among the threads. Each chunk finds
// its first ring once and walks forward past empty rings.
template <class S, class T>
p8::Buffers boundary_pass(const p8::Column& x, const p8::Column& y, const std::vector<int64_t>& off, int type) {
    const int64_t total = x.size;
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
    const int64_t chunks = (total + kChunkEdges - 1) / kChunkEdges;
#pragma omp parallel for schedule(static) if (total > kTeamEdges)
    for (int64_t c = 0; c < chunks; ++c) {
        const int64_t lo = c * kChunkEdges, hi = std::min(total, lo + kChunkEdges);
        int64_t ring = static_cast<int64_t>(std::upper_bound(off.begin(), off.end(), lo) - off.begin()) - 1;
        for (int64_t j = lo; j < hi; ++j) {
            while (j >= off[ring + 1]) ++ring;
            const int64_t from = j == off[ring] ? off[ring + 1] - 1 : j - 1;
            o[j] = j;
            ax[j] = static_cast<T>(load<S>(px + from * x.stride));
            ay[j] = static_cast<T>(load<S>(py + from * y.stride));
            bx[j] = static_cast<T>(load<S>(px + j * x.stride));
            by[j] = static_cast<T>(load<S>(py + j * y.stride));
        }
    }
    return {id, x1, y1, x2, y2};
}

template <class S>
p8::Buffers boundary_to(const p8::Column& x, const p8::Column& y, const std::vector<int64_t>& off, bool narrow) {
    return narrow ? boundary_pass<S, int32_t>(x, y, off, p8::I32) : boundary_pass<S, int64_t>(x, y, off, p8::I64);
}

template <class S>
bool all_equal(const p8::Column& c, int64_t value) {
    const auto* base = static_cast<const uint8_t*>(c.data);
    int equal = 1;
#pragma omp parallel for schedule(static) reduction(& : equal) if (c.size > kTeamEdges)
    for (int64_t r = 0; r < c.size; ++r) equal &= load<S>(base + r * c.stride) == static_cast<S>(value);
    return equal != 0;
}

// Whether every item of an integer column equals `value`, which came from an item of an integer column.
bool column_equals(const p8::Column& c, int64_t value) {
    switch (c.type) {
        case p8::Bool: case p8::U8: return value >= 0 && value <= UINT8_MAX && all_equal<uint8_t>(c, value);
        case p8::I8: return value >= INT8_MIN && value <= INT8_MAX && all_equal<int8_t>(c, value);
        case p8::I16: return value >= INT16_MIN && value <= INT16_MAX && all_equal<int16_t>(c, value);
        case p8::U16: return value >= 0 && value <= UINT16_MAX && all_equal<uint16_t>(c, value);
        case p8::I32: return value >= INT32_MIN && value <= INT32_MAX && all_equal<int32_t>(c, value);
        case p8::U32: return value >= 0 && value <= UINT32_MAX && all_equal<uint32_t>(c, value);
        case p8::I64: return all_equal<int64_t>(c, value);
        default: return value >= 0 && all_equal<uint64_t>(c, value);  // U64; the type was checked serially
    }
}

bool integer_type(int type) {
    switch (type) {
        case p8::Bool: case p8::U8: case p8::I8: case p8::I16: case p8::U16:
        case p8::I32: case p8::U32: case p8::I64: case p8::U64: return true;
        default: return false;
    }
}
}  // namespace

p8::Buffers uniform_vertex_counts(p8::Column first, p8::Column second, int64_t size) {
    if (!integer_type(first.type) || !integer_type(second.type)) throw std::invalid_argument("expected an integer column");
    // The first count is read serially: it also refuses a count above int64.
    const int64_t value = first.size ? first.integer(0) : second.size ? second.integer(0) : 0;
    if (!column_equals(first, value) || !column_equals(second, value)) return {};
    return {p8::sequence(size, p8::I64, value, false)};
}

p7::Split decide_meets(const p7::Rows& audit, const std::int64_t* rows, std::int64_t n, const std::uint8_t* bits,
                       std::int64_t nbits, bool negate, double share) {
    std::vector<std::uint8_t> taken(static_cast<size_t>(n));
    int outside = 0;
#pragma omp parallel for schedule(static) reduction(| : outside) if (n > kTeamEdges)
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int64_t r = rows[i];
        if (r < 0 || r >= nbits) outside |= 1;
        else taken[static_cast<size_t>(i)] = bits[r];
    }
    if (outside) throw std::out_of_range("row outside column");
    return audit.decide(rows, n, taken.data(), n, 1, negate, share);
}

p8::Buffers ring_boundary_edges(p8::Column x, p8::Column y, p8::Column sizes, bool narrow) {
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
    return x.type == p8::I32 ? boundary_to<int32_t>(x, y, off, narrow) : boundary_to<int64_t>(x, y, off, narrow);
}

}  // namespace davinci::port::commands
