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
#include "port/p8/preparation.hpp"
#include "port/p8/payload_columns.hpp"
#include "machine/column_ops.hpp"
#include "checks/parallel.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace davinci::port::p8 {
namespace {
using i64 = int64_t;
using u64 = uint64_t;
std::shared_ptr<Buffer> make(i64 n, int type = I64) { return std::make_shared<Buffer>(n, type); }
// NumPy int64 array arithmetic wraps. Use unsigned operations, then copy the bits, avoiding signed UB.
i64 signed_bits(u64 v) { i64 out; std::memcpy(&out, &v, sizeof out); return out; }
Column view(const Buffer& b) { return {b.words.data(), b.size, b.type == Bool || b.type == U8 ? 1 : 8, b.type}; }
void same(Column a, Column b) {
    if (a.size != b.size) throw std::invalid_argument("column lengths differ");
}
void columns(const std::vector<Column>& cols, size_t count) {
    if (cols.size() != count) throw std::invalid_argument("wrong preparation column count");
    for (auto col : cols) same(cols[0], col);
}
void real(Buffer& b, i64 at, double v) { std::memcpy(static_cast<char*>(b.data()) + 8 * at, &v, 8); }
}

namespace {
template<typename T>
std::string calibration_hex(T value) {
    char digits[32];
    auto end = std::to_chars(digits, digits + sizeof digits, value, 16);
    return {digits, end.ptr};
}

// Round toward zero as int(float) does, including finite doubles outside int64.
std::string integral_hex(double value) {
    if (std::isnan(value)) throw std::invalid_argument("cannot convert float NaN to integer");
    if (std::isinf(value)) throw std::overflow_error("cannot convert float infinity to integer");
    int exponent = 0;
    const double fraction = std::frexp(std::abs(value), &exponent);
    const int shift = std::max(0, exponent - std::numeric_limits<double>::digits);
    const auto significand = static_cast<uint64_t>(std::ldexp(fraction, exponent - shift));
    std::string digits = calibration_hex(significand << (shift % 4));
    digits.append(static_cast<size_t>(shift / 4), '0');
    if (significand && value < 0) digits.insert(digits.begin(), '-');
    return digits;
}
}  // namespace

std::vector<std::string> calibration_integers(Column input) {
    std::vector<std::string> words(static_cast<size_t>(input.size));
    std::generate(words.begin(), words.end(), [input, row = int64_t{0}]() mutable {
        const auto index = row++;
        if (input.type == F64) return integral_hex(input.real(index));
        if (input.type == U64) {
            uint64_t number;
            std::memcpy(&number, static_cast<const char*>(input.data) + index * input.stride, sizeof number);
            return calibration_hex(number);
        }
        const auto number = input.integer(index);
        return calibration_hex(input.type == Bool ? int64_t(number != 0) : number);
    });
    return words;
}

std::vector<int64_t> calibration_candidates(Column input) {
    std::vector<int64_t> result(static_cast<size_t>(input.size));
    std::generate(result.begin(), result.end(), [input, row = int64_t{0}]() mutable {
        const auto index = row++;
        if (input.type == F64) {
            const double number = input.real(index);
            if (std::isnan(number)) throw std::invalid_argument("cannot convert float NaN to integer");
            if (std::isinf(number)) throw std::overflow_error("cannot convert float infinity to integer");
            if (number < -0x1p63 || number >= 0x1p63)
                throw std::overflow_error("Python int too large to convert to C long");
            return static_cast<int64_t>(number);
        }
        if (input.type == U64) {
            uint64_t number;
            std::memcpy(&number, static_cast<const char*>(input.data) + index * input.stride, sizeof number);
            if (number > INT64_MAX) throw std::overflow_error("Python int too large to convert to C long");
            return static_cast<int64_t>(number);
        }
        const auto number = input.integer(index);
        return input.type == Bool ? int64_t(number != 0) : number;
    });
    return result;
}

std::string select_measurements(const FormatMeasurements& measurements, bool durable,
                                const std::string& rate, const std::string& tolerance) {
    const auto encoded = [](const std::vector<int64_t>& values) {
        return calibration_integers({values.data(), static_cast<int64_t>(values.size()), sizeof(int64_t), I64});
    };
    return calibration_select(encoded(measurements.widths), encoded(measurements.medians),
                              durable ? calibration_hex(measurements.bytes) : "0", durable, rate, tolerance);
}

p4::Column expression_numbers(Column source) {
    p4::Column result;
    if (source.type == F64 && source.stride == sizeof(double) && source.size > 0 &&
        reinterpret_cast<uintptr_t>(source.data) % alignof(double) == 0) {
        const auto* data = static_cast<const double*>(source.data);
        result.numbers.assign(data, data + source.size);
    } else if (source.type == Bool) {
        result.numbers.resize(source.size);
        // The caller may have written a noncanonical byte through a uint8 view.
        std::generate(result.numbers.begin(), result.numbers.end(), [source, row = int64_t{0}]() mutable {
            return double(source.integer(row++) != 0);
        });
    } else {
        result.numbers.resize(source.size);
        import_numbers(source, result.numbers);
    }
    p4::value_kind(result, false, false, source.type == Bool);
    return result;
}

hierarchy::TypedSpan expression_truth_span(const p4::Column& value, int64_t rows) {
    auto flags = std::make_shared<std::vector<uint8_t>>(p4::truth_column(value, rows));
    // The VM writes zero or one into every byte, the native boolean column format.
    static_assert(sizeof(bool) == sizeof(uint8_t));
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(flags,
        std::span(reinterpret_cast<bool*>(flags->data()), flags->size()));
}

void export_expression_bools(const p4::Column& value, uint8_t* output) noexcept {
    std::transform(value.numbers.begin(), value.numbers.end(), output,
                   [](double number) { return number != 0.0; });
}

int bind_expression_input(p4::Program& program, const std::string& key, const p4::Column& value) {
    program.input(key, value);
    return program.add("input", "", key, {}, {});
}


Buffers selection_rows(Column rows) {
    auto copy = convert(rows, I64, {}, false);
    bool changed = false;
    for (i64 i = 0; i < copy->size; ++i) {
        if (copy->words[i] < 0) throw std::invalid_argument("a kept row is not one of the receiver's");
        if (i && copy->words[i] <= copy->words[i - 1]) changed = true;
    }
    if (changed) {
        machine::math::ColumnOps ops;
        ops.sort_keys(copy->words.data(), copy->size);
        copy->size = std::unique(copy->words.begin(), copy->words.begin() + copy->size) - copy->words.begin();
    }
    return {copy, sequence(1, Bool, changed, false)};
}
Buffers array_members(const std::vector<Column>& a) {
    columns(a, 8);
    auto counts = make(a[0].size);
    for (i64 i = 0; i < counts->size; ++i)
        counts->put(i, signed_bits(u64(a[0].integer(i)) * u64(a[1].integer(i))));
    auto off = offsets(view(*counts));
    i64 total = off->integer(counts->size);
    Buffers out = {make(total), make(total), make(total), make(total)};
    // Member order is column-major: column = m / rows, row = m % rows.
    // Keep the three int64 affine operations separate and wrapping, as the array oracle does.
    for (i64 i = 0; i < counts->size; ++i) {
        const i64 rows = a[1].integer(i);
        for (i64 m = 0; m < counts->integer(i); ++m) {
            const i64 at = off->integer(i) + m;
            out[0]->put(at, i); out[1]->put(at, m);
            for (int axis = 0; axis < 2; ++axis) {
                const u64 v = u64(a[2 + axis].integer(i)) + u64(m / rows) * u64(a[4 + axis].integer(i))
                              + u64(m % rows) * u64(a[6 + axis].integer(i));
                out[2 + axis]->put(at, signed_bits(v));
            }
        }
    }
    return out;
}
Buffers bent_placements(const std::vector<Column>& v, const std::vector<Column>& s,
                        const std::vector<Column>& a, i64 cells) {
    columns(v, 4); columns(s, 5); columns(a, 11);
    auto members = array_members(std::vector<Column>(a.begin(), a.begin() + 8));
    const i64 n = s[0].size + members[0]->size;
    std::vector<i64> parent(n), child(n), id(n), member(n), dx(n), dy(n);
    std::vector<i64> lowest(cells, INT64_MAX);
    for (i64 i = 0; i < n; ++i) {
        bool single = i < s[0].size;
        i64 j = single ? i : members[0]->integer(i - s[0].size);
        parent[i] = single ? s[0].integer(j) : a[8].integer(j);
        child[i] = single ? s[1].integer(j) : a[9].integer(j);
        id[i] = single ? s[2].integer(j) : a[10].integer(j);
        member[i] = single ? 0 : members[1]->integer(i - s[0].size);
        dx[i] = single ? s[3].integer(j) : members[2]->integer(i - s[0].size);
        dy[i] = single ? s[4].integer(j) : members[3]->integer(i - s[0].size);
        auto cell = v[0].integer(parent[i]);
        if (cell < 0 || cell >= cells) throw std::invalid_argument("parent cell outside plan");
        lowest[cell] = std::min(lowest[cell], parent[i]);
    }
    i64 kept = 0;
    for (i64 i = 0; i < n; ++i) {
        if (parent[i] != lowest[v[0].integer(parent[i])]) continue;
        parent[kept] = parent[i]; child[kept] = child[i]; id[kept] = id[i];
        member[kept] = member[i]; dx[kept] = dx[i]; dy[kept] = dy[i]; ++kept;
    }
    machine::math::ColumnOps ops;
    auto order = machine::math::lexicographic_order(ops, {id.data(), member.data()}, kept);
    Buffers out = {make(kept), make(kept), make(kept, F64), make(kept, F64),
                   make(kept, Bool), make(kept), make(kept), make(kept)};
    for (i64 k = 0; k < kept; ++k) {
        auto i = order[k], p = parent[i], r = child[i];
        bool flip = v[3].integer(p) != 0;
        double angle = flip ? v[1].real(p) - v[1].real(r) : v[1].real(r) - v[1].real(p);
        angle = std::fmod(angle, 360.0);
        if (angle < 0) angle += 360.0;
        if (angle == 0) angle = 0.0;
        out[0]->put(k, v[0].integer(p)); out[1]->put(k, v[0].integer(r));
        real(*out[2], k, angle); real(*out[3], k, v[2].real(r) / v[2].real(p));
        out[4]->put(k, (v[3].integer(r) != 0) != flip);
        out[5]->put(k, dx[i]); out[6]->put(k, dy[i]); out[7]->put(k, id[i]);
    }
    return out;
}
std::shared_ptr<Buffer> edge_windows(Column edges) {
    if (edges.size % 4) throw std::invalid_argument("four endpoints per edge");
    auto out = make(edges.size);
    for (i64 i = 0; i < edges.size; i += 4) {
        out->put(i, std::min(edges.integer(i), edges.integer(i + 2)));
        out->put(i + 1, std::min(edges.integer(i + 1), edges.integer(i + 3)));
        out->put(i + 2, std::max(edges.integer(i), edges.integer(i + 2)));
        out->put(i + 3, std::max(edges.integer(i + 1), edges.integer(i + 3)));
    }
    return out;
}
Buffers split_masks(Column sloped, Column near) {
    same(sloped, near);
    auto manhattan = make(sloped.size, U8), rest = make(sloped.size, U8), counts = make(4);
    i64 slopes = 0, neighbours = 0, swept = 0, merged = 0;
    for (i64 i = 0; i < sloped.size; ++i) {
        auto s = sloped.integer(i), n = near.integer(i);
        manhattan->put(i, s == 0); rest->put(i, (s | n) != 0);
        slopes += s != 0; neighbours += n != 0; swept += (s == 0) + n; merged += (s | n) != 0;
    }
    counts->put(0, slopes != 0); counts->put(1, neighbours != 0);
    counts->put(2, swept); counts->put(3, merged);
    return {manhattan, rest, counts};
}
std::shared_ptr<Buffer> split_combine(Column swept, Column shared, Column merged) {
    same(swept, shared); same(swept, merged);
    auto a = convert(swept, I64, {}, false), b = convert(shared, I64, {}, false), c = convert(merged, I64, {}, false);
    const int team = checks::detail::threads_for(swept.size, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel for num_threads(team) if(team > 1)
    for (i64 i = 0; i < swept.size; ++i)
        a->words[i] = signed_bits(u64(a->words[i]) - u64(b->words[i]) + u64(c->words[i]));
    return a;
}
std::shared_ptr<Buffer> wanted_rows(Column nets, Column wanted) {
    auto out = make(nets.size);
    i64 n = 0;
    for (i64 i = 0; i < nets.size; ++i)
        if (wanted.integer(nets.integer(i)) != 0) out->put(n++, i);
    out->size = n;
    return out;
}
Buffers prepare_queries(Column rows, Column boxes, Column own) {
    if (boxes.size != 4 * rows.size || own.size % 4) throw std::invalid_argument("relate_to: one box per query");
    auto order = stable_order(rows);
    auto counts = make(own.size / 4), sorted = make(boxes.size), inverse = make(rows.size);
    for (i64 i = 0; i < rows.size; ++i) {
        i64 at = order->integer(i), row = rows.integer(at);
        if (row < 0 || row >= counts->size) throw std::invalid_argument("relate_to: a query names no row");
        ++counts->words[row]; inverse->put(at, i);
        for (i64 axis = 0; axis < 4; ++axis) {
            auto value = boxes.integer(4 * at + axis), bound = own.integer(4 * row + axis);
            if (axis < 2 ? value < bound : value > bound)
                throw std::invalid_argument("relate_to: a query box is not inside its row's box");
            sorted->put(4 * i + axis, value);
        }
    }
    return {offsets(view(*counts)), sorted, inverse};
}
namespace {
u64 natural(Column col, i64 row) {
    if (col.type == U64) {
        if (row < 0 || row >= col.size) throw std::out_of_range("point count row outside bounds");
        u64 out; std::memcpy(&out, static_cast<const char*>(col.data) + row * col.stride, 8); return out;
    }
    i64 out = col.integer(row);
    if (out < 0) throw std::overflow_error("negative point count or placement multiplicity");
    return out;
}
}
std::string placed_points(Column off, Column points, Column copies) {
    if (off.size != copies.size + 1 || off.integer(0) != 0 || off.integer(copies.size) != points.size)
        throw std::invalid_argument("probe counts and placement cells differ");
    // Base-1e9 limbs make the accumulated sum exact even beyond uint128.
    std::vector<u64> limbs(1, 0);
    for (i64 cell = 0; cell < copies.size; ++cell) {
        i64 begin = off.integer(cell), end = off.integer(cell + 1);
        if (begin < 0 || end < begin || end > points.size) throw std::invalid_argument("invalid probe offsets");
        u64 copies_here = natural(copies, cell);
        for (i64 j = begin; j < end; ++j) {
            unsigned __int128 term = static_cast<unsigned __int128>(natural(points, j)) * copies_here;
            size_t at = 0;
            while (term) {
                if (at == limbs.size()) limbs.push_back(0);
                u64 sum = limbs[at] + static_cast<u64>(term % 1000000000);
                limbs[at++] = sum % 1000000000;
                term = term / 1000000000 + sum / 1000000000;
            }
        }
    }
    std::string out = std::to_string(limbs.back());
    for (size_t i = limbs.size() - 1; i > 0; --i) {
        auto part = std::to_string(limbs[i - 1]); out += std::string(9 - part.size(), '0') + part;
    }
    return out;
}
}
