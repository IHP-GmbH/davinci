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

#include "port/p5/stack_columns.hpp"

#include "port/stream/admission.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <ranges>

namespace davinci::port::p5 {
namespace {
constexpr auto max_count = std::numeric_limits<int64_t>::max();

auto positions(int64_t size) {
    return std::views::iota(int64_t{0}, size);
}

// A contiguous NumPy column can start at an unaligned address.
int64_t word(WordSpan values, int64_t index) {
    int64_t value;
    std::memcpy(&value, reinterpret_cast<const uint8_t*>(values.data()) + index * sizeof(value), sizeof(value));
    return value;
}

bool any_torn(p8::Column torn, int64_t first, int64_t last) {
    if (first >= last) return false;
    auto rows = std::views::iota(first, last);
    const auto* flags = static_cast<const uint8_t*>(torn.data);
    return std::ranges::any_of(rows, [&](int64_t i) { return flags[i * torn.stride] != 0; });
}
}  // namespace

// Registration indices normally occupy a short interval. A dense table
// implements the declaration set and the later index map in linear space.
// A sparse interval declines to the original mapping over Python keys.
bool first_key_positions(const Column& keys, Column& order) {
    if (keys.empty()) return true;
    const auto [lo, hi] = std::minmax_element(keys.begin(), keys.end());
    const uint64_t range = static_cast<uint64_t>(*hi) - static_cast<uint64_t>(*lo);
    if (range >= keys.size()) return false;
    order.assign(range + 1, -1);
    std::ranges::for_each(positions(keys.size()), [&](int64_t i) {
        auto& first = order[keys[i] - *lo];
        if (first < 0) first = i;
    });
    std::erase(order, -1);
    return true;
}

bool local_endpoints(const Column& involved, const Column& keys, Column& local) {
    if (involved.empty()) return keys.empty();
    if (!std::is_sorted(involved.begin(), involved.end())) return false;
    const int64_t first = involved.front();
    const uint64_t range = static_cast<uint64_t>(involved.back()) - static_cast<uint64_t>(first);
    if (range >= involved.size() + keys.size()) return false;
    Column index(range + 1, -1);
    std::ranges::for_each(positions(involved.size()), [&](int64_t i) { index[involved[i] - first] = i; });
    local.resize(keys.size());
    std::transform(keys.begin(), keys.end(), local.begin(), [&](int64_t key) {
        const uint64_t offset = static_cast<uint64_t>(key) - static_cast<uint64_t>(first);
        return offset <= range ? index[offset] : int64_t{-1};
    });
    return std::find(local.begin(), local.end(), -1) == local.end();
}

bool bounds_counts(p8::Column bounds, Column& counts) {
    if (!bounds.size) return true;
    counts.resize(bounds.size - 1);
    const auto rows = positions(bounds.size - 1);
    return std::ranges::all_of(rows, [&](int64_t i) {
        return !__builtin_sub_overflow(bounds.integer(i + 1), bounds.integer(i), &counts[i]);
    });
}

bool in_range(WordSpan values, int64_t low, int64_t high) {
    return std::ranges::all_of(positions(values.size()), [&](int64_t i) {
        const auto value = word(values, i);
        return value >= low && value <= high;
    });
}

void net_sizes(WordSpan sizes, int64_t vertices) {
    const auto result = stream::check_sizes({sizes.data(), static_cast<int64_t>(sizes.size())}, vertices);
    if (result.failure == stream::Failure::negative_size)
        throw std::invalid_argument("ring stream: a negative ring size");
    if (result.failure == stream::Failure::large_size)
        throw std::invalid_argument("ring stream: a ring of " + std::to_string(result.low) +
                                    " vertices, the columns hold " + std::to_string(vertices));
    if (result.failure == stream::Failure::total) {
        auto total = (static_cast<unsigned __int128>(result.high) << 64) | result.low;
        std::string digits;
        do {
            digits.push_back(static_cast<char>('0' + total % 10));
            total /= 10;
        } while (total);
        std::reverse(digits.begin(), digits.end());
        throw std::invalid_argument("ring stream: the sizes add up to " + digits +
                                    " vertices, the columns hold " + std::to_string(vertices));
    }
}

std::pair<uint64_t, uint64_t> ring_count(const Column& lengths) {
    // The budget callback receives Python's exact sum before the extraction limit.
    const auto total = std::accumulate(lengths.begin(), lengths.end(), static_cast<unsigned __int128>(0));
    return {static_cast<uint64_t>(total >> 64), static_cast<uint64_t>(total)};
}

bool layer_ends(const Column& lengths, int64_t first, Column& ends) {
    const auto [high, low] = ring_count(lengths);
    if (high || low > static_cast<uint64_t>(max_count - first)) return false;
    ends.resize(lengths.size());
    std::inclusive_scan(lengths.begin(), lengths.end(), ends.begin(), std::plus<int64_t>{}, first);
    return true;
}

int64_t weighted_count(WordSpan owners, WordSpan cells, WordSpan multiplicity) {
    // The first failing owner wins, including overflow before a later bad index.
    const auto rows = positions(owners.size());
    return std::accumulate(rows.begin(), rows.end(), int64_t{0}, [&](int64_t total, int64_t row) {
        const auto variant = word(owners, row);
        if (variant < 0 || static_cast<size_t>(variant) >= cells.size()) throw std::invalid_argument("count: owner is no variant");
        const auto cell = word(cells, variant);
        if (cell < 0 || static_cast<size_t>(cell) >= multiplicity.size()) throw std::invalid_argument("count: variant is no cell");
        const auto weight = word(multiplicity, cell);
        if (weight < 0 || weight > max_count - total) throw std::overflow_error("count exceeds int64");
        return total + weight;
    });
}

void projection_starts(WordSpan counts, int64_t* starts) {
    // The final prefix is checked as well, even though expand only takes starts.
    int64_t at = 0;
    std::ranges::for_each(positions(counts.size()), [&](int64_t i) {
        const auto n = word(counts, i);
        if (n < 0 || n > max_count - at) throw std::invalid_argument("net projection: invalid ring sizes");
        starts[i] = at;
        at += n;
    });
}

void concat_columns(const std::vector<p8::Column>& columns, bool boolean,
                    Column& values, std::vector<uint8_t>& flags) {
    const auto total = std::accumulate(columns.begin(), columns.end(), size_t{0},
        [](size_t n, const auto& col) {
            if (static_cast<size_t>(col.size) > SIZE_MAX - n) throw std::bad_alloc{};
            return n + col.size;
        });
    if (boolean) flags.resize(total);
    else values.resize(total);
    size_t at = 0;
    for (const auto& col : columns) {
        if (!col.size) continue;
        if (boolean) {
            std::ranges::transform(positions(col.size), flags.begin() + at,
                                   [&](int64_t i) { return col.integer(i) != 0; });
        } else if (col.type == p8::I64) {
            std::memcpy(values.data() + at, col.data, col.size * sizeof(int64_t));
        } else {
            std::ranges::transform(positions(col.size), values.begin() + at,
                                   [&](int64_t i) { return col.integer(i); });
        }
        at += col.size;
    }
}

Column torn_layers(p8::Column torn, p8::Column bounds, size_t layers) {
    const auto clipped = [&](int64_t i) {
        const auto b = bounds.integer(i);
        return std::clamp(b < 0 ? b + torn.size : b, int64_t{0}, torn.size);
    };
    Column ids;
    ids.reserve(layers);
    const auto layer_rows = positions(layers);
    if (std::ranges::any_of(layer_rows, [&](int64_t k) { return clipped(k + 1) < clipped(k); })) {
        // Python slices can overlap. Count flags once instead of rescanning each slice.
        Column prefix(torn.size);
        const auto rows = positions(torn.size);
        const auto* flags = static_cast<const uint8_t*>(torn.data);
        std::transform_inclusive_scan(rows.begin(), rows.end(), prefix.begin(), std::plus<int64_t>{},
            [&](int64_t i) -> int64_t { return flags[i * torn.stride] != 0; });
        const auto count = [&](int64_t end) { return end ? prefix[end - 1] : int64_t{0}; };
        std::ranges::copy_if(layer_rows, std::back_inserter(ids), [&](int64_t k) {
            const auto first = clipped(k), last = clipped(k + 1);
            return first < last && count(last) > count(first);
        });
        return ids;
    }
    std::ranges::copy_if(layer_rows, std::back_inserter(ids), [&](int64_t k) {
        return any_torn(torn, clipped(k), clipped(k + 1));
    });
    return ids;
}

Column torn_source_layers(p8::Column torn, const Column& counts, const std::vector<uint8_t>& present) {
    // Counts are nonnegative. Saturating at the end implements Python slice clipping.
    int64_t at = 0;
    Column ids;
    ids.reserve(counts.size());
    std::ranges::for_each(positions(counts.size()), [&](int64_t k) {
        const auto end = at + std::min(counts[k], torn.size - at);
        if (present[k] && any_torn(torn, at, end)) ids.push_back(k);
        at = end;
    });
    return ids;
}

bool stack_rows(ColumnView labels, ColumnView source, int64_t rows, bool force,
                Column& stored, std::vector<uint8_t>& split) {
    stored = rows_and_forks(labels, source, rows, force, split);
    return std::ranges::any_of(split, [](uint8_t flag) { return flag != 0; });
}

}  // namespace davinci::port::p5
