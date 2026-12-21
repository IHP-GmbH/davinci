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
#include "port/nets/stack.hpp"

#include "checks/parallel.hpp"
#include "port/p5/stack_columns.hpp"

#include <omp.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace davinci::port::nets {
namespace {

// Stands for the bool column type: one byte, read as true when not zero.
struct Flag {};

// One pass writing every value as Out; answers whether a value lies outside
// Out's range (that value is written cast, and the caller throws). Where every
// In value fits Out the range test is constant and compiles away.
template <class In, class Out>
bool cast(const p8::Column& column, Out* out, int threads) {
    const auto* base = static_cast<const unsigned char*>(column.data);
    const int64_t stride = column.stride;
    unsigned char outside = 0;
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static) reduction(| : outside)
    for (int64_t i = 0; i < column.size; ++i) {
        if constexpr (std::is_same_v<In, Flag>) {
            out[i] = static_cast<Out>(base[i * stride] != 0);
        } else {
            In value;
            std::memcpy(&value, base + i * stride, sizeof value);
            outside |= static_cast<unsigned char>(!std::in_range<Out>(value));
            out[i] = static_cast<Out>(value);
        }
    }
    return outside != 0;
}

// The source type is switched on once; each case is one typed pass. Answers
// whether a value lies outside Out's range.
template <class Out>
bool from_column(const p8::Column& column, Out* out) {
    const int threads = checks::detail::threads_for(column.size, checks::detail::kTeamGrain, omp_get_max_threads());
    switch (column.type) {
    case p8::Bool: return cast<Flag>(column, out, threads);
    case p8::U8: return cast<uint8_t>(column, out, threads);
    case p8::I8: return cast<int8_t>(column, out, threads);
    case p8::I16: return cast<int16_t>(column, out, threads);
    case p8::U16: return cast<uint16_t>(column, out, threads);
    case p8::I32: return cast<int32_t>(column, out, threads);
    case p8::U32: return cast<uint32_t>(column, out, threads);
    case p8::I64: return cast<int64_t>(column, out, threads);
    default: return cast<uint64_t>(column, out, threads);
    }
}

void admit(const p8::Column& column) {
    if (!is_integer_column(column.type)) throw std::invalid_argument("expected an integer column");
    if (column.size < 0) throw std::invalid_argument("negative column length");
}

}  // namespace

bool is_integer_column(int type) noexcept {
    return type != p8::F64 && type >= p8::Bool && type <= p8::U16;
}

std::shared_ptr<p8::Buffer> widen_int64(p8::Column column) {
    admit(column);
    auto out = std::make_shared<p8::Buffer>(column.size, p8::I64);
    if (column.size && from_column(column, out->words.data()))
        throw std::overflow_error("a value is outside int64");
    return out;
}

std::shared_ptr<p8::Buffer> narrow_uint32(p8::Column column) {
    admit(column);
    auto out = std::make_shared<p8::Buffer>(column.size, p8::U32);
    if (column.size && from_column(column, static_cast<uint32_t*>(out->data())))
        throw std::overflow_error("a value is outside uint32");
    return out;
}

StackRows stack_rows_all(const std::vector<p5::ColumnView>& labels,
                         const std::vector<p5::ColumnView>& sources,
                         const std::vector<uint8_t>& has_source,
                         const std::vector<int64_t>& counts,
                         const std::vector<uint8_t>& force) {
    const size_t layers = labels.size();
    if (sources.size() != layers || has_source.size() != layers || counts.size() != layers ||
        force.size() != layers)
        throw std::invalid_argument("stack rows: the per-layer columns differ in length");
    int64_t total = 0;
    for (size_t k = 0; k < layers; ++k) {
        if (counts[k] < 0 || counts[k] > INT64_MAX - total) throw std::invalid_argument("stack rows: invalid row count");
        total += counts[k];
    }
    StackRows out;
    out.stored.resize(layers);
    out.use_labels.assign(layers, 1);
    out.torn.assign(static_cast<size_t>(total), 0);
    int64_t at = 0;
    std::vector<uint8_t> split;
    for (size_t k = 0; k < layers; ++k) {  // layers, each answered by one whole-column pass
        if (has_source[k]) {
            const bool torn_row = p5::stack_rows(labels[k], sources[k], counts[k], force[k] != 0,
                                                 out.stored[k], split);
            std::copy(split.begin(), split.end(), out.torn.begin() + at);
            if (torn_row) {
                out.stored[k].clear();
                out.stored[k].shrink_to_fit();
            } else {
                out.use_labels[k] = 0;
            }
        }
        at += counts[k];
    }
    return out;
}

p5::Column first_ring_rank(p5::ColumnView roots, p5::ColumnView new_roots, int64_t groups) {
    if (groups < 0) throw std::invalid_argument("graph: negative count");
    const auto count = static_cast<size_t>(groups);
    const size_t earlier = roots.size();
    const size_t total = earlier + new_roots.size();
    const auto component = [&](size_t at) { return at < earlier ? roots[at] : new_roots[at - earlier]; };
    constexpr int64_t unnamed = -1;
    p5::Column first(count, unnamed);  // the first position that names each component
    for (size_t at = 0; at < total; ++at) {
        const int64_t id = component(at);
        if (id < 0 || static_cast<uint64_t>(id) >= count)
            throw std::invalid_argument("graph: index outside the node range");
        if (first[id] == unnamed) first[id] = static_cast<int64_t>(at);
    }
    p5::Column rank(count);
    int64_t next = 0;
    for (size_t at = 0; at < total; ++at) {  // positions in order: a component is ranked at its first
        const int64_t id = component(at);
        if (first[id] == static_cast<int64_t>(at)) rank[id] = next++;
    }
    for (size_t id = 0; id < count; ++id)  // components no ring names, in index order
        if (first[id] == unnamed) rank[id] = next++;
    return rank;
}

std::vector<p5::Column> carry_totals_all(const std::vector<p5::ColumnView>& values,
                                         p5::ColumnView remap, int64_t nets) {
    const size_t length = remap.size();
    // The columns the loop would reach: up to the first one with a refused shape.
    size_t reached = 0;
    while (reached < values.size() && nets >= 0 && values[reached].size() == length) ++reached;
    const bool shape_refused = reached < values.size();
    // The first remap entry outside [0, nets): a column sums the rows before it.
    size_t limit = length;
    bool id_refused = false;
    if (reached) {
        for (size_t at = 0; at < length; ++at) {
            const int64_t id = remap[at];
            if (id < 0 || id >= nets) {
                limit = at;
                id_refused = true;
                break;
            }
        }
    }
    std::vector<p5::Column> out(reached);
    std::vector<int64_t> overflow(reached, -1);
    for (auto& column : out) column.assign(static_cast<size_t>(nets), 0);
    const auto columns = static_cast<int64_t>(reached);
    const int threads = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(
        columns, checks::detail::threads_for(columns * static_cast<int64_t>(limit),
                                             checks::detail::kTeamGrain, omp_get_max_threads()))));
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(dynamic, 1)
    for (int64_t j = 0; j < columns; ++j) {  // columns; each sums its rows in order, no throw
        auto& sums = out[j];
        const auto& column = values[j];
        for (size_t at = 0; at < limit; ++at) {
            int64_t sum;
            auto& cell = sums[remap[at]];
            if (__builtin_add_overflow(cell, column[at], &sum)) {
                overflow[j] = static_cast<int64_t>(at);
                break;
            }
            cell = sum;
        }
    }
    for (size_t j = 0; j < reached; ++j) {
        if (overflow[j] >= 0) throw std::overflow_error("totals: carried sum exceeds int64");
        if (id_refused) throw std::invalid_argument("totals: net id outside range");
    }
    if (shape_refused) throw std::invalid_argument("totals: invalid columns");
    return out;
}

std::vector<p5::Column> gather_all(p5::ColumnView values, const std::vector<p5::ColumnView>& indices) {
    std::vector<p5::Column> out;
    out.reserve(indices.size());
    for (const auto& column : indices) out.push_back(p5::gather(values, column));  // layers
    return out;
}

Relabelled relabel_all(p5::ColumnView net_of_old,
                       const std::vector<p5::ColumnView>& labels,
                       const std::vector<p5::ColumnView>& sources,
                       const std::vector<uint8_t>& renamed,
                       const std::vector<uint8_t>& has_source,
                       const std::vector<int64_t>& counts,
                       const std::vector<uint8_t>& force) {
    const size_t layers = labels.size();
    if (sources.size() != layers || renamed.size() != layers || has_source.size() != layers ||
        counts.size() != layers || force.size() != layers)
        throw std::invalid_argument("relabel: the per-layer columns differ in length");
    Relabelled out;
    out.columns.resize(layers);
    out.use_labels.assign(layers, 1);
    out.torn_layer.assign(layers, 0);
    std::vector<uint8_t> split;
    for (size_t k = 0; k < layers; ++k) {  // layers, each answered by one whole-column pass
        if (counts[k] < 0) throw std::invalid_argument("relabel: invalid row count");
        if (renamed[k]) {
            out.columns[k] = p5::gather(net_of_old, labels[k]);
            out.use_labels[k] = 0;
            out.torn.insert(out.torn.end(), static_cast<size_t>(counts[k]), uint8_t{0});
        } else if (has_source[k]) {
            const bool torn_row = p5::stack_rows(labels[k], sources[k], counts[k], force[k] != 0,
                                                 out.columns[k], split);
            out.torn.insert(out.torn.end(), split.begin(), split.end());
            if (torn_row) {
                out.columns[k].clear();
                out.columns[k].shrink_to_fit();
                out.torn_layer[k] = 1;
            } else {
                out.use_labels[k] = 0;
            }
        } else {
            out.torn.insert(out.torn.end(), static_cast<size_t>(counts[k]), uint8_t{0});
        }
    }
    return out;
}

}  // namespace davinci::port::nets
