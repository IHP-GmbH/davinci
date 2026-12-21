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
#include "port/p5/graph_columns.hpp"
#include "connectivity/net_components.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <omp.h>

namespace davinci::port::p5 {
namespace {
std::atomic<uint64_t> input_bytes{0}, output_bytes{0};

template<class Storage>
struct OwnedColumn : hierarchy::OwnerGeneration {
    Storage values;
    explicit OwnedColumn(Storage&& source)
        : OwnerGeneration{hierarchy::OwnerType::KernelColumn, 0}, values(std::move(source)) {}
};
}

void count_input_bytes(size_t bytes) { input_bytes.fetch_add(bytes, std::memory_order_relaxed); }
void count_output_bytes(size_t bytes) { output_bytes.fetch_add(bytes, std::memory_order_relaxed); }

CopyCounts copy_counts(bool reset) {
    return {reset ? input_bytes.exchange(0) : input_bytes.load(),
            reset ? output_bytes.exchange(0) : output_bytes.load(),
            column_bytes_widened_read(reset)};
}

void GraphInput::bind(stream::StreamColumn source, bool boolean, bool endpoint) {
    if (!source.count) return;
    const bool packed = source.count == 1 || source.stride == static_cast<ptrdiff_t>(source.width);
    const auto* data = source.data;
    size_t width = source.width;
    // Keep wide endpoints live through admission of both arguments, including unaligned arrays.
    const bool borrow = packed && !source.swapped &&
        ((width == 8 && !source.is_unsigned) ||
         (!endpoint && ((width == 4 && !source.is_unsigned) ||
                        (width == 1 && (source.is_unsigned || boolean)))));
    if (!borrow) {
        if (boolean && !endpoint) {
            bytes_ = std::make_unique_for_overwrite<uint8_t[]>(source.count);
            #pragma omp simd
            for (int64_t i = 0; i < source.count; ++i) bytes_[i] = data[i * source.stride];
            data = bytes_.get();
        } else {
            width = sizeof(int64_t);
            converted_.assign(source, width);
            data = static_cast<const unsigned char*>(converted_.data());
        }
        if (!endpoint) count_input_bytes(source.count * width);
    }
    set_view(data, source.count, width);
}

void GraphInput::set_view(const uint8_t* data, int64_t count, size_t width) {
    contiguous = {data, count, static_cast<int64_t>(width),
                  width == 8 ? p8::I64 : width == 4 ? p8::I32 : p8::U8};
    if (width == 8) view = ColumnView(reinterpret_cast<const int64_t*>(data), count);
    else if (width == 4) view = ColumnView(reinterpret_cast<const int32_t*>(data), count);
    else view = ColumnView(data, count);
}

// Keep the row IDs that have been checked across public allocation callbacks.
void GraphInput::snapshot() {
    if (view.empty() || bytes_ || converted_.data()) return;
    const size_t bytes = view.size() * static_cast<size_t>(contiguous.stride);
    bytes_ = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    std::memcpy(bytes_.get(), contiguous.data, bytes);
    set_view(bytes_.get(), contiguous.size, contiguous.stride);
}

void GraphInput::bind(const hierarchy::CheckedView& pin, bool endpoint) {
    using Kind = hierarchy::ColumnKind;
    const bool boolean = pin.kind == Kind::Bool;
    stream::StreamColumn source;
    source.data = static_cast<const unsigned char*>(pin.data);
    source.count = pin.length;
    source.stride = pin.stride * static_cast<ptrdiff_t>(pin.width);
    source.width = pin.width;
    source.is_unsigned = pin.kind == Kind::UInt32 || pin.kind == Kind::UInt64 || pin.kind == Kind::UInt8;
    bind(source, boolean, endpoint);
}

namespace {
template<class T>
hierarchy::TypedSpan alias_span(const std::shared_ptr<void>& owner, void* data, size_t n, bool writable) {
    if (writable)
        return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
            owner, std::span(static_cast<T*>(data), n));
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
        owner, std::span(static_cast<const T*>(data), n));
}
}

hierarchy::TypedSpan alias_column(const std::shared_ptr<void>& owner, void* data, size_t n,
                                  hierarchy::ColumnKind kind, bool writable) {
    using hierarchy::ColumnKind;
    switch (kind) {
    case ColumnKind::Int64: return alias_span<int64_t>(owner, data, n, writable);
    case ColumnKind::Int32: return alias_span<int32_t>(owner, data, n, writable);
    case ColumnKind::UInt32: return alias_span<uint32_t>(owner, data, n, writable);
    case ColumnKind::Bool: return alias_span<bool>(owner, data, n, writable);
    default: throw std::invalid_argument("unsupported native column dtype");
    }
}

hierarchy::TypedSpan constant_column(int64_t value, size_t length) {
    auto scalar = std::make_shared<OwnedColumn<int64_t>>(std::move(value));
    return hierarchy::TypedSpan::broadcast(hierarchy::OwnerToken(scalar), scalar->values, length);
}

hierarchy::TypedSpan copied_column(stream::StreamColumn source, int type) {
    auto buffer = std::make_shared<p8::Buffer>(source.count, type);
    const auto span = p8::buffer_span(buffer);
    source.copy_to(span.width(), buffer->data());
    count_input_bytes(span.width() * span.length());
    return span;
}

Column copy_column(ColumnView view) {
    Column result(view.begin(), view.end());
    count_input_bytes(result.size() * sizeof(int64_t));
    return result;
}

hierarchy::TypedSpan take_column(Column& values) {
    auto owner = std::make_shared<OwnedColumn<Column>>(std::move(values));
    return hierarchy::TypedSpan::from_column(hierarchy::OwnerToken(owner), owner->values);
}

hierarchy::TypedSpan take_flags(std::vector<uint8_t>& values) {
    auto owner = std::make_shared<OwnedColumn<std::vector<uint8_t>>>(std::move(values));
    return hierarchy::TypedSpan::from_flags(hierarchy::OwnerToken(owner), owner->values);
}

void export_mask(const Column& values, uint8_t* out) {
    std::transform(values.begin(), values.end(), out, [](int64_t value) { return value != 0; });
    count_output_bytes(values.size());
}

namespace {
template<class Word>
void write_integers(const Column& values, void* out, bool swapped) {
    auto* bytes = static_cast<unsigned char*>(out);
    #pragma omp simd
    for (size_t i = 0; i < values.size(); ++i) {
        Word word = static_cast<Word>(values[i]);
        if (swapped) {
            if constexpr (sizeof(Word) == 2) word = __builtin_bswap16(word);
            if constexpr (sizeof(Word) == 4) word = __builtin_bswap32(word);
            if constexpr (sizeof(Word) == 8) word = __builtin_bswap64(word);
        }
        std::memcpy(bytes + i * sizeof(Word), &word, sizeof(Word));
    }
}
}

void export_integer(const Column& values, void* out, size_t width, bool swapped) {
    switch (width) {
    case 1: write_integers<uint8_t>(values, out, swapped); break;
    case 2: write_integers<uint16_t>(values, out, swapped); break;
    case 4: write_integers<uint32_t>(values, out, swapped); break;
    case 8: write_integers<uint64_t>(values, out, swapped); break;
    default: throw std::invalid_argument("unsupported graph column width");
    }
    count_output_bytes(values.size() * width);
}

hierarchy::TypedSpan take_mask(Column& values) {
    auto owner = std::make_shared<OwnedColumn<std::unique_ptr<bool[]>>>(
        std::make_unique_for_overwrite<bool[]>(values.size()));
    auto flags = std::span(owner->values.get(), values.size());
    std::transform(values.begin(), values.end(), flags.begin(), [](int64_t value) { return value != 0; });
    count_output_bytes(flags.size());
    stream::release64(values);
    return hierarchy::TypedSpan::from_buffer(hierarchy::OwnerToken(owner), flags);
}

namespace {
void count_ok(int64_t n) {
    if (n < 0) throw std::invalid_argument("graph: negative count");
}
void index_ok(int64_t i, size_t n) {
    if (i < 0 || static_cast<uint64_t>(i) >= n)
        throw std::invalid_argument("graph: index outside the node range");
}
void same_size(ColumnView a, ColumnView b) {
    if (a.size() != b.size()) throw std::invalid_argument("graph: first column length against second differs");
}
void ptr_ok(ColumnView ptr, size_t n) {
    if (ptr.empty() || ptr[0] != 0 || ptr.back() != static_cast<int64_t>(n) ||
        !std::is_sorted(ptr.begin(), ptr.end()))
        throw std::invalid_argument("graph: invalid CSR offsets");
}
void tree_ok(ColumnView idom, ColumnView depth) {
    same_size(idom, depth);
    for (size_t i = 0; i < idom.size(); ++i) {
        index_ok(idom[i], idom.size());
        const bool unplaced = depth[i] == 0 && depth[idom[i]] == 0 && idom[idom[i]] == idom[i];
        if (depth[i] < 0 || (idom[i] != static_cast<int64_t>(i) && depth[idom[i]] >= depth[i] && !unplaced))
            throw std::invalid_argument("graph: invalid dominator tree");
    }
}
int64_t lca_one(int64_t a, int64_t b, ColumnView idom, ColumnView depth) {
    while (a != b) {
        const int64_t da = depth[a], db = depth[b];
        const int64_t aa = a, bb = b;
        if (da >= db) a = idom[a];
        if (db >= da) b = idom[b];
        if (a == aa && b == bb)
            throw std::runtime_error("dominator LCA: the two walks never met");
    }
    return a;
}
}
hierarchy::TypedSpan component_labels(size_t nodes, int64_t*& labels) {
    if (nodes >= std::numeric_limits<uint32_t>::max())
        throw std::length_error("components: node count exceeds the forest range");
    auto owner = std::make_shared<OwnedColumn<std::unique_ptr<int64_t[]>>>(
        std::make_unique_for_overwrite<int64_t[]>(nodes));
    labels = owner->values.get();
    return hierarchy::TypedSpan::from_buffer(hierarchy::OwnerToken(owner), std::span(labels, nodes));
}

int64_t components(ColumnView a, ColumnView b, int64_t nodes, int64_t offset_b,
                   bool active_only, bool dense, int threads, int64_t* labels) {
    Column aligned_a, aligned_b;
    return connectivity::edge_components(nodes, a.wide_data(aligned_a), b.wide_data(aligned_b), a.size(),
                                         offset_b, active_only, dense, threads, labels);
}

Column pairs_ptr(ColumnView a, ColumnView b, int64_t nodes) {
    count_ok(nodes); same_size(a, b);
    if (!std::is_sorted(a.begin(), a.end()))
        throw std::invalid_argument("pairs_to_csr: pid_1 must be ascending");
    Column ptr(static_cast<size_t>(nodes) + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        index_ok(a[i], nodes); index_ok(b[i], nodes); ++ptr[a[i] + 1];
    }
    std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    return ptr;
}
void group_csr(ColumnView labels, int64_t groups, Column& ptr, Column& members) {
    count_ok(groups); ptr.assign(static_cast<size_t>(groups) + 1, 0);
    for (auto label : labels) { index_ok(label, groups); ++ptr[label + 1]; }
    std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    Column cursor = ptr; members.resize(labels.size());
    for (size_t i = 0; i < labels.size(); ++i) members[cursor[labels[i]]++] = i;
}
Column segment(ColumnView ptr, ColumnView values, bool maximum, int64_t fill) {
    ptr_ok(ptr, values.size()); Column out(ptr.size() - 1, fill);
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < out.size(); ++g)
        for (int64_t j = ptr[g]; j < ptr[g + 1]; ++j)
            out[g] = maximum ? std::max(out[g], values[j]) : std::min(out[g], values[j]);
    return out;
}
void dominators(ColumnView parent, ColumnView child, ColumnView level,
                int64_t root, Column& idom, Column& depth) {
    same_size(parent, child);
    if (level.empty() && parent.empty()) { idom.clear(); depth.clear(); return; }
    index_ok(root, level.size());
    idom.assign(level.size(), root); depth.assign(level.size(), 0);
    std::vector<Column> parents(level.size());
    for (size_t i = 0; i < parent.size(); ++i) {
        index_ok(parent[i], level.size()); index_ok(child[i], level.size());
        if (level[parent[i]] >= level[child[i]])
            throw std::invalid_argument("dominator tree: levels must be topological");
        parents[child[i]].push_back(parent[i]);
    }
    Column order(level.size()); std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return level[a] < level[b]; });
    for (auto c : order) {
        if (level[c] < 1 || parents[c].empty()) continue;
        int64_t d = parents[c][0];
        for (size_t j = 1; j < parents[c].size(); ++j) d = lca_one(d, parents[c][j], idom, depth);
        idom[c] = d; depth[c] = depth[d] + 1;
    }
}
Column lca(ColumnView a, ColumnView b, ColumnView idom, ColumnView depth) {
    same_size(a, b); tree_ok(idom, depth);
    for (size_t i = 0; i < a.size(); ++i) { index_ok(a[i], idom.size()); index_ok(b[i], idom.size()); }
    // Validate cross-root queries before the parallel pass so no exception
    // can cross an OpenMP boundary.
    Column roots(idom.size());
    for (size_t i = 0; i < roots.size(); ++i) {
        int64_t r = i; while (idom[r] != r) r = idom[r]; roots[i] = r;
    }
    for (size_t i = 0; i < a.size(); ++i)
        if (roots[a[i]] != roots[b[i]]) throw std::runtime_error("dominator LCA: the two walks never met");
    Column out(a.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < a.size(); ++i) out[i] = lca_one(a[i], b[i], idom, depth);
    return out;
}
Column group_dominators(ColumnView ptr, ColumnView cells,
                        ColumnView idom, ColumnView depth) {
    ptr_ok(ptr, cells.size()); tree_ok(idom, depth);
    for (auto c : cells) index_ok(c, idom.size());
    Column out(ptr.size() - 1, 0);
    for (size_t g = 0; g < out.size(); ++g) {
        if (ptr[g] == ptr[g + 1]) continue;
        int64_t d = cells[ptr[g]];
        for (int64_t j = ptr[g] + 1; j < ptr[g + 1]; ++j) d = lca_one(d, cells[j], idom, depth);
        out[g] = d;
    }
    return out;
}
Column combine_dominators(ColumnView gid, ColumnView cells, int64_t groups,
                          ColumnView idom, ColumnView depth) {
    count_ok(groups); same_size(gid, cells); tree_ok(idom, depth);
    Column out(groups, gid.empty() && !idom.empty() ? idom[0] : 0);
    std::vector<uint8_t> seen(groups, 0);
    for (size_t i = 0; i < gid.size(); ++i) {
        index_ok(gid[i], groups); index_ok(cells[i], idom.size());
        const int64_t g = gid[i];
        out[g] = seen[g] ? lca_one(out[g], cells[i], idom, depth) : cells[i]; seen[g] = 1;
    }
    return out;
}
GraphResult interaction_groups(ColumnView a, ColumnView b, int64_t nodes,
    ColumnView level, ColumnView cell, int64_t top, ColumnView cell_level,
    ColumnView idom, ColumnView depth, bool has_level, bool has_cell,
    bool has_cell_level, int threads) {
    GraphResult out; out.indptr = pairs_ptr(a, b, nodes); out.indices = b.widened();  // the result owns its column
    out.labels.resize(nodes);
    // edge_components reads int64 pair memory: an int32 pair column is widened here, at this call only.
    Column wide_a, wide_b;
    out.groups = connectivity::edge_components(nodes, a.wide_data(wide_a), b.wide_data(wide_b), a.size(), 0,
                                               false, true, threads, out.labels.data());
    group_csr(out.labels, out.groups, out.ptr, out.members);
    if (has_level) {
        if (level.size() != static_cast<size_t>(nodes)) throw std::invalid_argument("group: level count differs");
        Column values(nodes);
        for (size_t i = 0; i < values.size(); ++i) values[i] = level[out.members[i]];
        out.top_level = segment(out.ptr, values, false, std::numeric_limits<int64_t>::max());
    }
    if (!has_cell) return out;
    if (cell.size() != static_cast<size_t>(nodes)) throw std::invalid_argument("group: cell count differs");
    Column seen(nodes);
    for (size_t i = 0; i < seen.size(); ++i) seen[i] = cell[out.members[i]];
    if (idom.empty()) {
        out.top_cell.resize(out.groups);
        for (int64_t g = 0; g < out.groups; ++g) {
            int64_t c = seen[out.ptr[g]];
            for (int64_t j = out.ptr[g] + 1; j < out.ptr[g + 1]; ++j)
                if (seen[j] != c) { c = top; break; }
            out.top_cell[g] = c;
        }
    } else out.top_cell = group_dominators(out.ptr, seen, idom, depth);
    if (has_cell_level) {
        out.top_level.resize(out.groups);
        for (int64_t g = 0; g < out.groups; ++g) {
            index_ok(out.top_cell[g], cell_level.size()); out.top_level[g] = cell_level[out.top_cell[g]];
        }
    }
    return out;
}
SparseGraph sparse_graph(ColumnView row, ColumnView col, int64_t nodes) {
    count_ok(nodes); same_size(row, col);
    Column order(row.size()); std::iota(order.begin(), order.end(), 0);
    for (size_t i = 0; i < row.size(); ++i) { index_ok(row[i], nodes); index_ok(col[i], nodes); }
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return row[a] != row[b] ? row[a] < row[b] : col[a] < col[b];
    });
    SparseGraph out; out.ptr.assign(static_cast<size_t>(nodes) + 1, 0);
    int64_t prev_row = -1, prev_col = -1;
    for (auto i : order) {
        if (row[i] == prev_row && col[i] == prev_col) ++out.data.back();
        else { ++out.ptr[row[i] + 1]; out.indices.push_back(col[i]); out.data.push_back(1); }
        prev_row = row[i]; prev_col = col[i];
    }
    std::partial_sum(out.ptr.begin(), out.ptr.end(), out.ptr.begin()); return out;
}
Column graph_depth(ColumnView child, ColumnView parent, int64_t nodes, ColumnView roots) {
    count_ok(nodes); auto graph = sparse_graph(parent, child, nodes);
    Column out(nodes, -1), queue;
    for (auto root : roots) { index_ok(root, nodes); if (out[root] < 0) { out[root] = 0; queue.push_back(root); } }
    for (size_t head = 0; head < queue.size(); ++head) {
        const auto p = queue[head];
        for (int64_t i = graph.ptr[p]; i < graph.ptr[p + 1]; ++i) {
            const auto c = graph.indices[i];
            if (out[c] < 0) { out[c] = out[p] + 1; queue.push_back(c); }
        }
    }
    return out;
}
namespace {
// Ring sizes ring_starts() has read in this process (see ring_starts_read).
std::atomic<uint64_t> g_ring_starts_read{0};
}  // namespace
uint64_t ring_starts_read() { return g_ring_starts_read.load(std::memory_order_relaxed); }
Column ring_starts(ColumnView sizes) {
    g_ring_starts_read.fetch_add(sizes.size(), std::memory_order_relaxed);
    Column out(sizes.size() + 1, 0);
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] < 0 || sizes[i] > std::numeric_limits<int64_t>::max() - out[i])
            throw std::invalid_argument("rings: invalid vertex count");
        out[i + 1] = out[i] + sizes[i];
    }
    return out;
}
namespace {
// The one gather body: ids read through a view, at their own width.
Rings take_rings_at(ColumnView x, ColumnView y, ColumnView sizes,
                    ColumnView starts, ColumnView ids, int threads) {
    same_size(x, y);
    if (starts.size() != sizes.size() + 1 || starts.front() != 0 ||
        starts.back() != static_cast<int64_t>(x.size()))
        throw std::invalid_argument("rings: sizes do not tile vertices");
    Rings out; out.sizes.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        index_ok(ids[i], sizes.size());
        const auto r = ids[i];
        if (starts[r] < 0 || starts[r + 1] < starts[r] ||
            starts[r + 1] > static_cast<int64_t>(x.size()) || starts[r + 1] - starts[r] != sizes[r])
            throw std::invalid_argument("rings: invalid vertex window");
        out.sizes[i] = sizes[r];
    }
    auto dest = ring_starts(out.sizes); out.x.resize(dest.back()); out.y.resize(dest.back());
    int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static)
    for (size_t i = 0; i < ids.size(); ++i) {
        std::copy_n(x.begin() + starts[ids[i]], out.sizes[i], out.x.data() + dest[i]);  // read in place, at the input's width
        std::copy_n(y.begin() + starts[ids[i]], out.sizes[i], out.y.data() + dest[i]);
    }
    return out;
}
}  // namespace
Rings take_rings(ColumnView x, ColumnView y, ColumnView sizes, ColumnView ids, int threads) {
    return take_rings_at(x, y, sizes, ring_starts(sizes), ids, threads);
}
Rings take_rings(ColumnView x, ColumnView y, ColumnView sizes,
                 ColumnView starts, std::span<const int64_t> ids, int threads) {
    return take_rings_at(x, y, sizes, starts, ColumnView(ids.data(), ids.size()), threads);
}
Column ring_areas(ColumnView x, ColumnView y, ColumnView sizes, int threads) {
    same_size(x, y); auto starts = ring_starts(sizes);
    if (starts.back() != static_cast<int64_t>(x.size())) throw std::invalid_argument("rings: sizes do not tile vertices");
    // Exact products of differences within the geometry core's coordinate range.
    constexpr int64_t limit = int64_t{1} << 60;
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] < -limit || x[i] > limit || y[i] < -limit || y[i] > limit)
            throw std::overflow_error("rings: coordinate beyond geometry range");
    Column out(sizes.size()); int overflow = 0;
    int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static) reduction(|:overflow)
    for (size_t r = 0; r < sizes.size(); ++r) {
        __int128 sum = 0;
        for (int64_t j = starts[r]; j < starts[r + 1]; ++j) {
            int64_t k = j + 1 == starts[r + 1] ? starts[r] : j + 1;
            __int128 ax = __int128(x[j]) - x[starts[r]], ay = __int128(y[j]) - y[starts[r]];
            __int128 bx = __int128(x[k]) - x[starts[r]], by = __int128(y[k]) - y[starts[r]];
            __int128 term = ax * by - bx * ay, next;
            if (__builtin_add_overflow(sum, term, &next)) { overflow = 1; break; }
            sum = next;
        }
        // Unsigned absolute value also covers the most negative wide integer.
        unsigned __int128 magnitude = sum < 0 ? -(static_cast<unsigned __int128>(sum)) : sum;
        magnitude /= 2;
        if (magnitude > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) overflow = 1;
        else out[r] = static_cast<int64_t>(magnitude);
    }
    if (overflow) throw std::overflow_error("rings: area exceeds int64");
    return out;
}
Column rows_and_forks(ColumnView labels, ColumnView source, int64_t rows, bool force, std::vector<uint8_t>& split) {
    count_ok(rows); same_size(labels, source); Column out(rows, 0); split.assign(rows, force ? 1 : 0);
    for (size_t i = 0; i < source.size(); ++i) { index_ok(source[i], rows); out[source[i]] = labels[i]; }
    for (size_t i = 0; i < source.size(); ++i) if (out[source[i]] != labels[i]) split[source[i]] = 1;
    return out;
}
Column first_ring_order(ColumnView roots, ColumnView new_roots, int64_t groups) {
    count_ok(groups); Column key(groups, std::numeric_limits<int64_t>::max());
    for (size_t i = 0; i < roots.size(); ++i) { index_ok(roots[i], groups); key[roots[i]] = std::min(key[roots[i]], static_cast<int64_t>(i)); }
    for (size_t i = 0; i < new_roots.size(); ++i) { index_ok(new_roots[i], groups); key[new_roots[i]] = std::min(key[new_roots[i]], static_cast<int64_t>(roots.size() + i)); }
    Column order(groups), rank(groups); std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return key[a] < key[b]; });
    for (int64_t i = 0; i < groups; ++i) rank[order[i]] = i;
    return rank;
}
ExtensionResult extend_components(ColumnView old_dense, ColumnView old_bounds,
    int64_t old_nets, ColumnView sub, ColumnView sub_layers,
    ColumnView sub_starts, ColumnView new_counts, int threads) {
    count_ok(old_nets); ptr_ok(old_bounds, old_dense.size()); same_size(sub_layers, sub_starts);
    int64_t sub_n = 0;
    for (auto c : sub) { count_ok(c); sub_n = std::max(sub_n, c + 1); }
    const size_t previous = old_bounds.size() - 1;
    Column where(previous + new_counts.size(), -1);
    for (size_t i = 0; i < sub_layers.size(); ++i) {
        index_ok(sub_layers[i], where.size()); where[sub_layers[i]] = sub_starts[i];
    }
    for (auto label : old_dense) index_ok(label, old_nets);
    Column u, v;
    for (size_t k = 0; k < previous; ++k) {
        if (where[k] < 0) continue;
        const int64_t count = old_bounds[k + 1] - old_bounds[k];
        if (where[k] > static_cast<int64_t>(sub.size()) - count) throw std::invalid_argument("extension: subrange out of bounds");
        for (int64_t i = 0; i < count; ++i) {
            u.push_back(old_dense[old_bounds[k] + i]); v.push_back(old_nets + sub[where[k] + i]);
        }
    }
    Column cc(old_nets + sub_n);
    int64_t groups = connectivity::edge_components(cc.size(), u.data(), v.data(), u.size(), 0, false, true, threads, cc.data());
    Column fresh;
    for (size_t j = 0; j < new_counts.size(); ++j) {
        count_ok(new_counts[j]); const int64_t at = where[previous + j];
        if (at >= 0 && at > static_cast<int64_t>(sub.size()) - new_counts[j]) throw std::invalid_argument("extension: new subrange out of bounds");
        for (int64_t i = 0; i < new_counts[j]; ++i) fresh.push_back(at >= 0 ? cc[old_nets + sub[at + i]] : groups++);
    }
    Column old_roots(cc.begin(), cc.begin() + old_nets);
    auto rank = first_ring_order(old_roots, fresh, groups);
    ExtensionResult out; out.groups = groups; out.remap.resize(old_nets);
    for (int64_t i = 0; i < old_nets; ++i) out.remap[i] = rank[cc[i]];
    out.labels.resize(old_dense.size() + fresh.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < old_dense.size(); ++i) out.labels[i] = out.remap[old_dense[i]];
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < fresh.size(); ++i) out.labels[old_dense.size() + i] = rank[fresh[i]];
    return out;
}
Column sparse_rows(const SparseGraph& graph) {
    ptr_ok(graph.ptr, graph.indices.size()); Column out(graph.indices.size());
    for (size_t row = 0; row + 1 < graph.ptr.size(); ++row)
        for (int64_t i = graph.ptr[row]; i < graph.ptr[row + 1]; ++i) out[i] = row;
    return out;
}
Column sparse_dense(const SparseGraph& graph, int64_t nodes) {
    count_ok(nodes); ptr_ok(graph.ptr, graph.indices.size()); same_size(graph.indices, graph.data);
    if (graph.ptr.size() != static_cast<size_t>(nodes) + 1) throw std::invalid_argument("CSR: shape mismatch");
    const size_t n = nodes;
    if (n && n > std::numeric_limits<size_t>::max()/n/sizeof(int64_t)) throw std::length_error("CSR: dense matrix too large");
    Column out(n*n, 0);
    for (size_t row = 0; row < n; ++row)
        for (int64_t i = graph.ptr[row]; i < graph.ptr[row + 1]; ++i) {
            index_ok(graph.indices[i], n); out[row*n + graph.indices[i]] = graph.data[i];
        }
    return out;
}
SparseGraph sparse_compare(const SparseGraph& a, const SparseGraph& b) {
    if (a.ptr.size() != b.ptr.size()) throw std::invalid_argument("CSR: shapes differ");
    SparseGraph out; out.ptr.push_back(0);
    for (size_t row = 0; row + 1 < a.ptr.size(); ++row) {
        int64_t i = a.ptr[row], j = b.ptr[row];
        while (i < a.ptr[row + 1] || j < b.ptr[row + 1]) {
            int64_t col, av = 0, bv = 0;
            if (j == b.ptr[row + 1] || (i < a.ptr[row + 1] && a.indices[i] < b.indices[j])) { col = a.indices[i]; av = a.data[i++]; }
            else if (i == a.ptr[row + 1] || b.indices[j] < a.indices[i]) { col = b.indices[j]; bv = b.data[j++]; }
            else { col = a.indices[i]; av = a.data[i++]; bv = b.data[j++]; }
            if (av != bv) { out.indices.push_back(col); out.data.push_back(1); }
        }
        out.ptr.push_back(out.indices.size());
    }
    return out;
}
}  // namespace davinci::port::p5
