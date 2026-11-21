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
#pragma once
#include "hier/regular_frames.hpp"
#include "bridge/distance.hpp"
#include "bridge/rings.hpp"
#include "api/polygon_set.hpp"
#include <array>
#include <map>
#include <set>

namespace davinci::hier {
// Validated source rows with identity variant attribution. Pointer lifetime is
// the binding's call; no owning copy of unaffected vertices on entry.
struct FrameCheckRows {
    const int64_t *x, *y, *starts, *sizes, *owners;
    int64_t rows, vertices;
};
using FramePair = std::array<int64_t, 8>;

// Checked byte bound before growing any class-check output. Includes live
// native columns, capacity slack and the binding's result copies. O(1).
inline void frame_check_memory(__int128 bytes, uint64_t budget) {
    if (bytes > budget) throw std::bad_alloc();
}

// Bound a regular resolution by its fully projected count, without forming
// images. O(cells log cells + placements + rows), 48 B/cell plus up to
// 32 B/placement for the temporary adjacency. This conservative
// preflight may refuse a resolution that would lift fewer images; it prevents
// the unbudgeted resolver from allocating beyond the run box.
inline __int128 frame_check_bound(const ResolvePlan<int64_t>& p,
    const FrameCheckRows& a, const FrameCheckRows& b, const int64_t* cells,
    int64_t variants, uint64_t budget) {
    frame_check_memory(__int128(p.n_cells) * 128 + __int128(p.n_single + p.n_array) * 256, budget);
    std::vector<__int128> count(p.n_cells, 0);
    std::vector<int64_t> order(p.n_cells);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) { return p.level[x] < p.level[y]; });
    count[p.top] = 1;
    std::vector<std::vector<std::pair<int64_t, int64_t>>> children(p.n_cells);
    for (int64_t k = 0; k < p.n_single; ++k) children[p.s_parent[k]].push_back({p.s_ref_cell[k], 1});
    for (int64_t k = 0; k < p.n_array; ++k) {
        const __int128 sites = __int128(p.a_cols[k]) * p.a_rows[k];
        if (sites < 0 || sites > INT64_MAX) throw std::overflow_error("regular check: array count overflow");
        children[p.a_parent[k]].push_back({p.a_ref_cell[k], int64_t(sites)});
    }
    // Counts saturate above the budget: no large product can wrap int128.
    for (int64_t cell : order) for (auto [child, sites] : children[cell])
        count[child] = std::min(__int128(budget) + 1, count[child] + count[cell] * sites);
    __int128 bytes = __int128(p.n_cells) * 128 + __int128(p.n_single + p.n_array) * 256;
    for (const auto* side : {&a, &b}) for (int64_t r = 0; r < side->rows; ++r) {
        if (side->owners[r] < 0 || side->owners[r] >= variants || side->sizes[r] < 0)
            throw std::invalid_argument("regular check: invalid row attribution");
        if (cells[side->owners[r]] < 0 || cells[side->owners[r]] >= p.n_cells)
            throw std::invalid_argument("regular check: invalid cell");
        bytes += std::max(__int128(1), count[cells[side->owners[r]]]) *
            (__int128(side->sizes[r]) * 128 + 512);
        frame_check_memory(bytes, budget);
    }
    return bytes;
}

// Insert once, ordering the two edges of a symmetric pair only. O(log pairs),
// 64 B payload per output pair plus the ordered set's node links/alignment.
inline void keep_frame_pair(std::set<FramePair>& out, FramePair row, bool symmetric, uint64_t budget, __int128 live) {
    if (symmetric && std::lexicographical_compare(row.begin() + 4, row.end(), row.begin(), row.begin() + 4))
        for (int c = 0; c < 4; ++c) std::swap(row[c], row[c + 4]);
    if (out.find(row) == out.end()) {
        frame_check_memory(live + (__int128(out.size()) + 1) * 384, budget);
        out.insert(row);
    }
}

// Stream a marker's occurrences up the pruned regular plan. No table of
// occurrences: O(depth) stack, O(placements visited * marker count). All
// transforms are integer isometries, including lattice displacements.
inline void expand_frame_pair(const ResolvePlan<int64_t>& p, int64_t cell,
    const FramePair& row, bool symmetric, const std::vector<std::vector<int64_t>>& incoming,
    std::set<FramePair>& out, uint64_t budget, __int128 live, int depth = 0) {
    if (depth > 300) throw std::runtime_error("regular check: placement depth exceeds 300");
    if (cell == p.top) { keep_frame_pair(out, row, symmetric, budget, live); return; }
    for (int64_t ref : incoming[cell]) {
        const bool array = ref >= p.n_single;
        const int64_t k = array ? ref - p.n_single : ref;
        const int64_t variant = array ? p.a_ref_ct[k] : p.s_ref_ct[k];
        const int64_t parent = array ? p.a_parent[k] : p.s_parent[k];
        const int64_t count = array ? p.a_cols[k] * p.a_rows[k] : 1;
        for (int64_t site = 0; site < count; ++site) {
            const int64_t dx = array ? p.a_x[k] + (site % p.a_cols[k]) * p.a_csx[k] +
                (site / p.a_cols[k]) * p.a_rsx[k] : p.s_dx[k];
            const int64_t dy = array ? p.a_y[k] + (site % p.a_cols[k]) * p.a_csy[k] +
                (site / p.a_cols[k]) * p.a_rsy[k] : p.s_dy[k];
            FramePair placed;
            for (int c = 0; c < 8; c += 2) {
                int64_t x = row[c], y = p.vm[variant] ? -row[c + 1] : row[c + 1];
                switch (p.vq[variant]) {
                    case 1: { const int64_t tmp = x; x = -y; y = tmp; break; }
                    case 2: x = -x; y = -y; break;
                    case 3: { const int64_t tmp = x; x = y; y = -tmp; break; }
                }
                placed[c] = x + dx; placed[c + 1] = y + dy;
            }
            if (p.vm[variant]) for (int edge = 0; edge < 8; edge += 4) {
                std::swap(placed[edge], placed[edge + 2]); std::swap(placed[edge + 1], placed[edge + 3]);
            }
            expand_frame_pair(p, parent, placed, symmetric, incoming, out, budget, live, depth + 1);
        }
    }
}

// Resolve both operands together, measure merged rows once per resolution
// frame with the route's flat kernel, stream markers through regular frames.
// The caller supplies a retained regular plan and checked source columns.
// Reach has already closed the local patch; remaining bends must refuse.
// Memory: combined stored stream (16 B/vertex + 24 B/row), resolve's documented
// indexes/copies, 16 B/resolved vertex + 8 B/resolved row in frame buckets,
// one frame's merged regions/kernel buffers, 8 B/placement incoming index,
// then the output set (64 B/pair plus node overhead). No all-image table.
inline std::vector<int64_t> regular_check_pairs(const ResolvePlan<int64_t>& plan,
    const FrameCheckRows& a, const FrameCheckRows& b, const int64_t* variant_cell,
    int64_t variants, const double* angle, const double* mag, const uint8_t* mirror,
    uint32_t key, int64_t halo, const checks::CheckOptions& options, bool symmetric, uint64_t budget) {
    const __int128 live = frame_check_bound(plan, a, b, variant_cell, variants, budget);
    std::vector<int64_t> x, y, starts, sizes, owners;
    for (const auto* side : {&a, &b}) {
        for (int64_t r = 0; r < side->rows; ++r) {
            const int64_t start = side->starts[r], size = side->sizes[r];
            if (start < 0 || size < 0 || start > side->vertices || size > side->vertices - start)
                throw std::invalid_argument("regular check: invalid row window");
            starts.push_back(x.size()); sizes.push_back(size); owners.push_back(side->owners[r]);
            x.insert(x.end(), side->x + start, side->x + start + size);
            y.insert(y.end(), side->y + start, side->y + start + size);
        }
    }
    ResolveRows<int64_t> rows;
    rows.n = sizes.size(); rows.x = x.data(); rows.y = y.data(); rows.starts = starts.data(); rows.sizes = sizes.data();
    ResolveAnswer<int64_t> resolved;
    resolve_regular_frames(plan, rows, x.size(), owners.data(), variant_cell, variants, angle, mag, mirror, halo, 1, resolved);
    struct Bucket { bridge::RingStream side[2]; };
    std::map<int64_t, Bucket> buckets;
    size_t offset = 0;
    for (size_t r = 0; r < resolved.sizes.size(); ++r) {
        auto& stream = buckets[resolved.frame[r]].side[resolved.pid[r] >= a.rows];
        const int64_t size = resolved.sizes[r];
        stream.sizes.push_back(size);
        stream.x.insert(stream.x.end(), resolved.x.begin() + offset, resolved.x.begin() + offset + size);
        stream.y.insert(stream.y.end(), resolved.y.begin() + offset, resolved.y.begin() + offset + size);
        offset += size;
    }
    std::vector<std::vector<int64_t>> incoming(plan.n_cells);
    for (int64_t k = 0; k < plan.n_single; ++k) incoming[plan.s_ref_cell[k]].push_back(k);
    for (int64_t k = 0; k < plan.n_array; ++k) incoming[plan.a_ref_cell[k]].push_back(plan.n_single + k);
    std::set<FramePair> unique;
    for (auto& [cell, bucket] : buckets) {
        auto& sa = bucket.side[0]; auto& sb = bucket.side[1];
        auto mine = bridge::polygon_set_from_rings(key, sa.x.data(), sa.y.data(), sa.sizes.data(), sa.sizes.size(), true);
        auto other = bridge::polygon_set_from_rings(key, sb.x.data(), sb.y.data(), sb.sizes.data(), sb.sizes.size(), true);
        bridge::PairColumns columns;
        bridge::region_distance_pairs(*mine, options.pool == 0 ? other.get() : nullptr,
            checks::CompareOp::Lt, options, true, columns);
        const auto* data = static_cast<const int64_t*>(columns.data());
        for (int64_t r = 0; r < columns.rows(); ++r) {
            FramePair pair;
            for (int c = 0; c < 8; ++c) pair[c] = data[c * columns.rows() + r];
            expand_frame_pair(plan, cell, pair, symmetric, incoming, unique, budget, live);
        }
    }
    std::vector<int64_t> out;
    out.reserve(unique.size() * 8);
    for (const auto& row : unique) out.insert(out.end(), row.begin(), row.end());
    return out;
}

// Halo columns of the already pruned regular plan. O(index + halo search),
// one cell id per stored row; the source vertex stream must be contiguous.
inline void retained_halo_pairs(const ResolvePlan<int64_t>& p, const FrameCheckRows& rows,
    const int64_t* variant_cell, int64_t variants, int64_t halo, bool exact,
    std::vector<int64_t>& first, std::vector<int64_t>& second, std::vector<int64_t>& lattice) {
    std::vector<int64_t> cell(rows.rows), sc(p.n_single), ac(p.n_array);
    int64_t offset = 0;
    for (int64_t r = 0; r < rows.rows; ++r) {
        if (rows.owners[r] < 0 || rows.owners[r] >= variants || rows.starts[r] != offset || rows.sizes[r] < 0)
            throw std::invalid_argument("retained halo: invalid row columns");
        offset += rows.sizes[r]; cell[r] = variant_cell[rows.owners[r]];
    }
    if (offset != rows.vertices) throw std::invalid_argument("retained halo: vertices do not tile rows");
    for (int64_t k = 0; k < p.n_single; ++k) sc[k] = p.vq[p.s_ref_ct[k]] + 4 * p.vm[p.s_ref_ct[k]];
    for (int64_t k = 0; k < p.n_array; ++k) ac[k] = p.vq[p.a_ref_ct[k]] + 4 * p.vm[p.a_ref_ct[k]];
    HierarchyView h;
    h.cell_count = p.n_cells; h.tops = {p.top};
    h.n_sref = p.n_single; h.s_parent = p.s_parent; h.s_child = p.s_ref_cell;
    h.s_code = sc.data(); h.s_x = p.s_dx; h.s_y = p.s_dy;
    h.n_aref = p.n_array; h.a_parent = p.a_parent; h.a_child = p.a_ref_cell;
    h.a_code = ac.data(); h.a_x = p.a_x; h.a_y = p.a_y;
    h.a_cols = p.a_cols; h.a_rows = p.a_rows; h.a_cx = p.a_csx;
    h.a_cy = p.a_csy; h.a_rx = p.a_rsx; h.a_ry = p.a_rsy;
    const RowsView view{rows.x, rows.y, true, rows.sizes, cell.data(), rows.rows};
    if (!halo_map_columns(h, view, p.top, halo, 1, nullptr, first, second, lattice, exact))
        throw std::runtime_error("retained halo: index refused");
}

// Join two column-major pair answers as an exact set. Inputs have eight
// columns of n entries. O((na+nb) log(na+nb)); output payload 64 B/pair.
inline std::vector<int64_t> join_frame_pairs(const int64_t* a, int64_t na,
    const int64_t* b, int64_t nb, bool symmetric, uint64_t budget) {
    const __int128 live = __int128(na + nb) * 128;
    frame_check_memory(live, budget);
    std::set<FramePair> unique;
    for (const auto& side : {std::make_pair(a, na), std::make_pair(b, nb)}) {
        for (int64_t r = 0; r < side.second; ++r) {
            FramePair pair;
            for (int c = 0; c < 8; ++c) pair[c] = side.first[c * side.second + r];
            keep_frame_pair(unique, pair, symmetric, budget, live);
        }
    }
    std::vector<int64_t> out;
    out.reserve(unique.size() * 8);
    for (const auto& row : unique) out.insert(out.end(), row.begin(), row.end());
    return out;
}
}  // namespace davinci::hier
