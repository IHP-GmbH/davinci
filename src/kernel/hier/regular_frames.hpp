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

#include "hier/halo_map.hpp"
#include "hier/resolve.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace davinci::hier {

// Operand-retained plan columns. Index vectors refer to original placement
// rows; edges are rebuilt without dead branches. One regularity verdict uses
// local placements, never composed transforms, so cancelling bends count.
// Temporary memory: 33 B/cell, 8 B/graph edge, 8 B/retained placement index,
// 16 B/retained graph edge, 20 B/variant; no occurrence table or geometry read.
struct RegularSelection {
    bool regular = true;
    std::vector<int64_t> singles, arrays, parent, child;
    std::vector<uint8_t> quarter, mirrors, used;
    std::vector<double> angles, magnifications;
};

// Prune before indexing. Owners are variants of either operand, validated
// against variant_cell. Graph levels and placement columns come from the core's
// checked host plan. O(cells log cells + graph edges + placements + rows).
inline RegularSelection retained_regular_plan(const ResolvePlan<int64_t>& input,
    const int64_t* first, int64_t n_first, const int64_t* second, int64_t n_second,
    const int64_t* variant_cell, int64_t variants, const double* angle,
    const double* mag, const uint8_t* mirror) {
    RegularSelection out;
    std::vector<uint8_t> carry(input.n_cells, 0);
    std::vector<int64_t> order(input.n_cells);
    out.used.resize(variants, 0); out.quarter.resize(variants, 0); out.mirrors.resize(variants, 0);
    // A row's own nonidentity transform is not the stored identity-frame
    // contract. Preserve the caller's existing refusal for this case.
    const auto seed = [&](const int64_t* owner, int64_t count) {
        for (int64_t r = 0; r < count; ++r) {
            if (owner[r] < 0 || owner[r] >= variants) throw std::invalid_argument("regular sizing: invalid variant");
            const int64_t cell = variant_cell[owner[r]];
            if (cell < 0 || cell >= input.n_cells) throw std::invalid_argument("regular sizing: invalid cell");
            carry[cell] = 1; out.used[owner[r]] = 1;
            if (angle[owner[r]] != 0.0 || mag[owner[r]] != 1.0 || mirror[owner[r]]) out.regular = false;
        }
    };
    seed(first, n_first); seed(second, n_second);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return input.level[a] > input.level[b]; });
    std::vector<std::vector<int64_t>> parents(input.n_cells);
    for (int64_t e = 0; e < input.n_edges; ++e) parents[input.e_child[e]].push_back(input.e_parent[e]);
    for (int64_t cell : order) if (carry[cell]) for (int64_t parent : parents[cell]) carry[parent] = 1;
    const auto keep = [&](int64_t parent, int64_t child, int64_t variant) {
        if (!carry[child]) return false;
        if (variant < 0 || variant >= variants) throw std::invalid_argument("regular sizing: invalid variant");
        out.used[variant] = 1;
        if (mag[variant] != 1.0 || std::fmod(angle[variant], 90.0) != 0.0) out.regular = false;
        out.parent.push_back(parent); out.child.push_back(child);
        return true;
    };
    for (int64_t k = 0; k < input.n_single; ++k)
        if (keep(input.s_parent[k], input.s_ref_cell[k], input.s_ref_ct[k])) out.singles.push_back(k);
    for (int64_t k = 0; k < input.n_array; ++k)
        if (keep(input.a_parent[k], input.a_ref_cell[k], input.a_ref_ct[k])) out.arrays.push_back(k);
    for (int64_t v = 0; v < variants; ++v) if (out.used[v]) {
        out.quarter[v] = static_cast<uint8_t>(std::fmod(std::floor(angle[v] / 90.0) + 4, 4));
        out.mirrors[v] = mirror[v] != 0;
    }
    out.angles.resize(variants, 0.0); out.magnifications.resize(variants, 1.0);
    for (int64_t v = 0; v < variants; ++v) if (out.used[v]) {
        out.angles[v] = angle[v]; out.magnifications[v] = mag[v];
    }
    return out;
}

// Gather one fixed plan column through retained placement indices. Inputs
// are checked core columns; O(retained rows), 8 B per returned entry.
inline std::vector<int64_t> retained_column(const int64_t* source, const std::vector<int64_t>& ids) {
    std::vector<int64_t> out;
    out.reserve(ids.size());
    for (int64_t id : ids) out.push_back(source[id]);
    return out;
}

// Resolve the safe remainder after local frame sizing, pruning branches with
// no remainder rows before the orthogonal halo index sees them. Inputs are
// validated column views in host_plan units, owner per row and cell per variant;
// all retained placement transforms must be unit quarter turns. Rows occur in
// cell coordinates (as the product's attributed owners hold them). Output is
// resolve_rows' lifted stream, not a flat projection. O(cells + stored placement
// rows + halo search + lifted vertices). Temporary logical memory: 33 B per
// cell (carry, order, parent-vector headers), 8 B per input graph edge, 8 B cell
// per row, 2 B orientation per variant, 48 B per retained SREF / 96 B per
// retained AREF and 16 B per retained graph edge, plus vector capacity slack,
// allocation overhead and the halo/resolve indexes.
// No occurrence table is made. A malformed owner/window or a remaining bent
// placement refuses before any geometry is read by the index.
inline void resolve_regular_frames(const ResolvePlan<int64_t>& input,
                                    const ResolveRows<int64_t>& input_rows, uint64_t vertices,
                                    const int64_t* owner, const int64_t* variant_cell,
                                    int64_t variants, const double* angle, const double* mag,
                                    const uint8_t* mirror, int64_t halo, int threads,
                                    ResolveAnswer<int64_t>& out) {
    const auto selection = retained_regular_plan(input, owner, input_rows.n, nullptr, 0,
        variant_cell, variants, angle, mag, mirror);
    if (!selection.regular) throw std::invalid_argument("regular sizing: a retained placement bends its frame");
    const auto& quarter = selection.quarter;
    const auto& mirrors = selection.mirrors;
    std::vector<int64_t> row_cell(input_rows.n), singles[5], arrays[11], single_code, array_code;
    for (int64_t r = 0; r < input_rows.n; ++r) {
        if (input_rows.starts[r] < 0 || input_rows.sizes[r] < 0 ||
            uint64_t(input_rows.starts[r]) > vertices ||
            uint64_t(input_rows.sizes[r]) > vertices - uint64_t(input_rows.starts[r]))
            throw std::invalid_argument("regular sizing: invalid row window");
        row_cell[r] = variant_cell[owner[r]];
    }
    for (int64_t k : selection.singles) {
        singles[0].push_back(input.s_parent[k]); singles[1].push_back(input.s_ref_cell[k]);
        singles[2].push_back(input.s_ref_ct[k]); singles[3].push_back(input.s_dx[k]); singles[4].push_back(input.s_dy[k]);
        single_code.push_back(quarter[input.s_ref_ct[k]] + 4 * mirrors[input.s_ref_ct[k]]);
    }
    for (int64_t k : selection.arrays) {
        const int64_t values[] = {input.a_parent[k], input.a_ref_cell[k], input.a_ref_ct[k],
            input.a_x[k], input.a_y[k], input.a_cols[k], input.a_rows[k], input.a_csx[k], input.a_csy[k], input.a_rsx[k], input.a_rsy[k]};
        for (int c = 0; c < 11; ++c) arrays[c].push_back(values[c]);
        array_code.push_back(quarter[input.a_ref_ct[k]] + 4 * mirrors[input.a_ref_ct[k]]);
    }
    ResolvePlan<int64_t> plan = input;
    plan.e_parent = selection.parent.data(); plan.e_child = selection.child.data(); plan.n_edges = selection.parent.size();
    plan.vq = quarter.data(); plan.vm = mirrors.data();
    plan.n_single = singles[0].size(); plan.s_parent = singles[0].data(); plan.s_ref_cell = singles[1].data();
    plan.s_ref_ct = singles[2].data(); plan.s_dx = singles[3].data(); plan.s_dy = singles[4].data();
    plan.n_array = arrays[0].size(); plan.a_parent = arrays[0].data(); plan.a_ref_cell = arrays[1].data();
    plan.a_ref_ct = arrays[2].data(); plan.a_x = arrays[3].data(); plan.a_y = arrays[4].data();
    plan.a_cols = arrays[5].data(); plan.a_rows = arrays[6].data(); plan.a_csx = arrays[7].data();
    plan.a_csy = arrays[8].data(); plan.a_rsx = arrays[9].data(); plan.a_rsy = arrays[10].data();
    HierarchyView hierarchy;
    hierarchy.cell_count = plan.n_cells; hierarchy.tops = {plan.top};
    hierarchy.n_sref = plan.n_single; hierarchy.s_parent = plan.s_parent; hierarchy.s_child = plan.s_ref_cell;
    hierarchy.s_code = single_code.data(); hierarchy.s_x = plan.s_dx; hierarchy.s_y = plan.s_dy;
    hierarchy.n_aref = plan.n_array; hierarchy.a_parent = plan.a_parent; hierarchy.a_child = plan.a_ref_cell;
    hierarchy.a_code = array_code.data(); hierarchy.a_x = plan.a_x; hierarchy.a_y = plan.a_y;
    hierarchy.a_cols = plan.a_cols; hierarchy.a_rows = plan.a_rows; hierarchy.a_cx = plan.a_csx;
    hierarchy.a_cy = plan.a_csy; hierarchy.a_rx = plan.a_rsx; hierarchy.a_ry = plan.a_rsy;
    ResolveRows<int64_t> rows = input_rows;
    rows.cell = row_cell.data();
    const RowsView row_view{rows.x, rows.y, true, rows.sizes, rows.cell, rows.n};
    std::vector<int64_t> first, second, lattice;
    if (!halo_map_columns(hierarchy, row_view, plan.top, halo, threads, nullptr,
                          first, second, lattice, halo == 0))
        throw std::runtime_error("regular sizing: halo index refused");
    resolve_rows(plan, rows, first.data(), second.data(), first.size(), lattice.data(),
                  lattice.size() / 3, threads, out);
}
}  // namespace davinci::hier
