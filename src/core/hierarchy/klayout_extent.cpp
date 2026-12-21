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

// THE REFERENCE'S `extent`, BY PROBING: the chosen top cell's box over every
// layer and text of the file, exactly as the reference's cell box is built
// (Cell::update_bbox), from what the open already holds -- each cell's own
// box per layer key (the probe's LayerTally / LabelTally kx0..ky1: GDS from
// its walk, OASIS from its index) and the placement tables. No layer is read,
// no shape is built.
//
// The walk goes up the hierarchy, deepest cells first. A cell's box is its own
// shapes' box grown by each placement's child box carried into it:
//   * a quarter-turn placement carries the child's box exactly (two corners);
//   * any other placement -- an angle off the quarter turn, a magnification --
//     carries it PER LAYER, as the reference does: each layer's box is carried
//     (four corners, each rounded) and the cell's box is the union of those,
//     which is smaller than carrying the union. So the cells beneath such a
//     placement keep their per-layer boxes; every other cell keeps one box.
//   * the displacement and an array's lattice span are added after the
//     corners are rounded (the reference's raw box, box * box).
// O(cells + placements) for the usual layout; per (cell, key) only beneath a
// placement off the quarter turn.

#include "geometry/klayout_box.hpp"
#include "hierarchy/layout_database.hpp"
#include "hierarchy/placement_tree.hpp"
#include "hierarchy/registries.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace davinci::hierarchy {

namespace {

namespace kl = davinci::geometry::klayout;

int64_t coordinate(const common::CoordColumn& column, std::size_t row) {
    return column.width == common::CoordWidth::Int32 ? static_cast<int64_t>(column.v32[row])
                                                     : column.v64[row];
}

using KeyBoxes = std::unordered_map<uint32_t, kl::KBox>;

// A cell's own box per key: its shapes' and its texts' (texts share the key
// space: a text on layer 8/25 is on the same layer as a boundary on 8/25).
void own_key_boxes(const CellRecord& cell, KeyBoxes& out) {
    for (const io::LayerTally& t : cell.local_layer_tallies) {
        if (t.kx0 > t.kx1) continue;
        out[t.key].add(kl::KBox {t.kx0, t.ky0, t.kx1, t.ky1});
    }
    for (const io::LabelTally& t : cell.local_label_tallies) {
        if (t.kx0 > t.kx1) continue;
        out[t.key].add(kl::KBox {t.kx0, t.ky0, t.kx1, t.ky1});
    }
}

kl::KBox own_box(const CellRecord& cell) {
    kl::KBox box;
    for (const io::LayerTally& t : cell.local_layer_tallies) {
        if (t.kx0 <= t.kx1) box.add(kl::KBox {t.kx0, t.ky0, t.kx1, t.ky1});
    }
    for (const io::LabelTally& t : cell.local_label_tallies) {
        if (t.kx0 <= t.kx1) box.add(kl::KBox {t.kx0, t.ky0, t.kx1, t.ky1});
    }
    return box;
}

} // namespace

std::vector<int64_t> PlacementTree::klayout_cell_box(uint32_t top_cell) const {
    if (top_cell >= m_cell_count) throw std::out_of_range("klayout_cell_box: cell outside the layout");
    const DesignRegistry& design = m_db->geometry().design;
    const std::vector<CellRecord>& cells = m_db->cells();
    // the reference's reader tolerances for a quarter turn and a unit
    // magnification: 1e-9 in GDS, 1e-6 in OASIS
    const bool oasis = m_db->backend() == LayoutDatabase::Backend::Oasis;
    const double tolerance = oasis ? 1e-6 : 1e-9;

    // Reached cells, deepest first (a child's level is past its parent's).
    std::vector<uint32_t> order;
    order.reserve(m_cell_count);
    for (uint32_t c = 0; c < m_cell_count; ++c) {
        if (m_reached.empty() || m_reached[c]) order.push_back(c);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t a, uint32_t b) { return m_level[a] < m_level[b]; });

    // Each placement's linear part, by the reference's reader rules, once per
    // variant (placements share their child's few transforms).
    const std::size_t variants = design.variants.size();
    std::vector<kl::Linear> linear_of_variant(variants);
    std::vector<uint8_t> known(variants, 0);
    const auto linear = [&](uint32_t ref) -> const kl::Linear& {
        const uint32_t variant = is_lattice(ref) ? design.arrays.ref_cell_trans_id[ref - m_single_count]
                                                 : design.instances.ref_cell_trans_id[ref];
        if (variant >= variants) throw std::out_of_range("klayout_cell_box: placement variant outside the registry");
        if (!known[variant]) {
            const CellTransform t = design.variants.transform_of(variant);
            linear_of_variant[variant] =
                kl::linear_of(t.angle_degrees, t.magnification, t.x_reflection, tolerance, tolerance);
            known[variant] = 1;
        }
        return linear_of_variant[variant];
    };
    const auto raw = [&](uint32_t ref) {
        if (!is_lattice(ref)) {
            const int64_t x = coordinate(design.instances.x, ref), y = coordinate(design.instances.y, ref);
            return kl::raw_box(x, y, 0, 0, 1, 0, 0, 1);
        }
        const ArrayInstanceArray& a = design.arrays;
        const uint32_t row = ref - m_single_count;
        return kl::raw_box(coordinate(a.x, row), coordinate(a.y, row), coordinate(a.col_step_x, row),
                           coordinate(a.col_step_y, row), static_cast<int64_t>(a.columns[row]),
                           coordinate(a.row_step_x, row), coordinate(a.row_step_y, row),
                           static_cast<int64_t>(a.rows[row]));
    };

    // The cells beneath a placement off the quarter turn keep per-key boxes.
    std::vector<uint8_t> per_key(m_cell_count, 0);
    bool any_complex = false;
    for (const uint32_t c : order) {          // top-down: parents before children
        for (const uint32_t* r = outgoing_begin(c); r != outgoing_end(c); ++r) {
            const uint32_t d = child_cell(*r);
            if (per_key[c] || linear(*r).complex) {
                per_key[d] = 1;
                any_complex = true;
            }
        }
    }

    std::vector<kl::KBox> total(m_cell_count);
    std::unordered_map<uint32_t, KeyBoxes> keyed;   // only the per-key cells
    for (auto it = order.rbegin(); it != order.rend(); ++it) {   // deepest first
        const uint32_t c = *it;
        if (any_complex && per_key[c]) {
            KeyBoxes& mine = keyed[c];
            own_key_boxes(cells[c], mine);
            for (const uint32_t* r = outgoing_begin(c); r != outgoing_end(c); ++r) {
                const uint32_t d = child_cell(*r);
                const auto found = keyed.find(d);
                if (found == keyed.end()) continue;
                const kl::Linear& lin = linear(*r);
                const kl::KBox sites = raw(*r);
                for (const auto& [key, box] : found->second) {
                    mine[key].add(kl::convolved(kl::carried(lin, box), sites));
                }
            }
            kl::KBox all;
            for (const auto& [key, box] : mine) all.add(box);
            total[c] = all;
            continue;
        }
        kl::KBox box = own_box(cells[c]);
        for (const uint32_t* r = outgoing_begin(c); r != outgoing_end(c); ++r) {
            const uint32_t d = child_cell(*r);
            const kl::Linear& lin = linear(*r);
            const kl::KBox sites = raw(*r);
            if (lin.complex) {
                const auto found = keyed.find(d);
                if (found == keyed.end()) continue;
                for (const auto& [key, child] : found->second) {
                    box.add(kl::convolved(kl::carried(lin, child), sites));
                }
            } else if (!total[d].empty()) {
                box.add(kl::convolved(kl::carried(lin, total[d]), sites));
            }
        }
        total[c] = box;
    }
    const kl::KBox& top = total[top_cell];
    if (top.empty()) return {};
    return {top.x0, top.y0, top.x1, top.y1};
}

} // namespace davinci::hierarchy
