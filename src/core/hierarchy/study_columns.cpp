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

#include "hierarchy/study_columns.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>
#include <ranges>
#include <stdexcept>

namespace davinci::hierarchy {
namespace {

// Strict UTF-8, including the overlong, surrogate and maximum-scalar bounds.
// The binding decodes the first failing string to produce the codec's own error.
bool valid_utf8(std::string_view name) {
    size_t i = 0;
    while (i < name.size()) {
        const auto lead = static_cast<unsigned char>(name[i++]);
        if (lead < 0x80) continue;
        if (lead < 0xc2 || lead > 0xf4) return false;
        const size_t tail = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (name.size() - i < tail) return false;
        const auto second = static_cast<unsigned char>(name[i]);
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
            return false;
        for (size_t end = i + tail; i < end; ++i) {
            if ((static_cast<unsigned char>(name[i]) & 0xc0) != 0x80) return false;
        }
    }
    return true;
}

} // namespace

size_t first_invalid_cell_name(const std::vector<CellRecord>& cells) {
    return std::find_if_not(cells.begin(), cells.end(), [](const CellRecord& cell) {
        return valid_utf8(cell.name);
    }) - cells.begin();
}

std::vector<CellId> LayoutDatabase::cell_name_rows(const std::string& name) const {
    if (m_cell_by_name.size() == m_cells.size()) {
        const CellId id = find_cell(name);
        if (id == kInvalidCellId) return {};
        return {id};
    }
    // A duplicate (or an adopted OASIS name) may have no unique index entry.
    auto matches = m_cells | std::views::filter([&](const CellRecord& cell) {
        return cell.name == name;
    });
    std::vector<CellId> ids;
    std::ranges::transform(matches, std::back_inserter(ids), &CellRecord::id);
    return ids;
}

void local_cell_counts(const std::vector<CellRecord>& cells, bool vertices,
                       uint64_t* out) {
    if (vertices)
        std::ranges::transform(cells, out, &CellRecord::local_vertex_count);
    else
        std::ranges::transform(cells, out, &CellRecord::local_element_count);
}

std::pair<uint64_t, uint64_t> local_totals(const std::vector<CellRecord>& cells) {
    using Counts = std::pair<uint64_t, uint64_t>;
    return std::accumulate(cells.begin(), cells.end(), Counts{},
                           [](Counts sum, const CellRecord& cell) -> Counts {
        return {sum.first + cell.local_element_count, sum.second + cell.local_vertex_count};
    });
}

void copy_levels(const std::vector<uint16_t>& levels, int64_t* out) {
    std::ranges::copy(levels, out);
}

common::BBox selected_extent(const std::vector<CellRecord>& cells,
                             const std::vector<CellId>& tops) {
    if (std::ranges::any_of(tops, [&](CellId id) { return id >= cells.size(); }))
        throw std::out_of_range("cell id outside layout");
    return std::accumulate(tops.begin(), tops.end(), common::BBox{},
                           [&](common::BBox box, CellId id) {
        box.merge(cells[id].total_bbox);
        return box;
    });
}

bool has_negative_multiplicity(const int64_t* counts, size_t n) {
    return std::any_of(counts, counts + n, [](int64_t count) { return count < 0; });
}

void box_columns(const std::vector<common::BBox>& boxes, uint8_t* has,
                 int64_t* coords) {
    const size_t n = boxes.size();
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        const auto& box = boxes[i];
        const bool valid = !box.is_empty();
        has[i] = valid;
        coords[i] = valid ? box.min_x : 0;
        coords[n + i] = valid ? box.min_y : 0;
        coords[2 * n + i] = valid ? box.max_x : 0;
        coords[3 * n + i] = valid ? box.max_y : 0;
    }
}

int64_t variant_columns(const CellTransRegistry& registry, size_t count, uint32_t* cell,
                     double* mag, double* angle, uint8_t* mirror) {
    // Reads may append new variants between sizing and filling the snapshot.
    int64_t max_cell = -1;
    #pragma omp simd reduction(max:max_cell)
    for (size_t i = 0; i < count; ++i) {
        cell[i] = registry.records()[i].cell;
        max_cell = std::max(max_cell, static_cast<int64_t>(cell[i]));
        mag[i] = registry.mag_column()[i];
        angle[i] = registry.angle_column()[i];
        mirror[i] = registry.mirror_column()[i] != 0;
    }
    return max_cell + 1;
}

void variant_cell_ids(const CellTransRegistry& registry, size_t count, uint32_t* out) {
    std::ranges::transform(registry.records() | std::views::take(count), out,
                           &CellTransRecord::cell);
}

void registry_entries(const CellTransRegistry& registry, const int64_t* rows,
                      size_t count, double* a, double* b, double* c, double* d) {
    linear_entries_columns(registry.angle_column().data(), registry.mag_column().data(),
                          registry.mirror_column().data(), count, a, b, c, d, rows, registry.size());
}

void part_columns(const std::vector<LinearPart>& parts, double* angle,
                  double* mag, uint8_t* mirror) {
    const size_t n = parts.size();
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        angle[i] = parts[i].angle_degrees;
        mag[i] = parts[i].magnification;
        mirror[i] = parts[i].mirror;
    }
}

void probe_offsets(const std::vector<CellRecord>& cells, uint64_t* offsets,
                   uint64_t* label_offsets) {
    offsets[0] = 0;
    std::transform_inclusive_scan(cells.begin(), cells.end(), offsets + 1, std::plus<>{},
        [](const CellRecord& cell) { return uint64_t(cell.local_layer_tallies.size()); });
    if (label_offsets) {
        label_offsets[0] = 0;
        std::transform_inclusive_scan(cells.begin(), cells.end(), label_offsets + 1, std::plus<>{},
            [](const CellRecord& cell) { return uint64_t(cell.local_label_tallies.size()); });
    }
}

void probe_columns(const std::vector<CellRecord>& cells, const uint64_t* offsets,
                   const uint64_t* label_offsets, ProbeColumns out) {
    #pragma omp simd
    for (size_t i = 0; i < cells.size(); ++i) {
        const CellRecord& cell = cells[i];
        out.placements[i] = cell.placement_rows;
        out.sites[i] = cell.placement_sites;
        size_t row = offsets[i];
        for (const auto& tally : cell.local_layer_tallies) {
            out.keys[row] = tally.key;
            out.polygons[row] = tally.polygons;
            out.points[row] = tally.points;
            out.estimated[row] = tally.estimated_points;
            out.boxes[4 * row] = tally.x0;
            out.boxes[4 * row + 1] = tally.y0;
            out.boxes[4 * row + 2] = tally.x1;
            out.boxes[4 * row + 3] = tally.y1;
            out.box_area[row] = tally.shape_box_area;
            ++row;
        }
        row = label_offsets[i];
        for (const auto& tally : cell.local_label_tallies) {
            out.label_keys[row] = tally.key;
            out.texts[row++] = tally.texts;
        }
    }
}

void probe_points(const std::vector<CellRecord>& cells, const uint64_t* offsets,
                  uint64_t* points) {
    #pragma omp simd
    for (size_t i = 0; i < cells.size(); ++i) {
        const auto& tallies = cells[i].local_layer_tallies;
        if (!tallies.empty())
            std::ranges::transform(tallies, points + offsets[i], &io::LayerTally::points);
    }
}

void classifier_rows(const uint64_t* const* columns, size_t n, io::LayerCountsRow* rows) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i)
        rows[i] = {columns[0][i], columns[1][i], columns[2][i], columns[3][i], columns[4][i]};
}

void classifier_metrics(const std::vector<io::LayerFormDecision>& decisions,
                        double* reuse, double* share, double* flat_bytes) {
    const size_t n = decisions.size();
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        reuse[i] = decisions[i].reuse;
        share[i] = decisions[i].top_share;
        flat_bytes[i] = decisions[i].flat_bytes;
    }
}

} // namespace davinci::hierarchy
