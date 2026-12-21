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

#include "hierarchy/layout_database.hpp"

#include "hierarchy/placement_tree.hpp"

#include "io/layout_probe_classify.hpp"

#include <utility>

namespace davinci::hierarchy {

size_t first_invalid_cell_name(const std::vector<CellRecord>& cells);
void local_cell_counts(const std::vector<CellRecord>& cells, bool vertices,
                       uint64_t* out);

std::pair<uint64_t, uint64_t> local_totals(const std::vector<CellRecord>& cells);
void copy_levels(const std::vector<uint16_t>& levels, int64_t* out);
common::BBox selected_extent(const std::vector<CellRecord>& cells,
                             const std::vector<CellId>& tops);
bool has_negative_multiplicity(const int64_t* counts, size_t n);
void box_columns(const std::vector<common::BBox>& boxes, uint8_t* has,
                 int64_t* coords);
int64_t variant_columns(const CellTransRegistry& registry, size_t count, uint32_t* cell,
                     double* mag, double* angle, uint8_t* mirror);
void registry_entries(const CellTransRegistry& registry, const int64_t* rows,
                      size_t count, double* a, double* b, double* c, double* d);
void variant_cell_ids(const CellTransRegistry& registry, size_t count, uint32_t* out);
// Reads can append registry records. A graph admission owns the IDs it saw at open.
inline TypedSpan variant_cell_snapshot(const CellTransRegistry& registry) {
    const auto count = registry.size();
    auto cells = std::make_shared_for_overwrite<uint32_t[]>(count);
    variant_cell_ids(registry, count, cells.get());
    return TypedSpan::from_result<OwnerType::CoreLayout>(cells, std::span(cells.get(), count));
}

void part_columns(const std::vector<LinearPart>& parts, double* angle,
                  double* mag, uint8_t* mirror);

// Caller-owned CSR buffers sized from probe_offsets. Each cell fills its own slice.
struct ProbeColumns {
    uint32_t* keys;
    uint64_t* polygons;
    uint64_t* points;
    uint64_t* estimated;
    int64_t* boxes;
    double* box_area;
    uint32_t* label_keys;
    uint64_t* texts;
    uint64_t* placements;
    uint64_t* sites;
};

void probe_offsets(const std::vector<CellRecord>& cells, uint64_t* offsets,
                   uint64_t* label_offsets);
void probe_columns(const std::vector<CellRecord>& cells, const uint64_t* offsets,
                   const uint64_t* label_offsets, ProbeColumns out);
void probe_points(const std::vector<CellRecord>& cells, const uint64_t* offsets,
                  uint64_t* points);

void classifier_rows(const uint64_t* const* columns, size_t n, io::LayerCountsRow* rows);
void classifier_metrics(const std::vector<io::LayerFormDecision>& decisions,
                        double* reuse, double* share, double* flat_bytes);

} // namespace davinci::hierarchy
